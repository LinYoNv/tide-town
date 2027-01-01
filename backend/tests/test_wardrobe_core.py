"""Comprehensive core unit & API tests for Wardrobe v2 migrations, assets, CRUD, AI & Plan B gifts.

Covers all 7 core wardrobe acceptance dimensions:
1. SCHEMA_VERSION >= 2 & idempotent v1 -> v2+ DB migration (preserving pre-existing rows).
2. Wardrobe image asset upload (PNG magic check, spoofed extension reject, auth protection,
   Cache-Control: private, no-cache + ETag + 304, replace/delete disk GC).
3. Wardrobe CRUD strictly isolated by character_id (cross-character wear rejected 400/404),
   favorites, category & search filters, verbatim description preservation.
4. Wearing outfit updates character_states.current_outfit_json + writes character_outfit_logs +
   increments wear_count/last_worn_date + syncs daily_outfit_by_char_date; lock/unlock; weather patch.
5. AI starter wardrobe preview ([STUB], verified zero DB writes) + batch confirm persistence.
6. AI visual outfit recognition ([STUB], verified multimodal image payload + schedule_revisor failure
   auto-fallback to chat_main + clear Chinese error without fabrication when both routes fail).
7. Interactive chat outfit change & gift storage ([STUB]):
   (a) 1v1 explicit attribution auto-storage + independent chat image copy + undo-gift restoring previous outfit;
   (b) Two-message photo lookback ("send photo first, then say '这是新衣服' in next message");
   (c) Plan B ambiguous multi-character room gift: NEVER auto-writes to wardrobe_items, creates persistent
       wardrobe_pending_gifts & broadcasts wardrobe.gift_pending, followed by claim (single / dual with
       independent image copies / wear_now) and dismiss (disk image GC).
"""

from __future__ import annotations

import json
import sqlite3
import struct
import zlib
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.api import characters as characters_api
from app.api import wardrobe as wardrobe_api
from app.auth.service import AuthService
from app.chat.timeline_service import resolve_upload_file, validate_and_save_upload
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import SCHEMA_VERSION, run_migrations
from app.llm.client import LLMResult
from app.runtime import AppContainer
from app.world.wardrobe_assets import resolve_wardrobe_asset
from app.world.wardrobe_service import WardrobeService
from app.world.wardrobe_store import (
    get_current_outfit,
    list_outfit_logs,
    list_pending_gifts,
    list_wardrobe_items,
    wear_outfit,
)

TEST_PASSWORD = "WardrobeCorePassword!2026"


def _make_png(rgb: tuple[int, int, int] = (200, 109, 78)) -> bytes:
    """Create a valid minimal 1x1 PNG with genuine PNG magic bytes and CRC."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes([0, rgb[0], rgb[1], rgb[2]]))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


class RecordingWSHub:
    """In-memory WS hub capturing broadcast events."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


class StubWardrobeLLM:
    """[STUB] Deterministic LLM client recording calls and dispatching queued or callback responses."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any]], Any] | None = None,
        responses: list[Any] | None = None,
    ) -> None:
        self._handler = handler
        self._responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> LLMResult:
        call_record = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": messages,
            "manifest": manifest,
            "character_id": character_id,
            "params": params,
        }
        self.calls.append(call_record)

        if self._handler is not None:
            outcome = self._handler(call_record)
        elif self._responses:
            outcome = self._responses.pop(0)
        else:
            raise RuntimeError("StubWardrobeLLM ran out of queued responses")

        if isinstance(outcome, Exception):
            raise outcome

        content = outcome if isinstance(outcome, str) else json.dumps(outcome, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_wardrobe_trace_{len(self.calls)}",
            provider_id="stub_provider",
            model_id=f"stub-{purpose}",
            latency_ms=8,
        )


def _build_wardrobe_test_app(
    tmp_path: Path,
    *,
    llm_client: Any = None,
    ws_hub: RecordingWSHub | None = None,
) -> tuple[FastAPI, Settings, RecordingWSHub]:
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    hub = ws_hub or RecordingWSHub()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()
        wardrobe_service = WardrobeService(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            ws_hub=hub,
        )

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            llm_client=llm_client,
            ws_hub=hub,
            wardrobe_service=wardrobe_service,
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
    app.include_router(characters_api.router)
    app.include_router(wardrobe_api.router)
    return app, cfg, hub


def _login(client: TestClient) -> str:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return token


def _seed_character(client: TestClient, char_id: str, name: str, *, room_id: str = "home_living") -> dict[str, Any]:
    resp = client.post(
        "/api/characters",
        json={
            "id": char_id,
            "name": name,
            "short_bio": f"{name}的简介",
            "persona_text": f"你是{name}，住在潮汐小镇，喜欢简洁舒适的日系穿搭。",
            "room_id": room_id,
            "activity_text": "在客厅休息",
            "enabled": True,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


async def _setup_async_env(
    tmp_path: Path,
    *,
    llm_client: Any = None,
) -> tuple[Settings, Database, WardrobeService, RecordingWSHub]:
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)

    now = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES ('char_a', '林晚', '["晚晚"]', '爱喝手冲咖啡的室友', '你是林晚，温和细腻。', 0, 1, ?, ?)
            """,
            (now, now),
        )
        await conn.execute(
            """
            INSERT INTO characters (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES ('char_b', '苏晴', '["晴晴"]', '活力满满的插画师', '你是苏晴，开朗活泼。', 1, 1, ?, ?)
            """,
            (now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, sleep_state, mood_updated_at, updated_at)
            VALUES ('char_a', 'home_living', '在客厅看书', 'awake', ?, ?)
            """,
            (now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, sleep_state, mood_updated_at, updated_at)
            VALUES ('char_b', 'home_living', '在客厅画画', 'awake', ?, ?)
            """,
            (now, now),
        )

    hub = RecordingWSHub()
    svc = WardrobeService(db=db, settings=cfg, llm_client=llm_client, ws_hub=hub)
    return cfg, db, svc, hub


# ---------------------------------------------------------------------------
# 1. SCHEMA_VERSION >= 2 & Idempotent v1 -> v2+ Migration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schema_v2_and_idempotent_v1_upgrade(tmp_path: Path) -> None:
    assert SCHEMA_VERSION >= 2

    db_path = tmp_path / "legacy_v1.db"
    now = utc_now_iso()

    # Construct a realistic v1 SQLite database WITHOUT current_outfit_json and WITHOUT the 3 wardrobe tables
    raw_conn = sqlite3.connect(db_path)
    try:
        raw_conn.executescript(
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

            CREATE TABLE town_places (
              id TEXT PRIMARY KEY,
              name TEXT NOT NULL,
              description TEXT NOT NULL DEFAULT '',
              category TEXT NOT NULL DEFAULT 'residential',
              map_x REAL NOT NULL DEFAULT 50.0,
              map_y REAL NOT NULL DEFAULT 50.0,
              cover_image_url TEXT,
              icon TEXT,
              sort_order INTEGER NOT NULL DEFAULT 0,
              enabled INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL
            );

            CREATE TABLE rooms (
              id TEXT PRIMARY KEY,
              place_id TEXT NOT NULL REFERENCES town_places(id) ON DELETE CASCADE,
              name TEXT NOT NULL,
              description TEXT NOT NULL DEFAULT '',
              room_x REAL NOT NULL DEFAULT 50.0,
              room_y REAL NOT NULL DEFAULT 50.0,
              bg_image_url TEXT,
              icon TEXT,
              sort_order INTEGER NOT NULL DEFAULT 0,
              enabled INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL
            );

            CREATE TABLE character_states (
              character_id TEXT PRIMARY KEY REFERENCES characters(id) ON DELETE CASCADE,
              room_id TEXT REFERENCES rooms(id) ON DELETE SET NULL,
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

            INSERT INTO town_places (id, name, created_at) VALUES ('home', '主角的家', '{now}');
            INSERT INTO rooms (id, place_id, name, created_at) VALUES ('home_living', 'home', '客厅', '{now}');
            INSERT INTO characters (id, name, persona_text, created_at, updated_at)
              VALUES ('legacy_char', '旧版角色', '保留原文不可丢失', '{now}', '{now}');
            INSERT INTO character_states (character_id, room_id, activity_text, mood_updated_at, updated_at)
              VALUES ('legacy_char', 'home_living', '喝热茶', '{now}', '{now}');
            """
        )
        raw_conn.commit()
    finally:
        raw_conn.close()

    db = Database(db_path)
    await db.connect()
    try:
        # Run migration twice to prove strict idempotency
        await run_migrations(db)
        await run_migrations(db)

        tables = {
            r["name"]
            for r in await db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
        }
        expected_v2_tables = {
            "wardrobe_items",
            "character_outfit_logs",
            "wardrobe_pending_gifts",
        }
        assert expected_v2_tables.issubset(tables), f"Missing v2 tables: {expected_v2_tables - tables}"

        cs_cols = {r["name"] for r in await db.fetchall("PRAGMA table_info(character_states)")}
        assert "current_outfit_json" in cs_cols

        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert {1, 2}.issubset(versions)
        assert SCHEMA_VERSION in versions and max(versions) >= 2

        # Verify legacy row survived with valid default '{}'
        legacy_state = await db.fetchone(
            "SELECT room_id, activity_text, current_outfit_json FROM character_states WHERE character_id = 'legacy_char'"
        )
        assert legacy_state is not None
        assert legacy_state["room_id"] == "home_living"
        assert legacy_state["activity_text"] == "喝热茶"
        assert legacy_state["current_outfit_json"] == "{}"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. Asset Upload, Auth, Magic Bytes, ETag/304 & Replace/Delete GC
# ---------------------------------------------------------------------------


def test_wardrobe_assets_auth_magic_etag_304_and_disk_gc(tmp_path: Path) -> None:
    app, cfg, _hub = _build_wardrobe_test_app(tmp_path)
    png_1 = _make_png((200, 109, 78))
    png_2 = _make_png((94, 131, 109))

    with TestClient(app) as client:
        # Unauthenticated upload & fetch MUST return 401
        unauth_post = client.post(
            "/api/wardrobe/assets",
            files={"file": ("dress.png", png_1, "image/png")},
        )
        assert unauth_post.status_code == 401
        unauth_get = client.get("/api/wardrobe/assets/wa_0123456789abcdef")
        assert unauth_get.status_code == 401

        _login(client)
        _seed_character(client, "char_a", "林晚")

        # Spoofed .png extension with HTML/text payload MUST be rejected by magic check
        bad_resp = client.post(
            "/api/wardrobe/assets",
            files={"file": ("spoofed.png", b"<html>not a real png</html>", "image/png")},
        )
        assert bad_resp.status_code == 400
        assert bad_resp.json()["error"]["code"] == "ERR_INVALID_IMAGE"

        # Genuine PNG upload succeeds
        up1 = client.post(
            "/api/wardrobe/assets",
            files={"file": ("knit.png", png_1, "image/png")},
        )
        assert up1.status_code == 200, up1.text
        meta1 = up1.json()
        asset_id_1 = meta1["asset_id"]
        etag_1 = meta1["etag"]
        assert asset_id_1.startswith("wa_")
        assert meta1["mime"] == "image/png"
        assert meta1["url"] == f"/api/wardrobe/assets/{asset_id_1}?v={etag_1}"
        assert resolve_wardrobe_asset(cfg, asset_id_1) is not None

        # Authenticated GET serves exact bytes with private, no-cache + ETag
        get1 = client.get(f"/api/wardrobe/assets/{asset_id_1}")
        assert get1.status_code == 200
        assert get1.content == png_1
        assert get1.headers["content-type"].startswith("image/png")
        assert get1.headers["cache-control"] == "private, no-cache"
        http_etag = get1.headers["etag"]
        assert etag_1 in http_etag

        # Conditional GET with matching If-None-Match returns 304
        not_mod = client.get(
            f"/api/wardrobe/assets/{asset_id_1}",
            headers={"If-None-Match": http_etag},
        )
        assert not_mod.status_code == 304
        assert not_mod.content == b""
        assert not_mod.headers["cache-control"] == "private, no-cache"

        # Link asset_id_1 to an item, then upload asset_id_2 and replace -> asset_id_1 MUST be GC-deleted
        created = client.post(
            "/api/wardrobe/items",
            json={
                "character_id": "char_a",
                "name": "奶白针织套装",
                "category": "outdoor",
                "description": "米白色绞花针织毛衣配浅驼色百褶半裙",
                "image_asset_id": asset_id_1,
                "image_etag": etag_1,
            },
        )
        assert created.status_code == 201, created.text
        item_id = created.json()["item"]["id"]

        up2 = client.post(
            "/api/wardrobe/assets",
            files={"file": ("knit_v2.png", png_2, "image/png")},
        )
        assert up2.status_code == 200
        asset_id_2 = up2.json()["asset_id"]
        etag_2 = up2.json()["etag"]
        assert asset_id_2 != asset_id_1

        replaced = client.put(
            f"/api/wardrobe/items/{item_id}",
            json={"image_asset_id": asset_id_2, "image_etag": etag_2},
        )
        assert replaced.status_code == 200
        assert replaced.json()["item"]["image_asset_id"] == asset_id_2
        assert resolve_wardrobe_asset(cfg, asset_id_1) is None
        assert resolve_wardrobe_asset(cfg, asset_id_2) is not None

        # Deleting the item MUST GC-delete asset_id_2 from disk
        deleted = client.delete(f"/api/wardrobe/items/{item_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
        assert resolve_wardrobe_asset(cfg, asset_id_2) is None
        assert client.get(f"/api/wardrobe/assets/{asset_id_2}").status_code == 404


# ---------------------------------------------------------------------------
# 3. CRUD Strict character_id Isolation, Favorites & Category Filters
# ---------------------------------------------------------------------------


def test_free_dressing_wear_restore_and_reject_stale_changes(tmp_path: Path) -> None:
    from app.world.wardrobe_state import EMPTY_NOTE, visual_outfit

    app, _, _ = _build_wardrobe_test_app(tmp_path)
    url = '/api/wardrobe/free/char_a'
    shirt = dict(slot='top', name='衬衫', description='白色', visual_tags='white shirt')
    coat = dict(slot='outerwear', name='风衣', description='蓝色', visual_tags='blue coat')

    def persisted():
        with sqlite3.connect(app.state.container.db.db_path) as conn:
            return json.loads(conn.execute(
                "SELECT current_outfit_json FROM character_states WHERE character_id = 'char_a'"
            ).fetchone()[0])

    with TestClient(app) as c:
        def current():
            response = c.get(url + '/current')
            assert response.status_code == 200, response.text
            return response.json()

        def wear(snapshot, expected=200, **changes):
            response = c.post(url + '/wear', json={'version': snapshot['version'], **changes})
            assert response.status_code == expected, response.text
            if expected == 200:
                assert response.json() == current()
            return response.json()

        assert c.get(url + '/current').status_code == 401
        _login(c)
        _seed_character(c, 'char_a', '林晚')
        _seed_character(c, 'char_b', '苏晴')
        assert c.get(url + '/current').status_code == 409
        assert c.put(url, json={'free_dressing': True}).status_code == 200
        initial = current()
        assert initial['pieces'] == initial['removed'] == []
        wear(initial, 422, pieces=[shirt, shirt])
        full = wear(initial, pieces=[shirt, coat], category='outdoor')
        assert full['pieces'] == [shirt, coat]
        assert c.get(url).json()['pieces'] == []
        assert c.get('/api/wardrobe/free/char_b/current').status_code == 409
        partial = wear(full, slot='outerwear', worn=False)
        assert partial['pieces'] == [shirt] and partial['removed'] == [coat]
        assert partial['set_fields']['visual_tags'] == 'white shirt'
        saved = persisted()
        assert saved['free_layers']['pieces'] == [shirt, coat]
        visual = visual_outfit(saved)
        assert 'free_layers' not in visual and 'blue coat' not in str(visual)
        assert '风衣' not in str(visual) and visual['visual_tags'] == 'white shirt'
        wear(full, 409, slot='top', worn=False)
        wear(partial, 409, slot='outerwear', worn=False)
        assert current() == partial
        empty = wear(current(), slot='top', worn=False)
        assert empty['pieces'] == [] and empty['set_fields'] is None
        assert visual_outfit(persisted()) == {'state_note': EMPTY_NOTE}
        restored = wear(current(), slot='outerwear', worn=True)
        assert restored['pieces'] == [coat] and restored['removed'] == [shirt]
        restored = wear(restored, slot='top', worn=True)
        assert restored['pieces'] == full['pieces'] and restored['removed'] == []
        assert restored['set_fields'] == full['set_fields']

        for locked in (True, False):
            resp = c.patch('/api/wardrobe/outfit/lock', json={'character_id': 'char_a', 'locked': locked})
            assert resp.status_code == 200, resp.text
            state = current()
            assert state['locked'] is locked and state['pieces'] == [shirt, coat]
            if locked:
                wear(state, 409, slot='outerwear', worn=False)
                wear(state, 409, pieces=[shirt])
                assert current() == state
        partial = wear(current(), slot='outerwear', worn=False)
        assert c.put(url, json={'free_dressing': False}).status_code == 200
        wear(partial, 409, slot='outerwear', worn=True)
        assert c.put(url, json={'free_dressing': True}).status_code == 200
        assert current() == partial
        item = c.post('/api/wardrobe/items', json=dict(character_id='char_a', name='旧套装',
                      description='红裙', visual_tags='red dress')).json()['item']
        regular = c.post('/api/wardrobe/outfit/wear', json={'character_id': 'char_a', 'wardrobe_item_id': item['id']})
        assert regular.status_code == 200, regular.text
        assert current()['removed'] == current()['pieces'] == []
        wear(partial, 409, slot='outerwear', worn=True)
        assert persisted()['wardrobe_item_id'] == item['id'] and 'free_layers' not in persisted()


def test_free_dressing_isolated_preview_and_collection(tmp_path: Path) -> None:
    app, _, _ = _build_wardrobe_test_app(tmp_path)
    url = '/api/wardrobe/free/char_a'
    other = '/api/wardrobe/free/char_b'
    with TestClient(app) as c:
        assert c.get(url).status_code == 401
        _login(c)
        _seed_character(c, 'char_a', '林晚')
        _seed_character(c, 'char_b', '苏晴')
        empty = {'free_dressing': False, 'ai_dressing': False, 'pieces': []}
        assert c.get(url).json() == empty
        assert c.put(url + '/ai', json={'ai_dressing': True}).status_code == 409
        assert c.post(url + '/preview', json={'base': []}).status_code == 409
        assert c.put(url, json={'free_dressing': True}).status_code == 200
        assert c.get(url).json() == {'free_dressing': True, 'ai_dressing': False, 'pieces': []}
        assert c.put(url + '/ai', json={'ai_dressing': True}).status_code == 200
        assert c.get(url).json()['ai_dressing'] is True
        shirt = dict(slot='top', name='衬衫', description='白色', visual_tags='white shirt')
        coat = dict(slot='outerwear', name='风衣', description='蓝色', visual_tags='blue coat')
        old = dict(coat, description='红色', visual_tags='red coat')
        base = [shirt, old]
        preview = url + '/preview'
        draft = c.post(preview, json={'base': base, 'equip': [coat]}).json()
        assert draft['pieces'] == [shirt, coat]
        assert draft['set_fields']['visual_tags'] == 'white shirt, blue coat'
        items = '/api/wardrobe/items'
        original = c.post(items, json=dict(character_id='char_a', name='旧套装', description='白衬衫配红风衣',
                                           visual_tags='white shirt, red coat')).json()['item']
        new = c.post(items, json=dict(character_id='char_a', name='新套装', **draft['set_fields'])).json()['item']
        assert new['id'] != original['id']
        rows = c.get(items, params={'character_id': 'char_a'}).json()['items']
        assert {r['id']: r['visual_tags'] for r in rows} == {
            original['id']: 'white shirt, red coat', new['id']: 'white shirt, blue coat'}
        assert c.post(preview, json={'base': base, 'remove': ['outerwear']}).json()['pieces'] == [shirt]
        assert c.post(preview, json={'base': base, 'remove': ['outerwear', 'top']}).json()['pieces'] == []
        assert c.post(preview, json={'base': [old, coat]}).status_code == 422
        too_long = dict(shirt, description='长' * 301)
        assert c.post(url + '/pieces', json=too_long).status_code == 422
        assert c.post(preview, json={'base': [too_long]}).status_code == 422
        assert c.get(url).json()['pieces'] == []
        saved = c.post(url + '/pieces', json=coat).json()
        assert saved['name'] == coat['name']
        assert c.post(url + '/pieces', json=coat).json() == saved
        assert c.get(other).json() == empty
        assert c.put(url, json={'free_dressing': False}).status_code == 200
        assert c.post(url + '/pieces', json=shirt).status_code == 409
        assert c.get(url).json() == {'free_dressing': False, 'ai_dressing': False, 'pieces': [saved]}


def test_wardrobe_crud_isolation_filters_and_cross_char_wear_rejected(tmp_path: Path) -> None:
    app, _cfg, _hub = _build_wardrobe_test_app(tmp_path)

    with TestClient(app) as client:
        _login(client)
        _seed_character(client, "char_a", "林晚")
        _seed_character(client, "char_b", "苏晴")

        r1 = client.post(
            "/api/wardrobe/items",
            json={
                "character_id": "char_a",
                "name": "海风亚麻长裙",
                "category": "outdoor",
                "description": "  浅蓝色亚麻长裙配米白草编手提包  ",
                "visual_tags": "light blue linen dress, straw tote",
                "seasons": ["spring", "summer"],
                "weather_tags": ["晴朗", "微风"],
                "is_favorite": True,
            },
        )
        assert r1.status_code == 201
        item_a1 = r1.json()["item"]
        # Description preserves verbatim whitespace (no silent strip)
        assert item_a1["description"] == "  浅蓝色亚麻长裙配米白草编手提包  "

        r2 = client.post(
            "/api/wardrobe/items",
            json={
                "character_id": "char_a",
                "name": "云朵棉质睡衣",
                "category": "sleepwear",
                "description": "浅粉色双层纱棉质长袖睡衣套装",
                "seasons": ["spring", "autumn"],
                "is_favorite": False,
            },
        )
        assert r2.status_code == 201
        item_a2 = r2.json()["item"]

        r3 = client.post(
            "/api/wardrobe/items",
            json={
                "character_id": "char_b",
                "name": "星夜斗篷礼服",
                "category": "formal",
                "description": "藏青色天鹅绒短斗篷配银丝刺绣礼服裙",
                "is_favorite": True,
            },
        )
        assert r3.status_code == 201
        item_b1 = r3.json()["item"]

        # Strict per-character list isolation (exact set comparison)
        list_a = client.get("/api/wardrobe/items", params={"character_id": "char_a"}).json()["items"]
        assert {it["id"] for it in list_a} == {item_a1["id"], item_a2["id"]}
        list_b = client.get("/api/wardrobe/items", params={"character_id": "char_b"}).json()["items"]
        assert {it["id"] for it in list_b} == {item_b1["id"]}

        # Category filter
        sleep_a = client.get(
            "/api/wardrobe/items",
            params={"character_id": "char_a", "category": "sleepwear"},
        ).json()["items"]
        assert [it["id"] for it in sleep_a] == [item_a2["id"]]

        # Favorite filter
        fav_a = client.get(
            "/api/wardrobe/items",
            params={"character_id": "char_a", "favorite_only": "true"},
        ).json()["items"]
        assert [it["id"] for it in fav_a] == [item_a1["id"]]

        # Search filter
        search_a = client.get(
            "/api/wardrobe/items",
            params={"character_id": "char_a", "search": "亚麻"},
        ).json()["items"]
        assert [it["id"] for it in search_a] == [item_a1["id"]]

        # Cross-character wear MUST be rejected (400/404)
        cross_wear = client.post(
            "/api/wardrobe/outfit/wear",
            json={
                "character_id": "char_b",
                "wardrobe_item_id": item_a1["id"],
                "date": "2026-12-02",
            },
        )
        assert cross_wear.status_code in (400, 404), cross_wear.text

        # char_b's current outfit remains untouched (None)
        cur_b = client.get(
            "/api/wardrobe/outfit/current",
            params={"character_id": "char_b", "date": "2026-12-02"},
        )
        assert cur_b.status_code == 200
        assert cur_b.json()["current_outfit"] is None


# ---------------------------------------------------------------------------
# 4. Wear Outfit Sync, Logs, wear_count, Lock/Unlock & Town Weather Update
# ---------------------------------------------------------------------------


def test_wear_outfit_sync_logs_lock_and_weather_update(tmp_path: Path) -> None:
    app, _cfg, hub = _build_wardrobe_test_app(tmp_path)
    target_date = "2026-12-02"

    with TestClient(app) as client:
        _login(client)
        _seed_character(client, "char_a", "林晚")

        item_resp = client.post(
            "/api/wardrobe/items",
            json={
                "character_id": "char_a",
                "name": "燕麦色风衣套装",
                "category": "outdoor",
                "description": "燕麦色中长风衣内搭白色高领针织衫与格纹短裙",
                "visual_tags": "oatmeal trench coat, white turtleneck, plaid skirt",
                "seasons": ["autumn", "winter"],
                "weather_tags": ["微凉", "多云"],
            },
        )
        assert item_resp.status_code == 201
        item = item_resp.json()["item"]
        assert item["wear_count"] == 0
        assert item["last_worn_date"] is None

        # Wear outfit
        wear_resp = client.post(
            "/api/wardrobe/outfit/wear",
            json={
                "character_id": "char_a",
                "wardrobe_item_id": item["id"],
                "accessories_text": "焦糖色格纹围巾",
                "state_note": "领口微微竖起挡风",
                "source": "manual",
                "date": target_date,
                "hour": 9,
            },
        )
        assert wear_resp.status_code == 200, wear_resp.text
        wear_body = wear_resp.json()
        cur = wear_body["current_outfit"]
        assert cur["wardrobe_item_id"] == item["id"]
        assert cur["name"] == "燕麦色风衣套装"
        assert cur["accessories_text"] == "焦糖色格纹围巾"
        assert cur["state_note"] == "领口微微竖起挡风"
        assert cur["local_date"] == target_date
        assert cur["locked_by_user"] is False
        assert wear_body["log"]["wardrobe_item_id"] == item["id"]
        assert wear_body["log"]["hour"] == 9

        # Verify wear_count incremented and last_worn_date updated
        items_after = client.get("/api/wardrobe/items", params={"character_id": "char_a"}).json()["items"]
        updated_item = next(it for it in items_after if it["id"] == item["id"])
        assert updated_item["wear_count"] == 1
        assert updated_item["last_worn_date"] == target_date

        # Verify character_states.current_outfit_json & system_config.daily_outfit_by_char_date synced in DB
        db = app.state.container.db
        with sqlite3.connect(db.db_path) as raw_conn:
            raw_conn.row_factory = sqlite3.Row
            cs_row = raw_conn.execute(
                "SELECT current_outfit_json FROM character_states WHERE character_id = 'char_a'"
            ).fetchone()
            assert cs_row is not None
            parsed_cs = json.loads(cs_row["current_outfit_json"])
            assert parsed_cs["wardrobe_item_id"] == item["id"]
            assert parsed_cs["accessories_text"] == "焦糖色格纹围巾"

            log_cnt = raw_conn.execute(
                "SELECT COUNT(*) AS c FROM character_outfit_logs WHERE character_id = 'char_a' AND local_date = ?",
                (target_date,),
            ).fetchone()["c"]
            assert log_cnt == 1

            cfg_row = raw_conn.execute(
                "SELECT value_json FROM system_config WHERE key = 'daily_outfit_by_char_date'"
            ).fetchone()
            assert cfg_row is not None
            daily_map = json.loads(cfg_row["value_json"])
            synced_text = daily_map[f"char_a:{target_date}"]
            assert "燕麦色" in synced_text
            assert len(synced_text) <= 80

        # Lock & unlock today's outfit
        lock_on = client.patch(
            "/api/wardrobe/outfit/lock",
            json={"character_id": "char_a", "locked": True, "date": target_date},
        )
        assert lock_on.status_code == 200
        assert lock_on.json()["locked_by_user"] is True
        assert lock_on.json()["current_outfit"]["locked_by_user"] is True

        lock_off = client.patch(
            "/api/wardrobe/outfit/lock",
            json={"character_id": "char_a", "locked": False, "date": target_date},
        )
        assert lock_off.status_code == 200
        assert lock_off.json()["locked_by_user"] is False
        assert lock_off.json()["current_outfit"]["locked_by_user"] is False

        # Update town weather & verify bundle reflects updated weather
        w_resp = client.patch(
            "/api/wardrobe/weather",
            json={"weather": "晴朗微凉 16°C 海风轻拂", "date": target_date},
        )
        assert w_resp.status_code == 200, w_resp.text
        assert w_resp.json() == {"local_date": target_date, "weather": "晴朗微凉 16°C 海风轻拂"}

        bundle = client.get(
            "/api/wardrobe/outfit/current",
            params={"character_id": "char_a", "date": target_date},
        ).json()
        assert bundle["weather"] == "晴朗微凉 16°C 海风轻拂"
        assert bundle["current_outfit"]["wardrobe_item_id"] == item["id"]
        assert len(bundle["logs"]) == 1

        event_types = [evt for evt, _ in hub.events]
        assert "outfit.updated" in event_types
        assert "schedule.updated" in event_types


# ---------------------------------------------------------------------------
# 5. AI Starter Wardrobe Preview ([STUB], No DB Write) + Batch Confirm
# ---------------------------------------------------------------------------


def test_ai_starter_wardrobe_preview_not_persisted_then_batch_save(tmp_path: Path) -> None:
    """[STUB] Verify starter preview returns normalized items without writing DB until batch confirm."""
    starter_payload = {
        "items": [
            {
                "name": "晴日针织开衫",
                "category": "outdoor",
                "description": "米白色细针织开衫内搭碎花连衣裙与棕色玛丽珍鞋",
                "visual_tags": "cream knit cardigan, floral dress, brown mary janes",
                "seasons": ["spring", "autumn"],
                "weather_tags": ["晴朗", "微风"],
            },
            {
                "name": "暖绒居家卫衣",
                "category": "homewear",
                "description": "奶杏色宽松抓绒卫衣配同色系针织阔腿居家裤",
                "visual_tags": "apricot oversized fleece hoodie, knit lounge pants",
                "seasons": ["autumn", "winter"],
                "weather_tags": ["室内", "微凉"],
            },
            {
                "name": "月光真丝睡裙",
                "category": "sleepwear",
                "description": "淡紫色蕾丝滚边长袖棉丝混纺睡裙",
                "visual_tags": "lavender silk-cotton nightgown, lace trim",
                "seasons": ["spring", "summer", "autumn"],
                "weather_tags": ["室内"],
            },
            {
                "name": "海湾小礼服",
                "category": "formal",
                "description": "香槟色收腰缎面过膝裙配珍珠纽扣短外套",
                "visual_tags": "champagne satin midi dress, pearl cropped jacket",
                "seasons": ["spring", "autumn"],
                "weather_tags": ["晴朗", "室内"],
            },
        ]
    }
    stub_llm = StubWardrobeLLM(responses=[starter_payload])
    app, _cfg, _hub = _build_wardrobe_test_app(tmp_path, llm_client=stub_llm)

    with TestClient(app) as client:
        _login(client)
        _seed_character(client, "char_a", "林晚")

        preview_resp = client.post("/api/wardrobe/generate-starter", json={"character_id": "char_a"})
        assert preview_resp.status_code == 200, preview_resp.text
        preview_items = preview_resp.json()["items"]
        assert len(preview_items) == 4
        assert {it["name"] for it in preview_items} == {
            "晴日针织开衫",
            "暖绒居家卫衣",
            "月光真丝睡裙",
            "海湾小礼服",
        }
        assert stub_llm.calls[0]["purpose"] == "schedule_planner"

        # Preview MUST NOT write to wardrobe_items!
        before_batch = client.get("/api/wardrobe/items", params={"character_id": "char_a"}).json()["items"]
        assert before_batch == []

        # Batch confirm persists selected subset
        selected = preview_items[:3]
        batch_resp = client.post(
            "/api/wardrobe/items/batch",
            json={"character_id": "char_a", "items": selected, "source": "ai"},
        )
        assert batch_resp.status_code == 201, batch_resp.text
        saved_items = batch_resp.json()["items"]
        assert len(saved_items) == 3
        assert all(it["source"] == "ai" for it in saved_items)

        after_batch = client.get("/api/wardrobe/items", params={"character_id": "char_a"}).json()["items"]
        assert {it["name"] for it in after_batch} == {it["name"] for it in selected}


# ---------------------------------------------------------------------------
# 6. AI Visual Outfit Recognition ([STUB]: Multimodal, Fallback & Both-Fail Error)
# ---------------------------------------------------------------------------


def test_ai_vision_recognition_multimodal_fallback_and_both_fail_error(tmp_path: Path) -> None:
    """[STUB] Verify image payload passing, schedule_revisor -> chat_main fallback, and clear error on double failure."""
    png_bytes = _make_png((63, 88, 114))

    def _assert_has_image_part(call: dict[str, Any]) -> None:
        content = call["messages"][0]["content"]
        assert isinstance(content, list), "Vision LLM call must send multimodal content list"
        image_parts = [p for p in content if isinstance(p, dict) and p.get("type") == "image_url"]
        assert len(image_parts) == 1
        url = image_parts[0]["image_url"]["url"]
        assert url.startswith("data:image/"), f"Expected image data URI, got {url[:32]}"

    # Scenario A: direct multipart upload succeeds via schedule_revisor
    def _handler_ok(call: dict[str, Any]) -> dict[str, Any]:
        _assert_has_image_part(call)
        return {
            "is_clothing": True,
            "name": "复古格纹百褶裙套装",
            "category": "outdoor",
            "description": "焦糖色粗花呢短外套搭配深棕格纹百褶短裙与黑色乐福鞋",
            "visual_tags": "caramel tweed jacket, brown plaid pleated skirt, black loafers",
            "seasons": ["autumn", "winter"],
            "weather_tags": ["晴朗", "微凉"],
        }

    stub_ok = StubWardrobeLLM(handler=_handler_ok)
    app_a, _cfg_a, _hub_a = _build_wardrobe_test_app(tmp_path / "case_a", llm_client=stub_ok)
    with TestClient(app_a) as client:
        _login(client)
        resp = client.post(
            "/api/wardrobe/recognize-image",
            files={"file": ("outfit.png", png_bytes, "image/png")},
            data={"hint_text": "刚买的新外套"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["is_clothing"] is True
        assert body["name"] == "复古格纹百褶裙套装"
        assert body["category"] == "outdoor"
        assert body["route_used"] == "schedule_revisor"
        assert [c["purpose"] for c in stub_ok.calls] == ["schedule_revisor"]

    # Scenario B: schedule_revisor fails -> auto-fallback to chat_main (using uploaded asset_id)
    def _handler_fallback(call: dict[str, Any]) -> dict[str, Any]:
        _assert_has_image_part(call)
        if call["purpose"] == "schedule_revisor":
            raise AppError("ERR_UPSTREAM_HTTP", "schedule_revisor does not support vision", status_code=400)
        return {
            "is_clothing": True,
            "name": "海军风针织开衫",
            "category": "outdoor",
            "description": "藏青色金扣针织开衫搭配白色衬衫领与牛仔直筒裤",
            "visual_tags": "navy knit cardigan, gold buttons, white collar, straight jeans",
            "seasons": ["spring", "autumn"],
            "weather_tags": ["微风", "多云"],
        }

    stub_fb = StubWardrobeLLM(handler=_handler_fallback)
    app_b, _cfg_b, _hub_b = _build_wardrobe_test_app(tmp_path / "case_b", llm_client=stub_fb)
    with TestClient(app_b) as client:
        _login(client)
        up = client.post(
            "/api/wardrobe/assets",
            files={"file": ("cardigan.png", png_bytes, "image/png")},
        )
        assert up.status_code == 200
        asset_id = up.json()["asset_id"]

        resp_fb = client.post(
            "/api/wardrobe/recognize-image",
            json={"asset_id": asset_id, "hint_text": "海军风"},
        )
        assert resp_fb.status_code == 200, resp_fb.text
        body_fb = resp_fb.json()
        assert body_fb["route_used"] == "chat_main"
        assert body_fb["asset_id"] == asset_id
        assert body_fb["name"] == "海军风针织开衫"
        assert [c["purpose"] for c in stub_fb.calls] == ["schedule_revisor", "chat_main"]

    # Scenario C: both routes fail -> explicit Chinese error, NEVER fabricates clothing
    def _handler_both_fail(call: dict[str, Any]) -> str:
        _assert_has_image_part(call)
        return "抱歉，我是纯文本模型，无法查看图片内容。"

    stub_fail = StubWardrobeLLM(handler=_handler_both_fail)
    app_c, _cfg_c, _hub_c = _build_wardrobe_test_app(tmp_path / "case_c", llm_client=stub_fail)
    with TestClient(app_c) as client:
        _login(client)
        resp_fail = client.post(
            "/api/wardrobe/recognize-image",
            files={"file": ("fail.png", png_bytes, "image/png")},
        )
        assert resp_fail.status_code == 502, resp_fail.text
        err = resp_fail.json()["error"]
        assert err["code"] == "ERR_VISION_FAILED"
        assert "识图" in err["message"]
        assert [c["purpose"] for c in stub_fail.calls] == ["schedule_revisor", "chat_main"]


# ---------------------------------------------------------------------------
# 7a. Chat 1v1 Explicit Gift Auto-Storage + Copy Upload + Undo-Gift Restore
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_gift_1v1_auto_store_copy_image_and_undo_restores_previous_outfit(tmp_path: Path) -> None:
    """[STUB] 1v1 explicit gift stores item + copies chat image + wears it; undo-gift deletes & restores prior outfit."""
    gift_png = _make_png((220, 140, 120))
    stub_llm = StubWardrobeLLM(
        responses=[
            {
                "changes": [],
                "gift": {
                    "is_clothing_gift": True,
                    "name": "樱桃格子吊带裙",
                    "category": "outdoor",
                    "description": "红白细格纹收腰吊带连衣裙配白色短款小开衫",
                    "visual_tags": "red gingham sundress, cropped white cardigan",
                    "seasons": ["spring", "summer"],
                    "weather_tags": ["晴朗", "暖阳"],
                    "wear_immediately": True,
                    "recipient_char_ids": ["char_a"],
                },
            }
        ]
    )
    cfg, db, svc, hub = await _setup_async_env(tmp_path, llm_client=stub_llm)
    try:
        # Step 1: char_a starts wearing a known previous outfit (recorded in character_outfit_logs)
        await wear_outfit(
            db,
            "char_a",
            name="浅灰针织居家服",
            category="homewear",
            description="浅灰色宽松针织衫配柔软棉质家居长裤",
            source="daily_gen",
            local_date="2026-12-02",
        )
        before_outfit = await get_current_outfit(db, "char_a")
        assert before_outfit is not None
        assert before_outfit["name"] == "浅灰针织居家服"

        # Step 2: User uploads a chat photo and sends 1v1 gift message
        upload_meta = validate_and_save_upload(cfg, "gift_dress.png", gift_png)
        upload_id = upload_meta["id"]
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            seq = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages (
                    seq, channel, room_key, room_id, sender_type, sender_id,
                    visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'phone', 'phone:dm:char_a', 'home_living', 'user', 'user', '["char_a"]', ?, ?, ?)
                """,
                (seq, "给你买了条新裙子，快换上试试看", json.dumps([{"id": upload_id}]), now_iso),
            )
            msg_id = int(cur.lastrowid or 0)

        res = await svc.process_chat_turn(
            room_key="phone:dm:char_a",
            room_char_ids=["char_a"],
            trigger_message_id=msg_id,
            user_text="给你买了条新裙子，快换上试试看",
            user_attachments=[{"id": upload_id}],
            reply_items=[{"character_id": "char_a", "content": "哇好好看！我马上去换上给你看～"}],
        )
        assert res["processed"] is True
        assert res["ambiguous"] is False
        assert res["pending_gift"] is None
        assert len(res["gifts"]) == 1
        gift_item_id = res["gifts"][0]["item_id"]

        items_a = await list_wardrobe_items(db, "char_a")
        assert len(items_a) == 1
        gift_item = items_a[0]
        assert gift_item["id"] == gift_item_id
        assert gift_item["source"] == "gift"
        assert gift_item["source_message_id"] == msg_id
        copied_asset_id = gift_item["image_asset_id"]
        assert copied_asset_id is not None and copied_asset_id.startswith("wa_")
        assert resolve_wardrobe_asset(cfg, copied_asset_id) is not None

        # char_a is now wearing the gifted dress
        worn_now = await get_current_outfit(db, "char_a")
        assert worn_now is not None
        assert worn_now["wardrobe_item_id"] == gift_item_id
        assert worn_now["name"] == "樱桃格子吊带裙"

        # WS events include gift_added with undo_item_id & outfit.updated
        gift_events = [
            payload
            for et, payload in hub.events
            if et == "wardrobe.updated" and payload.get("action") == "gift_added"
        ]
        assert len(gift_events) == 1
        assert gift_events[0]["undo_item_id"] == gift_item_id

        # Step 3: undo-gift deletes gift item, GC-deletes copied wardrobe asset, keeps chat upload, restores prior outfit!
        undo_res = await svc.undo_gift_item(gift_item_id)
        assert undo_res["undone"] is True
        assert undo_res["deleted_item_id"] == gift_item_id
        assert undo_res["restored_outfit"] is not None
        assert undo_res["restored_outfit"]["name"] == "浅灰针织居家服"

        assert await list_wardrobe_items(db, "char_a") == []
        assert resolve_wardrobe_asset(cfg, copied_asset_id) is None
        # Original chat upload file MUST remain intact
        orig_path, _mime = resolve_upload_file(cfg, upload_id)
        assert orig_path.is_file()

        restored_db = await get_current_outfit(db, "char_a")
        assert restored_db is not None
        assert restored_db["name"] == "浅灰针织居家服"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7b. Two-Message Photo Lookback ("send image first, then say '这是新衣服'")
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_gift_two_message_photo_lookback(tmp_path: Path) -> None:
    """[STUB] Sending photo in msg #1 and text '这是给林晚买的新衣服' in msg #2 retrieves msg #1's photo."""
    photo_png = _make_png((80, 120, 180))

    def _assert_lookback_image(call: dict[str, Any]) -> dict[str, Any]:
        content = call["messages"][0]["content"]
        assert isinstance(content, list)
        img_parts = [p for p in content if isinstance(p, dict) and p.get("type") == "image_url"]
        assert len(img_parts) == 1, "Lookback must attach photo from previous user message"
        return {
            "changes": [],
            "gift": {
                "is_clothing_gift": True,
                "name": "天蓝牛仔背带裙",
                "category": "outdoor",
                "description": "浅蓝色水洗牛仔背带短裙内搭白T恤",
                "visual_tags": "light blue denim pinafore dress, white tee",
                "seasons": ["spring", "summer"],
                "weather_tags": ["晴朗"],
                "wear_immediately": False,
                "recipient_char_ids": ["char_a"],
            },
        }

    stub_llm = StubWardrobeLLM(handler=_assert_lookback_image)
    cfg, db, svc, _hub = await _setup_async_env(tmp_path, llm_client=stub_llm)
    try:
        upload_meta = validate_and_save_upload(cfg, "lookback_dress.png", photo_png)
        upload_id = upload_meta["id"]

        t2 = datetime.now(timezone.utc)
        t1 = t2 - timedelta(seconds=45)
        t1_iso = t1.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        t2_iso = t2.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        async with db.write_transaction() as conn:
            seq1 = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                    seq, channel, room_key, room_id, sender_type, sender_id,
                    visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_living', 'home_living', 'user', 'user', '["char_a","char_b"]', '', ?, ?)
                """,
                (seq1, json.dumps([{"id": upload_id}]), t1_iso),
            )
            seq2 = await db.next_timeline_seq(conn)
            cur2 = await conn.execute(
                """
                INSERT INTO timeline_messages (
                    seq, channel, room_key, room_id, sender_type, sender_id,
                    visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_living', 'home_living', 'user', 'user', '["char_a","char_b"]', ?, '[]', ?)
                """,
                (seq2, "这是给林晚买的新衣服，收进衣橱吧", t2_iso),
            )
            msg2_id = int(cur2.lastrowid or 0)

        res = await svc.process_chat_turn(
            room_key="room:home_living",
            room_char_ids=["char_a", "char_b"],
            trigger_message_id=msg2_id,
            user_text="这是给林晚买的新衣服，收进衣橱吧",
            user_attachments=[],
            reply_items=[{"character_id": "char_a", "content": "谢谢你！背带裙好清爽，我先挂进衣橱～"}],
        )
        assert res["processed"] is True
        assert res["photo_lookback_used"] is True
        assert res["image_count"] == 1
        assert res["ambiguous"] is False
        assert res["target_char_ids"] == ["char_a"]
        assert len(res["gifts"]) == 1

        # Strictly stored ONLY in char_a's wardrobe with copied image; char_b has 0 items
        items_a = await list_wardrobe_items(db, "char_a")
        items_b = await list_wardrobe_items(db, "char_b")
        assert len(items_a) == 1
        assert items_a[0]["name"] == "天蓝牛仔背带裙"
        assert items_a[0]["image_asset_id"] is not None
        assert resolve_wardrobe_asset(cfg, items_a[0]["image_asset_id"]) is not None
        assert items_b == []
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7c. Plan B Multi-Char Ambiguous Gift -> Pending Gift -> Claim (Single/Dual) & Dismiss (GC)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plan_b_ambiguous_multi_char_gift_pending_claim_and_dismiss(tmp_path: Path) -> None:
    """[STUB] Ambiguous multi-char room gift NEVER auto-writes wardrobe_items; creates pending gift + claim/dismiss."""
    png_dual = _make_png((150, 90, 210))
    png_dismiss = _make_png((40, 160, 140))

    stub_llm = StubWardrobeLLM(
        responses=[
            {
                "changes": [],
                "gift": {
                    "is_clothing_gift": True,
                    "name": "绀色水手服套装",
                    "category": "special",
                    "description": "绀色白三本水手服上衣搭配红领巾与百褶短裙",
                    "visual_tags": "navy sailor uniform, red neckerchief, pleated skirt",
                    "seasons": ["spring", "autumn"],
                    "weather_tags": ["晴朗", "微风"],
                    "wear_immediately": True,
                    "recipient_char_ids": ["char_a"],  # Even if LLM guesses char_a, Plan B MUST hold pending!
                },
            },
            {
                "changes": [],
                "gift": {
                    "is_clothing_gift": True,
                    "name": "复古焦糖贝雷帽",
                    "category": "accessory",
                    "description": "焦糖色羊毛贝雷帽配金色小别针",
                    "visual_tags": "caramel wool beret, gold pin",
                    "seasons": ["autumn", "winter"],
                    "weather_tags": ["微凉"],
                    "wear_immediately": False,
                    "recipient_char_ids": [],
                },
            },
        ]
    )
    cfg, db, svc, hub = await _setup_async_env(tmp_path, llm_client=stub_llm)
    try:
        # --- Part 1: Ambiguous gift -> pending gift -> dual claim with independent image copies + wear_now ---
        up1 = validate_and_save_upload(cfg, "sailor.png", png_dual)
        async with db.write_transaction() as conn:
            seq = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages (
                    seq, channel, room_key, room_id, sender_type, sender_id,
                    visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_living', 'home_living', 'user', 'user', '["char_a","char_b"]', ?, ?, ?)
                """,
                (seq, "买了套水手服新衣服，谁想穿呀？", json.dumps([{"id": up1["id"]}]), utc_now_iso()),
            )
            msg1_id = int(cur.lastrowid or 0)

        res1 = await svc.process_chat_turn(
            room_key="room:home_living",
            room_char_ids=["char_a", "char_b"],
            trigger_message_id=msg1_id,
            user_text="买了套水手服新衣服，谁想穿呀？",
            user_attachments=[{"id": up1["id"]}],
            reply_items=[
                {"character_id": "char_a", "content": "哇，水手服真好看呢。"},
                {"character_id": "char_b", "content": "我也想试试看！"},
            ],
        )
        assert res1["processed"] is True
        assert res1["ambiguous"] is True
        assert res1["gifts"] == []
        assert res1["pending_gift"] is not None

        # ZERO auto-writes to wardrobe_items for either character!
        assert await list_wardrobe_items(db, "char_a") == []
        assert await list_wardrobe_items(db, "char_b") == []

        pending_list = await list_pending_gifts(db, room_key="room:home_living")
        assert len(pending_list) == 1
        pending_1 = pending_list[0]
        pending_1_id = pending_1["id"]
        assert pending_1["status"] == "pending"
        assert pending_1["image_asset_id"] is not None
        assert {c["id"] for c in pending_1["candidate_characters"]} == {"char_a", "char_b"}

        # Verify wardrobe.gift_pending WS broadcast
        pending_evts = [p for et, p in hub.events if et == "wardrobe.gift_pending"]
        assert len(pending_evts) == 1
        assert pending_evts[0]["id"] == pending_1_id

        # Claim for BOTH characters with wear_now=True -> independent image copies + both wear immediately
        claim_res = await svc.claim_pending_gift(pending_1_id, ["char_a", "char_b"], wear_now=True)
        assert claim_res["ok"] is True
        assert set(claim_res["worn_character_ids"]) == {"char_a", "char_b"}
        claimed_items = claim_res["items"]
        assert len(claimed_items) == 2
        item_by_char = {it["character_id"]: it for it in claimed_items}
        asset_a = item_by_char["char_a"]["image_asset_id"]
        asset_b = item_by_char["char_b"]["image_asset_id"]
        assert asset_a and asset_b
        assert asset_a != asset_b, "Multi-character claim MUST create independent image asset copies"
        assert resolve_wardrobe_asset(cfg, asset_a) is not None
        assert resolve_wardrobe_asset(cfg, asset_b) is not None

        # Both characters are now wearing their claimed outfit
        cur_a = await get_current_outfit(db, "char_a")
        cur_b = await get_current_outfit(db, "char_b")
        assert cur_a is not None and cur_a["wardrobe_item_id"] == item_by_char["char_a"]["id"]
        assert cur_b is not None and cur_b["wardrobe_item_id"] == item_by_char["char_b"]["id"]

        # Deleting char_a's claimed item GC-deletes asset_a while leaving char_b's asset_b intact
        await svc.delete_item(item_by_char["char_a"]["id"])
        assert resolve_wardrobe_asset(cfg, asset_a) is None
        assert resolve_wardrobe_asset(cfg, asset_b) is not None

        # Pending queue is now empty
        assert await list_pending_gifts(db, room_key="room:home_living") == []

        # --- Part 1b: Single-character claim (wear_now=False) only grants to selected character ---
        stub_single = StubWardrobeLLM(
            responses=[
                {
                    "changes": [],
                    "gift": {
                        "is_clothing_gift": True,
                        "name": "奶油针织披肩",
                        "category": "accessory",
                        "description": "奶油色羊绒披肩，边缘带细流苏",
                        "visual_tags": "cream cashmere shawl, fringe trim",
                        "seasons": ["autumn", "winter"],
                        "weather_tags": ["微凉"],
                        "wear_immediately": False,
                        "recipient_char_ids": [],
                    },
                }
            ]
        )
        svc_single = WardrobeService(db=db, settings=cfg, llm_client=stub_single, ws_hub=hub)
        async with db.write_transaction() as conn:
            seq_s = await db.next_timeline_seq(conn)
            cur_s = await conn.execute(
                """
                INSERT INTO timeline_messages (
                    seq, channel, room_key, room_id, sender_type, sender_id,
                    visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_living', 'home_living', 'user', 'user', '["char_a","char_b"]', ?, '[]', ?)
                """,
                (seq_s, "买了一条新披肩回来，看谁合适", utc_now_iso()),
            )
            msg_s_id = int(cur_s.lastrowid or 0)

        res_s = await svc_single.process_chat_turn(
            room_key="room:home_living",
            room_char_ids=["char_a", "char_b"],
            trigger_message_id=msg_s_id,
            user_text="买了一条新披肩回来，看谁合适",
            user_attachments=[],
            reply_items=[{"character_id": "char_a", "content": "看起来好软和呀。"}],
        )
        assert res_s["ambiguous"] is True
        pending_s = res_s["pending_gift"]
        assert pending_s is not None
        before_outfit_a = await get_current_outfit(db, "char_a")
        before_count_b = len(await list_wardrobe_items(db, "char_b"))

        claim_single = await svc_single.claim_pending_gift(pending_s["id"], ["char_a"], wear_now=False)
        assert claim_single["ok"] is True
        assert claim_single["worn_character_ids"] == []
        assert len(claim_single["items"]) == 1
        assert claim_single["items"][0]["character_id"] == "char_a"
        assert claim_single["items"][0]["name"] == "奶油针织披肩"
        assert len(await list_wardrobe_items(db, "char_b")) == before_count_b
        # wear_now=False keeps char_a's current outfit unchanged
        after_outfit_a = await get_current_outfit(db, "char_a")
        assert (after_outfit_a or {}).get("name") == (before_outfit_a or {}).get("name")

        # --- Part 2: Second ambiguous gift -> dismiss -> GC deletes pending image ---
        up2 = validate_and_save_upload(cfg, "beret.png", png_dismiss)
        async with db.write_transaction() as conn:
            seq2 = await db.next_timeline_seq(conn)
            cur2 = await conn.execute(
                """
                INSERT INTO timeline_messages (
                    seq, channel, room_key, room_id, sender_type, sender_id,
                    visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_living', 'home_living', 'user', 'user', '["char_a","char_b"]', ?, ?, ?)
                """,
                (seq2, "顺手买了一顶新帽子回来", json.dumps([{"id": up2["id"]}]), utc_now_iso()),
            )
            msg2_id = int(cur2.lastrowid or 0)

        res2 = await svc.process_chat_turn(
            room_key="room:home_living",
            room_char_ids=["char_a", "char_b"],
            trigger_message_id=msg2_id,
            user_text="顺手买了一顶新帽子回来",
            user_attachments=[{"id": up2["id"]}],
            reply_items=[{"character_id": "char_a", "content": "颜色很暖和呀～"}],
        )
        assert res2["ambiguous"] is True
        pending_2 = res2["pending_gift"]
        assert pending_2 is not None
        pending_2_id = pending_2["id"]
        pending_2_asset = pending_2["image_asset_id"]
        assert pending_2_asset is not None
        assert resolve_wardrobe_asset(cfg, pending_2_asset) is not None

        dismiss_res = await svc.dismiss_pending_gift(pending_2_id)
        assert dismiss_res["ok"] is True
        assert dismiss_res["status"] == "dismissed"
        assert resolve_wardrobe_asset(cfg, pending_2_asset) is None
        assert await list_pending_gifts(db, room_key="room:home_living") == []

        # Verify outfit logs recorded for char_b
        logs_b = await list_outfit_logs(db, "char_b")
        assert len(logs_b) >= 1
    finally:
        await db.close()
