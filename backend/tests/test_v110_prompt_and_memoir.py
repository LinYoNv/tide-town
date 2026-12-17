"""Comprehensive v1.1.0 tests for B3 scope:
- main.py wiring (ScheduleService calendar_fn, PromptComposer transit/map, BackgroundLife tv_service)
- A1: <live_state> independent anniversary line (never truncated by brief + weather > 35)
- A3: Backstage self-speech ('我'), energy care context activation, phone same-room peer awareness
      (strict cross-room isolation), and character selfie/scene image history footnotes
- D2: MapService recent user entry + PromptComposer transit ('在路上') & door entry ('推门而入')
- D5: <live_state> fridge_notes_json TTL filtering & KV-Cache static_prefix byte stability
- D3: Idempotent bookmark gentle memory boost (importance +0.12 capped at 0.95, reinforcement_count +1)
- B3: Multi-world isolation (world_scope=active|all) on search/bookmarks/memoir,
      30-day cross-month memoir export with world file_slug, and Pillow-compressed HTML embedded
      thumbnails with path-traversal protection and total-byte budget degradation
- F2: TV watch-together watchlist aggregation in memoir JSON / Markdown / HTML (zero memory pollution)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api import chat as chat_api
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.main import create_app
from app.prompt.composer import PromptComposer
from app.world.calendar_context import CalendarContextService
from app.world.map_service import MapService
from app.world.state_service import StateService

TEST_PASSWORD = "V110PromptMemoirPass!2026"


@pytest.fixture(autouse=True)
def _disable_bg_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")


def _make_app(tmp_path: Path) -> tuple[Any, Settings]:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
    )
    return create_app(settings), settings


def _login(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-v110-b3", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _run_on_client_loop(client: TestClient, coro_factory):
    portal = getattr(client, "portal", None)
    assert portal is not None
    return portal.call(coro_factory)


def _split_static_prefix(system_prompt: str) -> str:
    """Return the static prefix strictly before the first dynamic XML block."""
    m = re.search(r"\n\n<(?:live_state|system_note|memory_briefing|relevant_memories|current_state)>", system_prompt)
    return system_prompt[: m.start()] if m else system_prompt


def _extract_slot_text(manifest: dict[str, Any], slot_key: str) -> str:
    for slot in manifest.get("slots") or []:
        if slot.get("slot_key") == slot_key:
            return str(slot.get("rendered_text") or "")
    return ""


def _make_test_png_bytes(width: int, height: int, *, rgba: bool = True, seed_offset: int = 0) -> bytes:
    mode = "RGBA" if rgba else "RGB"
    img = Image.new(mode, (width, height))
    pixels = img.load()
    assert pixels is not None
    # Deterministic varied pattern so JPEG output is non-trivial in size
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            r = (x * 7 + y * 3 + seed_offset * 31) % 256
            g = (x * 5 + y * 11 + seed_offset * 17) % 256
            b = (x * 13 + y * 2 + seed_offset * 43) % 256
            val = (r, g, b, 220) if rgba else (r, g, b)
            for dy in range(min(4, height - y)):
                for dx in range(min(4, width - x)):
                    pixels[x + dx, y + dy] = val
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def _init_isolated_db(tmp_path: Path) -> tuple[Database, Settings]:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    return db, settings


async def _seed_character(
    db: Database,
    char_id: str,
    name: str,
    *,
    room_id: str = "home_living",
    activity: str = "看书",
    sleep_state: str = "awake",
    energy: int = 80,
    persona_text: str = "温柔细心的小镇居民，说话自然。",
) -> None:
    now = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (id, name, persona_text, enabled, sort_order, created_at, updated_at)
            VALUES (?, ?, ?, 1, 1, ?, ?)
            """,
            (char_id, name, persona_text, now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
              mood_updated_at, sleep_state, conditions_json, input_epoch, updated_at
            )
            VALUES (?, ?, ?, 'planned', ?, 6.0, 6.0, 6.0, 6.0, ?, ?, '[]', 0, ?)
            """,
            (char_id, room_id, activity, energy, now, sleep_state, now),
        )


# ---------------------------------------------------------------------------
# 1. Main App Wiring Verification (A1 + A3 + D2)
# ---------------------------------------------------------------------------


def test_main_wiring_calendar_transit_map_and_tv_service(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        container = app.state.container

        # ScheduleService calendar_fn is bound to CalendarContextService.get_today_context
        cal_fn = container.schedule_service.calendar_fn
        assert getattr(cal_fn, "__self__", None) is container.calendar_context
        assert getattr(cal_fn, "__name__", "") == "get_today_context"

        # PromptComposer receives transit_service and map_service
        assert container.prompt_composer.transit_service is container.transit_service
        assert container.prompt_composer.map_service is container.map_service

        # BackgroundLifeScheduler receives tv_service
        assert getattr(container.background_life, "tv_service", None) is container.tv_service


# ---------------------------------------------------------------------------
# 2. KV-Cache Static Prefix Stability + A1 Anniversary + D5 Fridge Notes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_kv_cache_static_prefix_invariant_and_anniversary_and_fridge_notes(tmp_path: Path) -> None:
    db, settings = await _init_isolated_db(tmp_path)
    try:
        await _seed_character(db, "char_a", "林汐", room_id="home_living", energy=25)
        await _seed_character(db, "char_b", "白桃", room_id="cafe_window", activity="喝热可可")
        await db.set_config("user_persona", {"name": "阿晴", "description": "温和的旅人"})
        await db.set_config("user_room_id", "cafe_window")

        map_svc = MapService(db=db, settings=settings)
        cal_svc = CalendarContextService(db=db, settings=settings)
        state_svc = StateService(db=db, settings=settings)

        class _FakeTransit:
            def __init__(self) -> None:
                self.walking = False
                self.heading: list[str] = []

            def get_transit(self, char_id: str) -> dict[str, Any] | None:
                if self.walking and char_id == "char_a":
                    return {
                        "character_id": "char_a",
                        "character_name": "林汐",
                        "from_place_id": "home",
                        "from_place_name": "主角的家",
                        "from_room_name": "客厅",
                        "to_place_id": "cafe",
                        "to_place_name": "街角咖啡馆",
                        "to_room_name": "窗边卡座",
                    }
                return None

            def get_characters_heading_to(self, room_id: str) -> list[str]:
                return list(self.heading) if room_id == "home_living" else []

        transit_stub = _FakeTransit()
        composer = PromptComposer(
            db=db,
            settings=settings,
            calendar_service=cal_svc,
            state_service=state_svc,
            transit_service=transit_stub,
            map_service=map_svc,
        )

        fixed_now = datetime(2026, 12, 17, 4, 0, tzinfo=timezone.utc)  # 2026-12-17 12:00 CST

        # Baseline build (no fridge notes, no anniversary, no transit, no door entry)
        base_prompt = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
            now_utc=fixed_now,
        )
        base_static = _split_static_prefix(base_prompt.system_prompt)
        assert "冰箱贴" not in base_prompt.system_prompt
        assert "纪念日" not in base_prompt.system_prompt

        # Now activate ALL dynamic features at once:
        # 1) Anniversary + super-long weather (> 35 chars so brief_tag + weather drops anniversary)
        await db.set_config(
            "important_dates",
            [
                {
                    "id": "ann_1",
                    "name": "冬日初遇纪念日",
                    "title": "冬日初遇纪念日",
                    "calendar": "solar",
                    "is_lunar": False,
                    "month": 12,
                    "day": 17,
                    "note": "一起在海边看晚霞吃热红薯",
                }
            ],
        )
        await db.set_config(
            "town_weather_by_date",
            {"2026-12-17": "多云转细雨伴随清凉海风与薄雾"},
        )
        # 2) Fridge notes: 1 expired + 4 active (must filter expired & keep max 3)
        await db.set_config(
            "fridge_notes_json",
            [
                {
                    "id": "fn_expired",
                    "text": "已经过期的旧纸条不应出现",
                    "ttl_hours": 24,
                    "created_at": "2026-12-15T00:00:00Z",
                    "expires_at": "2026-12-16T00:00:00Z",
                },
                {
                    "id": "fn_1",
                    "text": "明天记得买草莓牛奶",
                    "ttl_hours": 24,
                    "created_at": "2026-12-17T00:00:00Z",
                    "expires_at": "2026-12-18T00:00:00Z",
                },
                {
                    "id": "fn_2",
                    "text": "晚上一起拼拼图吧",
                    "ttl_hours": 48,
                    "created_at": "2026-12-17T01:00:00Z",
                    "expires_at": "2026-12-19T01:00:00Z",
                },
                {
                    "id": "fn_3",
                    "text": "围巾晾在阳台上了",
                    "ttl_hours": 24,
                    "created_at": "2026-12-17T02:00:00Z",
                    "expires_at": "2026-12-18T02:00:00Z",
                },
                {
                    "id": "fn_4_overflow",
                    "text": "第四条超出上限不应注入",
                    "ttl_hours": 24,
                    "created_at": "2026-12-17T03:00:00Z",
                    "expires_at": "2026-12-18T03:00:00Z",
                },
            ],
        )
        # 3) User pushes door open into home_living + char_b walking toward home_living
        await map_svc.move_user("home_living")
        transit_stub.heading = ["char_b"]

        rich_prompt = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
            now_utc=fixed_now,
        )
        rich_static = _split_static_prefix(rich_prompt.system_prompt)
        live_text = _extract_slot_text(rich_prompt.manifest, "live_state")

        # Strict KV-Cache static prefix byte equality!
        assert rich_static == base_static

        # A1: Anniversary independent line preserved with note even when live tag is clipped
        assert "冬日初遇纪念日" in live_text
        assert "一起在海边看晚霞吃热红薯" in live_text
        assert "冬日初遇纪念日" not in rich_static

        # D5: Only active notes (max 3), strictly in <live_state>, never in static_prefix
        assert "明天记得买草莓牛奶" in live_text
        assert "晚上一起拼拼图吧" in live_text
        assert "围巾晾在阳台上了" in live_text
        assert "已经过期的旧纸条不应出现" not in live_text
        assert "第四条超出上限不应注入" not in live_text
        assert "草莓牛奶" not in rich_static

        # D2: Incoming peer + user door entry in <live_state>
        assert "白桃正朝这边走来，很快进门" in live_text
        assert "阿晴刚刚推门走进房间" in live_text
        assert "刚刚推门" not in rich_static

        # Also verify calendar_service compatibility with important_event_details dict list
        class _DetailsCalStub:
            async def get_live_tag(self, now_utc: datetime | None = None) -> str:
                return "2026-12-17 周四 · 超长天气标签把纪念日挤掉"

            async def get_today_context(self, now_utc: datetime | None = None) -> dict[str, Any]:
                return {
                    "important_event_details": [
                        {"title": "一周年纪念", "note": "带她去看港口烟花"},
                    ],
                    "important_events": ["一周年纪念"],
                }

        composer.calendar_service = _DetailsCalStub()
        det_prompt = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            now_utc=fixed_now,
        )
        det_live = _extract_slot_text(det_prompt.manifest, "live_state")
        assert "一周年纪念（带她去看港口烟花）" in det_live
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. A3: Backstage Self-Speech, Energy Care Context, Phone Same-Room Peers, Char Image Footnotes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a3_backstage_self_energy_care_phone_peers_and_image_footnotes(tmp_path: Path) -> None:
    db, settings = await _init_isolated_db(tmp_path)
    try:
        await _seed_character(db, "char_a", "林汐", room_id="home_living", activity="泡茶", energy=22)
        await _seed_character(db, "char_b", "白桃", room_id="home_living", activity="翻画册", energy=85)
        await _seed_character(db, "char_c", "苏木", room_id="cafe_window", activity="煮咖啡", energy=80)
        await db.set_config("user_room_id", "bookstore_reading")

        state_svc = StateService(db=db, settings=settings)

        class _RouteStubRetriever:
            def __init__(self, route_layer: str) -> None:
                self.route_layer = route_layer

            async def recall(self, *_args: Any, **_kwargs: Any) -> Any:
                return SimpleNamespace(
                    route_layer=self.route_layer,
                    relevant_memories_text="",
                    memory_briefing_text="",
                    recalled=[],
                    recalled_ids=[],
                    blocked_candidates=[],
                    degraded_to_fts=False,
                    should_curate=False,
                    core_cards=[],
                    core_cards_text="",
                )

        composer = PromptComposer(
            db=db,
            settings=settings,
            state_service=state_svc,
            memory_retriever=_RouteStubRetriever("normal"),
        )

        # Seed backstage messages (char_a self + char_b peer visible to char_a, plus private char_b+char_c)
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, created_at
                )
                VALUES
                  (1, 'backstage', 'backstage:home_living', 'home_living', 'character', 'char_a',
                   '["char_a","char_b"]', '我刚泡好一壶桂花乌龙，要不要来一杯？', ?),
                  (2, 'backstage', 'backstage:home_living', 'home_living', 'character', 'char_b',
                   '["char_a","char_b"]', '好呀，正画到最后一页呢！', ?),
                  (3, 'backstage', 'backstage:cafe_window', 'cafe_window', 'character', 'char_c',
                   '["char_b","char_c"]', '绝密异房幕后_不应泄露给林汐', ?),
                  (4, 'in_person', 'room:home_living', 'home_living', 'character', 'char_a',
                   '["char_a","char_b"]', '普通当面自言自语不应进未读同伴动态', ?)
                """,
                (now, now, now, now),
            )

        # (1) Backstage self-speech ('我') + peer real name + strict isolation
        p_bs = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        cs_text = _extract_slot_text(p_bs.manifest, "current_state_peer")
        assert "幕后·主角的家·客厅 · 我] 我刚泡好一壶桂花乌龙" in cs_text
        assert "幕后·主角的家·客厅 · 白桃] 好呀，正画到最后一页呢！" in cs_text
        assert "绝密异房幕后_不应泄露给林汐" not in p_bs.system_prompt
        assert "普通当面自言自语不应进未读同伴动态" not in cs_text

        # (2) Energy care context: OFF for ordinary chat, ON for care keywords, ON for current_state_guard
        normal_msg = {
            "id": 100,
            "seq": 100,
            "channel": "in_person",
            "room_key": "room:home_living",
            "room_id": "home_living",
            "sender_type": "user",
            "sender_id": "user",
            "visible_char_ids": ["char_a"],
            "content": "午后阳光真不错",
            "attachments": [],
            "created_at": now,
        }
        p_normal = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
            history_messages=[],
            current_user_message=normal_msg,
        )
        live_normal = _extract_slot_text(p_normal.manifest, "live_state")
        assert "精神状态：" not in live_normal

        care_msg = {**normal_msg, "id": 101, "seq": 101, "content": "你今天累不累呀，要不要休息一下？"}
        # Deliberately freeze local clock to 2026-12-22 22:22 CST so the timestamp itself contains "22",
        # proving the numeric-leak assertion scopes strictly to the mood/energy line and never flakes.
        fixed_22_now = datetime(2026, 12, 22, 14, 22, tzinfo=timezone.utc)
        p_care = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
            history_messages=[],
            current_user_message=care_msg,
            now_utc=fixed_22_now,
        )
        live_care = _extract_slot_text(p_care.manifest, "live_state")
        mood_energy_lines = [
            ln for ln in live_care.splitlines()
            if ln.startswith("当前心境：") or "精神状态：" in ln
        ]
        assert len(mood_energy_lines) == 1
        assert "精神状态：略显疲惫" in mood_energy_lines[0]
        assert "22" not in mood_energy_lines[0]  # zero raw numeric leak!

        composer.memory_retriever = _RouteStubRetriever("current_state_guard")
        p_guard = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
            history_messages=[],
            current_user_message=normal_msg,
        )
        live_guard = _extract_slot_text(p_guard.manifest, "live_state")
        assert "精神状态：略显疲惫" in live_guard

        # (3) Phone chat: reports same-room peer (白桃) ONLY; strictly hides other-room peer (苏木)
        p_phone = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=[],
        )
        live_phone = _extract_slot_text(p_phone.manifest, "live_state")
        assert "此刻同房同伴：白桃（翻画册）" in live_phone
        assert "苏木" not in live_phone
        assert "煮咖啡" not in live_phone

        # (4) Character selfie/scene/generic image footnotes in history (and byte-identical when no attachments)
        hist = [
            {
                "id": 201,
                "seq": 201,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "sender_type": "character",
                "sender_id": "char_a",
                "visible_char_ids": ["char_a"],
                "content": "刚换好裙子给你看一眼",
                "attachments": [{"id": "gen_selfie01", "mode": "selfie", "mime": "image/png", "source": "generated"}],
                "created_at": now,
            },
            {
                "id": 202,
                "seq": 202,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "sender_type": "character",
                "sender_id": "char_a",
                "visible_char_ids": ["char_a"],
                "content": "窗外夕阳特别好看",
                "attachments": [{"id": "gen_scene01", "mode": "scene", "mime": "image/png", "source": "generated"}],
                "created_at": now,
            },
            {
                "id": 203,
                "seq": 203,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "sender_type": "character",
                "sender_id": "char_a",
                "visible_char_ids": ["char_a"],
                "content": "顺手拍了张小猫",
                "attachments": [{"id": "img_generic01", "mime": "image/jpeg"}],
                "created_at": now,
            },
            {
                "id": 204,
                "seq": 204,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "sender_type": "character",
                "sender_id": "char_a",
                "visible_char_ids": ["char_a"],
                "content": "纯文字消息保持原样",
                "attachments": [],
                "created_at": now,
            },
        ]
        p_img = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=hist,
        )
        contents = [m["content"] for m in p_img.messages]
        assert contents[0] == "刚换好裙子给你看一眼（附了一张自拍）"
        assert contents[1] == "窗外夕阳特别好看（附了一张场景图）"
        assert contents[2] == "顺手拍了张小猫（附了一张图片）"
        assert contents[3] == "纯文字消息保持原样"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. D2: MapService Door Entry Lifecycle & Phone Walking Transit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_d2_map_user_entry_window_and_phone_transit_and_superseded_by_reply(tmp_path: Path) -> None:
    db, settings = await _init_isolated_db(tmp_path)
    try:
        await _seed_character(db, "char_a", "林汐", room_id="home_living")
        await db.set_config("user_persona", {"name": "旅人", "description": ""})
        await db.set_config("user_room_id", "cafe_window")

        map_svc = MapService(db=db, settings=settings)

        class _WalkStub:
            def get_transit(self, char_id: str) -> dict[str, Any] | None:
                if char_id == "char_a":
                    return {
                        "from_place_id": "home",
                        "from_place_name": "主角的家",
                        "from_room_name": "客厅",
                        "to_place_id": "cafe",
                        "to_place_name": "街角咖啡馆",
                        "to_room_name": "窗边卡座",
                    }
                return None

            def get_characters_heading_to(self, _room_id: str) -> list[str]:
                return []

        composer = PromptComposer(
            db=db,
            settings=settings,
            transit_service=_WalkStub(),
            map_service=map_svc,
        )

        # Phone chat while character is walking -> '正从...步行前往...途中（马上就到）'
        p_walk = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=[],
        )
        live_walk = _extract_slot_text(p_walk.manifest, "live_state")
        assert "你正从主角的家·客厅步行前往街角咖啡馆·窗边卡座途中（马上就到）" in live_walk

        # User switches cafe_window -> home_living
        assert map_svc.get_recent_user_entry("home_living") is None
        await map_svc.move_user("home_living")
        entry_ts = map_svc.get_recent_user_entry("home_living", window_seconds=180)
        assert entry_ts is not None
        assert map_svc.get_recent_user_entry("cafe_window", window_seconds=180) is None

        # Opening turn (user just sent 1st message right after entering, no character reply yet) -> triggers!
        t_after_entry = datetime.fromtimestamp(entry_ts + 2.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, created_at
                )
                VALUES (1, 'in_person', 'room:home_living', 'home_living', 'user', 'user',
                        '["char_a"]', '我回来啦！', ?)
                """,
                (t_after_entry,),
            )
        p_first_turn = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        assert "旅人刚刚推门走进房间" in _extract_slot_text(p_first_turn.manifest, "live_state")

        # After character replies in that room -> newer message exists -> NO LONGER triggers!
        t_reply = datetime.fromtimestamp(entry_ts + 4.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, created_at
                )
                VALUES (2, 'in_person', 'room:home_living', 'home_living', 'character', 'char_a',
                        '["char_a"]', '欢迎回来呀！', ?)
                """,
                (t_reply,),
            )
        p_second_turn = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        assert "刚刚推门走进房间" not in _extract_slot_text(p_second_turn.manifest, "live_state")

        # Expired entry (> 180s ago) returns None
        map_svc._last_user_enter = ("home_living", time.time() - 240.0)
        assert map_svc.get_recent_user_entry("home_living", window_seconds=180) is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. D3: Idempotent Bookmark Gentle Memory Boost & Character Isolation
# ---------------------------------------------------------------------------


def test_d3_bookmark_memory_boost_idempotent_and_isolated(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        assert client.post(
            "/api/characters",
            json={"id": "char_a", "name": "林汐", "persona_text": "A", "room_id": "home_living"},
            headers=headers,
        ).status_code == 201
        assert client.post(
            "/api/characters",
            json={"id": "char_b", "name": "白桃", "persona_text": "B", "room_id": "cafe_window"},
            headers=headers,
        ).status_code == 201

        container = app.state.container

        async def _seed() -> dict[str, int]:
            db = container.db
            now = utc_now_iso()
            async with db.write_transaction() as conn:
                cur_msg = await conn.execute(
                    """
                    INSERT INTO timeline_messages (
                      seq, channel, room_key, room_id, sender_type, sender_id,
                      visible_char_ids_json, content, created_at
                    )
                    VALUES (1, 'phone', 'phone:dm:char_a', NULL, 'character', 'char_a',
                            '["char_a"]', '今晚海风特别温柔，想一直记住。', ?)
                    """,
                    (now,),
                )
                msg_id = int(cur_msg.lastrowid or 0)
                src_json = json.dumps([msg_id])

                # 1) Normal memory for visible char_a (0.60 -> 0.72, reinf 1 -> 2)
                c1 = await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, content, tokenized_content,
                      importance, reinforcement_count, source_msg_ids_json, status, created_at, updated_at
                    )
                    VALUES ('char_a', 'atom', '记得海风温柔的约定', '海风 温柔',
                            0.60, 1, ?, 'active', ?, ?)
                    """,
                    (src_json, now, now),
                )
                # 2) Near-cap memory for char_a (0.90 -> capped at 0.95)
                c2 = await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, content, tokenized_content,
                      importance, reinforcement_count, source_msg_ids_json, status, created_at, updated_at
                    )
                    VALUES ('char_a', 'episodic', '高权重海风记忆', '海风',
                            0.90, 2, ?, 'active', ?, ?)
                    """,
                    (src_json, now, now),
                )
                # 3) Already above 0.95 pinned memory (0.98 -> stays 0.98, never downgraded!)
                c3 = await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, content, tokenized_content,
                      importance, reinforcement_count, source_msg_ids_json, status, created_at, updated_at
                    )
                    VALUES ('char_a', 'pinned', '核心誓言', '核心',
                            0.98, 5, ?, 'active', ?, ?)
                    """,
                    (src_json, now, now),
                )
                # 4) Non-visible char_b memory referencing same msg_id -> MUST NOT boost!
                c4 = await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, content, tokenized_content,
                      importance, reinforcement_count, source_msg_ids_json, status, created_at, updated_at
                    )
                    VALUES ('char_b', 'atom', '无关角色记忆', '无关',
                            0.50, 0, ?, 'active', ?, ?)
                    """,
                    (src_json, now, now),
                )
                return {
                    "msg_id": msg_id,
                    "mem_norm": int(c1.lastrowid or 0),
                    "mem_cap": int(c2.lastrowid or 0),
                    "mem_high": int(c3.lastrowid or 0),
                    "mem_other": int(c4.lastrowid or 0),
                }

        ids = _run_on_client_loop(client, _seed)

        async def _read_mems() -> dict[int, tuple[float, int]]:
            rows = await container.db.fetchall(
                "SELECT id, importance, reinforcement_count FROM memories"
            )
            return {int(r["id"]): (float(r["importance"]), int(r["reinforcement_count"])) for r in rows}

        # 1st bookmark -> gentle boost applied once
        r1 = client.post(
            f"/api/chat/messages/{ids['msg_id']}/bookmark",
            json={"note": "初版批注"},
            headers=headers,
        )
        assert r1.status_code == 200
        snap1 = _run_on_client_loop(client, _read_mems)
        assert snap1[ids["mem_norm"]] == (pytest.approx(0.72), 2)
        assert snap1[ids["mem_cap"]] == (pytest.approx(0.95), 3)
        assert snap1[ids["mem_high"]] == (pytest.approx(0.98), 6)
        assert snap1[ids["mem_other"]] == (pytest.approx(0.50), 0)

        # Repeated note edits & empty re-POST MUST NOT stack boost
        for note_text in ("改批注1", "改批注2", "改批注3"):
            assert client.post(
                f"/api/chat/messages/{ids['msg_id']}/bookmark",
                json={"note": note_text},
                headers=headers,
            ).status_code == 200
        assert client.post(f"/api/chat/messages/{ids['msg_id']}/bookmark", headers=headers).status_code == 200
        snap2 = _run_on_client_loop(client, _read_mems)
        assert snap2 == snap1

        # Delete & re-bookmark same message STILL idempotent (prevents delete/add score farming)
        assert client.delete(f"/api/chat/messages/{ids['msg_id']}/bookmark", headers=headers).status_code == 200
        assert client.post(
            f"/api/chat/messages/{ids['msg_id']}/bookmark",
            json={"note": "重新收藏"},
            headers=headers,
        ).status_code == 200
        snap3 = _run_on_client_loop(client, _read_mems)
        assert snap3 == snap1


# ---------------------------------------------------------------------------
# 6. B3 + F2: Multi-World Isolation, 30-Day Cross-Month, HTML Pillow Embed & Budget, TV Watchlist
# ---------------------------------------------------------------------------


def test_b3_f2_multiworld_isolation_30d_cross_month_html_embed_and_tv_watchlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, settings = _make_app(tmp_path)
    # Fix local time to 2026-12-05 12:00 CST so days=30 crosses into November (2026-11-06..2026-12-05)
    fixed_local_now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(chat_api, "get_local_now", lambda tz_name="Asia/Shanghai", now_utc=None: fixed_local_now)

    with TestClient(app) as client:
        headers = _login(client)
        assert client.post(
            "/api/characters",
            json={"id": "char_a", "name": "林汐", "persona_text": "A", "room_id": "home_living"},
            headers=headers,
        ).status_code == 201
        assert client.post(
            "/api/characters",
            json={"id": "char_b", "name": "白桃", "persona_text": "B", "room_id": "home_living"},
            headers=headers,
        ).status_code == 201

        container = app.state.container

        async def _seed_multiworld_and_memoir() -> dict[str, int]:
            db = container.db
            now = utc_now_iso()
            # Write two real generated PNG images (1200x900 RGBA) + one wardrobe PNG on disk
            settings.generated_images_dir.mkdir(parents=True, exist_ok=True)
            settings.wardrobe_assets_dir.mkdir(parents=True, exist_ok=True)
            (settings.generated_images_dir / "gen_embed0001.png").write_bytes(
                _make_test_png_bytes(1200, 900, rgba=True, seed_offset=1)
            )
            (settings.generated_images_dir / "gen_embed0002.png").write_bytes(
                _make_test_png_bytes(1000, 800, rgba=False, seed_offset=2)
            )
            (settings.wardrobe_assets_dir / "wa_outfit0001.png").write_bytes(
                _make_test_png_bytes(800, 800, rgba=False, seed_offset=3)
            )

            async with db.write_transaction() as conn:
                # Seed a second world 'starlight_city' with its own place and room
                await conn.execute(
                    """
                    INSERT INTO worlds (id, name, badge_char, subtitle, is_builtin, sort_order, created_at, updated_at)
                    VALUES ('starlight_city', '星光港', '星', '第二世界', 0, 2, ?, ?)
                    """,
                    (now, now),
                )
                await conn.execute(
                    """
                    INSERT INTO town_places (id, world_id, name, description, category, map_x, map_y, sort_order, enabled, created_at)
                    VALUES ('place_star', 'starlight_city', '天文台', '观星', 'landmark', 50, 50, 1, 1, ?)
                    """,
                    (now,),
                )
                await conn.execute(
                    """
                    INSERT INTO rooms (id, place_id, floor_id, name, description, room_x, room_y, sort_order, enabled, created_at)
                    VALUES ('room_star_dome', 'place_star', '1f', '穹顶大厅', '星空穹顶', 50, 50, 1, 1, ?)
                    """,
                    (now,),
                )

                # Messages in 2026-12-03 (current month) & 2026-11-20 (prev month inside 30d) & 2026-10-15 (outside 30d)
                ts_dec03 = "2026-12-03T06:00:00.000000Z"  # 14:00 CST
                ts_nov20 = "2026-11-20T06:00:00.000000Z"  # 14:00 CST
                ts_oct15 = "2026-10-15T06:00:00.000000Z"  # outside 30d

                msg_specs = [
                    ("tide_dec", 10, "in_person", "room:home_living", "home_living", "character", "char_a", '["char_a"]', "潮汐客厅的星河灯很暖", None, ts_dec03),
                    ("star_dec", 11, "in_person", "room:room_star_dome", "room_star_dome", "character", "char_a", '["char_a"]', "星光港穹顶的星河真亮", None, ts_dec03),
                    ("phone_nov", 12, "phone", "phone:dm:char_a", None, "character", "char_a", '["char_a"]', "手机聊到上个月的星河约定", None, ts_nov20),
                    ("tide_oct", 13, "in_person", "room:home_living", "home_living", "character", "char_a", '["char_a"]', "十月久远回忆不在近30天", None, ts_oct15),
                    # Backstage in both worlds
                    ("bs_tide", 14, "backstage", "backstage:home_living", "home_living", "character", "char_a", '["char_a","char_b"]', "潮汐客厅幕后泡茶", None, ts_dec03),
                    ("bs_star", 15, "backstage", "backstage:room_star_dome", "room_star_dome", "character", "char_a", '["char_a","char_b"]', "星光港幕后观星", None, ts_dec03),
                    # TV co-watch messages in tide_town (2 valid + 1 recalled) + 1 in starlight_city
                    ("tv_m1", 16, "in_person", "room:home_living", "home_living", "character", "char_a", '["char_a","char_b"]', "这段海边火车镜头太治愈了！", None, ts_dec03),
                    ("tv_m2", 17, "in_person", "room:home_living", "home_living", "user", "user", '["char_a","char_b"]', "配乐也很好听", None, ts_dec03),
                    ("tv_m_rec", 18, "in_person", "room:home_living", "home_living", "character", "char_b", '["char_a","char_b"]', "撤回的弹幕", ts_dec03, ts_dec03),
                    ("tv_star", 19, "in_person", "room:room_star_dome", "room_star_dome", "character", "char_a", '["char_a"]', "第二世界看银河纪录片", None, ts_dec03),
                ]
                ids: dict[str, int] = {}
                for key, seq, ch, rk, rid, st, sid, vis, content, rec, created in msg_specs:
                    cur = await conn.execute(
                        """
                        INSERT INTO timeline_messages (
                          seq, channel, room_key, room_id, sender_type, sender_id,
                          visible_char_ids_json, content, recalled_at, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (seq, ch, rk, rid, st, sid, vis, content, rec, created),
                    )
                    ids[key] = int(cur.lastrowid or 0)

                # TV tags
                await conn.execute(
                    """
                    INSERT INTO tv_message_tags (message_id, world_id, room_id, tv_title, source_kind, created_at)
                    VALUES
                      (?, 'tide_town', 'home_living', '千与千寻<script>tv()</script>', 'local', ?),
                      (?, 'tide_town', 'home_living', '千与千寻<script>tv()</script>', 'local', ?),
                      (?, 'tide_town', 'home_living', '千与千寻<script>tv()</script>', 'local', ?),
                      (?, 'starlight_city', 'room_star_dome', '星际漫游', 'bilibili', ?)
                    """,
                    (
                        ids["tv_m1"], ts_dec03,
                        ids["tv_m2"], ts_dec03,
                        ids["tv_m_rec"], ts_dec03,
                        ids["tv_star"], ts_dec03,
                    ),
                )

                # Generated images (2 real disk files + 1 malicious traversal id + 1 bound to starlight_city)
                await conn.execute(
                    """
                    INSERT INTO generated_images (
                      id, character_id, message_id, kind, backend_type, prompt, file_ext, created_at
                    )
                    VALUES
                      ('gen_embed0001', 'char_a', ?, 'chat_selfie', 'sta1n', 'sunny balcony selfie', 'png', ?),
                      ('gen_embed0002', 'char_a', NULL, 'chat_scene', 'sta1n', 'warm tea table', 'png', ?),
                      ('../../etc/passwd', 'char_a', NULL, 'chat_scene', 'sta1n', 'traversal probe', 'png', ?),
                      ('gen_star_only', 'char_a', ?, 'chat_scene', 'sta1n', 'other world scene', 'png', ?)
                    """,
                    (ids["tide_dec"], ts_dec03, ts_nov20, ts_dec03, ids["star_dec"], ts_dec03),
                )

                # Outfit log with disk wardrobe asset
                await conn.execute(
                    """
                    INSERT INTO character_outfit_logs (
                      id, character_id, local_date, hour, outfit_name, outfit_description, image_asset_id, source, created_at
                    )
                    VALUES ('olog_embed', 'char_a', '2026-12-03', 10, '暖冬针织', '米色毛衣配长裙', 'wa_outfit0001', 'daily_gen', ?)
                    """,
                    (ts_dec03,),
                )
            return ids

        ids = _run_on_client_loop(client, _seed_multiworld_and_memoir)

        # Bookmark tide_dec, star_dec, phone_nov, tide_oct, and tv_m1
        for k, note in (
            ("tide_dec", "潮汐客厅"),
            ("star_dec", "星光穹顶"),
            ("phone_nov", "上月手机金句"),
            ("tide_oct", "十月旧金句"),
            ("tv_m1", "共看泪目瞬间"),
        ):
            assert client.post(
                f"/api/chat/messages/{ids[k]}/bookmark",
                json={"note": note},
                headers=headers,
            ).status_code == 200

        # ---- (A) Multi-world isolation on /api/chat/search ----
        s_active = client.get("/api/chat/search", params={"q": "星河"}, headers=headers)
        assert s_active.status_code == 200
        assert s_active.json()["world_scope"] == "active"
        assert {m["id"] for m in s_active.json()["messages"]} == {ids["tide_dec"], ids["phone_nov"]}

        s_all = client.get("/api/chat/search", params={"q": "星河", "world_scope": "all"}, headers=headers)
        assert s_all.status_code == 200
        assert s_all.json()["world_scope"] == "all"
        assert {m["id"] for m in s_all.json()["messages"]} == {ids["tide_dec"], ids["star_dec"], ids["phone_nov"]}

        assert client.get("/api/chat/search", params={"q": "星河", "world_scope": "invalid"}, headers=headers).status_code == 400

        # ---- (B) Multi-world isolation on /api/chat/bookmarks ----
        bm_active = client.get("/api/chat/bookmarks", headers=headers).json()
        assert bm_active["world_scope"] == "active"
        bm_active_ids = {b["message_id"] for b in bm_active["bookmarks"]}
        assert ids["tide_dec"] in bm_active_ids
        assert ids["phone_nov"] in bm_active_ids
        assert ids["star_dec"] not in bm_active_ids
        assert bm_active["total"] == 4  # tide_dec, phone_nov, tide_oct, tv_m1

        bm_all = client.get("/api/chat/bookmarks", params={"world_scope": "all"}, headers=headers).json()
        assert bm_all["total"] == 5
        assert ids["star_dec"] in {b["message_id"] for b in bm_all["bookmarks"]}

        # ---- (C) 30-day cross-month memoir + world isolation + TV watchlist ----
        mem_30 = client.get("/api/chat/memoir", params={"days": 30}, headers=headers)
        assert mem_30.status_code == 200
        m30 = mem_30.json()
        assert m30["world_scope"] == "active"
        assert m30["days_window"] == 30
        assert m30["start_date"] == "2026-11-06"
        assert m30["end_date"] == "2026-12-05"
        assert [d["local_date"] for d in m30["days"]] == ["2026-12-03", "2026-11-20"]

        # Verify world isolation inside memoir: starlight_city backstage/bookmarks/images/tv excluded!
        dec03 = m30["days"][0]
        assert {b["message_id"] for b in dec03["bookmarks"]} == {ids["tide_dec"], ids["tv_m1"]}
        assert [b["content"] for b in dec03["backstage"]] == ["潮汐客厅幕后泡茶"]
        assert "gen_star_only" not in {i["id"] for i in dec03["images"]}

        # Verify F2 TV watchlist aggregation (excludes recalled tv_m_rec and starlight_city show)
        assert len(m30["tv_watchlist"]) == 1
        tv_entry = m30["tv_watchlist"][0]
        assert tv_entry["date"] == "2026-12-03"
        assert tv_entry["title"] == "千与千寻<script>tv()</script>"
        assert tv_entry["source_kind"] == "local"
        assert set(tv_entry["companions"]) == {"林汐", "白桃"}
        assert tv_entry["message_count"] == 2  # tv_m1 + tv_m2; recalled tv_m_rec excluded!
        assert len(tv_entry["bookmarked_quotes"]) == 1
        assert tv_entry["bookmarked_quotes"][0]["message_id"] == ids["tv_m1"]
        assert tv_entry["bookmarked_quotes"][0]["note"] == "共看泪目瞬间"

        # Verify world_scope=all includes starlight_city items & starlight_city TV show
        m30_all = client.get("/api/chat/memoir", params={"days": 30, "world_scope": "all"}, headers=headers).json()
        assert {t["title"] for t in m30_all["tv_watchlist"]} == {"千与千寻<script>tv()</script>", "星际漫游"}
        assert ids["star_dec"] in {b["message_id"] for b in m30_all["days"][0]["bookmarks"]}

        # Verify F2 did NOT pollute memories table
        async def _count_memories() -> int:
            row = await container.db.fetchone("SELECT COUNT(*) AS cnt FROM memories")
            return int(row["cnt"]) if row else 0

        assert _run_on_client_loop(client, _count_memories) == 0

        # ---- (D) 30-day cross-month HTML export with Pillow embedded thumbnails + filename slug ----
        html_resp = client.get(
            "/api/chat/memoir/export",
            params={"days": 30, "format": "html"},
            headers=headers,
        )
        assert html_resp.status_code == 200
        assert 'filename="tide-town-memoir-last30d.html"' in html_resp.headers["content-disposition"]
        html_body = html_resp.text
        assert "<script" not in html_body.lower()
        assert "上月手机金句" in html_body  # November record included in 30d export!
        assert "十月久远回忆" not in html_body
        assert "千与千寻&lt;script&gt;tv()&lt;/script&gt;" in html_body  # XSS-safe TV watchlist!

        # Verify real JPEG base64 thumbnails embedded with max side <= 640px (2 gallery + 1 outfit = 3)
        data_uris = re.findall(r'src="(data:image/jpeg;base64,[A-Za-z0-9+/=]+)"', html_body)
        assert len(data_uris) == 3
        for uri in data_uris:
            b64_payload = uri.split(",", 1)[1]
            decoded = base64.b64decode(b64_payload)
            with Image.open(io.BytesIO(decoded)) as thumb:
                assert thumb.format == "JPEG"
                assert max(thumb.size) <= 640

        # Verify embed_images=false produces zero embedded images
        html_no_img = client.get(
            "/api/chat/memoir/export",
            params={"days": 30, "format": "html", "embed_images": "false"},
            headers=headers,
        )
        assert html_no_img.status_code == 200
        assert "data:image/jpeg;base64," not in html_no_img.text
        assert "<img " not in html_no_img.text.lower()

        # Verify total embed budget guardrail gracefully degrades excess images to text
        first_uri_size = len(data_uris[0])
        budget_html = chat_api._render_memoir_html(
            m30,
            world_name="潮汐小镇",
            embed_images=True,
            settings=settings,
            max_embed_bytes=first_uri_size + 100,  # Fits only 1 image; rest degrade cleanly to text!
        )
        budget_uris = re.findall(r'src="(data:image/jpeg;base64,[A-Za-z0-9+/=]+)"', budget_html)
        assert len(budget_uris) == 1
        assert "warm tea table" in budget_html  # Degraded image still shown as text!

        # Verify Markdown export includes TV watchlist & 30d filename
        md_resp = client.get(
            "/api/chat/memoir/export",
            params={"days": 30, "format": "md"},
            headers=headers,
        )
        assert md_resp.status_code == 200
        assert 'filename="tide-town-memoir-last30d.md"' in md_resp.headers["content-disposition"]
        assert "### 电视共看片单" in md_resp.text
        assert "千与千寻" in md_resp.text
        assert "上月手机金句" in md_resp.text

        # Switch active world to starlight_city -> filename uses world file_slug!
        _run_on_client_loop(
            client,
            lambda: container.db.set_config("active_world_id", "starlight_city"),
        )
        star_exp = client.get(
            "/api/chat/memoir/export",
            params={"days": 30, "format": "html"},
            headers=headers,
        )
        assert star_exp.status_code == 200
        assert 'filename="starlight-city-memoir-last30d.html"' in star_exp.headers["content-disposition"]
        assert "星际漫游" in star_exp.text
        assert "潮汐客厅幕后泡茶" not in star_exp.text


# ---------------------------------------------------------------------------
# 7. Codex Cross-Review Regression Suite (BX3):
#    - Phone transit precedence over origin room & origin peers
#    - MemoirImageItem message_id/room_key + P1-06 provenance isolation
#    - world_scope=all TV cross-world grouping & "全部世界" / all-worlds export
#    - 31-day full month & rolling limit_days narrowing + HTML to_thread offload
#    - GET /api/system/llm-stats retention coverage metadata
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_phone_transit_precedence_suppresses_origin_room_and_peers(tmp_path: Path) -> None:
    db, settings = await _init_isolated_db(tmp_path)
    try:
        await _seed_character(db, "char_a", "林汐", room_id="home_living", activity="出门")
        await _seed_character(db, "char_b", "白桃", room_id="home_living", activity="泡茶")
        await db.set_config("user_persona", {"name": "旅人", "description": ""})
        await db.set_config("user_room_id", "cafe_window")

        class _ToggleTransit:
            def __init__(self) -> None:
                self.walking = True

            def get_transit(self, char_id: str) -> dict[str, Any] | None:
                if self.walking and char_id == "char_a":
                    return {
                        "from_place_id": "home",
                        "from_place_name": "主角的家",
                        "from_room_name": "客厅",
                        "to_place_id": "cafe",
                        "to_place_name": "街角咖啡馆",
                        "to_room_name": "窗边卡座",
                    }
                return None

            def get_characters_heading_to(self, _room_id: str) -> list[str]:
                return []

        class _OriginTvStub:
            def build_room_live_state(self, *, world_id: str, room_id: str, channel: str) -> str:
                if room_id == "home_living":
                    return "客厅电视正在播放《海边列车》"
                return ""

        transit = _ToggleTransit()
        composer = PromptComposer(
            db=db,
            settings=settings,
            transit_service=transit,
            tv_service=_OriginTvStub(),
        )
        fixed_now = datetime(2026, 12, 17, 6, 0, tzinfo=timezone.utc)

        # While walking: describes transit ONLY, never stationary origin room / origin peers / origin TV!
        p_walking = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=[],
            now_utc=fixed_now,
        )
        live_walking = _extract_slot_text(p_walking.manifest, "live_state")
        assert "你正从主角的家·客厅步行前往街角咖啡馆·窗边卡座途中（马上就到）" in live_walking
        assert "此刻你位于「主角的家 · 客厅」" not in live_walking
        assert "你所在地点环境：" not in live_walking
        assert "你所在房间环境：" not in live_walking
        assert "此刻同房同伴：" not in live_walking
        assert "白桃" not in live_walking
        assert "海边列车" not in live_walking

        # When not walking: stationary origin room + same-room peer + origin TV render normally,
        # and static_prefix remains byte-identical across the transition (KV-Cache safe).
        transit.walking = False
        p_stationary = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=[],
            now_utc=fixed_now,
        )
        live_stationary = _extract_slot_text(p_stationary.manifest, "live_state")
        assert "此刻你位于「主角的家 · 客厅」" in live_stationary
        assert "此刻同房同伴：白桃（泡茶）" in live_stationary
        assert "海边列车" in live_stationary
        assert _split_static_prefix(p_walking.system_prompt) == _split_static_prefix(p_stationary.system_prompt)
    finally:
        await db.close()


def test_memoir_image_origin_provenance_tv_crossworld_all_export_and_thread_offload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, settings = _make_app(tmp_path)
    fixed_local_now = datetime(2026, 12, 10, 12, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(chat_api, "get_local_now", lambda tz_name="Asia/Shanghai", now_utc=None: fixed_local_now)

    with TestClient(app) as client:
        headers = _login(client)
        assert client.post(
            "/api/characters",
            json={"id": "char_a", "name": "林汐", "persona_text": "A", "room_id": "home_living"},
            headers=headers,
        ).status_code == 201
        assert client.post(
            "/api/characters",
            json={"id": "char_b", "name": "白桃", "persona_text": "B", "room_id": "home_living"},
            headers=headers,
        ).status_code == 201

        container = app.state.container

        async def _seed() -> dict[str, int]:
            db = container.db
            now = utc_now_iso()
            settings.generated_images_dir.mkdir(parents=True, exist_ok=True)
            (settings.generated_images_dir / "gen_origin_tide.png").write_bytes(
                _make_test_png_bytes(600, 400, rgba=False, seed_offset=5)
            )
            ts = "2026-12-08T06:00:00.000000Z"  # 14:00 CST

            async with db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO worlds (id, name, badge_char, subtitle, is_builtin, sort_order, created_at, updated_at)
                    VALUES ('starlight_city', '星光港', '星', '第二世界', 0, 2, ?, ?)
                    """,
                    (now, now),
                )
                await conn.execute(
                    """
                    INSERT INTO town_places (id, world_id, name, description, category, map_x, map_y, sort_order, enabled, created_at)
                    VALUES ('place_star', 'starlight_city', '天文台', '观星', 'landmark', 50, 50, 1, 1, ?)
                    """,
                    (now,),
                )
                await conn.execute(
                    """
                    INSERT INTO rooms (id, place_id, floor_id, name, description, room_x, room_y, sort_order, enabled, created_at)
                    VALUES ('room_star_dome', 'place_star', '1f', '穹顶大厅', '星空穹顶', 50, 50, 1, 1, ?)
                    """,
                    (now,),
                )

                msgs = [
                    ("tide_msg", 101, "in_person", "room:home_living", "home_living", "character", "char_a", '["char_a"]', "潮汐客厅留影消息"),
                    ("star_msg", 102, "in_person", "room:room_star_dome", "room_star_dome", "character", "char_a", '["char_a"]', "星光港穹顶消息"),
                    ("phone_msg", 103, "phone", "phone:dm:char_a", None, "character", "char_a", '["char_a"]', "手机聊消息"),
                    ("tv_tide", 104, "in_person", "room:home_living", "home_living", "character", "char_a", '["char_a"]', "潮汐看同名纪录片"),
                    ("tv_star", 105, "in_person", "room:room_star_dome", "room_star_dome", "character", "char_b", '["char_b"]', "星光港也看同名纪录片"),
                ]
                ids: dict[str, int] = {}
                for key, seq, ch, rk, rid, st, sid, vis, content in msgs:
                    cur = await conn.execute(
                        """
                        INSERT INTO timeline_messages (
                          seq, channel, room_key, room_id, sender_type, sender_id,
                          visible_char_ids_json, content, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (seq, ch, rk, rid, st, sid, vis, content, ts),
                    )
                    ids[key] = int(cur.lastrowid or 0)

                # Same TV title & source_kind watched in TWO different worlds on the same day!
                await conn.execute(
                    """
                    INSERT INTO tv_message_tags (message_id, world_id, room_id, tv_title, source_kind, created_at)
                    VALUES
                      (?, 'tide_town', 'home_living', '星空物语', 'bilibili', ?),
                      (?, 'starlight_city', 'room_star_dome', '星空物语', 'bilibili', ?)
                    """,
                    (ids["tv_tide"], ts, ids["tv_star"], ts),
                )

                # Images:
                # 1) Bound to tide_town message -> exposes message_id + room_key
                # 2) Standalone with no world_id -> kept in active, message_id=None, room_key=None
                # 3) Standalone with params_json.world_id='starlight_city' -> excluded in active, included in all!
                await conn.execute(
                    """
                    INSERT INTO generated_images (
                      id, character_id, message_id, kind, backend_type, prompt, params_json, file_ext, created_at
                    )
                    VALUES
                      ('gen_origin_tide', 'char_a', ?, 'chat_selfie', 'sta1n', 'tide selfie', '{}', 'png', ?),
                      ('gen_shared_free', 'char_a', NULL, 'chat_scene', 'sta1n', 'shared sketch', '{}', 'png', ?),
                      ('gen_meta_star', 'char_a', NULL, 'chat_scene', 'sta1n', 'starlight only', '{"world_id": "starlight_city"}', 'png', ?)
                    """,
                    (ids["tide_msg"], ts, ts, ts),
                )

                # Diaries:
                # 1) char_a diary strictly sourced from starlight_city room message -> excluded in active
                # 2) char_b diary sourced from phone/shared (empty source_msg_ids) -> kept in active
                await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, diary_date, content, tokenized_content,
                      source_msg_ids_json, status, created_at, updated_at
                    )
                    VALUES
                      ('char_a', 'diary', '2026-12-08', '星光港专属日记', '星光港', ?, 'active', ?, ?),
                      ('char_b', 'diary', '2026-12-08', '角色共享日常日记', '共享', '[]', 'active', ?, ?)
                    """,
                    (json.dumps([ids["star_msg"]]), ts, ts, ts, ts),
                )

                # Outfit logs:
                # 1) Triggered by starlight_city in-person message -> excluded in active
                # 2) Daily outfit (trigger_message_id NULL) -> kept in active
                await conn.execute(
                    """
                    INSERT INTO character_outfit_logs (
                      id, character_id, local_date, hour, outfit_name, outfit_description,
                      source, trigger_message_id, created_at
                    )
                    VALUES
                      ('olog_star_chat', 'char_a', '2026-12-08', 14, '星港礼服', '在星光港换上的裙子', 'chat_change', ?, ?),
                      ('olog_daily_shared', 'char_b', '2026-12-08', 9, '日常针织', '米色针织开衫', 'daily_gen', NULL, ?)
                    """,
                    (ids["star_msg"], ts, ts),
                )
            return ids

        ids = _run_on_client_loop(client, _seed)

        # (1) Active world memoir: verifies image message_id/room_key + P1-06 provenance filtering + scope_note
        m_active = client.get("/api/chat/memoir", params={"month": "2026-12"}, headers=headers).json()
        assert m_active["world_scope"] == "active"
        assert m_active["world_id"] == "tide_town"
        assert m_active["world_name"] == "潮汐小镇"
        assert "当前世界（潮汐小镇）" in m_active["scope_note"]

        day_a = m_active["days"][0]
        imgs_by_id = {img["id"]: img for img in day_a["images"]}
        assert set(imgs_by_id.keys()) == {"gen_origin_tide", "gen_shared_free"}
        assert imgs_by_id["gen_origin_tide"]["message_id"] == ids["tide_msg"]
        assert imgs_by_id["gen_origin_tide"]["room_key"] == "room:home_living"
        assert imgs_by_id["gen_shared_free"]["message_id"] is None
        assert imgs_by_id["gen_shared_free"]["room_key"] is None
        assert "gen_meta_star" not in imgs_by_id

        assert [d["content"] for d in day_a["diaries"]] == ["角色共享日常日记"]
        assert [o["id"] for o in day_a["outfits"]] == ["olog_daily_shared"]
        assert len(m_active["tv_watchlist"]) == 1
        assert m_active["tv_watchlist"][0]["world_id"] == "tide_town"

        # (2) world_scope=all: same-title TV shows from 2 worlds stay SEPARATE (never merged!)
        m_all = client.get(
            "/api/chat/memoir",
            params={"month": "2026-12", "world_scope": "all"},
            headers=headers,
        ).json()
        assert m_all["world_scope"] == "all"
        assert m_all["world_id"] == "all"
        assert m_all["world_name"] == "全部世界"
        assert "全部世界" in m_all["scope_note"]

        day_all = m_all["days"][0]
        assert {img["id"] for img in day_all["images"]} == {"gen_origin_tide", "gen_shared_free", "gen_meta_star"}
        assert {d["content"] for d in day_all["diaries"]} == {"星光港专属日记", "角色共享日常日记"}
        assert {o["id"] for o in day_all["outfits"]} == {"olog_star_chat", "olog_daily_shared"}

        tv_all = m_all["tv_watchlist"]
        assert len(tv_all) == 2
        assert {t["title"] for t in tv_all} == {"星空物语"}
        assert {t["world_id"] for t in tv_all} == {"tide_town", "starlight_city"}
        assert {t["world_name"] for t in tv_all} == {"潮汐小镇", "星光港"}

        # (3) world_scope=all exports use "全部世界" title & "all-worlds" filename (not active world name)
        md_all = client.get(
            "/api/chat/memoir/export",
            params={"month": "2026-12", "world_scope": "all", "format": "md"},
            headers=headers,
        )
        assert md_all.status_code == 200
        assert 'filename="all-worlds-memoir-2026-12.md"' in md_all.headers["content-disposition"]
        assert "# 全部世界 · 2026-12 回忆录" in md_all.text
        assert "# 潮汐小镇 · 2026-12 回忆录" not in md_all.text
        assert "[潮汐小镇]" in md_all.text
        assert "[星光港]" in md_all.text

        # (4) HTML export offloads _render_memoir_html to worker thread via asyncio.to_thread
        offloaded_calls: list[Any] = []
        real_to_thread = asyncio.to_thread

        async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
            offloaded_calls.append(func)
            return await real_to_thread(func, *args, **kwargs)

        monkeypatch.setattr(chat_api.asyncio, "to_thread", _spy_to_thread)
        html_all = client.get(
            "/api/chat/memoir/export",
            params={"days": 30, "world_scope": "all", "format": "html"},
            headers=headers,
        )
        assert html_all.status_code == 200
        assert 'filename="all-worlds-memoir-last30d.html"' in html_all.headers["content-disposition"]
        assert "<title>全部世界 ·" in html_all.text
        assert "<h1>全部世界 ·" in html_all.text
        assert chat_api._render_memoir_html in offloaded_calls


def test_memoir_full_31_day_month_and_rolling_limit_days(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, _ = _make_app(tmp_path)
    fixed_local_now = datetime(2026, 12, 31, 20, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(chat_api, "get_local_now", lambda tz_name="Asia/Shanghai", now_utc=None: fixed_local_now)

    with TestClient(app) as client:
        headers = _login(client)
        assert client.post(
            "/api/characters",
            json={"id": "char_a", "name": "林汐", "persona_text": "A", "room_id": "home_living"},
            headers=headers,
        ).status_code == 201

        container = app.state.container

        async def _seed_31_days() -> None:
            async with container.db.write_transaction() as conn:
                for day_num in range(1, 32):
                    d_str = f"2026-12-{day_num:02d}"
                    ts = f"{d_str}T04:00:00.000000Z"  # 12:00 CST
                    await conn.execute(
                        """
                        INSERT INTO character_outfit_logs (
                          id, character_id, local_date, hour, outfit_name, outfit_description, source, created_at
                        )
                        VALUES (?, 'char_a', ?, 9, ?, ?, 'daily_gen', ?)
                        """,
                        (f"olog_d{day_num:02d}", d_str, f"穿搭第{day_num}天", f"12月{day_num}日穿搭", ts),
                    )

        _run_on_client_loop(client, _seed_31_days)

        # Monthly JSON default returns ALL 31 days (no 30-day truncation!)
        m_full = client.get("/api/chat/memoir", params={"month": "2026-12"}, headers=headers).json()
        assert m_full["total_days"] == 31
        dates_full = [d["local_date"] for d in m_full["days"]]
        assert dates_full[0] == "2026-12-31"
        assert dates_full[-1] == "2026-12-01"

        # Monthly export default also includes all 31 days
        md_full = client.get(
            "/api/chat/memoir/export",
            params={"month": "2026-12", "format": "md"},
            headers=headers,
        )
        assert md_full.status_code == 200
        assert "2026-12-01" in md_full.text
        assert "2026-12-31" in md_full.text

        # Rolling window without limit_days returns full 30 days
        m_roll_30 = client.get("/api/chat/memoir", params={"days": 30}, headers=headers).json()
        assert m_roll_30["total_days"] == 30
        assert m_roll_30["days"][0]["local_date"] == "2026-12-31"
        assert m_roll_30["days"][-1]["local_date"] == "2026-12-02"

        # Rolling window WITH explicit limit_days=5 strictly narrows to 5 most recent days!
        m_roll_5 = client.get(
            "/api/chat/memoir",
            params={"days": 30, "limit_days": 5},
            headers=headers,
        ).json()
        assert m_roll_5["total_days"] == 5
        assert [d["local_date"] for d in m_roll_5["days"]] == [
            "2026-12-31",
            "2026-12-30",
            "2026-12-29",
            "2026-12-28",
            "2026-12-27",
        ]


def test_system_llm_stats_returns_retention_coverage_metadata(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        container = app.state.container

        # (1) Empty trace table: default trace_max_rows=300, retained_trace_count=0, may_be_truncated=False
        s_empty = client.get("/api/system/llm-stats", params={"hours": 24}, headers=headers)
        assert s_empty.status_code == 200
        empty_data = s_empty.json()
        assert empty_data["retained_trace_count"] == 0
        assert empty_data["trace_max_rows"] == 300
        assert empty_data["may_be_truncated"] is False

        # (2) Configure trace_max_rows=5 and seed 3 recent traces (< limit -> not truncated)
        now_utc = datetime.now(timezone.utc)
        recent_iso = (now_utc - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        old_48h_iso = (now_utc - timedelta(hours=48)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        async def _seed_traces(specs: list[tuple[str, str]]) -> None:
            await container.db.set_config("trace_max_rows", 5)
            async with container.db.write_transaction() as conn:
                for tid, ts in specs:
                    await conn.execute(
                        """
                        INSERT INTO llm_call_traces (
                          id, purpose, manifest_json, wire_request_json, wire_response_meta, status, created_at
                        )
                        VALUES (?, 'chat_main', '{}', '{}', '{"latency_ms": 120}', 'ok', ?)
                        """,
                        (tid, ts),
                    )

        _run_on_client_loop(
            client,
            lambda: _seed_traces([("tr_cov_1", recent_iso), ("tr_cov_2", recent_iso), ("tr_cov_3", recent_iso)]),
        )
        s_under = client.get("/api/system/llm-stats", params={"hours": 24}, headers=headers).json()
        assert s_under["retained_trace_count"] == 3
        assert s_under["trace_max_rows"] == 5
        assert s_under["may_be_truncated"] is False

        # (3) Reach trace_max_rows=5 with all traces inside last 24h -> 24h window MAY be truncated!
        _run_on_client_loop(
            client,
            lambda: _seed_traces([("tr_cov_4", recent_iso), ("tr_cov_5", recent_iso)]),
        )
        s_at_cap = client.get("/api/system/llm-stats", params={"hours": 24}, headers=headers).json()
        assert s_at_cap["retained_trace_count"] == 5
        assert s_at_cap["trace_max_rows"] == 5
        assert s_at_cap["may_be_truncated"] is True

        # (4) If oldest retained trace is 48h ago (older than 24h since), 24h window is covered (False)
        #     while 72h window extends before oldest retained trace -> may_be_truncated is True!
        async def _age_oldest() -> None:
            async with container.db.write_transaction() as conn:
                await conn.execute(
                    "UPDATE llm_call_traces SET created_at = ? WHERE id = 'tr_cov_1'",
                    (old_48h_iso,),
                )

        _run_on_client_loop(client, _age_oldest)
        s_24_covered = client.get("/api/system/llm-stats", params={"hours": 24}, headers=headers).json()
        assert s_24_covered["retained_trace_count"] == 5
        assert s_24_covered["trace_max_rows"] == 5
        assert s_24_covered["may_be_truncated"] is False

        s_72_trunc = client.get("/api/system/llm-stats", params={"hours": 72}, headers=headers).json()
        assert s_72_trunc["retained_trace_count"] == 5
        assert s_72_trunc["trace_max_rows"] == 5
        assert s_72_trunc["may_be_truncated"] is True
