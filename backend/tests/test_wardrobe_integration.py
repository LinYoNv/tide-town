"""End-to-end integration tests for Wardrobe & Daily Outfit cross-module wiring.

Covers all 5 full-chain integration criteria:
1. CalendarContextService.get_live_tag() reads system_config.town_weather_by_date[today]
   (verifying the production weather disconnect bug is fixed) with legacy town_weather fallback.
2. PromptComposer verification:
   (a) byte-0 persona_text static prefix is 100% byte-identical before & after outfit change (zero KV Cache bust);
   (b) <live_state> contains today's weather, self current outfit, and same-room peer current outfit;
   (c) ordinary chat injects ZERO wardrobe catalog tokens, while clothing-intent chat injects a compact
       wardrobe catalog on-demand in tunnel-whitelisted <current_state> (flattened with zero blank lines).
3. ScheduleService daily generation ([STUB]) feeds wardrobe brief (marking items worn within 3 days)
   into planner prompt, records chosen wardrobe item wear, and strictly honors locked_by_user without
   overwriting a user-locked outfit on regeneration.
4. GET /api/characters, GET /api/characters/{char_id}, GET /api/map/town, and GET /api/map/places/{place_id}
   all return current_outfit (plus legacy daily_outfit_by_char_date fallback when current_outfit_json is empty).
5. BackstageService (backstage theater + daily diary, also updated to 「潮汐小镇」) and ProactiveEngine
   (build_greeting_context + evaluate_opportunity -> PersonaJudge) inject today's weather and current outfit.
"""

from __future__ import annotations

import inspect
import json
import sqlite3
import struct
import zlib
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import pytest

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from app.api import auth as auth_api
    from app.api import characters as characters_api
    from app.api import map as map_api
    from app.api import system as system_api
    from app.api import wardrobe as wardrobe_api

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - optional in minimal local Python
    FastAPI = None  # type: ignore[misc, assignment]
    Request = None  # type: ignore[misc, assignment]
    JSONResponse = None  # type: ignore[misc, assignment]
    TestClient = None  # type: ignore[misc, assignment]
    auth_api = None  # type: ignore[assignment]
    characters_api = None  # type: ignore[assignment]
    map_api = None  # type: ignore[assignment]
    system_api = None  # type: ignore[assignment]
    wardrobe_api = None  # type: ignore[assignment]
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in local environment")
from app.auth.service import AuthService
from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.proactive.engine import ProactiveEngine, ProactiveOpportunity, build_proactive_draft_context
from app.proactive.persona_judge import PersonaJudge
from app.prompt.composer import PromptComposer
from app.prompt.templates import split_system_like_aether_8320
from app.realtime.ws_hub import WSHub
from app.runtime import AppContainer
from app.world.backstage_service import BackstageService
from app.world.calendar_context import CalendarContextService, get_calendar_context
from app.world.map_service import MapService
from app.world.schedule_service import ScheduleService
from app.world.state_service import StateService
from app.world.wardrobe_service import WardrobeService
from app.world.wardrobe_store import (
    create_wardrobe_item,
    get_current_outfit,
    get_wardrobe_item,
    set_outfit_lock,
    update_town_weather,
    wear_outfit,
)

TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "WardrobeIntegration!2026"


def _make_png(rgb: tuple[int, int, int] = (94, 131, 109)) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes([0, rgb[0], rgb[1], rgb[2]]))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


class RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


class StubLLM:
    """[STUB] Deterministic async LLM client recording every complete() call."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any = None,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
                "params": params,
            }
        )
        if not self._responses:
            raise RuntimeError("StubLLM ran out of queued responses")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        content = nxt if isinstance(nxt, str) else json.dumps(nxt, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_int_trace_{len(self.calls)}",
            provider_id="stub_util",
            model_id=f"stub-{purpose}",
            latency_ms=5,
        )


def _make_diverse_24h_slots(bedroom_id: str) -> list[dict[str, Any]]:
    """Build 24 valid hours with realistic bedroom sleep and varied daytime rooms (no overlap/my_bedroom issues)."""
    daytime_rooms = [
        "home_kitchen",
        "home_living",
        "cafe_window",
        "bookstore_reading",
        "park_lake",
        "home_living",
        "home_kitchen",
        "bookstore_terrace",
    ]
    slots: list[dict[str, Any]] = []
    for h in range(24):
        if h < 7 or h >= 23:
            room_id = bedroom_id
            activity = "在卧室休息熟睡"
        else:
            room_id = daytime_rooms[(h - 7) % len(daytime_rooms)]
            activity = f"{h:02d}点日常安排"
        slots.append(
            {
                "hour": h,
                "room_id": room_id,
                "activity": activity,
                "detail_note": "",
                "companion_with": [],
            }
        )
    return slots


async def _init_base_db(tmp_path: Path) -> tuple[Settings, Database]:
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)

    now = utc_now_iso()
    persona_a = (
        "  <Role_Profile>\n"
        "姓名：林晚\n"
        "性格：温和细腻、喜欢手冲咖啡与文学。\n"
        "</Role_Profile>  "
    )
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (id, name, aliases_json, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_a', '林晚', '["晚晚"]', '爱喝手冲咖啡的室友', ?, '{"bedroom_room_id":"home_char_a_bedroom","wake_hour":7,"sleep_hour":23}', 0, 1, ?, ?)
            """,
            (persona_a, now, now),
        )
        await conn.execute(
            """
            INSERT INTO characters (id, name, aliases_json, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_b', '苏晴', '["晴晴"]', '爱画插画的室友', '你是苏晴，活泼开朗。', '{"bedroom_room_id":"home_char_b_bedroom","wake_hour":8,"sleep_hour":23}', 1, 1, ?, ?)
            """,
            (now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, sleep_state, energy, mood_joy, mood_updated_at, updated_at)
            VALUES ('char_a', 'home_living', '在客厅看散文集', 'awake', 73, 7.6, ?, ?)
            """,
            (now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, sleep_state, energy, mood_joy, mood_updated_at, updated_at)
            VALUES ('char_b', 'home_living', '在客厅画水彩插画', 'awake', 81, 7.2, ?, ?)
            """,
            (now, now),
        )
    return cfg, db


# ---------------------------------------------------------------------------
# 1. CalendarContextService.get_live_tag() Reads town_weather_by_date
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_calendar_live_tag_reads_town_weather_by_date_with_legacy_fallback(tmp_path: Path) -> None:
    cfg, db = await _init_base_db(tmp_path)
    try:
        cal = CalendarContextService(db=db, settings=cfg)
        await db.set_config("town_weather", "旧天气占位")
        await update_town_weather(db, "晴朗微凉 18°C", local_date="2026-12-02")

        dt_dec2 = datetime(2026, 12, 2, 10, 30, tzinfo=TZ).astimezone(timezone.utc)
        tag_dec2 = await cal.get_live_tag(now_utc=dt_dec2)
        assert "晴朗微凉 18°C" in tag_dec2
        assert "旧天气占位" not in tag_dec2
        assert len(tag_dec2) <= 35

        # Date absent from town_weather_by_date falls back cleanly to legacy town_weather
        dt_dec3 = datetime(2026, 12, 3, 10, 30, tzinfo=TZ).astimezone(timezone.utc)
        tag_dec3 = await cal.get_live_tag(now_utc=dt_dec3)
        assert "旧天气占位" in tag_dec3
        assert len(tag_dec3) <= 35
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. PromptComposer: Byte-0 Static Prefix Zero KV-Cache Bust + Live Outfit + On-Demand Catalog
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_composer_kv_cache_zero_bust_live_state_and_on_demand_wardrobe_catalog(
    tmp_path: Path,
) -> None:
    cfg, db = await _init_base_db(tmp_path)
    try:
        target_date = "2026-12-02"
        now_dt = datetime(2026, 12, 2, 14, 0, tzinfo=TZ)
        now_utc = now_dt.astimezone(timezone.utc)

        await update_town_weather(db, "晴朗微凉 17°C", local_date=target_date)

        # Seed char_a wardrobe items (to verify on-demand catalog injection)
        item_dress = await create_wardrobe_item(
            db,
            "char_a",
            name="樱桃格子裙",
            category="outdoor",
            description="红白细格纹连衣裙配白色短开衫",
            seasons=["spring", "summer"],
            is_favorite=True,
        )
        item_pajama = await create_wardrobe_item(
            db,
            "char_a",
            name="星空棉睡衣",
            category="sleepwear",
            description="藏青底银星印花长袖纯棉睡衣套装",
            seasons=["autumn", "winter"],
        )

        # Both char_a and char_b wear distinct outfits in home_living
        await wear_outfit(
            db,
            "char_a",
            name="燕麦色风衣套装",
            category="outdoor",
            description="燕麦色中长风衣配米白高领针织衫",
            accessories_text="焦糖色围巾",
            source="daily_gen",
            local_date=target_date,
        )
        await wear_outfit(
            db,
            "char_b",
            name="白色猫耳宽大卫衣",
            category="homewear",
            description="奶白色宽大猫耳连帽卫衣配深灰百褶短裙",
            source="daily_gen",
            local_date=target_date,
        )

        timeline = TimelineService(db=db, settings=cfg)
        cal = CalendarContextService(db=db, settings=cfg)
        state_svc = StateService(db=db, settings=cfg)
        sched_svc = ScheduleService(
            db=db,
            settings=cfg,
            llm_client=None,
            calendar_fn=get_calendar_context,
        )
        wardrobe_svc = WardrobeService(db=db, settings=cfg)

        composer_kwargs: dict[str, Any] = {
            "db": db,
            "settings": cfg,
            "timeline_service": timeline,
            "calendar_service": cal,
            "state_service": state_svc,
            "schedule_service": sched_svc,
        }
        if "wardrobe_service" in inspect.signature(PromptComposer.__init__).parameters:
            composer_kwargs["wardrobe_service"] = wardrobe_svc
        composer = PromptComposer(**composer_kwargs)

        char_a_row = await db.fetchone("SELECT persona_text FROM characters WHERE id = 'char_a'")
        assert char_a_row is not None
        raw_persona = str(char_a_row["persona_text"])

        # Turn 1: ordinary chitchat (NO clothing keywords)
        normal_msg = {
            "id": 1,
            "seq": 1,
            "channel": "in_person",
            "room_key": "room:home_living",
            "room_id": "home_living",
            "sender_type": "user",
            "sender_id": "user",
            "visible_char_ids": ["char_a", "char_b"],
            "content": "中午想喝点热汤，你饿了吗？",
            "attachments": [],
            "created_at": now_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        }
        p1 = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
            history_messages=[],
            current_user_message=normal_msg,
            now_utc=now_utc,
        )
        # Byte-0 static persona prefix preserved verbatim
        assert p1.system_prompt.startswith(raw_persona)
        static_1, live_1 = split_system_like_aether_8320(p1.system_prompt)
        assert static_1.startswith(raw_persona)

        live_state_1 = next((b for b in live_1 if b.startswith("<live_state>")), "")
        assert live_state_1.endswith("</live_state>")
        assert "\n\n" not in live_state_1, "<live_state> must be flattened for tunnel KV isolation"
        # Contains today's weather, self outfit, and same-room peer outfit
        assert "晴朗微凉 17°C" in live_state_1
        assert "燕麦色风衣套装" in live_state_1
        assert "焦糖色围巾" in live_state_1
        assert "白色猫耳宽大卫衣" in live_state_1

        # Ordinary chat MUST NOT inject wardrobe catalog (0 extra tokens!)
        assert item_dress["name"] not in p1.system_prompt
        assert item_pajama["name"] not in p1.system_prompt
        assert item_dress["id"] not in p1.system_prompt

        # Turn 2: change char_a's outfit -> static prefix MUST remain 100% byte-identical!
        await wear_outfit(
            db,
            "char_a",
            name="焦糖格子家居服",
            category="homewear",
            description="焦糖色法兰绒格子长袖居家套装",
            accessories_text="毛绒兔耳拖鞋",
            state_note="刚泡完热茶袖口微卷",
            source="manual",
            local_date=target_date,
        )
        p2 = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
            history_messages=[],
            current_user_message=normal_msg,
            now_utc=now_utc,
        )
        static_2, live_2 = split_system_like_aether_8320(p2.system_prompt)
        assert static_2 == static_1, "Changing outfit MUST NOT alter byte-0 static prefix (KV Cache zero bust)"

        live_state_2 = next((b for b in live_2 if b.startswith("<live_state>")), "")
        assert "焦糖格子家居服" in live_state_2
        assert "毛绒兔耳拖鞋" in live_state_2
        assert "刚泡完热茶袖口微卷" in live_state_2
        assert "燕麦色风衣套装" not in live_state_2

        # Turn 3: clothing/wardrobe query -> 0ms on-demand compact catalog injected into <current_state>
        wardrobe_msg = {
            **normal_msg,
            "id": 2,
            "seq": 2,
            "content": "你衣橱里有什么衣服呀？待会想让你换衣服出门",
        }
        p3 = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
            history_messages=[],
            current_user_message=wardrobe_msg,
            now_utc=now_utc,
        )
        static_3, live_3 = split_system_like_aether_8320(p3.system_prompt)
        assert static_3 == static_1, "On-demand wardrobe catalog MUST stay in dynamic_tail, never static_prefix"

        current_state_3 = next((b for b in live_3 if b.startswith("<current_state>")), "")
        assert current_state_3, "Expected <current_state> dynamic block when user asks about wardrobe"
        assert current_state_3.endswith("</current_state>")
        assert "\n\n" not in current_state_3, "<current_state> must be flattened with zero blank lines for tunnel KV isolation"
        assert item_dress["name"] in current_state_3
        assert item_pajama["name"] in current_state_3
        assert item_dress["id"] in current_state_3
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. ScheduleService: Planner Wardrobe Brief (3-Day Recent Tag) & Locked Outfit Protection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schedule_service_wardrobe_brief_recent_tag_and_locked_outfit_protection(
    tmp_path: Path,
) -> None:
    """[STUB] Verify planner receives wardrobe list with recent-3-day tag and respects locked_by_user."""
    cfg, db = await _init_base_db(tmp_path)
    try:
        # Seed 2 wardrobe items: one worn yesterday (2026-12-01), one fresh
        item_recent = await create_wardrobe_item(
            db,
            "char_a",
            name="蓝白条纹衬衫",
            category="outdoor",
            description="清爽蓝白细条纹棉衬衫配卡其直筒裤",
            seasons=["spring", "autumn"],
        )
        item_fresh = await create_wardrobe_item(
            db,
            "char_a",
            name="米杏针织连衣裙",
            category="outdoor",
            description="米杏色修身坑条针织过膝连衣裙配浅棕短靴",
            seasons=["autumn", "winter"],
            weather_tags=["微凉", "晴朗"],
        )
        await wear_outfit(
            db,
            "char_a",
            wardrobe_item_id=item_recent["id"],
            source="daily_gen",
            local_date="2026-12-01",
        )

        stub_llm = StubLLM(
            responses=[
                # Call 1: unlocked generation picks item_fresh
                {
                    "town_weather": "晴朗微凉 17°C",
                    "daily_outfit": "米杏色修身坑条针织过膝连衣裙配浅棕短靴",
                    "outfit_item_id": item_fresh["id"],
                    "slots": _make_diverse_24h_slots("home_char_a_bedroom"),
                },
                # Call 2: forced regen while outfit is locked attempts to change outfit (must be ignored!)
                {
                    "town_weather": "晴朗微凉 17°C",
                    "daily_outfit": "荧光绿运动套装",
                    "outfit_item_id": item_recent["id"],
                    "slots": _make_diverse_24h_slots("home_char_a_bedroom"),
                },
            ]
        )
        hub = RecordingWSHub()
        sched_svc = ScheduleService(
            db=db,
            settings=cfg,
            llm_client=stub_llm,
            ws_hub=hub,
            calendar_fn=get_calendar_context,
        )

        # Part A: Unlocked generation on 2026-12-02
        res_1 = await sched_svc.generate_daily_schedule(
            "char_a",
            local_date="2026-12-02",
            now=datetime(2026, 12, 2, 8, 0, tzinfo=TZ),
        )
        assert res_1["generated"] is True
        assert res_1["fallback_used"] is False
        assert len(stub_llm.calls) == 1

        sys_prompt_1 = stub_llm.calls[0]["system_prompt"]
        user_prompt_1 = stub_llm.calls[0]["messages"][0]["content"]
        assert "潮汐小镇" in sys_prompt_1
        assert "私人轻 AI 小镇" not in sys_prompt_1

        # Verify wardrobe brief was injected and recent-3-day marker applied strictly to item_recent
        recent_line = next((ln for ln in user_prompt_1.splitlines() if item_recent["id"] in ln), "")
        fresh_line = next((ln for ln in user_prompt_1.splitlines() if item_fresh["id"] in ln), "")
        assert recent_line, "Planner prompt must include recent wardrobe item"
        assert fresh_line, "Planner prompt must include fresh wardrobe item"
        assert "[近期已穿，优先换别的]" in recent_line
        assert "[近期已穿，优先换别的]" not in fresh_line

        # Verify item_fresh was applied as today's outfit & wear_count incremented
        cur_1 = await get_current_outfit(db, "char_a", local_date="2026-12-02")
        assert cur_1 is not None
        assert cur_1["wardrobe_item_id"] == item_fresh["id"]
        assert cur_1["name"] == "米杏针织连衣裙"
        fresh_after = await get_wardrobe_item(db, item_fresh["id"])
        assert fresh_after is not None
        assert fresh_after["wear_count"] == 1
        assert fresh_after["last_worn_date"] == "2026-12-02"
        assert res_1.get("current_outfit") is not None
        assert res_1["current_outfit"]["wardrobe_item_id"] == item_fresh["id"]

        # Part B: User wears a locked outfit -> regeneration MUST NOT overwrite locked outfit!
        await wear_outfit(
            db,
            "char_a",
            name="焦糖毛呢大衣",
            category="outdoor",
            description="焦糖色双排扣长款毛呢大衣配奶白围巾",
            source="manual",
            local_date="2026-12-02",
        )
        await set_outfit_lock(db, "char_a", True, local_date="2026-12-02")

        res_2 = await sched_svc.generate_daily_schedule(
            "char_a",
            local_date="2026-12-02",
            force_unlocked=True,
            now=datetime(2026, 12, 2, 10, 0, tzinfo=TZ),
        )
        assert res_2["generated"] is True
        cur_2 = await get_current_outfit(db, "char_a", local_date="2026-12-02")
        assert cur_2 is not None
        assert cur_2["name"] == "焦糖毛呢大衣"
        assert cur_2["locked_by_user"] is True
        assert "荧光绿运动套装" not in cur_2["description"]

        daily_map = await db.get_config("daily_outfit_by_char_date", {})
        assert "焦糖毛呢大衣" in str(daily_map.get("char_a:2026-12-02", ""))
        assert "荧光绿运动套装" not in str(daily_map.get("char_a:2026-12-02", ""))
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. GET /api/characters, GET /api/characters/{id}, GET /api/map/town & Place Detail
# ---------------------------------------------------------------------------


@_SKIP_WITHOUT_FASTAPI
def test_characters_and_town_map_apis_return_current_outfit(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)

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
        wardrobe_service = WardrobeService(db=db, settings=cfg, ws_hub=ws_hub)

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            ws_hub=ws_hub,
            map_service=map_service,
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
    app.include_router(map_api.router)
    app.include_router(wardrobe_api.router)

    with TestClient(app) as client:
        login = client.post(
            "/api/auth/login",
            json={"password": TEST_PASSWORD, "device_name": "pytest", "issue_token": True},
        )
        assert login.status_code == 200

        # Seed char_a (with outfit + image) and char_b (no outfit yet)
        assert client.post(
            "/api/characters",
            json={
                "id": "char_a",
                "name": "林晚",
                "persona_text": "林晚人设",
                "room_id": "home_living",
                "activity_text": "泡茶",
            },
        ).status_code == 201
        assert client.post(
            "/api/characters",
            json={
                "id": "char_b",
                "name": "苏晴",
                "persona_text": "苏晴人设",
                "room_id": "cafe_window",
                "activity_text": "画速写",
            },
        ).status_code == 201

        up = client.post(
            "/api/wardrobe/assets",
            files={"file": ("coat.png", _make_png(), "image/png")},
        )
        assert up.status_code == 200
        asset_id = up.json()["asset_id"]
        asset_etag = up.json()["etag"]

        item_resp = client.post(
            "/api/wardrobe/items",
            json={
                "character_id": "char_a",
                "name": "海雾风衣裙",
                "category": "outdoor",
                "description": "雾霾蓝收腰风衣连衣裙配白色短靴",
                "image_asset_id": asset_id,
                "image_etag": asset_etag,
            },
        )
        assert item_resp.status_code == 201
        item_id = item_resp.json()["item"]["id"]

        wear_resp = client.post(
            "/api/wardrobe/outfit/wear",
            json={
                "character_id": "char_a",
                "wardrobe_item_id": item_id,
                "accessories_text": "银色贝壳胸针",
                "locked_by_user": True,
            },
        )
        assert wear_resp.status_code == 200

        # 1. GET /api/characters
        chars_resp = client.get("/api/characters")
        assert chars_resp.status_code == 200
        chars_by_id = {c["id"]: c for c in chars_resp.json()["characters"]}
        assert chars_by_id["char_a"]["current_outfit"] is not None
        assert chars_by_id["char_a"]["current_outfit"]["name"] == "海雾风衣裙"
        assert chars_by_id["char_a"]["current_outfit"]["accessories_text"] == "银色贝壳胸针"
        assert chars_by_id["char_a"]["current_outfit"]["locked_by_user"] is True
        assert chars_by_id["char_a"]["current_outfit"]["image_url"] == f"/api/wardrobe/assets/{asset_id}?v={asset_etag}"
        assert chars_by_id["char_b"]["current_outfit"] is None

        # 2. GET /api/characters/{char_id}
        single_resp = client.get("/api/characters/char_a")
        assert single_resp.status_code == 200
        assert single_resp.json()["current_outfit"]["wardrobe_item_id"] == item_id
        assert client.get("/api/characters/nonexistent").status_code == 404

        # 3. GET /api/map/town
        town_resp = client.get("/api/map/town")
        assert town_resp.status_code == 200
        places_by_id = {p["id"]: p for p in town_resp.json()["places"]}
        home_chars = {c["id"]: c for c in places_by_id["home"]["characters"]}
        cafe_chars = {c["id"]: c for c in places_by_id["cafe"]["characters"]}
        assert home_chars["char_a"]["current_outfit"] is not None
        assert home_chars["char_a"]["current_outfit"]["name"] == "海雾风衣裙"
        assert home_chars["char_a"]["current_outfit"]["image_url"] == f"/api/wardrobe/assets/{asset_id}?v={asset_etag}"
        assert cafe_chars["char_b"]["current_outfit"] is None

        # 4. GET /api/map/places/home
        detail_resp = client.get("/api/map/places/home")
        assert detail_resp.status_code == 200
        living = next(r for r in detail_resp.json()["rooms"] if r["id"] == "home_living")
        living_a = next(c for c in living["characters"] if c["id"] == "char_a")
        assert living_a["current_outfit"] is not None
        assert living_a["current_outfit"]["name"] == "海雾风衣裙"

        # 5. Legacy fallback: empty current_outfit_json falls back to daily_outfit_by_char_date
        today_str = datetime.now(timezone.utc).astimezone(TZ).strftime("%Y-%m-%d")
        with sqlite3.connect(app.state.container.db.db_path) as raw_conn:
            raw_conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES ('daily_outfit_by_char_date', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (json.dumps({f"char_b:{today_str}": "浅蓝牛仔外套配白T恤"}, ensure_ascii=False), utc_now_iso()),
            )
            raw_conn.commit()
        char_b_fb = client.get("/api/characters/char_b").json()
        assert char_b_fb["current_outfit"] is not None
        assert char_b_fb["current_outfit"]["description"] == "浅蓝牛仔外套配白T恤"
        town_fb = client.get("/api/map/town").json()
        cafe_fb = next(p for p in town_fb["places"] if p["id"] == "cafe")
        cafe_b_fb = next(c for c in cafe_fb["characters"] if c["id"] == "char_b")
        assert cafe_b_fb["current_outfit"] is not None
        assert cafe_b_fb["current_outfit"]["description"] == "浅蓝牛仔外套配白T恤"


# ---------------------------------------------------------------------------
# 5. BackstageService & ProactiveEngine Context Include Weather & Current Outfit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backstage_theater_daily_diary_and_proactive_context_include_weather_and_outfit(
    tmp_path: Path,
) -> None:
    """[STUB] Verify BackstageService (theater + diary) and ProactiveEngine inject weather & outfit."""
    cfg, db = await _init_base_db(tmp_path)
    try:
        target_date = "2026-12-02"
        await update_town_weather(db, "晴朗微凉 17°C", local_date=target_date)
        await wear_outfit(
            db,
            "char_a",
            name="燕麦针织开衫",
            category="outdoor",
            description="燕麦色柔软针织开衫配深棕长裙",
            source="daily_gen",
            local_date=target_date,
        )
        await wear_outfit(
            db,
            "char_b",
            name="奶白猫耳卫衣",
            category="homewear",
            description="奶白色宽大猫耳卫衣配居家短裤",
            source="daily_gen",
            local_date=target_date,
        )

        # --- Part A: Backstage theater & daily diary ---
        bs_llm = StubLLM(
            responses=[
                # Backstage theater response
                {
                    "turns": [
                        {"speaker_id": "char_a", "content": "今天海风微凉，披着开衫看书刚好。"},
                        {"speaker_id": "char_b", "content": "嗯嗯，我这件猫耳卫衣也软乎乎的超暖和！"},
                    ]
                },
                # Daily diary response (passes anti-hallucination QA)
                "今天屋里很安静，外头晴朗微凉。换上燕麦针织开衫在客厅翻了一会儿书，还和苏晴顺口聊了几句天，整个人舒展又放松。",
            ]
        )
        bs_hub = RecordingWSHub()
        bs_svc = BackstageService(
            db=db,
            settings=cfg,
            llm_client=bs_llm,
            state_service=StateService(db=db, settings=cfg),
            ws_hub=bs_hub,
        )

        theater_dt = datetime(2026, 12, 2, 15, 0, tzinfo=TZ)
        theater_res = await bs_svc.maybe_run_backstage_theater(now=theater_dt)
        assert theater_res["triggered"] is True
        assert len(bs_llm.calls) == 1
        theater_sys = bs_llm.calls[0]["system_prompt"]
        theater_user = bs_llm.calls[0]["messages"][0]["content"]
        assert "潮汐小镇" in theater_sys
        assert "私人轻 AI 小镇" not in theater_sys
        assert "晴朗微凉 17°C" in theater_user
        assert "燕麦针织开衫" in theater_user
        assert "奶白猫耳卫衣" in theater_user

        diary_dt = datetime(2026, 12, 2, 22, 30, tzinfo=TZ)
        diary_res = await bs_svc.generate_daily_diary("char_a", local_date=target_date, now=diary_dt)
        assert diary_res["created"] is True
        assert diary_res["degraded"] is False
        assert len(bs_llm.calls) == 2
        diary_user = bs_llm.calls[1]["messages"][0]["content"]
        assert "晴朗微凉 17°C" in diary_user
        assert "燕麦针织开衫" in diary_user

        # --- Part B: ProactiveEngine context & PersonaJudge prompt ---
        # User is in another room so char_a in home_living is eligible for phone DM proactive messaging.
        await db.set_config("user_room_id", "home_my_bedroom")
        await db.set_config("proactive_config", {"enabled": True, "ntfy_enabled": False})
        proactive_llm = StubLLM(
            responses=[
                {"decision": "send", "score": 90, "reason": "自然贴合人设与今日天气穿搭"}
            ]
        )
        secrets = SecretManager(cfg.secret_path)
        judge = PersonaJudge(llm_client=proactive_llm, settings=cfg)
        engine = ProactiveEngine(
            db=db,
            settings=cfg,
            secrets=secrets,
            persona_judge=judge,
            llm_client=proactive_llm,
            ws_hub=WSHub(),
        )
        proactive_dt = datetime(2026, 12, 2, 16, 0, tzinfo=TZ)

        # Direct helper check (and zero physiological numbers!)
        ctx_str = await engine.build_greeting_context("char_a", intent="greeting", now=proactive_dt)
        assert "晴朗微凉 17°C" in ctx_str
        assert "燕麦针织开衫" in ctx_str
        assert "73" not in ctx_str
        assert "energy" not in ctx_str.lower()

        # Also verify pure build_proactive_draft_context parses state_row.current_outfit_json directly
        st_row = await db.fetchone("SELECT * FROM character_states WHERE character_id = 'char_a'")
        direct_ctx = build_proactive_draft_context(
            state_row=st_row,
            intent="greeting",
            place_name="主角的家",
            room_name="客厅",
            town_weather="晴朗微凉 17°C",
        )
        assert "晴朗微凉 17°C" in direct_ctx
        assert "燕麦针织开衫" in direct_ctx

        # Full evaluate_opportunity -> PersonaJudge LLM prompt receives weather + current outfit
        opp = ProactiveOpportunity(
            character_id="char_a",
            intent="greeting",
            draft="下午风有点凉，我披了件开衫在客厅翻书，屋里记得多穿点呀～",
            dedupe_key="greeting:char_a:2026-12-02:afternoon",
            event_source="schedule",
            greeting_window="afternoon",
            has_execution_receipt=True,
        )
        eval_res = await engine.evaluate_opportunity(opp, now=proactive_dt)
        assert eval_res.verdict is not None
        assert eval_res.verdict.allow is True
        assert len(proactive_llm.calls) == 1
        judge_prompt = proactive_llm.calls[0]["messages"][0]["content"]
        assert "晴朗微凉 17°C" in judge_prompt
        assert "燕麦针织开衫" in judge_prompt
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Built-in Room Watercolor Asset Resolution (GET /api/places, /api/rooms & system_api)
# ---------------------------------------------------------------------------


@_SKIP_WITHOUT_FASTAPI
def test_places_and_rooms_resolve_builtin_room_bg_and_null_for_custom_room(tmp_path: Path) -> None:
    """Verify GET /api/places, GET /api/rooms, system_api, and GET /api/map/assets/room_* work in fresh data_dir."""
    cfg = Settings(data_dir=tmp_path / "isolated_data", admin_password=TEST_PASSWORD)

    def _build_app(mount_map_router: bool) -> FastAPI:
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
        if mount_map_router:
            app.include_router(map_api.router)
        app.include_router(system_api.router)
        return app

    # 1. Full map_api + system_api routing (fresh empty settings.map_assets_dir)
    app_full = _build_app(mount_map_router=True)
    with TestClient(app_full) as client:
        login = client.post(
            "/api/auth/login",
            json={"password": TEST_PASSWORD, "device_name": "pytest", "issue_token": True},
        )
        assert login.status_code == 200

        # Add a custom room with no bg_image_url and no built-in preset file
        create_custom = client.post(
            "/api/rooms",
            json={
                "id": "custom_loft",
                "place_id": "home",
                "name": "阁楼画室",
                "description": "没有预设水彩图的自定义房间",
            },
        )
        assert create_custom.status_code == 201
        assert create_custom.json()["bg_image_url"] is None

        # GET /api/places resolves all 12 built-in rooms (incl. home_kitchen) while keeping custom_loft=None
        places_resp = client.get("/api/places")
        assert places_resp.status_code == 200
        rooms_from_places = {
            r["id"]: r
            for p in places_resp.json()["places"]
            for r in p["rooms"]
        }
        assert rooms_from_places["home_kitchen"]["bg_image_url"] == "/api/map/assets/room_home_kitchen"
        assert rooms_from_places["home_living"]["bg_image_url"] == "/api/map/assets/room_home_living"
        assert rooms_from_places["custom_loft"]["bg_image_url"] is None

        # GET /api/rooms matches the exact same single-source resolution
        rooms_resp = client.get("/api/rooms")
        assert rooms_resp.status_code == 200
        rooms_from_list = {r["id"]: r for r in rooms_resp.json()["rooms"]}
        assert rooms_from_list["home_kitchen"]["bg_image_url"] == "/api/map/assets/room_home_kitchen"
        assert rooms_from_list["custom_loft"]["bg_image_url"] is None

        # Built-in preset PNG is actually served with HTTP 200, PNG magic bytes, private no-cache + ETag + 304
        asset_resp = client.get("/api/map/assets/room_home_kitchen")
        assert asset_resp.status_code == 200
        assert asset_resp.content.startswith(b"\x89PNG\r\n\x1a\n")
        assert asset_resp.headers["cache-control"] == "private, no-cache"
        etag = asset_resp.headers.get("etag")
        assert etag
        not_mod = client.get("/api/map/assets/room_home_kitchen", headers={"If-None-Match": etag})
        assert not_mod.status_code == 304

        # Nonexistent room preset returns 404 cleanly
        assert client.get("/api/map/assets/room_custom_loft").status_code == 404

    # 2. Standalone system_api.router GET /api/places resolves identically
    app_sys_only = _build_app(mount_map_router=False)
    with TestClient(app_sys_only) as client:
        assert client.post(
            "/api/auth/login",
            json={"password": TEST_PASSWORD, "device_name": "pytest-sys", "issue_token": True},
        ).status_code == 200
        sys_places = client.get("/api/places")
        assert sys_places.status_code == 200
        sys_rooms = {
            r["id"]: r
            for p in sys_places.json()["places"]
            for r in p["rooms"]
        }
        assert sys_rooms["home_kitchen"]["bg_image_url"] == "/api/map/assets/room_home_kitchen"
        assert sys_rooms["custom_loft"]["bg_image_url"] is None

