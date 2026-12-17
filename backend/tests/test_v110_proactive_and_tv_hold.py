"""Comprehensive tests for Tide Town v1.1.0 Wave 1 B2:
- A2: minute_sync room-arrival proactive buffering (immediate + deferred walk, stale & early_arrival guards)
- A2: Same-room collision guard blocking phone:dm proactive sends (engine pre-gate, pre-Stage-9 race, scheduler)
- A2: PersonaJudge non-duplicate persona_excerpt (up to 900 chars) & enriched proactive drafting context
- A3: Active TV playback room-hold & asleep-guard integration (playing holds; paused/closed/user-left moves)
- D4: Anniversary / major festival wakeup blessing (`anniversary`) with note consumption & same-day dedupe
- D4: Quiet care follow-up (`care_followup`) for unexpired SELF_DEPRECATION_CARE_LABEL in 90..150 min window

All SQLite, ScheduleService, CharacterTransitService, TvService, StateService, TimelineService,
PersonaJudge, PushDispatcher, ProactiveEngine, and BackgroundLifeScheduler code runs for real.
Only external LLM completions and outbound ntfy HTTP transport use explicit [STUB] doubles.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.chat.timeline_service import (
    PHONE_READ_GROUP_SCOPE_KEY,
    WAKEUP_PENDING_GROUP_SCOPE_KEY,
    TimelineService,
)
from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.proactive.dispatcher import PushDispatcher, USER_REST_SILENCE_KEY, save_proactive_config
from app.proactive.engine import ProactiveEngine, ProactiveOpportunity, build_dedupe_key
from app.proactive.persona_judge import DEFAULT_PERSONA_EXCERPT_MAX_CHARS, PersonaJudge
from app.tv.models import TvConfigUpdateRequest, TvLoadRequest, TvRoomSessionPublic, TvSyncRequest, make_tv_room_key
from app.tv.service import TvService
from app.world.background_life import TV_HOLD_STALE_SECONDS, BackgroundLifeScheduler
from app.world.schedule_service import ScheduleService
from app.world.state_service import SELF_DEPRECATION_CARE_LABEL, StateService
from app.world.transit_service import CharacterTransitService

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "V110ProactiveHoldTest!2026"
BASE_DATE = "2026-12-16"


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class _StubLLM:
    """[STUB] Deterministic external LLM double recording every wire call."""

    def __init__(self, handler: Callable[[dict[str, Any], int], Any], *, db: Database | None = None) -> None:
        self._handler = handler
        self.db = db
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: Any = None,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> LLMResult:
        call = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": list(messages),
            "manifest": manifest,
            "character_id": character_id,
            "params": dict(params or {}),
        }
        self.calls.append(call)
        outcome = self._handler(call, len(self.calls))
        if asyncio.iscoroutine(outcome):
            outcome = await outcome
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, LLMResult):
            return outcome
        content = json.dumps(outcome, ensure_ascii=False) if isinstance(outcome, dict) else str(outcome)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_v110_{len(self.calls)}",
            provider_id="stub_prov",
            model_id=f"stub_{purpose}",
            latency_ms=6,
        )


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        client_types: tuple[str, ...] | None = None,
    ) -> int:
        self.events.append((event_type, dict(payload)))
        return 1

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]

    def clear(self) -> None:
        self.events.clear()


def _default_draft_and_judge(call: dict[str, Any], _n: int) -> Any:
    if call["purpose"] == "persona_judge":
        return {"decision": "send", "score": 91, "reason": "自然贴合人设且符合语境"}
    return "刚坐下来翻了会儿画册，你那边忙得还顺手吗？"


async def _init_env(
    tmp_path: Path,
    *,
    subdir: str = "data",
    llm_handler: Callable[[dict[str, Any], int], Any] | None = None,
    user_room_id: str = "home_my_bedroom",
    char_room_id: str = "home_char_a_bedroom",
    short_bio: str = "安静温柔的插画师室友",
    persona_text: str = "<Role_Profile>\n林汐语气温和俏皮，爱画插画喝热茶，说话自然不造作。\n</Role_Profile>",
    walk_seconds_per_hop: float = 0.0,
    attach_tv: bool = False,
    proactive_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = Settings(
        data_dir=tmp_path / subdir,
        admin_password=TEST_PASSWORD,
        walk_seconds_per_hop=walk_seconds_per_hop,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)

    now_iso = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO characters (
          id, name, aliases_json, avatar_url, short_bio, persona_text,
          default_routine_json, tts_provider, tts_voice_id, tts_config_json,
          sort_order, enabled, created_at, updated_at
        )
        VALUES (
          'char_a', '林汐', '[]', NULL, ?, ?,
          '{"bedroom_room_id":"home_char_a_bedroom","wake_hour":8,"sleep_hour":23}',
          'fish_audio', NULL, '{}', 0, 1, ?, ?
        )
        """,
        (short_bio, persona_text, now_iso, now_iso),
    )
    await db.execute_write(
        """
        INSERT INTO character_states (
          character_id, room_id, activity_text, activity_basis,
          energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
          mood_updated_at, sleep_state, busy_until, conditions_json,
          input_epoch, updated_at
        )
        VALUES (
          'char_a', ?, '在房间整理速写本', 'planned',
          80, 6.2, 6.0, 6.0, 6.0,
          ?, 'awake', NULL, '[]', 0, ?
        )
        """,
        (char_room_id, now_iso, now_iso),
    )
    await db.set_config("user_room_id", user_room_id)
    await db.set_config("system_timezone", "Asia/Shanghai")

    cfg: dict[str, Any] = {
        "enabled": True,
        "quiet_start": "23:30",
        "quiet_end": "08:00",
        "intensity": "balanced",
        "daily_limit_per_char": 5,
        "unanswered_pause_after": 3,
        "cooldown_minutes": 0,
        "persona_judge_min_score": 70,
        "ntfy_enabled": True,
        "ntfy_url": "http://127.0.0.1:8415",
        "ntfy_topic": "rp_v110_test_topic",
        "public_base_url": "https://town.example.com",
        "ntfy_token": "tk_v110_stub",
        "native_apk_push_enabled": False,
        "base_interval_minutes": 60,
    }
    if proactive_cfg:
        cfg.update(proactive_cfg)
    await save_proactive_config(db, secrets, cfg)

    ntfy_requests: list[httpx.Request] = []

    def _ntfy_stub(req: httpx.Request) -> httpx.Response:
        ntfy_requests.append(req)
        return httpx.Response(200, json={"id": f"ntfy_{len(ntfy_requests)}"})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_ntfy_stub))
    ws_hub = _RecordingWSHub()
    stub_llm = _StubLLM(llm_handler or _default_draft_and_judge, db=db)

    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=walk_seconds_per_hop)
    tv_service = (
        TvService(db=db, settings=settings, secrets=secrets, llm_client=stub_llm, ws_hub=ws_hub)
        if attach_tv
        else None
    )
    timeline = TimelineService(db=db, settings=settings)
    state_service = StateService(db=db, settings=settings)
    schedule_service = ScheduleService(
        db=db,
        settings=settings,
        llm_client=stub_llm,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    judge = PersonaJudge(llm_client=stub_llm, settings=settings, timeout_seconds=2.0)
    dispatcher = PushDispatcher(db, settings, secrets, ws_hub=ws_hub, http_client=http_client)
    engine = ProactiveEngine(
        db=db,
        settings=settings,
        secrets=secrets,
        timeline_service=timeline,
        persona_judge=judge,
        dispatcher=dispatcher,
        llm_client=stub_llm,
        ws_hub=ws_hub,
    )
    scheduler = BackgroundLifeScheduler(
        db=db,
        settings=settings,
        schedule_service=schedule_service,
        state_service=state_service,
        ws_hub=ws_hub,
        proactive_engine=engine,
        llm_client=stub_llm,
        transit_service=transit,
        tv_service=tv_service,
    )
    return {
        "settings": settings,
        "db": db,
        "secrets": secrets,
        "http_client": http_client,
        "ntfy_requests": ntfy_requests,
        "ws_hub": ws_hub,
        "stub_llm": stub_llm,
        "transit": transit,
        "tv_service": tv_service,
        "timeline": timeline,
        "state_service": state_service,
        "schedule_service": schedule_service,
        "judge": judge,
        "dispatcher": dispatcher,
        "engine": engine,
        "scheduler": scheduler,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["scheduler"].stop()
    await env["transit"].stop()
    if env.get("tv_service") is not None:
        await env["tv_service"].aclose()
    await env["http_client"].aclose()
    await env["db"].close()


async def _seed_24h_slots(
    db: Database,
    *,
    character_id: str = "char_a",
    local_date: str = BASE_DATE,
    overrides: dict[int, tuple[str, str, str]] | None = None,
    default_awake_room: str = "home_char_a_bedroom",
) -> None:
    now_iso = utc_now_iso()
    ov = overrides or {}
    async with db.write_transaction() as conn:
        await conn.execute(
            "DELETE FROM schedule_slots WHERE character_id = ? AND local_date = ?",
            (character_id, local_date),
        )
        for h in range(24):
            if h in ov:
                rid, act, note = ov[h]
            elif h < 8 or h >= 23:
                rid, act, note = "home_char_a_bedroom", "安稳睡眠", ""
            else:
                rid, act, note = default_awake_room, f"{h:02d}点自由活动", ""
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 0, 60, ?, ?, ?, '[]', 'planned', NULL, 'daily_gen', 0, ?)
                """,
                (character_id, local_date, h, rid, act, note, now_iso),
            )


async def _insert_user_message(
    db: Database,
    *,
    content: str,
    visible_char_ids: list[str],
    created_at: datetime,
    channel: str = "phone",
    room_key: str = "phone:dm:char_a",
    room_id: str | None = None,
) -> int:
    async with db.write_transaction() as conn:
        seq = await db.next_timeline_seq(conn)
        cur = await conn.execute(
            """
            INSERT INTO timeline_messages (
              seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json,
              is_proactive, recalled_at, created_at
            )
            VALUES (?, ?, ?, ?, 'user', 'user', ?, ?, '[]', 0, NULL, ?)
            """,
            (
                seq,
                channel,
                room_key,
                room_id,
                json.dumps(visible_char_ids, ensure_ascii=False),
                content,
                _utc_iso(created_at),
            ),
        )
        return int(cur.lastrowid or 0)


# ---------------------------------------------------------------------------
# 1. A2: minute_sync Room Arrival No Longer Starves Schedule Proactive Trigger
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a2_minute_sync_immediate_and_walk_arrivals_not_starved(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] minute_sync room switches (immediate & deferred walk) are buffered and evaluated by run_tick."""
    # --- Part A: walk_enabled=False (immediate move in minute_sync -> consumed in run_tick) ---
    env = await _init_env(
        tmp_path,
        subdir="a2_immediate",
        user_room_id="home_my_bedroom",
        char_room_id="home_char_a_bedroom",
        walk_seconds_per_hop=0.0,
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        stub_llm: _StubLLM = env["stub_llm"]

        await _seed_24h_slots(
            db,
            local_date=BASE_DATE,
            overrides={14: ("cafe_window", "靠窗喝手冲咖啡", "打算顺手画几张速写")},
        )

        t_14_00 = datetime(2026, 12, 16, 14, 0, tzinfo=SH_TZ)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            sync_res = await scheduler.run_minute_sync_tick(now=t_14_00)

        # minute_sync MUST remain zero-LLM, move the character, and buffer the arrival
        assert len(stub_llm.calls) == 0
        assert len(sync_res["moved_characters"]) == 1
        assert sync_res["moved_characters"][0]["to_room_id"] == "cafe_window"
        assert any("Buffered minute_sync room arrival" in r.message for r in caplog.records)

        # 10 minutes later, heavy run_tick runs: character is ALREADY in cafe_window,
        # yet buffered minute_sync arrival is drained and triggers the schedule proactive share!
        t_14_10 = datetime(2026, 12, 16, 14, 10, tzinfo=SH_TZ)
        tick_res = await scheduler.run_tick(now=t_14_10)
        assert tick_res["moved_characters"] == []
        assert tick_res["proactive_sent"] == 1
        assert len(tick_res["proactive"]) == 1
        assert tick_res["proactive"][0]["intent"] == "schedule"
        assert tick_res["proactive"][0]["action"] == "sent"
        assert [c["purpose"] for c in stub_llm.calls] == ["utility_default", "persona_judge"]

        # Subsequent run_tick in the same hour must NOT re-fire (buffer drained & deduped)
        stub_llm.calls.clear()
        tick_repeat = await scheduler.run_tick(now=datetime(2026, 12, 16, 14, 25, tzinfo=SH_TZ))
        assert tick_repeat["proactive_sent"] == 0
        assert len(stub_llm.calls) == 0
    finally:
        await _close_env(env)

    # --- Part B: walk_enabled=True (deferred walk started by minute_sync -> buffered on arrival -> consumed) ---
    env_walk = await _init_env(
        tmp_path,
        subdir="a2_walk",
        user_room_id="home_my_bedroom",
        char_room_id="home_char_a_bedroom",
        walk_seconds_per_hop=0.05,
    )
    try:
        db = env_walk["db"]
        scheduler = env_walk["scheduler"]
        stub_llm = env_walk["stub_llm"]
        transit: CharacterTransitService = env_walk["transit"]

        await _seed_24h_slots(
            db,
            local_date=BASE_DATE,
            overrides={15: ("cafe_window", "去咖啡馆挑甜点", "")},
        )
        t_15_00 = datetime(2026, 12, 16, 15, 0, tzinfo=SH_TZ)
        sync_walk = await scheduler.run_minute_sync_tick(now=t_15_00)
        assert len(sync_walk["walking_characters"]) == 1
        assert len(stub_llm.calls) == 0

        # Wait until the walk finishes and commits arrival
        for _ in range(40):
            if transit.get_transit("char_a") is None:
                break
            await asyncio.sleep(0.03)
        assert transit.get_transit("char_a") is None
        assert len(stub_llm.calls) == 0  # Still 0 LLM calls during minute_sync walk

        tick_after_walk = await scheduler.run_tick(now=datetime(2026, 12, 16, 15, 10, tzinfo=SH_TZ))
        assert tick_after_walk["proactive_sent"] == 1
        assert tick_after_walk["proactive"][0]["intent"] == "schedule"

        # --- Part C: Stale buffered arrival discarded if character moved elsewhere before run_tick ---
        await _seed_24h_slots(
            db,
            local_date=BASE_DATE,
            overrides={16: ("home_living", "回客厅看书", "")},
        )
        t_16_00 = datetime(2026, 12, 16, 16, 0, tzinfo=SH_TZ)
        await scheduler.run_minute_sync_tick(now=t_16_00)
        for _ in range(40):
            if transit.get_transit("char_a") is None:
                break
            await asyncio.sleep(0.03)

        # Simulate character relocated to another room before run_tick
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_kitchen' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE schedule_slots SET room_id = 'home_kitchen' "
            "WHERE character_id = 'char_a' AND local_date = ? AND hour = 16",
            (BASE_DATE,),
        )
        stub_llm.calls.clear()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            tick_stale = await scheduler.run_tick(now=datetime(2026, 12, 16, 16, 10, tzinfo=SH_TZ))
        assert tick_stale["proactive_sent"] == 0
        assert len(stub_llm.calls) == 0
        assert any("Discarded stale buffered minute_sync arrival" in r.message for r in caplog.records)

        # --- Part D: early_arrival walk (user pushed door) MUST NOT buffer or trigger proactive ---
        await _seed_24h_slots(
            db,
            local_date=BASE_DATE,
            overrides={17: ("cafe_window", "再去咖啡馆坐会儿", "")},
        )
        t_17_00 = datetime(2026, 12, 16, 17, 0, tzinfo=SH_TZ)
        await scheduler.run_minute_sync_tick(now=t_17_00)
        assert transit.get_transit("char_a") is not None
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            early_evt = await transit.arrive_immediately("char_a")
        assert early_evt is not None and early_evt.get("early_arrival") is True
        assert any("early_arrival" in r.message for r in caplog.records)
        stub_llm.calls.clear()
        tick_after_early = await scheduler.run_tick(now=datetime(2026, 12, 16, 17, 10, tzinfo=SH_TZ))
        assert tick_after_early["proactive_sent"] == 0
        assert len(stub_llm.calls) == 0
    finally:
        await _close_env(env_walk)


# ---------------------------------------------------------------------------
# 2. A2: Same-Room Guard Blocks Phone DM (with Logs), Different Room Passes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a2_same_room_blocks_phone_dm_and_different_room_passes(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Same room blocks phone:dm across engine pre-gate, pre-Stage-9 race, and scheduler hooks."""
    env = await _init_env(
        tmp_path,
        subdir="a2_same_room",
        user_room_id="home_living",
        char_room_id="home_living",
    )
    try:
        db: Database = env["db"]
        engine: ProactiveEngine = env["engine"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        stub_llm: _StubLLM = env["stub_llm"]

        t_11_00 = datetime(2026, 12, 16, 11, 0, tzinfo=SH_TZ)
        dedupe = build_dedupe_key("daily_slot", "char_a", local_date=BASE_DATE, hour=11)

        # (a) ProactiveEngine precheck & evaluate_opportunity block with 0 LLM calls and log
        pre = await engine.precheck_opportunity(
            character_id="char_a",
            intent="schedule",
            dedupe_key=dedupe,
            now=t_11_00,
        )
        assert pre is not None
        assert pre.allowed is False
        assert pre.gate == "same_room_as_user"
        assert pre.reason == "character_in_same_room"

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.proactive.engine"):
            blocked = await engine.evaluate_opportunity(
                character_id="char_a",
                intent="schedule",
                draft="客厅的阳光真暖和呀。",
                dedupe_key=dedupe,
                now=t_11_00,
            )
        assert blocked.allowed is False
        assert blocked.action == "defer"
        assert blocked.gate == "same_room_as_user"
        assert blocked.reason == "character_in_same_room"
        assert len(stub_llm.calls) == 0
        assert any("same_room_as_user" in r.message for r in caplog.records)
        assert int((await db.fetchone("SELECT COUNT(*) AS c FROM timeline_messages"))["c"]) == 0

        # (b) Scheduler _run_proactive_hooks & arrival hook skip same-room with log & 0 LLM calls
        await _seed_24h_slots(
            db,
            local_date=BASE_DATE,
            overrides={11: ("home_living", "在客厅整理画具", "")},
        )
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            tick_same = await scheduler.run_tick(now=t_11_00)
        assert tick_same["proactive_sent"] == 0
        assert len(stub_llm.calls) == 0
        assert any("same_room_as_user" in r.message for r in caplog.records)

        # (c) User moves to another room -> SAME dedupe_key passes normally (not locked by judged_drop_cooldown!)
        await db.set_config("user_room_id", "home_my_bedroom")
        allowed = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="客厅里刚晒进阳光，准备泡壶红茶。",
            dedupe_key=dedupe,
            now=t_11_00 + timedelta(minutes=5),
        )
        assert allowed.allowed is True
        assert allowed.action == "sent"
        assert allowed.message_id is not None
        assert len(stub_llm.calls) == 1
    finally:
        await _close_env(env)

    # (d) Mid-judge race: user walks into char_a's room while PersonaJudge is evaluating -> pre-Stage-9 aborts!
    db_ref: dict[str, Database] = {}

    async def _enter_same_room_during_judge(call: dict[str, Any], _n: int) -> dict[str, Any]:
        await db_ref["db"].set_config("user_room_id", "cafe_window")
        return {"decision": "send", "score": 93, "reason": "通过"}

    env_race = await _init_env(
        tmp_path,
        subdir="a2_same_room_race",
        llm_handler=_enter_same_room_during_judge,
        user_room_id="home_my_bedroom",
        char_room_id="cafe_window",
    )
    try:
        db = env_race["db"]
        db_ref["db"] = db
        engine = env_race["engine"]

        t_12_00 = datetime(2026, 12, 16, 12, 0, tzinfo=SH_TZ)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.proactive.engine"):
            res_race = await engine.evaluate_opportunity(
                character_id="char_a",
                intent="schedule",
                draft="咖啡馆窗边刚好空出位置啦。",
                dedupe_key=build_dedupe_key("daily_slot", "char_a", local_date=BASE_DATE, hour=12),
                now=t_12_00,
            )
        assert res_race.allowed is False
        assert res_race.action == "defer"
        assert res_race.gate == "same_room_as_user"
        assert res_race.detail is not None and res_race.detail["stage"] == "pre_stage9"
        assert res_race.message_id is None
        assert int((await db.fetchone("SELECT COUNT(*) AS c FROM timeline_messages"))["c"]) == 0
        assert (
            int((await db.fetchone("SELECT COUNT(*) AS c FROM proactive_records WHERE status = 'pending'"))["c"])
            == 0
        )
        assert any("before Stage 9 (same_room_as_user)" in r.message for r in caplog.records)
    finally:
        await _close_env(env_race)


# ---------------------------------------------------------------------------
# 3. A2: PersonaJudge Non-Duplicate >400..900 Char Persona & Rich Draft Context
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a2_persona_judge_900_char_non_duplicate_and_enriched_draft_context(
    tmp_path: Path,
) -> None:
    """[STUB] PersonaJudge gets non-duplicated persona_excerpt (>400, <=900 chars) & draft gets rich context."""
    assert DEFAULT_PERSONA_EXCERPT_MAX_CHARS == 900

    short_bio = "UNIQUE_BIO_HEAD_7788"
    filler_a = "她喜欢在安静的午后沿着海边步道散步收集贝壳，并随身携带便携水彩本记录潮汐光影变化。" * 10
    boundary_marker = "BOUNDARY_RULE_PAST_550_NEVER_CLINGY"
    filler_b = "她对熟人总是嘴硬心软，不会用夸张甜腻的套话，而是通过细微的举动表达关心。" * 12
    overflow_marker = "OVERFLOW_TAIL_BEYOND_950_CUT"
    long_persona = f"<Role_Profile>\n{filler_a}\n{boundary_marker}\n{filler_b}\n{overflow_marker}\n</Role_Profile>"

    env = await _init_env(
        tmp_path,
        subdir="a2_persona_rich",
        user_room_id="home_my_bedroom",
        char_room_id="cafe_window",
        short_bio=short_bio,
        persona_text=long_persona,
    )
    try:
        db: Database = env["db"]
        engine: ProactiveEngine = env["engine"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        stub_llm: _StubLLM = env["stub_llm"]

        # Seed user_persona, character core card, current outfit (gift), and mood/condition
        await db.set_config("user_persona", {"name": "阿哲", "description": "温和细心的同行者"})
        now_iso = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO character_core_cards (
              character_id, label, kind, content, priority, enabled, updated_by, updated_at
            )
            VALUES (
              'char_a', '默契约定', 'promise',
              '核心印记：最讨厌被敷衍，最珍惜一起看海的默契。',
              90, 1, 'user', ?
            )
            """,
            (now_iso,),
        )
        outfit_payload = {
            "name": "燕麦针织开衫",
            "description": "柔软燕麦色针织开衫配深棕半身裙",
            "item_source": "gift",
            "wear_count": 1,
        }
        await db.execute_write(
            """
            UPDATE character_states
            SET current_outfit_json = ?, mood_joy = 8.4, updated_at = ?
            WHERE character_id = 'char_a'
            """,
            (json.dumps(outfit_payload, ensure_ascii=False), now_iso),
        )

        # (a) ProactiveEngine -> PersonaJudge wire prompt check
        t_14_00 = datetime(2026, 12, 16, 14, 0, tzinfo=SH_TZ)
        eval_res = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="窗外海风正好，打算先勾几笔草图，阿哲这会儿忙完没？",
            dedupe_key=build_dedupe_key("daily_slot", "char_a", local_date=BASE_DATE, hour=14),
            now=t_14_00,
        )
        assert eval_res.allowed is True
        judge_call = next(c for c in stub_llm.calls if c["purpose"] == "persona_judge")
        judge_user_prompt = judge_call["messages"][0]["content"]

        # short_bio appears ONLY ONCE (in 角色简介), NEVER duplicated inside 人设摘录
        assert judge_user_prompt.count(short_bio) == 1
        m_excerpt = re.search(r"人设摘录：([\s\S]*?)\n当前本地时间：", judge_user_prompt)
        assert m_excerpt is not None
        excerpt_body = m_excerpt.group(1).strip()
        assert short_bio not in excerpt_body
        assert "核心印记：最讨厌被敷衍" in excerpt_body
        assert boundary_marker in excerpt_body
        assert overflow_marker not in excerpt_body
        assert 400 < len(excerpt_body) <= 900

        # (b) BackgroundLifeScheduler._draft_proactive_message enriched context check
        stub_llm.calls.clear()
        draft = await scheduler._draft_proactive_message(
            char_info={
                "id": "char_a",
                "name": "林汐",
                "short_bio": short_bio,
                "persona_text": long_persona,
            },
            intent="schedule",
            natural_room="街角咖啡馆的窗边卡座",
            activity_text="喝手冲咖啡画速写",
            weather_text="海风微凉 18°C",
            context_summary="刚坐下打算画几页草图",
            has_execution_receipt=False,
            local_dt=t_14_00,
        )
        assert draft is not None
        assert len(stub_llm.calls) == 1
        draft_call = stub_llm.calls[0]
        draft_sys = draft_call["system_prompt"]
        draft_user = draft_call["messages"][0]["content"]

        assert "阿哲" in draft_sys
        assert "对方称呼：阿哲" in draft_user
        assert "角色核心记忆卡：" in draft_user and "最珍惜一起看海的默契" in draft_user
        assert "当前穿搭：" in draft_user and "燕麦针织开衫" in draft_user
        assert "当前心境与余韵：" in draft_user and "欢喜" in draft_user
        assert "max_tokens" not in draft_call["params"]
    finally:
        await _close_env(env)


# ---------------------------------------------------------------------------
# 4. A3: TV Watch-Together Room Hold & Asleep Guard (Real TvService)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a3_tv_watch_together_room_hold_and_asleep_guard_boundaries(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[REAL TvService] Playing TV + user in room holds across hour boundary & bedtime; paused/closed/user-left moves."""
    env = await _init_env(
        tmp_path,
        subdir="a3_tv_hold",
        user_room_id="home_living",
        char_room_id="home_living",
        attach_tv=True,
    )
    try:
        db: Database = env["db"]
        tv_service: TvService = env["tv_service"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        # Enable TV extension in home_living and start playing a local movie (ZERO recent chat messages!)
        await tv_service.update_config(
            TvConfigUpdateRequest(enabled=True, active_world_room_id="home_living")
        )
        await tv_service.open_tv(room_id="home_living")
        await tv_service.load_media(
            TvLoadRequest(room_id="home_living", source_kind="local", title="海街物语剧场版", duration_sec=3600.0)
        )
        await tv_service.sync_state(
            TvSyncRequest(room_id="home_living", current_time_sec=1200.0, is_playing=True)
        )

        # (a) Playing TV + user in home_living -> 14:00 schedule to cafe_window is HELD in home_living!
        await _seed_24h_slots(
            db,
            local_date=BASE_DATE,
            overrides={
                14: ("cafe_window", "去咖啡馆看书", ""),
                15: ("cafe_window", "继续看书", ""),
                16: ("home_kitchen", "准备晚饭", ""),
                23: ("home_living", "准备休息睡觉", ""),
            },
            default_awake_room="home_living",
        )

        # Keep simulated TV heartbeat fresh relative to each synthetic test tick timestamp
        tv_rt = tv_service._sessions[make_tv_room_key("tide_town", "home_living")]
        t_14_00 = datetime(2026, 12, 16, 14, 0, tzinfo=SH_TZ)
        tv_rt.updated_at = _utc_iso(t_14_00 - timedelta(minutes=2))

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            res_hold = await scheduler.run_minute_sync_tick(now=t_14_00)

        st_14 = await db.fetchone("SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id = 'char_a'")
        assert st_14 is not None
        assert st_14["room_id"] == "home_living"
        assert "一起看电视" in str(st_14["activity_text"] or "")
        assert res_hold["moved_characters"] == []
        assert any("during active TV playback" in r.message for r in caplog.records)

        # (b) Asleep guard: 23:00 same-room sleep slot while TV is actively playing -> held awake (drowsy, NOT asleep)!
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        t_23_00 = datetime(2026, 12, 16, 23, 0, tzinfo=SH_TZ)
        tv_rt.updated_at = _utc_iso(t_23_00 - timedelta(minutes=2))
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            await scheduler.run_minute_sync_tick(now=t_23_00)

        st_23 = await db.fetchone("SELECT room_id, sleep_state FROM character_states WHERE character_id = 'char_a'")
        assert st_23 is not None
        assert st_23["room_id"] == "home_living"
        assert st_23["sleep_state"] == "drowsy"
        assert any("Holding character awake during active TV playback" in r.message for r in caplog.records)

        # (c) TV PAUSED (is_open=True, is_playing=False) -> normal schedule departure occurs!
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await tv_service.sync_state(
            TvSyncRequest(room_id="home_living", current_time_sec=1205.0, is_playing=False)
        )
        res_paused = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 16, 15, 0, tzinfo=SH_TZ))
        st_paused = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_paused is not None and st_paused["room_id"] == "cafe_window"
        assert len(res_paused["moved_characters"]) == 1

        # (d) TV PLAYING again, but USER LEFT ROOM -> normal schedule departure occurs!
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await tv_service.sync_state(
            TvSyncRequest(room_id="home_living", current_time_sec=1300.0, is_playing=True)
        )
        await db.set_config("user_room_id", "home_my_bedroom")
        res_user_left = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 16, 16, 0, tzinfo=SH_TZ))
        st_left = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_left is not None and st_left["room_id"] == "home_kitchen"
        assert len(res_user_left["moved_characters"]) == 1

        # (e) TV CLOSED + user back in room -> normal schedule departure occurs!
        await db.set_config("user_room_id", "home_living")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await tv_service.close_tv(room_id="home_living")
        await _seed_24h_slots(
            db,
            local_date=BASE_DATE,
            overrides={17: ("cafe_window", "傍晚散步", "")},
            default_awake_room="home_living",
        )
        res_closed = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 16, 17, 0, tzinfo=SH_TZ))
        st_closed = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_closed is not None and st_closed["room_id"] == "cafe_window"
        assert len(res_closed["moved_characters"]) == 1
    finally:
        await _close_env(env)


# ---------------------------------------------------------------------------
# 5. D4: Anniversary / Festival Wakeup Blessing & Same-Day Dedupe
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_d4_anniversary_wakeup_blessing_note_and_same_day_dedupe(
    tmp_path: Path,
) -> None:
    """[STUB] Anniversary important_date (with note) & major festival trigger once per day after waking up."""
    env = await _init_env(
        tmp_path,
        subdir="d4_anniversary",
        user_room_id="home_my_bedroom",
        char_room_id="home_char_a_bedroom",
    )
    try:
        db: Database = env["db"]
        engine: ProactiveEngine = env["engine"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        stub_llm: _StubLLM = env["stub_llm"]

        await db.set_config(
            "important_dates",
            [
                {
                    "id": "anniv_1",
                    "title": "相识一周年纪念日",
                    "name": "相识一周年纪念日",
                    "month": 12,
                    "day": 16,
                    "is_lunar": False,
                    "calendar": "solar",
                    "note": "去年今天一起在海堤边喝热可可看落日",
                }
            ],
        )
        await _seed_24h_slots(db, local_date=BASE_DATE)

        # (a) 07:30 still asleep -> blocked with 0 LLM calls
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = 'char_a'"
        )
        tick_asleep = await scheduler.run_tick(now=datetime(2026, 12, 16, 7, 30, tzinfo=SH_TZ))
        assert tick_asleep["proactive_sent"] == 0
        assert len(stub_llm.calls) == 0

        # (b) 09:00 awake & outside quiet_hours -> triggers anniversary blessing reading `note`!
        tick_awake = await scheduler.run_tick(now=datetime(2026, 12, 16, 9, 0, tzinfo=SH_TZ))
        assert tick_awake["proactive_sent"] == 1
        assert len(tick_awake["proactive"]) == 1
        assert tick_awake["proactive"][0]["intent"] == "anniversary"

        draft_call = next(c for c in stub_llm.calls if c["purpose"] == "utility_default")
        draft_prompt = draft_call["messages"][0]["content"]
        assert "相识一周年纪念日" in draft_prompt
        assert "去年今天一起在海堤边喝热可可看落日" in draft_prompt

        rec = await db.fetchone(
            "SELECT intent, dedupe_key, status FROM proactive_records WHERE character_id = 'char_a' ORDER BY id DESC LIMIT 1"
        )
        assert rec is not None
        assert rec["intent"] == "anniversary"
        assert rec["dedupe_key"] == build_dedupe_key("anniversary", "char_a", local_date=BASE_DATE, tag="daily")
        assert rec["status"] == "dispatched"

        # (c) Second tick same day -> strictly deduped (0 extra LLM calls, still 1 total message)
        stub_llm.calls.clear()
        tick_second = await scheduler.run_tick(now=datetime(2026, 12, 16, 11, 0, tzinfo=SH_TZ))
        assert tick_second["proactive_sent"] == 0
        assert len(stub_llm.calls) == 0

        # (d) Direct engine call with same anniversary dedupe_key -> Gate 7a dedupe blocks
        dup_res = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="anniversary",
            draft="再次祝纪念日快乐！",
            dedupe_key=build_dedupe_key("anniversary", "char_a", local_date=BASE_DATE, tag="daily"),
            now=datetime(2026, 12, 16, 11, 30, tzinfo=SH_TZ),
        )
        assert dup_res.allowed is False
        assert dup_res.gate == "dedupe"

        # (e) Major festival (2026-12-25 Christmas) without important_dates also triggers once cleanly
        await db.set_config("important_dates", [])
        xmas_date = "2026-12-25"
        await _seed_24h_slots(db, local_date=xmas_date)
        stub_llm.calls.clear()
        tick_xmas = await scheduler.run_tick(now=datetime(2026, 12, 25, 9, 30, tzinfo=SH_TZ))
        assert tick_xmas["proactive_sent"] == 1
        assert tick_xmas["proactive"][0]["intent"] == "anniversary"
        xmas_draft_prompt = next(c for c in stub_llm.calls if c["purpose"] == "utility_default")["messages"][0]["content"]
        assert "圣诞节" in xmas_draft_prompt
    finally:
        await _close_env(env)


# ---------------------------------------------------------------------------
# 6. D4: Quiet Care Follow-up (`care_followup`) Window, Expiry, Same-Room & Gates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_d4_care_followup_window_expiry_same_room_dedupe_and_gates(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] care_followup fires strictly inside 90..150 min for unexpired condition when awake & away."""
    env = await _init_env(
        tmp_path,
        subdir="d4_care_followup",
        user_room_id="home_my_bedroom",
        char_room_id="cafe_window",
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        stub_llm: _StubLLM = env["stub_llm"]

        await _seed_24h_slots(db, local_date=BASE_DATE, default_awake_room="cafe_window")

        t_user_msg = datetime(2026, 12, 16, 10, 0, tzinfo=SH_TZ)
        await _insert_user_message(
            db,
            content="我今天好笨，什么都做不好……",
            visible_char_ids=["char_a"],
            created_at=t_user_msg,
        )

        # Seed active SELF_DEPRECATION_CARE_LABEL (expires at +180 min -> 13:00)
        care_cond = [
            {
                "label": SELF_DEPRECATION_CARE_LABEL,
                "category": "empathy",
                "created_at": _utc_iso(t_user_msg),
                "expires_at": _utc_iso(t_user_msg + timedelta(hours=3)),
            }
        ]
        await db.execute_write(
            "UPDATE character_states SET conditions_json = ? WHERE character_id = 'char_a'",
            (json.dumps(care_cond, ensure_ascii=False),),
        )

        # (a) 60 min elapsed (< 90 min): MUST NOT trigger
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            tick_60 = await scheduler.run_tick(now=t_user_msg + timedelta(minutes=60))
        assert tick_60["proactive_sent"] == 0
        assert len(stub_llm.calls) == 0
        assert any("outside [90, 150]" in r.message for r in caplog.records)

        # (b) 160 min elapsed (> 150 min): MUST NOT trigger
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            tick_160 = await scheduler.run_tick(now=t_user_msg + timedelta(minutes=160))
        assert tick_160["proactive_sent"] == 0
        assert len(stub_llm.calls) == 0
        assert any("outside [90, 150]" in r.message for r in caplog.records)

        # (c) Expired condition at 120 min: MUST NOT trigger (both via _find_care_followup_signal & full run_tick)
        expired_cond = [
            {
                "label": SELF_DEPRECATION_CARE_LABEL,
                "category": "empathy",
                "created_at": _utc_iso(t_user_msg),
                "expires_at": _utc_iso(t_user_msg + timedelta(minutes=110)),
            }
        ]
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            direct_expired = await scheduler._find_care_followup_signal(
                "char_a",
                json.dumps(expired_cond, ensure_ascii=False),
                (t_user_msg + timedelta(minutes=120)).astimezone(timezone.utc),
            )
        assert direct_expired is None
        assert any("condition expired" in r.message for r in caplog.records)

        await db.execute_write(
            "UPDATE character_states SET conditions_json = ? WHERE character_id = 'char_a'",
            (json.dumps(expired_cond, ensure_ascii=False),),
        )
        tick_expired = await scheduler.run_tick(now=t_user_msg + timedelta(minutes=120))
        assert tick_expired["proactive_sent"] == 0
        assert len(stub_llm.calls) == 0

        # Restore unexpired condition (expires at +3h = 13:00)
        await db.execute_write(
            "UPDATE character_states SET conditions_json = ? WHERE character_id = 'char_a'",
            (json.dumps(care_cond, ensure_ascii=False),),
        )

        # (d) Same room as user at 120 min: MUST NOT trigger
        await db.set_config("user_room_id", "cafe_window")
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            tick_same = await scheduler.run_tick(now=t_user_msg + timedelta(minutes=120))
        assert tick_same["proactive_sent"] == 0
        assert len(stub_llm.calls) == 0
        assert any("care_followup proactive candidate (same_room_as_user)" in r.message for r in caplog.records)

        # Move user back to different room, but set user_rest_silence -> Gate 2 MUST block (zero bypass!)
        await db.set_config("user_room_id", "home_my_bedroom")
        await db.set_config(
            USER_REST_SILENCE_KEY,
            {"until": _utc_iso(t_user_msg + timedelta(hours=4)), "reason": "user_rest_nap"},
        )
        tick_silenced = await scheduler.run_tick(now=t_user_msg + timedelta(minutes=115))
        assert tick_silenced["proactive_sent"] == 0
        assert len(tick_silenced["proactive"]) == 1
        assert tick_silenced["proactive"][0]["intent"] == "care_followup"
        assert tick_silenced["proactive"][0]["gate"] == "user_rest_silence"
        assert len(stub_llm.calls) == 0

        # Clear rest silence -> 120 min elapsed, awake, different room -> TRIGGERED!
        await db.set_config(USER_REST_SILENCE_KEY, None)
        tick_ok = await scheduler.run_tick(now=t_user_msg + timedelta(minutes=120))
        assert tick_ok["proactive_sent"] == 1
        assert len(tick_ok["proactive"]) == 1
        assert tick_ok["proactive"][0]["intent"] == "care_followup"
        assert tick_ok["proactive"][0]["action"] == "sent"
        assert [c["purpose"] for c in stub_llm.calls] == ["utility_default", "persona_judge"]

        rec = await db.fetchone(
            "SELECT intent, dedupe_key, status FROM proactive_records WHERE character_id = 'char_a' ORDER BY id DESC LIMIT 1"
        )
        assert rec is not None
        assert rec["intent"] == "care_followup"
        assert rec["dedupe_key"] == build_dedupe_key(
            "care_followup",
            "char_a",
            local_date=BASE_DATE,
            anchor=_utc_iso(t_user_msg),
        )
        assert rec["status"] == "dispatched"

        # (e) Second tick at 135 min (still inside 90..150 window): strictly deduped!
        stub_llm.calls.clear()
        tick_dup = await scheduler.run_tick(now=t_user_msg + timedelta(minutes=135))
        assert tick_dup["proactive_sent"] == 0
        assert len(stub_llm.calls) == 0
    finally:
        await _close_env(env)


# ---------------------------------------------------------------------------
# 7. P1-03: Unread Sleep Group Floor Isolation in Proactive Snippet & Care Timing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_03_proactive_snippet_care_followup_and_idle_care_respect_unread_sleep_group_floor(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Pending unread `phone:group` messages (`seq > floor`) must never enter proactive snippets or distort care timing."""
    env = await _init_env(
        tmp_path,
        subdir="p1_03_sleep_group_floor",
        user_room_id="home_my_bedroom",
        char_room_id="cafe_window",
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        stub_llm: _StubLLM = env["stub_llm"]

        await db.set_config("sleep_gate_enabled", True)
        await _seed_24h_slots(db, local_date=BASE_DATE, default_awake_room="cafe_window")

        t_base = datetime(2026, 12, 16, 10, 0, tzinfo=SH_TZ)
        # seq 1: read DM message at 10:00 (user self-deprecation)
        await _insert_user_message(
            db,
            content="早上觉得自己好笨，什么都搞砸了",
            visible_char_ids=["char_a"],
            created_at=t_base,
            channel="phone",
            room_key="phone:dm:char_a",
        )
        # seq 2: read group message at 10:01 (BEFORE sleep -> floor = 2)
        await _insert_user_message(
            db,
            content="READ_BEFORE_SLEEP_GROUP_MSG",
            visible_char_ids=["char_a"],
            created_at=t_base + timedelta(minutes=1),
            channel="phone",
            room_key="phone:group",
        )
        # seq 3 & seq 4: UNREAD sleeping group messages sent 5 min before 12:00 (MUST BE EXCLUDED!)
        await _insert_user_message(
            db,
            content="SECRET_UNREAD_SLEEP_GROUP_SURPRISE_1",
            visible_char_ids=["char_a"],
            created_at=t_base + timedelta(minutes=114),
            channel="phone",
            room_key="phone:group",
        )
        await _insert_user_message(
            db,
            content="SECRET_UNREAD_SLEEP_GROUP_SURPRISE_2",
            visible_char_ids=["char_a"],
            created_at=t_base + timedelta(minutes=115),
            channel="phone",
            room_key="phone:group",
        )

        # Record phone_read cursor at seq=2 and active wakeup_pending cursor at seq=4
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO character_read_cursors (character_id, scope_key, last_seen_seq, last_spoke_at)
                VALUES
                  ('char_a', ?, 2, ?),
                  ('char_a', ?, 4, NULL)
                """,
                (PHONE_READ_GROUP_SCOPE_KEY, _utc_iso(t_base + timedelta(minutes=1)), WAKEUP_PENDING_GROUP_SCOPE_KEY),
            )

        # (a) _load_recent_chat_snippet must exclude seq 3 & 4 BEFORE LIMIT, keeping read seq 1 & 2!
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            snippet = await scheduler._load_recent_chat_snippet("char_a", "林汐", limit=2, user_name="阿哲")
        assert "SECRET_UNREAD_SLEEP_GROUP_SURPRISE_1" not in snippet
        assert "SECRET_UNREAD_SLEEP_GROUP_SURPRISE_2" not in snippet
        assert "READ_BEFORE_SLEEP_GROUP_MSG" in snippet
        assert "早上觉得自己好笨" in snippet
        assert any("Excluding unread sleeping phone:group messages (seq > 2)" in r.message for r in caplog.records)

        # (b) care_followup at 12:00 (119 min since last READ message, only 5 min since UNREAD group message):
        # Unread group messages MUST NOT reset care_followup elapsed timer, and MUST NOT leak into draft prompt!
        care_cond = [
            {
                "label": SELF_DEPRECATION_CARE_LABEL,
                "category": "empathy",
                "created_at": _utc_iso(t_base),
                "expires_at": _utc_iso(t_base + timedelta(hours=3)),
            }
        ]
        await db.execute_write(
            "UPDATE character_states SET conditions_json = ? WHERE character_id = 'char_a'",
            (json.dumps(care_cond, ensure_ascii=False),),
        )

        t_12_00 = t_base + timedelta(minutes=120)
        sig = await scheduler._find_care_followup_signal(
            "char_a",
            json.dumps(care_cond, ensure_ascii=False),
            t_12_00.astimezone(timezone.utc),
        )
        assert sig is not None
        assert 118.0 <= sig["elapsed_minutes"] <= 120.0

        tick_care = await scheduler.run_tick(now=t_12_00)
        assert tick_care["proactive_sent"] == 1
        assert tick_care["proactive"][0]["intent"] == "care_followup"
        draft_call = next(c for c in stub_llm.calls if c["purpose"] == "utility_default")
        draft_prompt = draft_call["messages"][0]["content"]
        assert "SECRET_UNREAD_SLEEP_GROUP_SURPRISE_1" not in draft_prompt
        assert "SECRET_UNREAD_SLEEP_GROUP_SURPRISE_2" not in draft_prompt
        assert "READ_BEFORE_SLEEP_GROUP_MSG" in draft_prompt

        # (c) idle_care timing: clear care condition and test at 15:00 (5h after read msg, 3h after unread group msg).
        # With idle_hours=4, unread group msg at 11:55 MUST NOT block idle_care at 15:00!
        await db.execute_write("UPDATE character_states SET conditions_json = '[]' WHERE character_id = 'char_a'")
        await db.set_config("proactive_idle_care_hours", 4)
        stub_llm.calls.clear()
        tick_idle = await scheduler.run_tick(now=t_base + timedelta(hours=5))
        assert tick_idle["proactive_sent"] == 1
        assert tick_idle["proactive"][0]["intent"] == "care"
        idle_draft = next(c for c in stub_llm.calls if c["purpose"] == "utility_default")["messages"][0]["content"]
        assert "SECRET_UNREAD_SLEEP_GROUP_SURPRISE_1" not in idle_draft
        assert "SECRET_UNREAD_SLEEP_GROUP_SURPRISE_2" not in idle_draft

        # (d) Positive control: once wakeup_pending:phone:group is cleared (catch-up done), group messages become visible!
        await db.execute_write(
            "DELETE FROM character_read_cursors WHERE character_id = 'char_a' AND scope_key = ?",
            (WAKEUP_PENDING_GROUP_SCOPE_KEY,),
        )
        snippet_after = await scheduler._load_recent_chat_snippet("char_a", "林汐", limit=5, user_name="阿哲")
        assert "SECRET_UNREAD_SLEEP_GROUP_SURPRISE_2" in snippet_after
    finally:
        await _close_env(env)


# ---------------------------------------------------------------------------
# 8. P1-09: Stale Disconnected / Completed / Screen-Share TV Releases Hold
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_09_stale_disconnected_completed_and_screen_share_tv_release_holds(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[REAL TvService] Stale disconnected TV (>20 min), completed playback, and stale screen_share release holds."""
    assert TV_HOLD_STALE_SECONDS == 1200

    env = await _init_env(
        tmp_path,
        subdir="p1_09_stale_tv",
        user_room_id="home_living",
        char_room_id="home_living",
        attach_tv=True,
    )
    try:
        db: Database = env["db"]
        tv_service: TvService = env["tv_service"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        await tv_service.update_config(
            TvConfigUpdateRequest(enabled=True, active_world_room_id="home_living")
        )
        await tv_service.open_tv(room_id="home_living")
        await tv_service.load_media(
            TvLoadRequest(room_id="home_living", source_kind="local", title="断联测试电影", duration_sec=3600.0)
        )
        await tv_service.sync_state(
            TvSyncRequest(room_id="home_living", current_time_sec=900.0, is_playing=True)
        )
        tv_rt = tv_service._sessions[make_tv_room_key("tide_town", "home_living")]

        await _seed_24h_slots(
            db,
            local_date=BASE_DATE,
            overrides={
                14: ("cafe_window", "去咖啡馆看书", ""),
                15: ("cafe_window", "继续看书", ""),
                16: ("home_kitchen", "准备晚饭", ""),
                23: ("home_living", "准备休息睡觉", ""),
            },
            default_awake_room="home_living",
        )

        # (a) Disconnected client: last heartbeat 25 min before 14:00 (> 20 min) -> releases room hold!
        t_14_00 = datetime(2026, 12, 16, 14, 0, tzinfo=SH_TZ)
        tv_rt.updated_at = _utc_iso(t_14_00 - timedelta(minutes=25))

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            res_stale_move = await scheduler.run_minute_sync_tick(now=t_14_00)

        st_14 = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_14 is not None and st_14["room_id"] == "cafe_window"
        assert len(res_stale_move["moved_characters"]) == 1
        assert any("stale playback heartbeat" in r.message for r in caplog.records)

        # (b) Disconnected client at bedtime (23:00, heartbeat 25 min stale) -> releases asleep guard!
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        t_23_00 = datetime(2026, 12, 16, 23, 0, tzinfo=SH_TZ)
        tv_rt.updated_at = _utc_iso(t_23_00 - timedelta(minutes=25))

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            await scheduler.run_minute_sync_tick(now=t_23_00)

        st_23 = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = 'char_a'")
        assert st_23 is not None and st_23["sleep_state"] == "asleep"
        assert any("stale playback heartbeat" in r.message for r in caplog.records)

        # (c) Completed playback (current_time_sec >= duration_sec even with fresh heartbeat) -> releases hold!
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        t_15_00 = datetime(2026, 12, 16, 15, 0, tzinfo=SH_TZ)
        await tv_service.sync_state(
            TvSyncRequest(room_id="home_living", current_time_sec=3600.0, duration_sec=3600.0, is_playing=True)
        )
        tv_rt.updated_at = _utc_iso(t_15_00 - timedelta(seconds=10))

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            res_done = await scheduler.run_minute_sync_tick(now=t_15_00)

        st_15 = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_15 is not None and st_15["room_id"] == "cafe_window"
        assert len(res_done["moved_characters"]) == 1
        assert any("playback completed" in r.message for r in caplog.records)

        # (d) Stale screen_share (duration_sec=0.0, heartbeat 25 min stale) -> releases room hold!
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await tv_service.load_media(
            TvLoadRequest(room_id="home_living", source_kind="screen_share", title="标签页同屏伴刷")
        )
        t_16_00 = datetime(2026, 12, 16, 16, 0, tzinfo=SH_TZ)
        tv_rt.updated_at = _utc_iso(t_16_00 - timedelta(minutes=25))

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            res_screen_stale = await scheduler.run_minute_sync_tick(now=t_16_00)

        st_16 = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_16 is not None and st_16["room_id"] == "home_kitchen"
        assert len(res_screen_stale["moved_characters"]) == 1
        assert any("stale playback heartbeat" in r.message for r in caplog.records)

        # (e) Direct unit checks: blank updated_at on real TvRoomSessionPublic fails closed; minimal stub stays compatible.
        class _FixedStubTv:
            def __init__(self, snap: Any) -> None:
                self._snap = snap

            async def get_session(self, *, room_id: str) -> Any:
                return self._snap

        scheduler.tv_service = _FixedStubTv(
            TvRoomSessionPublic(
                world_id="tide_town",
                room_id="home_living",
                is_open=True,
                is_playing=True,
                updated_at="",
            )
        )
        playing_blank, _ = await scheduler._is_room_tv_playing("home_living", now_utc=t_16_00.astimezone(timezone.utc))
        assert playing_blank is False

        scheduler.tv_service = _FixedStubTv(
            SimpleNamespace(is_open=True, is_playing=True, current_item=SimpleNamespace(title="Stub剧集"))
        )
        playing_stub, stub_title = await scheduler._is_room_tv_playing("home_living", now_utc=t_16_00.astimezone(timezone.utc))
        assert playing_stub is True
        assert stub_title == "Stub剧集"
    finally:
        await _close_env(env)
