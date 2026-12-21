"""Unit and integration tests for same-town/same-house proactive spatial awareness and guardrails.

Only external LLM and outbound push HTTP boundaries use deterministic ``[STUB]`` doubles;
SQLite (``Database`` + ``run_migrations``), ``BackgroundLifeScheduler``, ``ProactiveEngine``,
``PersonaJudge``, ``ScheduleService``, and ``TimelineService`` all execute real production code.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.chat.timeline_service import TimelineService
from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.proactive.dispatcher import PushDispatcher, save_proactive_config
from app.proactive.engine import (
    ProactiveEngine,
    ProactiveOpportunity,
    build_dedupe_key,
    build_proactive_draft_context,
    build_proactive_spatial_relation,
    classify_proactive_spatial_relation,
)
from app.proactive.persona_judge import (
    PersonaJudge,
    detect_remote_location_mismatch,
)
from app.world.background_life import BackgroundLifeScheduler
from app.world.schedule_service import ScheduleService

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "SpatialAwarenessTestPass!2026"
BASE_DATE = "2026-12-21"


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class _StubLLM:
    """[STUB] Deterministic external LLM double recording every call."""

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
            "messages": messages,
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
            trace_id=f"tr_spatial_{len(self.calls)}",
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
        self.events.append((event_type, payload))
        return 0


async def _init_env(
    tmp_path: Path,
    *,
    llm_handler: Callable[[dict[str, Any], int], Any] | None = None,
    char_room_id: str = "home_char_a_bedroom",
    user_room_id: str | None = "home_my_bedroom",
) -> dict[str, Any]:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    if user_room_id is not None:
        await db.set_config("user_room_id", user_room_id)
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
          'char_a', '林汐', '[]', NULL,
          '温柔细心的同屋室友，喜欢画速写与泡热茶。',
          '<Role_Profile>林汐温柔细腻，说话自然贴近生活日常。</Role_Profile>',
          '{"bedroom_room_id":"home_char_a_bedroom","wake_hour":8,"sleep_hour":23}',
          'fish_audio', NULL, '{}', 0, 1, ?, ?
        )
        """,
        (now_iso, now_iso),
    )
    await db.execute_write(
        """
        INSERT INTO character_states (
          character_id, room_id, activity_text, activity_basis,
          energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
          mood_updated_at, sleep_state, busy_until, conditions_json,
          input_epoch, updated_at
        )
        VALUES ('char_a', ?, '整理速写本', 'planned', 76, 6.4, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 0, ?)
        """,
        (char_room_id, now_iso, now_iso),
    )

    await save_proactive_config(
        db,
        secrets,
        {
            "enabled": True,
            "quiet_start": "23:30",
            "quiet_end": "08:00",
            "intensity": "balanced",
            "daily_limit_per_char": 6,
            "unanswered_pause_after": 4,
            "cooldown_minutes": 0,
            "persona_judge_min_score": 70,
            "ntfy_enabled": False,
            "native_apk_push_enabled": False,
            "base_interval_minutes": 60,
        },
    )

    def _default_handler(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            return {"decision": "send", "score": 88, "reason": "自然贴合本地日常语境"}
        return "外面飘小雪了，屋里挺冷的，记得多穿点呀～"

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"id": "ok"})))
    ws_hub = _RecordingWSHub()
    stub_llm = _StubLLM(llm_handler or _default_handler, db=db)

    timeline = TimelineService(db=db, settings=settings)
    schedule_service = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)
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
        ws_hub=ws_hub,
        proactive_engine=engine,
        llm_client=stub_llm,
    )
    return {
        "settings": settings,
        "db": db,
        "secrets": secrets,
        "http_client": http_client,
        "ws_hub": ws_hub,
        "stub_llm": stub_llm,
        "timeline": timeline,
        "schedule_service": schedule_service,
        "judge": judge,
        "engine": engine,
        "scheduler": scheduler,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["http_client"].aclose()
    await env["db"].close()


async def _seed_24h_slots(
    db: Database,
    *,
    local_date: str,
    room_id: str,
    activity: str = "整理画册",
) -> None:
    now_iso = utc_now_iso()
    for hour in range(24):
        act = "安稳睡眠" if (hour < 7 or hour >= 23) else activity
        rid = "home_char_a_bedroom" if (hour < 7 or hour >= 23) else room_id
        await db.execute_write(
            """
            INSERT INTO schedule_slots (
              character_id, local_date, hour, start_minute, duration_minutes,
              room_id, activity, detail_note, companion_with_json,
              status, execution_receipt, source, locked_by_user, updated_at
            )
            VALUES ('char_a', ?, ?, 0, 60, ?, ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
            ON CONFLICT(character_id, local_date, hour, start_minute) DO UPDATE SET
              room_id = excluded.room_id,
              activity = excluded.activity,
              status = excluded.status,
              updated_at = excluded.updated_at
            """,
            (local_date, hour, rid, act, now_iso),
        )


# ===========================================================================
# 1. Pure Spatial Relation Helper: All 4 Modes + Zero Placeholder Leakage
# ===========================================================================


def test_build_proactive_spatial_relation_four_modes_and_no_placeholder_leak() -> None:
    valid_rooms: dict[str, dict[str, Any]] = {
        "home_my_bedroom": {
            "id": "home_my_bedroom",
            "place_id": "home",
            "place_name": "主角的家",
            "room_name": "我的卧室",
            "room_role": "user_bedroom",
        },
        "home_char_a_bedroom": {
            "id": "home_char_a_bedroom",
            "place_id": "home",
            "place_name": "主角的家",
            "room_name": "角色A的卧室",
            "room_role": "char_bedroom",
        },
        "home_living": {
            "id": "home_living",
            "place_id": "home",
            "place_name": "主角的家",
            "room_name": "客厅",
            "room_role": "living",
        },
        "cafe_window": {
            "id": "cafe_window",
            "place_id": "cafe",
            "place_name": "街角咖啡馆",
            "room_name": "窗边卡座",
            "room_role": "public",
        },
        "cafe_bar": {
            "id": "cafe_bar",
            "place_id": "cafe",
            "place_name": "街角咖啡馆",
            "room_name": "吧台座位",
            "room_role": "public",
        },
    }

    # (1) 同屋不同房: raw "角色A的卧室" & "主角的家" must NEVER leak
    kind_home, rel_home = classify_proactive_spatial_relation(
        char_room_id="home_char_a_bedroom",
        user_room_id="home_my_bedroom",
        valid_rooms=valid_rooms,
        home_place_id="home",
        world_name="潮汐小镇",
    )
    assert kind_home == "same_home"
    assert rel_home == "你和对方同住在潮汐小镇，此刻你们都在同一栋家里（你在自己房间，对方在家里另一间房），共享同一片天空与天气"
    assert "主角的家" not in rel_home
    assert "角色A的卧室" not in rel_home

    # Defensive sanitization even if caller passes noisy natural_char_room
    rel_home_sanitized = build_proactive_spatial_relation(
        char_room_id="home_char_a_bedroom",
        user_room_id="home_my_bedroom",
        valid_rooms=valid_rooms,
        home_place_id="home",
        world_name="潮汐小镇",
        natural_char_room="主角的家·角色A的卧室",
    )
    assert "主角的家" not in rel_home_sanitized
    assert "角色A的卧室" not in rel_home_sanitized
    assert "你在自己房间" in rel_home_sanitized

    # Custom world & custom home_place_id
    custom_rooms = {
        "villa_study": {
            "place_id": "sea_villa",
            "place_name": "海边别墅",
            "room_name": "二楼书房",
            "room_role": "general",
        },
        "villa_master": {
            "place_id": "sea_villa",
            "place_name": "海边别墅",
            "room_name": "主卧",
            "room_role": "user_bedroom",
        },
    }
    rel_custom_home = build_proactive_spatial_relation(
        char_room_id="villa_study",
        user_room_id="villa_master",
        valid_rooms=custom_rooms,
        home_place_id="sea_villa",
        world_name="星港城",
    )
    assert rel_custom_home == "你和对方同住在星港城，此刻你们都在同一栋家里（你在二楼书房，对方在家里另一间房），共享同一片天空与天气"

    # (2) 同地点不同区域 (non-home)
    kind_place, rel_place = classify_proactive_spatial_relation(
        char_room_id="cafe_window",
        user_room_id="cafe_bar",
        valid_rooms=valid_rooms,
        home_place_id="home",
        world_name="潮汐小镇",
        natural_char_room="街角咖啡馆的窗边卡座",
    )
    assert kind_place == "same_place"
    assert rel_place == "你和对方同在潮汐小镇，此刻都在街角咖啡馆（你在窗边卡座，对方在附近另一处区域），共享同一片天空与天气"
    assert "主角的家" not in rel_place

    # (3) 同镇不同地点
    kind_diff, rel_diff = classify_proactive_spatial_relation(
        char_room_id="cafe_window",
        user_room_id="home_my_bedroom",
        valid_rooms=valid_rooms,
        home_place_id="home",
        world_name="潮汐小镇",
    )
    assert kind_diff == "different_place"
    assert rel_diff == "你和对方同住在潮汐小镇，共享同一片天空与天气（只是此刻不在同一个地方）"

    # (4) 用户位置未知 (None + unknown room_id + fallback world_name='这个小镇')
    kind_unk, rel_unk = classify_proactive_spatial_relation(
        char_room_id="home_living",
        user_room_id=None,
        valid_rooms=valid_rooms,
        home_place_id="home",
        world_name="潮汐小镇",
    )
    assert kind_unk == "unknown_user"
    assert rel_unk == "你和对方同住在潮汐小镇，共享同一片天空与天气（只是此刻不在同一个地方）"

    rel_default_world = build_proactive_spatial_relation(
        char_room_id="home_living",
        user_room_id="unknown_room_xyz",
        valid_rooms=valid_rooms,
        home_place_id="home",
        world_name=None,
    )
    assert rel_default_world == "你和对方同住在这个小镇，共享同一片天空与天气（只是此刻不在同一个地方）"


def test_build_proactive_draft_context_spatial_and_weather_and_sanitization() -> None:
    fake_state = {
        "activity_text": "靠窗看雪",
        "activity_basis": "planned",
        "energy": 74,
        "mood_joy": 6.4,
        "mood_anger": 6.0,
        "mood_sorrow": 6.0,
    }
    # Backward-compatible call without spatial_relation
    ctx_no_spatial = build_proactive_draft_context(
        state_row=fake_state,
        intent="life",
        place_name="主角的家",
        room_name="角色A的卧室",
        town_weather="局部小雪",
    )
    assert "小镇今日天气：局部小雪（同镇共享）" in ctx_no_spatial
    assert "主角的家·" not in ctx_no_spatial
    assert "角色A的卧室" not in ctx_no_spatial
    assert "自己房间" in ctx_no_spatial
    assert "74" not in ctx_no_spatial

    # With explicit spatial_relation
    spatial = "你和对方同住在潮汐小镇，此刻你们都在同一栋家里（你在自己房间，对方在家里另一间房），共享同一片天空与天气"
    ctx_with_spatial = build_proactive_draft_context(
        state_row=fake_state,
        intent="care",
        place_name="主角的家",
        room_name="角色A的卧室",
        town_weather="局部小雪",
        spatial_relation=spatial,
    )
    assert f"空间关系：{spatial}" in ctx_with_spatial
    assert "小镇今日天气：局部小雪（同镇共享）" in ctx_with_spatial
    assert "主角的家·" not in ctx_with_spatial
    assert "角色A的卧室" not in ctx_with_spatial


# ===========================================================================
# 2. Remote-Location Guardrail Positive & Negative Coverage (0ms + Logging)
# ===========================================================================


@pytest.mark.parametrize(
    "remote_draft",
    [
        "外面飘小雪了，你那边冷不冷呀？",
        "你那边冷吗？记得多穿点衣服",
        "今天有点闷热，你那边热不热呀？",
        "窗外开始飘雪了，你那边也下雪了吗？",
        "刚刚突然起风，你那边下雨了没？",
        "你那边在下雨吗？",
        "你那边刮风了吗",
        "你那边天气怎么样呀？",
        "你那边今天降温了吗？",
        "你那边现在几点了？",
        "你那边几点了呀？",
        "你那边天黑了吗？",
        "你那儿冷不冷呀",
        "你那个城市下雪了吗？",
    ],
)
def test_detect_remote_location_mismatch_intercepts_unambiguous_remote_phrases(remote_draft: str) -> None:
    reason = detect_remote_location_mismatch(remote_draft)
    assert reason is not None and "remote_location_mismatch" in reason, f"Expected intercept for {remote_draft!r}"


@pytest.mark.parametrize(
    "local_draft",
    [
        "你那边忙完没？",
        "窗外起风了，你那边忙完了吗？",
        "刚坐下来翻了会儿画册，你那边忙得还顺手吗？",
        "我待会儿去你那边",
        "外面下雪了，待会儿我去你那边送杯热茶",
        "往你那边蹭了蹭",
        "你那边几点方便一起吃晚饭？",
        "你那边几点下班呀？",
        "你那边安静吗？",
        "你那边灯还亮着吗？",
        "你那边空调开得冷吗？",
        "你那边冷不丁响了一声吓我一跳",
        "你老家冬天是不是也会下雪呀",
        "外面飘小雪了，屋里挺冷的，记得多穿点呀～",
        "今天降温好明显，出门记得加件外套哦",
    ],
)
def test_detect_remote_location_mismatch_allows_normal_local_expressions(local_draft: str) -> None:
    reason = detect_remote_location_mismatch(local_draft)
    assert reason is None, f"False positive on local draft {local_draft!r}: {reason}"


# ===========================================================================
# 3. BackgroundLifeScheduler: idle_care Prompt & End-to-End Spatial Awareness
# ===========================================================================


@pytest.mark.asyncio
async def test_idle_care_draft_prompt_includes_same_home_spatial_relation_and_anti_remote_rules(
    tmp_path: Path,
) -> None:
    """[STUB] Real idle_care tick in same house injects same-home spatial relation, shared weather, and anti-remote rules."""
    env = await _init_env(
        tmp_path,
        char_room_id="home_char_a_bedroom",
        user_room_id="home_my_bedroom",
    )
    db: Database = env["db"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]
    stub_llm: _StubLLM = env["stub_llm"]

    try:
        t_now = datetime(2026, 12, 21, 15, 0, tzinfo=SH_TZ)
        await db.set_config("town_weather_by_date", {BASE_DATE: "局部小雪"})
        await _seed_24h_slots(db, local_date=BASE_DATE, room_id="home_char_a_bedroom", activity="整理速写本")

        # Seed a prior interaction 18 hours ago to trigger idle_care
        t_last = t_now - timedelta(hours=18)
        async with db.write_transaction() as conn:
            seq = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json,
                  is_proactive, recalled_at, created_at
                )
                VALUES (?, 'phone', 'phone:dm:char_a', NULL, 'user', 'user', '["char_a"]', '早点休息呀', '[]', 0, NULL, ?)
                """,
                (seq, _utc_iso(t_last)),
            )

        tick_res = await scheduler.run_tick(now=t_now)
        assert tick_res["proactive_sent"] == 1
        assert [c["purpose"] for c in stub_llm.calls] == ["utility_default", "persona_judge"]

        draft_call = stub_llm.calls[0]
        draft_sys = draft_call["system_prompt"]
        draft_user = draft_call["messages"][0]["content"]

        # System prompt checks
        assert "像同住一个小镇的熟人/伴侣随手发出的日常手机消息" in draft_sys
        assert "日常微信/私信" not in draft_sys
        assert "同镇空间一致铁律" in draft_sys
        assert "你那边冷不冷" in draft_sys
        assert "你那边下雪/下雨了吗" in draft_sys
        assert "你那边天气怎么样" in draft_sys
        assert "你那边几点了" in draft_sys

        # User prompt checks
        assert (
            "空间关系：你和对方同住在潮汐小镇，此刻你们都在同一栋家里（你在自己房间，对方在家里另一间房），共享同一片天空与天气"
            in draft_user
        )
        assert "小镇今日天气（你们共享同一片天气）：局部小雪" in draft_user
        assert "18 小时没和在家另一间房的对方聊上话" in draft_user
        assert "主角的家·" not in draft_user
        assert "角色A的卧室" not in draft_user

        # PersonaJudge call checks (real ProactiveEngine -> PersonaJudge wiring)
        judge_call = stub_llm.calls[1]
        judge_sys = judge_call["system_prompt"]
        judge_user = judge_call["messages"][0]["content"]

        assert "同镇空间一致硬规则" in judge_sys
        assert "<=35" in judge_sys
        assert "你那边忙完没" in judge_sys
        assert "我待会儿去你那边" in judge_sys
        assert "往你那边蹭了蹭" in judge_sys

        assert (
            "空间关系：你和对方同住在潮汐小镇，此刻你们都在同一栋家里（你在自己房间，对方在家里另一间房），共享同一片天空与天气"
            in judge_user
        )
        assert "小镇今日天气：局部小雪（同镇共享）" in judge_user
        assert "主角的家·" not in judge_user
        assert "角色A的卧室" not in judge_user

        # Backward compatibility: direct _draft_proactive_message without spatial_relation falls back cleanly
        stub_llm.calls.clear()
        fallback_draft = await scheduler._draft_proactive_message(
            char_info={"id": "char_a", "name": "林汐", "short_bio": "画师", "persona_text": ""},
            intent="care",
            natural_room="客厅",
            activity_text="喝热茶",
            weather_text="局部小雪",
            context_summary="午后闲暇",
            has_execution_receipt=False,
            local_dt=t_now,
        )
        assert fallback_draft is not None
        fb_user = stub_llm.calls[0]["messages"][0]["content"]
        assert "空间关系：你和对方同住在这个小镇，共享同一片天空与天气（只是此刻不在同一个地方）" in fb_user
        assert "小镇今日天气（你们共享同一片天气）：局部小雪" in fb_user
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_idle_care_different_place_and_custom_world_name(tmp_path: Path) -> None:
    """[STUB] Different-place idle_care reflects active custom world name and non-same-home phrasing."""
    env = await _init_env(
        tmp_path,
        char_room_id="cafe_window",
        user_room_id="home_my_bedroom",
    )
    db: Database = env["db"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]
    stub_llm: _StubLLM = env["stub_llm"]

    try:
        await db.execute_write("UPDATE worlds SET name = '雾港小镇' WHERE id = 'tide_town'")
        await db.set_config("town_weather_by_date", {BASE_DATE: "海雾微凉"})
        await _seed_24h_slots(db, local_date=BASE_DATE, room_id="cafe_window", activity="靠窗看书")

        t_now = datetime(2026, 12, 21, 16, 0, tzinfo=SH_TZ)
        t_last = t_now - timedelta(hours=10)
        async with db.write_transaction() as conn:
            seq = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json,
                  is_proactive, recalled_at, created_at
                )
                VALUES (?, 'phone', 'phone:dm:char_a', NULL, 'user', 'user', '["char_a"]', '回头聊', '[]', 0, NULL, ?)
                """,
                (seq, _utc_iso(t_last)),
            )

        tick_res = await scheduler.run_tick(now=t_now)
        assert tick_res["proactive_sent"] == 1
        draft_user = stub_llm.calls[0]["messages"][0]["content"]
        judge_user = stub_llm.calls[1]["messages"][0]["content"]

        expected_rel = "空间关系：你和对方同住在雾港小镇，共享同一片天空与天气（只是此刻不在同一个地方）"
        assert expected_rel in draft_user
        assert expected_rel in judge_user
        assert "在家另一间房" not in draft_user
        assert "10 小时没收到对方消息" in draft_user
    finally:
        await _close_env(env)


# ===========================================================================
# 4. PersonaJudge & ProactiveEngine: Spatial Context & Positive/Negative Guard
# ===========================================================================


@pytest.mark.asyncio
async def test_persona_judge_and_engine_block_remote_weather_and_allow_local_expressions(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] PersonaJudge & ProactiveEngine drop '你那边冷不冷呀？' with explicit log and pass local idioms."""
    env = await _init_env(
        tmp_path,
        char_room_id="cafe_window",
        user_room_id="cafe_bar",
    )
    db: Database = env["db"]
    engine: ProactiveEngine = env["engine"]
    judge: PersonaJudge = env["judge"]
    stub_llm: _StubLLM = env["stub_llm"]

    try:
        t_1400 = datetime(2026, 12, 21, 14, 0, tzinfo=SH_TZ)
        await db.set_config("town_weather_by_date", {BASE_DATE: "局部小雪"})

        # (a) Direct PersonaJudge blocks "你那边冷不冷呀？" at 0ms with explicit log (no silent drop!)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.proactive.persona_judge"):
            verdict_blocked = await judge.evaluate(
                character_id="char_a",
                character_name="林汐",
                draft="外面飘小雪了，你那边冷不冷呀？",
                intent="care",
            )
        assert verdict_blocked.allow is False
        assert verdict_blocked.decision == "drop"
        assert verdict_blocked.score <= 35
        assert verdict_blocked.source == "remote_location_rule"
        assert "你那边冷不冷" in verdict_blocked.reason
        assert len(stub_llm.calls) == 0
        assert any("blocked remote-location phrasing" in rec.message for rec in caplog.records)

        # (b) Direct PersonaJudge allows normal local idioms and forwards upgraded system prompt
        for ok_draft in ("你那边忙完没？", "我待会儿去你那边"):
            v_ok = await judge.evaluate(
                character_id="char_a",
                character_name="林汐",
                draft=ok_draft,
                intent="care",
            )
            assert v_ok.allow is True, f"Should allow local idiom {ok_draft!r}"

        assert len(stub_llm.calls) == 2
        assert "同镇空间一致硬规则" in stub_llm.calls[0]["system_prompt"]

        # (c) End-to-end ProactiveEngine blocks remote weather draft at Gate 8a (0ms, 0 LLM calls, no DB reservation)
        stub_llm.calls.clear()
        res_blocked = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_a",
                intent="care",
                draft="外面飘小雪了，你那边冷不冷呀？",
                dedupe_key=build_dedupe_key("idle_care", "char_a", local_date=BASE_DATE),
            ),
            now=t_1400,
        )
        assert res_blocked.allowed is False
        assert res_blocked.action == "blocked"
        assert res_blocked.gate == "remote_location_mismatch"
        assert res_blocked.verdict is not None
        assert res_blocked.verdict.source == "remote_location_rule"
        assert res_blocked.verdict.score <= 35
        assert len(stub_llm.calls) == 0
        tm_cnt = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"])
        assert tm_cnt == 0

        # (d) End-to-end ProactiveEngine passes local idiom & injects same-place spatial relation into judge prompt
        res_ok = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_a",
                intent="life",
                draft="外面飘小雪了，我待会儿去你那边顺便带杯热可可。",
                dedupe_key="same_place_local_ok_1",
            ),
            now=t_1400,
        )
        assert res_ok.allowed is True
        assert res_ok.action == "sent"
        assert len(stub_llm.calls) == 1
        judge_user = stub_llm.calls[0]["messages"][0]["content"]
        assert (
            "空间关系：你和对方同在潮汐小镇，此刻都在街角咖啡馆（你在窗边卡座，对方在附近另一处区域），共享同一片天空与天气"
            in judge_user
        )
        assert "小镇今日天气：局部小雪（同镇共享）" in judge_user

        # (e) build_greeting_context also includes spatial_relation & shared town weather
        greeting_ctx = await engine.build_greeting_context("char_a", intent="greeting", now=t_1400)
        assert (
            "空间关系：你和对方同在潮汐小镇，此刻都在街角咖啡馆（你在窗边卡座，对方在附近另一处区域），共享同一片天空与天气"
            in greeting_ctx
        )
        assert "小镇今日天气：局部小雪（同镇共享）" in greeting_ctx

        # (f) When user_room_id is unset, ProactiveEngine falls back to unknown-user same-town spatial relation
        await db.set_config("user_room_id", None)
        greeting_ctx_unknown = await engine.build_greeting_context("char_a", intent="greeting", now=t_1400)
        assert (
            "空间关系：你和对方同住在潮汐小镇，共享同一片天空与天气（只是此刻不在同一个地方）"
            in greeting_ctx_unknown
        )
    finally:
        await _close_env(env)
