"""Comprehensive tests for M2-02, M2-03, M2-04, M2-05, M2-06:
- 24h daily schedule generation, completeness, valid rooms, three-part principle, repeat motifs, cheap routing
- 0ms chitchat pre-filter (strictly 0 LLM calls)
- Real-time interactive schedule revision (future hour + current hour + WS events)
- Triple safety fences (past hour, locked_by_user, concurrent stale input_epoch, invalid room)
- Continuous chat state folding, on-demand self-timeline (0 tokens by default), and BackgroundLifeScheduler tick
- Schedule API auth enforcement (401 unauthenticated) & full endpoint contract
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import httpx
import pytest
import respx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.api import schedule as schedule_api
from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMClient, LLMResult
from app.llm.wire_inspector import WireInspector
from app.runtime import AppContainer
from app.world.background_life import BackgroundLifeScheduler
from app.world.schedule_service import (
    ScheduleService,
    extract_recent_repeat_motifs,
    needs_schedule_revision,
    should_include_self_timeline,
)

TZ = ZoneInfo("Asia/Shanghai")


def _sse_openai_json(payload_obj: dict[str, Any]) -> bytes:
    content = json.dumps(payload_obj, ensure_ascii=False)
    chunks = [
        "data: "
        + json.dumps({"choices": [{"delta": {"content": content}, "finish_reason": None}]}, ensure_ascii=False)
        + "\n\n",
        "data: "
        + json.dumps(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 60, "total_tokens": 160},
            },
            ensure_ascii=False,
        )
        + "\n\n",
        "data: [DONE]\n\n",
    ]
    return "".join(chunks).encode("utf-8")


class RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


async def _setup_env(tmp_path: Path) -> tuple[Settings, Database, SecretManager, WireInspector, LLMClient, RecordingWSHub]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="ScheduleTestPassword!1")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)
    llm_client = LLMClient(db=db, secrets=secrets, wire_inspector=wire, settings=settings)
    ws_hub = RecordingWSHub()

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        # Two distinct providers: chat_main (expensive) vs utility (cheap)
        await conn.execute(
            """
            INSERT INTO providers (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
            VALUES (?, ?, 'openai_chat', ?, ?, 1, '["main-rp-model"]', 1, ?, ?)
            """,
            ("prov_main", "Main RP Tunnel", "http://main-rp.test/v1", secrets.encrypt("sk-main"), now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO providers (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
            VALUES (?, ?, 'openai_chat', ?, ?, 0, '["cheap-flash"]', 1, ?, ?)
            """,
            ("prov_util", "Cheap Utility", "http://cheap-util.test/v1", secrets.encrypt("sk-util"), now_iso, now_iso),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_main', model_id = 'main-rp-model', updated_at = ? WHERE purpose = 'chat_main'",
            (now_iso,),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_util', model_id = 'cheap-flash', updated_at = ? WHERE purpose = 'utility_default'",
            (now_iso,),
        )

        # Two characters + initial states
        await conn.execute(
            """
            INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_a', '林晚', '爱喝手冲与逛书店的温和室友', '林晚人设原文', '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_b', '苏禾', '元气画手，喜欢在咖啡馆写生', '苏禾人设原文', '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, sleep_state, input_epoch, mood_updated_at, updated_at)
            VALUES ('char_a', 'home_living', '在客厅看杂志', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, sleep_state, input_epoch, mood_updated_at, updated_at)
            VALUES ('char_b', 'home_char_b_bedroom', '在卧室画草图', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso),
        )

    return settings, db, secrets, wire, llm_client, ws_hub


# ---------------------------------------------------------------------------
# M2-02: Daily 24h Schedule Completeness, Repeat Motifs, Cheap Routing, Fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m2_02_daily_schedule_generation_completeness_motifs_and_routing(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, ws_hub = await _setup_env(tmp_path)
    try:
        # Seed recent 3 days with repeated food/activity motifs for char_a
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            for d in ("2026-11-28", "2026-11-29", "2026-11-30"):
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, room_id, activity, detail_note,
                      companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', ?, 14, 'cafe_window', '点一杯抹茶拿铁配草莓蛋糕', '靠窗品尝抹茶拿铁', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                    """,
                    (d, now_iso),
                )

        motifs = await extract_recent_repeat_motifs(db, "char_a", "2026-12-01", days=3)
        assert any("抹茶" in m or "拿铁" in m for m in motifs), f"Expected repeat coffee motif, got {motifs}"
        assert any("草莓" in m or "蛋糕" in m for m in motifs), f"Expected repeat cake motif, got {motifs}"

        # Deliberately omit hours 22 & 23 and put an invalid room_id at hour 15 for char_a to prove self-repair
        planner_slots_a = [
            {
                "hour": h,
                "room_id": "nonexistent_invalid_room" if h == 15 else ("home_char_a_bedroom" if h < 7 else "home_living"),
                "activity": "卧室安睡" if h < 7 else f"第{h}小时日常活动",
                "detail_note": "",
                "companion_with": [],
            }
            for h in range(22)
        ]
        planner_slots_b = [
            {
                "hour": h,
                "room_id": "home_char_b_bedroom" if (h < 8 or h >= 23) else "cafe_window",
                "activity": "在卧室睡觉" if (h < 8 or h >= 23) else f"在咖啡馆画画({h}点)",
                "detail_note": "",
                "companion_with": [],
            }
            for h in range(24)
        ]

        captured_requests: list[dict[str, Any]] = []

        def _fake_calendar(dt: datetime) -> dict[str, Any]:
            return {
                "date": dt.strftime("%Y-%m-%d"),
                "summary": "2026-12-01 周二 农历十月廿二 · 初冬工作日",
            }

        svc = ScheduleService(
            db=db,
            settings=settings,
            llm_client=llm_client,
            ws_hub=ws_hub,
            calendar_fn=_fake_calendar,
        )

        with respx.mock(assert_all_mocked=True, assert_all_called=False) as mock_http:
            main_route = mock_http.post("http://main-rp.test/v1/chat/completions").mock(
                return_value=httpx.Response(500, text="MUST_NOT_CALL_CHAT_MAIN")
            )

            call_idx = 0

            def _util_handler(request: httpx.Request) -> httpx.Response:
                nonlocal call_idx
                body = json.loads(request.content.decode("utf-8"))
                captured_requests.append(body)
                call_idx += 1
                if call_idx == 1:
                    payload = {
                        "town_weather": "冬日晴冷微风",
                        "daily_outfit": "米白色高领针织毛衣配格纹长裙与浅棕短靴",
                        "slots": planner_slots_a,
                    }
                else:
                    payload = {
                        "town_weather": "冬日晴冷微风",
                        "daily_outfit": "焦糖色灯芯绒外套配针织围巾",
                        "slots": planner_slots_b,
                    }
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=_sse_openai_json(payload),
                )

            util_route = mock_http.post("http://cheap-util.test/v1/chat/completions").mock(side_effect=_util_handler)

            fixed_now = datetime(2026, 12, 1, 9, 30, tzinfo=TZ)
            sched_a = await svc.generate_daily_schedule("char_a", local_date="2026-12-01", now=fixed_now)
            sched_b = await svc.generate_daily_schedule("char_b", local_date="2026-12-01", now=fixed_now)

            # Strictly cheap route, NEVER chat_main
            assert main_route.call_count == 0
            assert util_route.call_count == 2

        valid_room_rows = await db.fetchall("SELECT id FROM rooms WHERE enabled = 1")
        valid_room_ids = {str(r["id"]) for r in valid_room_rows}

        for sched in (sched_a, sched_b):
            hours_set = {s["hour"] for s in sched["slots"]}
            diff = hours_set.symmetric_difference(set(range(24)))
            assert hours_set == set(range(24)), f"Hour set mismatch, symmetric diff={diff}"
            for slot in sched["slots"]:
                assert slot["room_id"] in valid_room_ids, f"Invalid room_id {slot['room_id']}"
                assert slot["status"] == "planned"
                assert slot["execution_receipt"] is None
            assert 1 <= len(sched["town_weather"]) <= 10
            assert 1 <= len(sched["daily_outfit"]) <= 35

        # Verify wire prompt for char_a carried calendar summary & repeat motifs
        first_user_msg = captured_requests[0]["messages"][-1]["content"]
        assert "农历十月廿二" in first_user_msg
        assert any(m in first_user_msg for m in motifs)

        # Verify char_b prompt carried char_a's public room reference
        second_user_msg = captured_requests[1]["messages"][-1]["content"]
        assert "林晚" in second_user_msg

        # Verify llm_call_traces strictly recorded schedule_planner on prov_util (zero chat_main)
        traces = await db.fetchall("SELECT purpose, provider_id, model_id, manifest_json FROM llm_call_traces")
        assert len(traces) == 2
        assert all(t["purpose"] == "schedule_planner" for t in traces)
        assert all(t["provider_id"] == "prov_util" and t["model_id"] == "cheap-flash" for t in traces)
        assert not any(t["purpose"] == "chat_main" for t in traces)

        # Verify WS schedule.updated emitted for both
        updated_events = [p for et, p in ws_hub.events if et == "schedule.updated"]
        assert len(updated_events) == 2
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_m2_02_fallback_and_locked_slot_protection_on_regen(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, ws_hub = await _setup_env(tmp_path)
    try:
        # Remove utility_default so schedule_planner is unconfigured -> must gracefully degrade!
        await db.execute_write("UPDATE model_routes SET provider_id = NULL, model_id = NULL WHERE purpose = 'utility_default'")

        svc = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)
        fixed_now = datetime(2026, 12, 1, 10, 0, tzinfo=TZ)
        sched = await svc.generate_daily_schedule("char_a", local_date="2026-12-01", now=fixed_now)

        assert sched["fallback_used"] is True
        assert {s["hour"] for s in sched["slots"]} == set(range(24))
        assert 1 <= len(sched["town_weather"]) <= 10
        assert 1 <= len(sched["daily_outfit"]) <= 35

        # Lock hour 14 manually and force regeneration -> locked slot MUST NOT be overwritten
        slot_14 = next(s for s in sched["slots"] if s["hour"] == 14)
        await svc.patch_slot(
            slot_14["id"],
            {"room_id": "bookstore_terrace", "activity": "用户锁定的露台下午茶", "locked_by_user": True},
            now=fixed_now,
        )

        regen = await svc.generate_daily_schedule(
            "char_a", local_date="2026-12-01", force_unlocked=True, now=fixed_now
        )
        assert 14 in regen["skipped_locked_hours"]
        slot_14_after = next(s for s in regen["slots"] if s["hour"] == 14)
        assert slot_14_after["room_id"] == "bookstore_terrace"
        assert slot_14_after["activity"] == "用户锁定的露台下午茶"
        assert slot_14_after["locked_by_user"] is True
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# M2-03: Non-Schedule Chitchat 0ms Pre-Filter (Zero LLM Calls)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m2_03_chitchat_zero_ms_prefilter_zero_llm_calls(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, ws_hub = await _setup_env(tmp_path)
    try:
        for chitchat in ("今天天气真好呀", "哈哈太好玩了", "摸摸头", "多喝热水早点休息"):
            assert needs_schedule_revision(chitchat, ("客厅", "街角咖啡馆", "窗边卡座")) is False

        assert needs_schedule_revision("下午2点别去咖啡馆了，回客厅陪我打游戏吧！", ("客厅", "街角咖啡馆")) is True
        assert needs_schedule_revision("我们现在去窗边卡座坐坐", ("窗边卡座",)) is True

        svc = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)

        with respx.mock(assert_all_mocked=True, assert_all_called=False) as mock_http:
            util_route = mock_http.post("http://cheap-util.test/v1/chat/completions").mock(
                return_value=httpx.Response(500, text="SHOULD_NOT_BE_CALLED")
            )
            res = await svc.revise_from_interaction(
                "char_a",
                "今天天气真好呀",
                expected_epoch=1,
                now=datetime(2026, 12, 1, 12, 0, tzinfo=TZ),
            )
            assert res["revised"] is False
            assert res["skipped_reason"] == "no_schedule_intent"
            assert util_route.call_count == 0

        traces = await db.fetchall("SELECT * FROM llm_call_traces WHERE purpose = 'schedule_revisor'")
        assert len(traces) == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# M2-04: Interactive Real-Time Revision (Future Hour & Current Hour + WS Push)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m2_04_interactive_revision_future_and_current_hour_with_ws_events(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, ws_hub = await _setup_env(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 12, 15, tzinfo=TZ)
        now_iso = utc_now_iso()

        # Seed today's 24h schedule where hour 12 is home_living and hour 14 is cafe_window
        async with db.write_transaction() as conn:
            for h in range(24):
                rid = "cafe_window" if h == 14 else "home_living"
                act = "去咖啡馆喝手冲" if h == 14 else f"{h}点居家日常"
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, room_id, activity, detail_note,
                      companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', '2026-12-01', ?, ?, ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                    """,
                    (h, rid, act, now_iso),
                )

        svc = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)

        with respx.mock(assert_all_mocked=True, assert_all_called=False) as mock_http:
            main_route = mock_http.post("http://main-rp.test/v1/chat/completions").mock(
                return_value=httpx.Response(500, text="MUST_NOT_CALL_CHAT_MAIN")
            )

            # Scenario 1: Future hour (14:00 cafe_window -> home_living play games)
            mock_http.post("http://cheap-util.test/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=_sse_openai_json(
                        {
                            "should_revise": True,
                            "revisions": [
                                {
                                    "local_date": "2026-12-01",
                                    "hour": 14,
                                    "room_id": "home_living",
                                    "activity": "在客厅陪你打游戏",
                                    "companion_with": ["user"],
                                    "reason": "中午用户约好下午两点改在客厅打游戏",
                                }
                            ],
                        }
                    ),
                )
            )

            res_future = await svc.revise_from_interaction(
                "char_a",
                "下午2点别去咖啡馆了，回客厅陪我打游戏吧！",
                trigger_message_id=101,
                expected_epoch=1,
                now=now_dt,
            )

            assert main_route.call_count == 0
            assert res_future["revised"] is True
            assert len(res_future["applied"]) == 1
            assert res_future["moved"] is None  # Future hour does not move current position

            slot_14 = await db.fetchone(
                "SELECT * FROM schedule_slots WHERE character_id='char_a' AND local_date='2026-12-01' AND hour=14"
            )
            assert slot_14 is not None
            assert slot_14["room_id"] == "home_living"
            assert slot_14["activity"] == "在客厅陪你打游戏"
            assert slot_14["source"] == "user_interaction"
            assert slot_14["status"] == "modified"

            revs = await svc.list_revisions(character_id="char_a", local_date="2026-12-01")
            assert len(revs) == 1
            assert revs[0]["before"]["room_id"] == "cafe_window"
            assert revs[0]["after"]["room_id"] == "home_living"
            assert revs[0]["trigger_type"] == "user_interaction"
            assert revs[0]["trigger_message_id"] == 101
            assert revs[0]["trace_id"] is not None

            assert any(et == "schedule.updated" for et, _ in ws_hub.events)
            assert not any(et == "character.moved" for et, _ in ws_hub.events)

            # Scenario 2: Current hour (12:00 home_living -> cafe_window) + outfit update
            ws_hub.events.clear()
            mock_http.post("http://cheap-util.test/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=_sse_openai_json(
                        {
                            "should_revise": True,
                            "daily_outfit": "浅蓝色羊绒大衣配米色围巾",
                            "revisions": [
                                {
                                    "local_date": "2026-12-01",
                                    "hour": 12,
                                    "room_id": "cafe_window",
                                    "activity": "去街角咖啡馆窗边喝拿铁",
                                    "companion_with": ["user"],
                                    "reason": "用户邀请现在一起去咖啡馆",
                                }
                            ],
                        }
                    ),
                )
            )

            res_cur = await svc.revise_from_interaction(
                "char_a",
                "我们现在去咖啡馆吧，换件外套出发吧",
                trigger_message_id=102,
                expected_epoch=1,
                now=now_dt,
            )

            assert res_cur["revised"] is True
            assert res_cur["daily_outfit"] == "浅蓝色羊绒大衣配米色围巾"
            assert res_cur["moved"] is not None

            state = await db.fetchone("SELECT room_id, activity_text FROM character_states WHERE character_id='char_a'")
            assert state is not None
            assert state["room_id"] == "cafe_window"
            assert state["activity_text"] == "去街角咖啡馆窗边喝拿铁"

            event_types = [et for et, _ in ws_hub.events]
            assert "schedule.updated" in event_types
            assert "character.moved" in event_types

            moved_payload = next(p for et, p in ws_hub.events if et == "character.moved")
            assert moved_payload["character_id"] == "char_a"
            assert moved_payload["character_name"] == "林晚"
            assert moved_payload["from_room_id"] == "home_living"
            assert moved_payload["to_room_id"] == "cafe_window"
            assert moved_payload["to_place_name"] == "街角咖啡馆"
            assert moved_payload["to_room_name"] == "窗边卡座"
            assert moved_payload["reason"] == "用户邀请现在一起去咖啡馆"

            # Check traces recorded schedule_revisor on cheap provider
            traces = await db.fetchall("SELECT purpose, provider_id FROM llm_call_traces WHERE purpose='schedule_revisor'")
            assert len(traces) == 2
            assert all(t["provider_id"] == "prov_util" for t in traces)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# M2-05: Triple Safety Fences Reverse Validation (Past + Locked + Stale Epoch)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m2_05_triple_safety_fences_past_locked_and_stale_epoch(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, ws_hub = await _setup_env(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 12, 0, tzinfo=TZ)
        now_iso = utc_now_iso()

        async with db.write_transaction() as conn:
            for h in range(24):
                locked = 1 if h == 15 else 0  # current_hour + 3 is locked by user!
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, room_id, activity, detail_note,
                      companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', '2026-12-01', ?, 'home_living', ?, '', '[]', 'planned', NULL, 'daily_gen', ?, ?)
                    """,
                    (h, f"原始活动_{h}", locked, now_iso),
                )

        svc = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)

        # Fence 1 (past hour = 11) & Fence 2 (locked hour = 15) & invalid room (hour = 16)
        with respx.mock(assert_all_mocked=True, assert_all_called=False) as mock_http:
            mock_http.post("http://cheap-util.test/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=_sse_openai_json(
                        {
                            "should_revise": True,
                            "revisions": [
                                {
                                    "local_date": "2026-12-01",
                                    "hour": 11,  # past hour!
                                    "room_id": "cafe_bar",
                                    "activity": "篡改过去小时",
                                    "reason": "非法尝试修改过去",
                                },
                                {
                                    "local_date": "2026-12-01",
                                    "hour": 15,  # locked_by_user=1!
                                    "room_id": "park_lake",
                                    "activity": "篡改用户锁定槽位",
                                    "reason": "非法尝试覆盖锁定",
                                },
                                {
                                    "local_date": "2026-12-01",
                                    "hour": 16,  # invalid room!
                                    "room_id": "mars_base_99",
                                    "activity": "去火星",
                                    "reason": "非法房间",
                                },
                            ],
                        }
                    ),
                )
            )

            res = await svc.revise_from_interaction(
                "char_a",
                "上午11点和下午3点改去咖啡馆吧",
                expected_epoch=1,
                now=now_dt,
            )

            assert res["revised"] is False
            assert res["applied"] == []
            reasons = {(s.get("hour"), s.get("reason")) for s in res["skipped"]}
            assert (11, "past_slot") in reasons
            assert (15, "locked_by_user") in reasons
            assert (16, "invalid_room") in reasons

        # Assert DB rows for hours 11, 15, 16 are 100% untouched
        for h in (11, 15, 16):
            row = await db.fetchone(
                "SELECT room_id, activity, status FROM schedule_slots WHERE character_id='char_a' AND local_date='2026-12-01' AND hour=?",
                (h,),
            )
            assert row is not None
            assert row["room_id"] == "home_living"
            assert row["activity"] == f"原始活动_{h}"
            assert row["status"] == "planned"

        assert len(await svc.list_revisions(character_id="char_a")) == 0

        # Fence 3: Concurrent stale input_epoch drops entire valid patch!
        llm_started = asyncio.Event()
        allow_llm_return = asyncio.Event()

        class SlowRevisorLLM:
            async def complete(self, **kwargs: Any) -> LLMResult:
                assert kwargs["purpose"] == "schedule_revisor"
                llm_started.set()
                await allow_llm_return.wait()
                return LLMResult(
                    content=json.dumps(
                        {
                            "should_revise": True,
                            "revisions": [
                                {
                                    "local_date": "2026-12-01",
                                    "hour": 14,
                                    "room_id": "cafe_window",
                                    "activity": "过期Epoch企图写入的活动",
                                    "reason": "旧轮次返回",
                                }
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    thought_content="",
                    raw_reasoning="",
                    trace_id="trace_slow_epoch",
                    provider_id="prov_util",
                    model_id="cheap-flash",
                )

        svc_concurrent = ScheduleService(db=db, settings=settings, llm_client=SlowRevisorLLM(), ws_hub=ws_hub)

        task = asyncio.create_task(
            svc_concurrent.revise_from_interaction(
                "char_a",
                "下午2点一起去咖啡馆吧",
                expected_epoch=1,
                now=now_dt,
            )
        )
        await llm_started.wait()

        # Simulate newer conversation turn arriving and advancing input_epoch 1 -> 2
        await db.execute_write("UPDATE character_states SET input_epoch = 2 WHERE character_id = 'char_a'")
        allow_llm_return.set()

        stale_res = await task
        assert stale_res["revised"] is False
        assert stale_res["skipped_reason"] == "stale_epoch"
        assert stale_res["expected_epoch"] == 1
        assert stale_res["current_epoch"] == 2

        # Verify slot 14 remained untouched!
        slot_14 = await db.fetchone(
            "SELECT room_id, activity, status FROM schedule_slots WHERE character_id='char_a' AND local_date='2026-12-01' AND hour=14"
        )
        assert slot_14 is not None
        assert slot_14["room_id"] == "home_living"
        assert slot_14["activity"] == "原始活动_14"
        assert slot_14["status"] == "planned"
        assert len(await svc_concurrent.list_revisions(character_id="char_a")) == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# M2-06: Continuous Folding, On-Demand Self-Timeline & BackgroundLifeScheduler Tick
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m2_06_folding_on_demand_timeline_and_background_tick(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, ws_hub = await _setup_env(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 14, 0, tzinfo=TZ)
        now_iso = utc_now_iso()

        async with db.write_transaction() as conn:
            for h in range(24):
                status = "planned"
                receipt = None
                rid = "home_living"
                act = f"{h}点安排"
                if h < 7:
                    rid, act = "home_char_a_bedroom", "在卧室熟睡"
                elif h == 9:
                    rid, act, status, receipt = "cafe_window", "喝美式看书", "completed", "已确认在窗边喝完一杯热美式"
                elif h == 11:
                    rid, act, status, receipt = "park_path", "林荫道散步", "planned", None
                elif h == 14:
                    rid, act = "bookstore_reading", "在书店静读区挑绘本"
                elif h == 15:
                    rid, act = "bookstore_terrace", "在二楼露台晒太阳"
                elif h == 16:
                    rid, act = "cafe_bar", "喝热可可"

                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, room_id, activity, detail_note,
                      companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', '2026-12-01', ?, ?, ?, '', '[]', ?, ?, 'daily_gen', 0, ?)
                    """,
                    (h, rid, act, status, receipt, now_iso),
                )

        svc = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)

        # Turn 1: Unfolded full current + next 3h; on-demand timeline is strictly "" (0 tokens)
        assert should_include_self_timeline("今天天气真好") is False
        assert should_include_self_timeline("你今天上午干嘛去了？") is True

        ctx1 = await svc.build_prompt_schedule_context("char_a", "今天天气真好", prev_fingerprint=None, now=now_dt)
        assert ctx1["folded"] is False
        assert "未来3小时日程" in ctx1["live_schedule_text"]
        assert "[计划中/未确认执行]" in ctx1["live_schedule_text"]
        assert "\n\n" not in ctx1["live_schedule_text"]
        assert ctx1["on_demand_timeline_text"] == ""

        # Turn 2: Same fingerprint + pure chitchat -> folded=True into 1 single anchor line!
        ctx2 = await svc.build_prompt_schedule_context(
            "char_a", "哈哈真开心", prev_fingerprint=ctx1["fingerprint"], now=now_dt
        )
        assert ctx2["folded"] is True
        assert ctx2["fingerprint"] == ctx1["fingerprint"]
        assert "\n" not in ctx2["live_schedule_text"]
        assert "未来3小时日程" not in ctx2["live_schedule_text"]
        assert ctx2["on_demand_timeline_text"] == ""

        # Turn 3: User asks about earlier today -> on-demand timeline populated distinguishing completed vs planned
        ctx3 = await svc.build_prompt_schedule_context(
            "char_a", "你今天上午干嘛去了？", prev_fingerprint=ctx2["fingerprint"], now=now_dt
        )
        assert ctx3["folded"] is False
        tl = ctx3["on_demand_timeline_text"]
        assert tl != ""
        assert "\n\n" not in tl
        assert "completed" in tl and "已确认在窗边喝完一杯热美式" in tl
        assert "planned" in tl and "林荫道散步" in tl

        # BackgroundLifeScheduler.run_tick tests
        decay_calls: list[datetime] = []
        wakeup_calls: list[str] = []

        class FakeStateService:
            async def decay_all_states(self, now: datetime) -> dict[str, Any]:
                decay_calls.append(now)
                return {"decayed": 2}

        class FakeRestGate:
            async def collect_wakeup_unread(self, char_id: str) -> list[dict[str, Any]]:
                wakeup_calls.append(char_id)
                return [{"seq": 10, "content": "早安，昨晚睡得好吗"}]

        # Disable utility_default so char_b auto-generation cleanly degrades to default routine
        await db.execute_write("UPDATE model_routes SET provider_id = NULL, model_id = NULL WHERE purpose = 'utility_default'")

        # Mark char_a as asleep first so ticking at 14:00 wakes her up!
        await db.execute_write("UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = 'char_a'")

        ws_hub.events.clear()
        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=svc,
            state_service=FakeStateService(),
            rest_gate=FakeRestGate(),
            ws_hub=ws_hub,
            tick_interval_seconds=1800,
        )

        tick_res = await scheduler.run_tick(now=now_dt)

        # char_b had no schedule -> auto-generated 24h
        assert "char_b" in tick_res["generated_schedules"]
        b_rows = await db.fetchall("SELECT hour FROM schedule_slots WHERE character_id='char_b' AND local_date='2026-12-01'")
        assert {int(r["hour"]) for r in b_rows} == set(range(24))

        # char_a hour 14 advanced planned -> in_progress (NEVER completed!)
        slot_14 = await db.fetchone(
            "SELECT status, execution_receipt FROM schedule_slots WHERE character_id='char_a' AND local_date='2026-12-01' AND hour=14"
        )
        assert slot_14 is not None
        assert slot_14["status"] == "in_progress"
        assert slot_14["execution_receipt"] is None

        # char_a synced room_id to bookstore_reading & woke up
        st_a = await db.fetchone("SELECT room_id, activity_text, activity_basis, sleep_state FROM character_states WHERE character_id='char_a'")
        assert st_a is not None
        assert st_a["room_id"] == "bookstore_reading"
        assert st_a["activity_text"] == "在书店静读区挑绘本"
        assert st_a["activity_basis"] == "planned"
        assert st_a["sleep_state"] == "awake"

        # state_service decay & rest_gate wakeup & WS broadcasts fired
        assert len(decay_calls) == 1
        assert wakeup_calls == ["char_a"]
        assert any(et == "character.moved" and p["character_id"] == "char_a" and p["to_room_id"] == "bookstore_reading" for et, p in ws_hub.events)
        assert any(et == "character.woke_up" and p["character_id"] == "char_a" and p["unread_count"] == 1 for et, p in ws_hub.events)

        # Night-hour sleep detection check (02:00 -> asleep)
        night_dt = datetime(2026, 12, 1, 2, 0, tzinfo=TZ)
        await scheduler.run_tick(now=night_dt)
        st_a_night = await db.fetchone("SELECT sleep_state, room_id FROM character_states WHERE character_id='char_a'")
        assert st_a_night is not None
        assert st_a_night["sleep_state"] == "asleep"
        assert st_a_night["room_id"] == "home_char_a_bedroom"

        # Verify start() / stop() lifecycle works cleanly
        scheduler.start()
        scheduler.start()  # idempotent
        await asyncio.sleep(0.02)
        await scheduler.stop()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Schedule API Auth & Endpoint Integration Test
# ---------------------------------------------------------------------------


def test_schedule_api_auth_and_endpoints(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "api_data", admin_password="ApiSchedulePassword!9")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.ensure_data_dirs()
        db = Database(settings.db_path)
        await db.connect()
        await run_migrations(db)
        secrets = SecretManager(settings.secret_path)
        auth_service = AuthService(db=db, settings=settings)
        await auth_service.ensure_password_initialized()
        wire = WireInspector(db=db, settings=settings)
        llm_client = LLMClient(db=db, secrets=secrets, wire_inspector=wire, settings=settings)
        ws_hub = RecordingWSHub()
        schedule_service = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)
        background_life = BackgroundLifeScheduler(
            db=db, settings=settings, schedule_service=schedule_service, ws_hub=ws_hub
        )

        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                VALUES ('char_a', '林晚', '温和室友', '林晚人设', '{"wake_hour":7,"sleep_hour":23}', 0, 1, ?, ?)
                """,
                (now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO character_states (character_id, room_id, activity_text, mood_updated_at, updated_at)
                VALUES ('char_a', 'home_living', '发呆', ?, ?)
                """,
                (now_iso, now_iso),
            )

        app.state.container = AppContainer(
            settings=settings,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            wire_inspector=wire,
            llm_client=llm_client,
            ws_hub=ws_hub,
            schedule_service=schedule_service,
            background_life=background_life,
        )
        try:
            yield
        finally:
            await db.close()

    test_app = FastAPI(lifespan=lifespan)

    @test_app.exception_handler(AppError)
    async def _handle_err(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    test_app.include_router(auth_api.router)
    test_app.include_router(schedule_api.router)

    with TestClient(test_app) as client:
        # Unauthenticated requests must 100% return 401
        assert client.get("/api/schedules?character_id=char_a").status_code == 401
        assert client.post("/api/schedules/generate", json={"character_id": "char_a"}).status_code == 401
        assert client.patch("/api/schedules/slots/1", json={"locked_by_user": True}).status_code == 401
        assert client.get("/api/schedules/revisions").status_code == 401
        assert client.post("/api/schedules/tick").status_code == 401

        # Authenticate
        login_res = client.post("/api/auth/login", json={"password": "ApiSchedulePassword!9"})
        assert login_res.status_code == 200

        # Generate schedule (degrades cleanly when no utility model configured)
        gen_res = client.post("/api/schedules/generate", json={"character_id": "char_a", "date": "2026-12-01"})
        assert gen_res.status_code == 200
        gen_body = gen_res.json()
        assert {s["hour"] for s in gen_body["slots"]} == set(range(24))

        # Fetch schedule
        get_res = client.get("/api/schedules?character_id=char_a&date=2026-12-01")
        assert get_res.status_code == 200
        slots = get_res.json()["slots"]
        assert len(slots) == 24
        slot_14 = next(s for s in slots if s["hour"] == 14)

        # Patch slot manually
        patch_res = client.patch(
            f"/api/schedules/slots/{slot_14['id']}",
            json={
                "room_id": "park_lake",
                "activity": "在湖边长椅喂鸽子",
                "locked_by_user": True,
                "reason": "手动安排下午散心",
            },
        )
        assert patch_res.status_code == 200
        patched = patch_res.json()["slot"]
        assert patched["room_id"] == "park_lake"
        assert patched["locked_by_user"] is True
        assert patched["source"] == "manual"

        # List revisions
        rev_res = client.get("/api/schedules/revisions?character_id=char_a&date=2026-12-01")
        assert rev_res.status_code == 200
        revs = rev_res.json()["revisions"]
        assert len(revs) == 1
        assert revs[0]["trigger_type"] == "manual"
        assert revs[0]["after"]["room_id"] == "park_lake"

        # Manual tick endpoint
        tick_res = client.post("/api/schedules/tick")
        assert tick_res.status_code == 200
        assert "tick" in tick_res.json()
        assert "advanced_slots" in tick_res.json()["tick"]
