"""Targeted tests for Plan B in-person room departure guard & walk retention.

Coverage:
1. Real-world repro & Gate 1 inner-monologue stripping:
   - ``strip_inner_monologue_blocks`` (including nested brackets & edge cases)
   - User "下楼吧，小星好像在弄吃的了" + character reply with "【哼，待会儿第一口必须喂林晚】"
     skips at Gate 1 with strictly 0 LLM calls.
   - Reverse: non-monologue "待会儿去客厅" still passes Gate 1 and invokes LLM.
   - ``dialogue_lines`` strips ``【...】`` only from character replies (fallback to raw if empty),
     never from ``system_event`` or ``user`` messages.
2. Plan B hard guard (Fence 5) on active sub-slot:
   - ``channel="in_person"`` + same room + ``companion_with=["user"]`` + ``timing="now"``
     blocks current active sub-slot (``reason="in_person_companion_no_unilateral_departure"``),
     keeps ``character_states.room_id`` & active ``schedule_slots`` in-room, prevents follow-up
     ``minute_sync`` from dragging the character away, and still writes future-hour slots in the
     same LLM batch.
   - Also blocks ``timing="scheduled"`` covering the current bucket and ``companion_with=[]`` with
     companion activity phrasing (e.g. "被抱下楼去厨房").
3. Plan B allow boundaries:
   - Same-room in-place activity update (``room_id == current_room``) allowed.
   - Explicit solo departure ("去厨房给用户热牛奶", ``companion_with=[]``) allowed & walks.
   - ``channel="phone"`` with ``companion_with=["user"]`` + ``timing="now"`` allowed & walks.
   - Omitted ``channel=None`` preserves legacy behavior even when ``timeline_messages.channel``
     is ``in_person`` and character shares the user's room.
4. In-person continuation walk cancellation & active-slot retention (service + HTTP route):
   - Active ``user_interaction`` walk departing bedroom is cancelled on in-person reply, emits
     ``character.walk_cancelled``, retains ``character_states.room_id`` and active slot (restoring
     ``before_json`` activity/detail_note or falling back to ``character_states.activity_text``),
     and subsequent ``minute_sync`` does not re-depart.
   - Protects ``locked_by_user=1`` and non-``user_interaction`` (``daily_gen``/``manual``) slots.
   - Reverse guards: ``phone`` chat does not cancel ``user_interaction`` departure walk;
     ``in_person`` chat does not cancel ``minute_sync`` departure walk; empty 400 does not cancel.
   - Post-turn hook passes ``channel`` and ``current_room_id`` to ``revise_from_interaction``.

All SQLite, ScheduleService, CharacterTransitService, TurnOrchestrator, BackgroundLifeScheduler,
and FastAPI router code runs for real. Only external LLM calls use explicit ``[STUB: LLM]`` doubles.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Callable
from zoneinfo import ZoneInfo

import pytest

from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult, LLMStreamChunk
from app.prompt.composer import PromptComposer
from app.world.background_life import BackgroundLifeScheduler
from app.world.calendar_context import get_local_now
from app.world.schedule_service import (
    ScheduleService,
    _is_companion_with_user_revision,
    _match_reply_schedule_revision_trigger,
    floor_quarter_minute,
    get_active_slot_for_time,
    needs_schedule_revision,
    strip_inner_monologue_blocks,
)
from app.world.transit_service import CharacterTransitService

try:
    from fastapi.testclient import TestClient

    from app.main import create_app

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "DepartureGuardPass!2026"


# ---------------------------------------------------------------------------
# Shared Helpers & Explicit [STUB: LLM] Double
# ---------------------------------------------------------------------------


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))

    def clear(self) -> None:
        self.events.clear()

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]


class _StubLLM:
    """[STUB: LLM] Deterministic external LLM double for complete() and stream_chat()."""

    def __init__(
        self,
        *,
        complete_responses: list[dict[str, Any] | str] | None = None,
        chat_reply: str = "好呀，再赖一会儿嘛。",
    ) -> None:
        self._complete_responses = list(
            complete_responses or [{"should_revise": False, "revisions": []}]
        )
        self._chat_reply = chat_reply
        self.complete_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []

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
        self.complete_calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "manifest": manifest,
                "character_id": character_id,
            }
        )
        idx = min(len(self.complete_calls) - 1, len(self._complete_responses) - 1)
        raw = self._complete_responses[idx]
        content = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_complete_{len(self.complete_calls)}",
            provider_id="stub_util",
            model_id="stub-fast",
        )

    async def stream_chat(
        self,
        *,
        purpose: str = "chat_main",
        system_prompt: str = "",
        messages: list[dict[str, Any]] | None = None,
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[LLMStreamChunk]:
        self.stream_calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": list(messages or []),
                "manifest": manifest,
                "character_id": character_id,
            }
        )
        reply = self._chat_reply
        trace_id = f"stub_stream_{len(self.stream_calls)}"
        yield LLMStreamChunk(kind="content", delta=reply)
        yield LLMStreamChunk(
            kind="done",
            result=LLMResult(
                content=reply,
                thought_content="",
                raw_reasoning="",
                trace_id=trace_id,
                provider_id="stub_main",
                model_id="stub-rp",
            ),
        )


async def _setup_world(
    tmp_path: Path,
    *,
    subdir: str = "guard_data",
    walk_seconds_per_hop: float = 0.0,
) -> tuple[Settings, Database, _RecordingWSHub]:
    settings = Settings(
        data_dir=tmp_path / subdir,
        admin_password=TEST_PASSWORD,
        walk_seconds_per_hop=walk_seconds_per_hop,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (
              id, name, short_bio, persona_text, default_routine_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES
              ('char_a', '林晚', '爱赖床撒娇的温柔室友', '你是林晚，语气温柔带点撒娇。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?),
              ('char_b', '苏禾', '早起做早饭的室友', '你是苏禾，开朗细致。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              sleep_state, input_epoch, mood_updated_at, updated_at
            )
            VALUES
              ('char_a', 'home_char_a_bedroom', '在卧室刚睡醒赖床', 'planned', 'awake', 1, ?, ?),
              ('char_b', 'home_kitchen', '在厨房准备早饭', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso),
        )
    await db.set_config("user_room_id", "home_char_a_bedroom")
    return settings, db, _RecordingWSHub()


async def _seed_24h_schedule(
    db: Database,
    character_id: str,
    local_date: str,
    *,
    overrides: dict[int, tuple[str, str, str, int, str]] | None = None,
) -> None:
    now_iso = utc_now_iso()
    ov = overrides or {}
    bedroom = "home_char_a_bedroom" if character_id == "char_a" else "home_char_b_bedroom"
    async with db.write_transaction() as conn:
        for h in range(24):
            if h in ov:
                rid, act, status, locked, source = ov[h]
            elif h < 7 or h >= 23:
                rid, act, status, locked, source = bedroom, "在卧室安静睡觉", "planned", 0, "daily_gen"
            else:
                rid, act, status, locked, source = bedroom, f"{h:02d}点在卧室休息", "planned", 0, "daily_gen"
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 0, 60, ?, ?, '', '[]', ?, NULL, ?, ?, ?)
                """,
                (character_id, local_date, h, rid, act, status, source, locked, now_iso),
            )


async def _insert_timeline_message(
    db: Database,
    *,
    sender_type: str,
    sender_id: str,
    content: str,
    visible_char_ids: list[str],
    channel: str = "in_person",
    room_key: str = "room:home_char_a_bedroom",
    room_id: str | None = "home_char_a_bedroom",
) -> int:
    ts = utc_now_iso()
    async with db.write_transaction() as conn:
        seq = await db.next_timeline_seq(conn)
        cur = await conn.execute(
            """
            INSERT INTO timeline_messages (
              seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json,
              is_proactive, recalled_at, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, '[]', 0, NULL, ?)
            """,
            (
                seq,
                channel,
                room_key,
                room_id,
                sender_type,
                sender_id,
                json.dumps(visible_char_ids, ensure_ascii=False),
                content,
                ts,
            ),
        )
        return int(cur.lastrowid or 0)


# ---------------------------------------------------------------------------
# 1. Real-World Repro & Gate 1 Inner-Monologue Stripping
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gate1_inner_monologue_stripping_repro_and_dialogue_sanitization(
    tmp_path: Path,
) -> None:
    """Repro: '下楼吧，小星好像在弄吃的了' + reply with '【哼，待会儿第一口必须喂林晚】' -> 0 LLM calls."""
    # Pure function unit checks (nested, empty, plain)
    assert strip_inner_monologue_blocks("普通对话") == "普通对话"
    assert strip_inner_monologue_blocks("…腿软软的【哼，待会儿吃小点心】") == "…腿软软的"
    assert strip_inner_monologue_blocks("前【外层【内层待会儿】还在】后") == "前后"
    assert strip_inner_monologue_blocks("【全是心声待会儿去客厅】") == ""
    assert strip_inner_monologue_blocks("") == ""

    settings, db, ws_hub = await _setup_world(tmp_path, subdir="case1_gate1")
    try:
        target_date = "2026-12-14"
        await _seed_24h_schedule(db, "char_a", target_date)
        fixed_now = datetime(2026, 12, 14, 9, 10, tzinfo=TZ)

        user_line = "下楼吧，小星好像在弄吃的了"
        reply_with_monologue = "…刚睡醒腿软软的嘛，要你抱下去……【哼，待会儿第一口必须喂林晚】"

        rooms = ("客厅", "厨房", "林晚的卧室")
        assert _match_reply_schedule_revision_trigger(reply_with_monologue, rooms) is None
        assert needs_schedule_revision(user_line, rooms, reply_content=reply_with_monologue) is False

        # [STUB: LLM]
        stub_skip = _StubLLM(
            complete_responses=[
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 9,
                            "timing": "now",
                            "room_id": "home_kitchen",
                            "activity": "下楼吃早饭",
                            "companion_with": ["user"],
                        }
                    ],
                }
            ]
        )
        svc_skip = ScheduleService(db=db, settings=settings, llm_client=stub_skip, ws_hub=ws_hub)
        res_skip = await svc_skip.revise_from_interaction(
            "char_a",
            user_line,
            reply_content=reply_with_monologue,
            channel="in_person",
            current_room_id="home_char_a_bedroom",
            now=fixed_now,
        )
        assert res_skip["revised"] is False
        assert res_skip["skipped_reason"] == "no_schedule_intent"
        assert len(stub_skip.complete_calls) == 0

        # Reverse: non-monologue "待会儿去客厅" in character reply STILL triggers Gate 1 and calls LLM
        reply_explicit = "好呀，待会儿去客厅找你【偷偷记一下】"
        assert _match_reply_schedule_revision_trigger(reply_explicit, rooms) == "time:待会"
        assert needs_schedule_revision("嗯嗯好的", rooms, reply_content=reply_explicit) is True

        # Also verify dialogue_lines strips 【...】 from character messages & effective_reply,
        # falls back to raw text when a character message is pure monologue,
        # and NEVER strips 【...】 from system_event or user messages.
        await _insert_timeline_message(
            db,
            sender_type="system_event",
            sender_id="system",
            content="【系统提示】早晨阳光照进了卧室",
            visible_char_ids=["char_a"],
        )
        await _insert_timeline_message(
            db,
            sender_type="character",
            sender_id="char_a",
            content="【纯内心独白测试】",
            visible_char_ids=["char_a"],
        )
        await _insert_timeline_message(
            db,
            sender_type="character",
            sender_id="char_a",
            content="刚醒还有点迷糊【偷偷藏起的心声】",
            visible_char_ids=["char_a"],
        )
        trig_id = await _insert_timeline_message(
            db,
            sender_type="user",
            sender_id="user",
            content="【用户括号保留】嗯嗯好的",
            visible_char_ids=["char_a"],
        )

        # [STUB: LLM]
        stub_pass = _StubLLM(complete_responses=[{"should_revise": False, "revisions": []}])
        svc_pass = ScheduleService(db=db, settings=settings, llm_client=stub_pass, ws_hub=ws_hub)
        res_pass = await svc_pass.revise_from_interaction(
            "char_a",
            "【用户括号保留】嗯嗯好的",
            reply_content=reply_explicit,
            trigger_message_id=trig_id,
            channel="in_person",
            current_room_id="home_char_a_bedroom",
            now=fixed_now,
        )
        assert res_pass["skipped_reason"] == "no_revision_needed"
        assert len(stub_pass.complete_calls) == 1
        user_prompt = stub_pass.complete_calls[0]["messages"][0]["content"]
        assert "系统事件: 【系统提示】早晨阳光照进了卧室" in user_prompt
        assert "用户: 【用户括号保留】嗯嗯好的" in user_prompt
        assert "林晚: 【纯内心独白测试】" in user_prompt  # empty-after-strip falls back to raw
        assert "林晚: 刚醒还有点迷糊" in user_prompt
        assert "偷偷藏起的心声" not in user_prompt
        assert "林晚: 好呀，待会儿去客厅找你" in user_prompt
        assert "偷偷记一下" not in user_prompt
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. Plan B Hard Guard (Fence 5) — Active Sub-Slot Blocking & Future Preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fence5_blocks_in_person_companion_unilateral_departure_and_preserves_future(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: LLM] Fence 5 blocks timing='now', overlapping timing='scheduled', and companion activity phrasing."""
    assert _is_companion_with_user_revision(["user"], "去厨房") is True
    assert _is_companion_with_user_revision([" USER "], "下楼") is True
    assert _is_companion_with_user_revision([], "被抱下楼去厨房") is True
    assert _is_companion_with_user_revision([], "和用户一起去客厅") is True
    assert _is_companion_with_user_revision([], "去厨房给用户热牛奶") is False

    settings, db, ws_hub = await _setup_world(tmp_path, subdir="case2_fence5", walk_seconds_per_hop=0.2)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.2)
    try:
        target_date = "2026-12-14"
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={
                9: ("home_char_a_bedroom", "在卧室刚睡醒赖床", "in_progress", 0, "daily_gen"),
                10: ("home_living", "在客厅看杂志", "planned", 0, "daily_gen"),
            },
        )
        fixed_now = datetime(2026, 12, 14, 9, 20, tzinfo=TZ)

        # Case 2a: timing="now" companion departure blocked, while future 10:00 slot in same batch is written
        # [STUB: LLM]
        stub_now_and_future = _StubLLM(
            complete_responses=[
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 9,
                            "timing": "now",
                            "start_minute": 15,
                            "duration_minutes": 45,
                            "room_id": "home_kitchen",
                            "activity": "和用户一起下楼吃早饭",
                            "companion_with": ["user"],
                            "reason": "准备一起下楼吃早饭",
                        },
                        {
                            "local_date": target_date,
                            "hour": 10,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "home_kitchen",
                            "activity": "和用户一起在厨房吃早餐",
                            "companion_with": ["user"],
                            "reason": "10点一起吃早饭",
                        },
                    ],
                }
            ]
        )
        svc = ScheduleService(
            db=db,
            settings=settings,
            llm_client=stub_now_and_future,
            ws_hub=ws_hub,
            transit_service=transit,
        )
        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            caplog.clear()
            res = await svc.revise_from_interaction(
                "char_a",
                "待会儿一起下楼吃早饭吧",
                reply_content="要抱下去才起得来嘛",
                channel="in_person",
                current_room_id="home_char_a_bedroom",
                now=fixed_now,
            )

        assert res["revised"] is True
        assert res["moved"] is None
        assert res["transit"] is None
        assert len(res["skipped"]) == 1
        assert res["skipped"][0]["reason"] == "in_person_companion_no_unilateral_departure"
        assert res["skipped"][0]["hour"] == 9
        assert res["skipped"][0]["room_id"] == "home_kitchen"
        assert any(
            "schedule_revisor blocked in-person companion unilateral departure" in rec.message
            for rec in caplog.records
        )

        # Future 10:00 slot in same batch was still written
        assert len(res["applied"]) == 1
        assert res["applied"][0]["hour"] == 10
        assert res["applied"][0]["room_id"] == "home_kitchen"

        # Prompt carried in-person same-room context and tightened Rule 1
        call = stub_now_and_future.complete_calls[0]
        assert "当面同房聊" in call["messages"][0]["content"]
        assert "home_char_a_bedroom" in call["messages"][0]["content"]
        assert "严禁把当前正在进行的时段改到别的房间" in call["system_prompt"]
        assert call["manifest"]["same_room_in_person"] is True

        # DB live state and active 09:20 slot remain in bedroom; no walk started
        st = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st is not None and st["room_id"] == "home_char_a_bedroom"
        active_0920 = await get_active_slot_for_time(db, "char_a", target_date, 9, 20)
        assert active_0920 is not None and active_0920["room_id"] == "home_char_a_bedroom"
        assert transit.get_transit("char_a") is None
        assert ws_hub.by_type("character.walking") == []
        assert ws_hub.by_type("character.moved") == []

        # Follow-up minute_sync at 09:21 must NOT drag char_a out of bedroom
        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=svc,
            ws_hub=ws_hub,
            transit_service=transit,
        )
        ws_hub.clear()
        tick = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 14, 9, 21, tzinfo=TZ))
        assert tick["moved_characters"] == []
        assert transit.get_transit("char_a") is None
        st_after_tick = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_after_tick is not None and st_after_tick["room_id"] == "home_char_a_bedroom"

        # Case 2b: timing="scheduled" overlapping current bucket (09:15..09:45 at 09:20)
        # Case 2c: companion_with=[] + activity="被抱下楼去厨房"
        # [STUB: LLM]
        stub_variants = _StubLLM(
            complete_responses=[
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 9,
                            "timing": "scheduled",
                            "start_minute": 15,
                            "duration_minutes": 30,
                            "room_id": "home_kitchen",
                            "activity": "在厨房吃早餐",
                            "companion_with": ["user"],
                        }
                    ],
                },
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 9,
                            "timing": "now",
                            "start_minute": 15,
                            "duration_minutes": 45,
                            "room_id": "home_kitchen",
                            "activity": "被抱下楼去厨房",
                            "companion_with": [],
                        }
                    ],
                },
            ]
        )
        svc_v = ScheduleService(
            db=db,
            settings=settings,
            llm_client=stub_variants,
            ws_hub=ws_hub,
            transit_service=transit,
        )
        res_sched_overlap = await svc_v.revise_from_interaction(
            "char_a",
            "待会儿一起去厨房吧",
            channel="in_person",
            current_room_id="home_char_a_bedroom",
            now=fixed_now,
        )
        assert res_sched_overlap["revised"] is False
        assert res_sched_overlap["skipped_reason"] == "all_revisions_blocked"
        assert res_sched_overlap["skipped"][0]["reason"] == "in_person_companion_no_unilateral_departure"

        res_phrase = await svc_v.revise_from_interaction(
            "char_a",
            "现在要抱下去厨房吗",
            channel="in_person",
            current_room_id="home_char_a_bedroom",
            now=fixed_now,
        )
        assert res_phrase["revised"] is False
        assert res_phrase["skipped_reason"] == "all_revisions_blocked"
        assert res_phrase["skipped"][0]["reason"] == "in_person_companion_no_unilateral_departure"
        assert transit.get_transit("char_a") is None
    finally:
        await transit.stop()
        await db.close()


# ---------------------------------------------------------------------------
# 3. Plan B Allow Boundaries (In-Place, Solo Departure, Phone, Legacy channel=None)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fence5_allow_boundaries_in_place_solo_phone_and_legacy_none(
    tmp_path: Path,
) -> None:
    """[STUB: LLM] Verify all 4 allow boundaries are never falsely blocked by Fence 5."""
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="case3_allow", walk_seconds_per_hop=0.12)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.12)
    try:
        target_date = "2026-12-14"
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={9: ("home_char_a_bedroom", "在卧室刚睡醒赖床", "in_progress", 0, "daily_gen")},
        )
        fixed_now = datetime(2026, 12, 14, 9, 20, tzinfo=TZ)

        # 3a. Same-room in-place activity update -> ALLOWED
        # [STUB: LLM]
        stub_in_place = _StubLLM(
            complete_responses=[
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 9,
                            "timing": "now",
                            "start_minute": 15,
                            "duration_minutes": 45,
                            "room_id": "home_char_a_bedroom",
                            "activity": "在卧室和用户窝在床边聊天",
                            "companion_with": ["user"],
                        }
                    ],
                }
            ]
        )
        svc_in_place = ScheduleService(
            db=db, settings=settings, llm_client=stub_in_place, ws_hub=ws_hub, transit_service=transit
        )
        res_in_place = await svc_in_place.revise_from_interaction(
            "char_a",
            "现在先在房间再赖一会儿陪我聊聊天",
            channel="in_person",
            current_room_id="home_char_a_bedroom",
            now=fixed_now,
        )
        assert res_in_place["revised"] is True
        assert res_in_place["skipped"] == []
        st_in_place = await db.fetchone(
            "SELECT room_id, activity_text FROM character_states WHERE character_id = 'char_a'"
        )
        assert st_in_place is not None
        assert st_in_place["room_id"] == "home_char_a_bedroom"
        assert st_in_place["activity_text"] == "在卧室和用户窝在床边聊天"

        # 3b. In-person explicit solo departure ("去厨房给用户热牛奶", companion_with=[]) -> ALLOWED & walks
        # [STUB: LLM]
        stub_solo = _StubLLM(
            complete_responses=[
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 9,
                            "timing": "now",
                            "start_minute": 15,
                            "duration_minutes": 45,
                            "room_id": "home_kitchen",
                            "activity": "去厨房给用户热牛奶",
                            "companion_with": [],
                        }
                    ],
                }
            ]
        )
        svc_solo = ScheduleService(
            db=db, settings=settings, llm_client=stub_solo, ws_hub=ws_hub, transit_service=transit
        )
        res_solo = await svc_solo.revise_from_interaction(
            "char_a",
            "好渴呀",
            reply_content="我现在先去厨房给你热杯牛奶",
            channel="in_person",
            current_room_id="home_char_a_bedroom",
            now=fixed_now,
        )
        assert res_solo["revised"] is True
        assert res_solo["skipped"] == []
        assert res_solo["transit"] is not None
        assert res_solo["transit"]["to_room_id"] == "home_kitchen"
        assert res_solo["transit"]["source"] == "user_interaction"
        await transit.cancel_walk("char_a", reason="test_cleanup", broadcast=False)

        # Reset active slot & state back to bedroom for 3c
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE schedule_slots SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a' AND local_date = ? AND hour = 9",
            (target_date,),
        )

        # 3c. channel="phone" with companion_with=["user"] + timing="now" -> ALLOWED & walks
        # [STUB: LLM]
        stub_phone = _StubLLM(
            complete_responses=[
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 9,
                            "timing": "now",
                            "start_minute": 15,
                            "duration_minutes": 45,
                            "room_id": "home_living",
                            "activity": "去客厅陪用户喝茶",
                            "companion_with": ["user"],
                        }
                    ],
                }
            ]
        )
        svc_phone = ScheduleService(
            db=db, settings=settings, llm_client=stub_phone, ws_hub=ws_hub, transit_service=transit
        )
        res_phone = await svc_phone.revise_from_interaction(
            "char_a",
            "现在来客厅陪我喝茶吧",
            channel="phone",
            now=fixed_now,
        )
        assert res_phone["revised"] is True
        assert res_phone["skipped"] == []
        assert res_phone["transit"] is not None
        assert res_phone["transit"]["to_room_id"] == "home_living"
        assert "手机聊天" in stub_phone.complete_calls[0]["messages"][0]["content"]
        await transit.cancel_walk("char_a", reason="test_cleanup", broadcast=False)

        # 3d. Legacy omitted channel=None (even when timeline_messages has channel='in_person'
        #     and user_room_id == char_room_id!) -> MUST stay backward-compatible and ALLOW!
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE schedule_slots SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a' AND local_date = ? AND hour = 9",
            (target_date,),
        )
        await db.set_config("user_room_id", "home_char_a_bedroom")
        trig_legacy = await _insert_timeline_message(
            db,
            sender_type="user",
            sender_id="user",
            content="现在一起去客厅吧",
            visible_char_ids=["char_a"],
            channel="in_person",
            room_key="room:home_char_a_bedroom",
            room_id="home_char_a_bedroom",
        )
        # [STUB: LLM]
        stub_legacy = _StubLLM(
            complete_responses=[
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 9,
                            "timing": "now",
                            "start_minute": 15,
                            "duration_minutes": 45,
                            "room_id": "home_living",
                            "activity": "和用户一起去客厅聊天",
                            "companion_with": ["user"],
                        }
                    ],
                }
            ]
        )
        svc_legacy = ScheduleService(
            db=db, settings=settings, llm_client=stub_legacy, ws_hub=ws_hub
        )
        res_legacy = await svc_legacy.revise_from_interaction(
            "char_a",
            "现在一起去客厅吧",
            trigger_message_id=trig_legacy,
            now=fixed_now,
        )
        assert res_legacy["revised"] is True
        assert res_legacy["skipped"] == []
        st_legacy = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_legacy is not None and st_legacy["room_id"] == "home_living"
    finally:
        await transit.stop()
        await db.close()


# ---------------------------------------------------------------------------
# 4. In-Person Continuation Walk Cancel + Active Slot Retention & Reverse Guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_in_person_continuation_cancels_user_interaction_walk_and_retains_slot(
    tmp_path: Path,
) -> None:
    """Service-layer E2E: in-person chat cancels user_interaction departure walk, reverts slot, blocks minute_sync re-departure, and never cancels phone or minute_sync walks."""
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="case4_retain", walk_seconds_per_hop=0.35)
    await db.set_config("phone_debounce_enabled", False)

    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.35)
    timeline_svc = TimelineService(db=db, settings=settings)
    composer = PromptComposer(db=db, settings=settings, timeline_service=timeline_svc)

    # Spy wrapper around ScheduleService to also verify _hook_schedule_revisor forwards channel & current_room_id
    # [STUB: LLM]
    stub_llm = _StubLLM(
        complete_responses=[{"should_revise": False, "revisions": []}],
        chat_reply="那我乖乖留在卧室陪你嘛。",
    )
    sched_svc = ScheduleService(
        db=db,
        settings=settings,
        llm_client=stub_llm,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    observed_revisor_kwargs: list[dict[str, Any]] = []
    orig_revise = sched_svc.revise_from_interaction

    async def _spy_revise(char_id: str, user_text: str, **kwargs: Any) -> dict[str, Any]:
        observed_revisor_kwargs.append({"char_id": char_id, "user_text": user_text, **kwargs})
        return await orig_revise(char_id, user_text, **kwargs)

    sched_svc.revise_from_interaction = _spy_revise  # type: ignore[method-assign]

    orchestrator = TurnOrchestrator(
        db=db,
        settings=settings,
        llm_client=stub_llm,
        prompt_composer=composer,
        timeline_service=timeline_svc,
        schedule_service=sched_svc,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    scheduler = BackgroundLifeScheduler(
        db=db,
        settings=settings,
        schedule_service=sched_svc,
        ws_hub=ws_hub,
        transit_service=transit,
    )

    try:
        # Use live local clock so retain_character_in_room_for_active_slot matches active slot cleanly
        live_now = get_local_now("Asia/Shanghai")
        today_str = live_now.strftime("%Y-%m-%d")
        cur_hour = live_now.hour
        cur_bucket = floor_quarter_minute(live_now.minute)
        rem_dur = 60 - cur_bucket

        await _seed_24h_schedule(
            db,
            "char_a",
            today_str,
            overrides={cur_hour: ("home_char_a_bedroom", "在卧室刚睡醒赖床", "in_progress", 0, "daily_gen")},
        )
        await _seed_24h_schedule(
            db,
            "char_b",
            today_str,
            overrides={cur_hour: ("home_kitchen", "在厨房准备早饭", "in_progress", 0, "daily_gen")},
        )

        # Simulate char_a having had her active sub-slot changed by user_interaction to home_kitchen
        # with an audit revision whose before_json points back to home_char_a_bedroom, AND starting a walk.
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await sched_svc.upsert_hour_segment(
                conn,
                "char_a",
                today_str,
                cur_hour,
                cur_bucket,
                rem_dur,
                {
                    "room_id": "home_kitchen",
                    "activity": "下楼去厨房热牛奶",
                    "detail_note": "准备早饭",
                    "companion_with": [],
                    "status": "modified",
                    "source": "user_interaction",
                    "locked_by_user": 0,
                },
                now_iso=now_iso,
            )
            await conn.execute(
                """
                INSERT INTO schedule_revisions (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'user_interaction', NULL, 'trace_prev', ?)
                """,
                (
                    "char_a",
                    today_str,
                    cur_hour,
                    cur_bucket,
                    rem_dur,
                    json.dumps(
                        {
                            "room_id": "home_char_a_bedroom",
                            "activity": "在卧室刚睡醒赖床",
                            "detail_note": "裹着被子伸懒腰",
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        {"room_id": "home_kitchen", "activity": "下楼去厨房热牛奶"},
                        ensure_ascii=False,
                    ),
                    "临时去厨房",
                    now_iso,
                ),
            )

        walk_a = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "home_kitchen",
            target_activity="下楼去厨房热牛奶",
            source="user_interaction",
        )
        assert walk_a is not None
        ws_hub.clear()

        # User continues in-person chat in bedroom (even with visible_char_ids=[])
        run, queue = await orchestrator.start_send_turn(
            channel="in_person",
            room_key="room:home_char_a_bedroom",
            room_id="home_char_a_bedroom",
            visible_char_ids=[],
            content="别急着下楼，再陪我待会儿嘛",
        )
        events = [evt async for evt in orchestrator.iter_run_events(run, queue)]
        await orchestrator.flush_post_turn_tasks(timeout=2.0)

        assert any(e.get("type") == "character_done" and e.get("character_id") == "char_a" for e in events)
        assert transit.get_transit("char_a") is None

        # Verify character.walk_cancelled WS broadcast
        cancelled_evts = ws_hub.by_type("character.walk_cancelled")
        assert len(cancelled_evts) == 1
        assert cancelled_evts[0]["character_id"] == "char_a"
        assert cancelled_evts[0]["walk_id"] == walk_a["walk_id"]
        assert cancelled_evts[0]["from_room_id"] == "home_char_a_bedroom"
        assert cancelled_evts[0]["to_room_id"] == "home_kitchen"
        assert cancelled_evts[0]["source"] == "user_interaction"
        assert cancelled_evts[0]["reason"] == "in_person_chat_retained"

        # Verify character_states stayed in bedroom & active slot reverted to bedroom with restored activity/detail_note
        st_a = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_a is not None and st_a["room_id"] == "home_char_a_bedroom"
        slot_after = await get_active_slot_for_time(db, "char_a", today_str, cur_hour, live_now.minute)
        assert slot_after is not None
        assert slot_after["room_id"] == "home_char_a_bedroom"
        assert slot_after["activity"] == "在卧室刚睡醒赖床"
        assert slot_after["detail_note"] == "裹着被子伸懒腰"
        assert any(
            e.get("character_id") == "char_a" and e.get("source") == "in_person_chat_retained"
            for e in ws_hub.by_type("schedule.updated")
        )

        # Verify _hook_schedule_revisor forwarded channel="in_person" & current_room_id="home_char_a_bedroom"
        assert len(observed_revisor_kwargs) == 1
        assert observed_revisor_kwargs[0].get("channel") == "in_person"
        assert observed_revisor_kwargs[0].get("current_room_id") == "home_char_a_bedroom"

        # Subsequent minute_sync must NOT drag char_a back to kitchen
        ws_hub.clear()
        await scheduler.run_minute_sync_tick(now=live_now)
        assert transit.get_transit("char_a") is None
        assert ws_hub.by_type("character.walking") == []
        assert not any(m.get("character_id") == "char_a" for m in ws_hub.by_type("character.moved"))

        # --- Reverse guard A: phone chat MUST NOT cancel user_interaction departure walk ---
        ws_hub.clear()
        walk_phone = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "cafe_bar",
            target_activity="出门买咖啡",
            source="user_interaction",
        )
        assert walk_phone is not None
        phone_run, phone_q = await orchestrator.start_send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="路上慢点走呀",
        )
        _ = [evt async for evt in orchestrator.iter_run_events(phone_run, phone_q)]
        assert transit.get_transit("char_a") is not None
        assert transit.get_transit("char_a")["walk_id"] == walk_phone["walk_id"]
        assert ws_hub.by_type("character.walk_cancelled") == []
        await transit.cancel_walk("char_a", reason="test_cleanup", broadcast=False)

        # --- Reverse guard B: minute_sync departure walk MUST NOT be cancelled by in_person chat ---
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id IN ('char_a', 'char_b')"
        )
        ws_hub.clear()
        walk_ms = await transit.start_walk(
            "char_b",
            "home_char_a_bedroom",
            "home_kitchen",
            target_activity="按日程去厨房",
            source="minute_sync",
        )
        assert walk_ms is not None
        ip_run, ip_q = await orchestrator.start_send_turn(
            channel="in_person",
            room_key="room:home_char_a_bedroom",
            room_id="home_char_a_bedroom",
            visible_char_ids=["char_a"],
            content="早安呀林晚",
        )
        _ = [evt async for evt in orchestrator.iter_run_events(ip_run, ip_q)]
        still_ms = transit.get_transit("char_b")
        assert still_ms is not None and still_ms["walk_id"] == walk_ms["walk_id"]
        assert ws_hub.by_type("character.walk_cancelled") == []
    finally:
        await orchestrator.flush_post_turn_tasks(timeout=2.0)
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_retain_slot_guards_locked_and_non_interaction_and_falls_back_to_state(
    tmp_path: Path,
) -> None:
    """retain_character_in_room_for_active_slot protects locked/daily_gen/manual slots and falls back to character_states.activity_text."""
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="case4b_slot_guards")
    svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub)
    try:
        fixed_now = datetime(2026, 12, 14, 11, 10, tzinfo=TZ)
        target_date = "2026-12-14"

        # 1. daily_gen slot -> NOT touched
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={11: ("home_kitchen", "按日计划做饭", "planned", 0, "daily_gen")},
        )
        assert (
            await svc.retain_character_in_room_for_active_slot(
                "char_a", "home_char_a_bedroom", only_if_source="user_interaction", now=fixed_now
            )
            is False
        )
        slot_daily = await get_active_slot_for_time(db, "char_a", target_date, 11, 10)
        assert slot_daily is not None and slot_daily["room_id"] == "home_kitchen"

        # 2. locked_by_user=1 even if source='user_interaction' -> NOT touched
        await db.execute_write(
            "UPDATE schedule_slots SET source = 'user_interaction', locked_by_user = 1 WHERE character_id = 'char_a' AND local_date = ? AND hour = 11",
            (target_date,),
        )
        assert (
            await svc.retain_character_in_room_for_active_slot(
                "char_a", "home_char_a_bedroom", only_if_source="user_interaction", now=fixed_now
            )
            is False
        )
        slot_locked = await get_active_slot_for_time(db, "char_a", target_date, 11, 10)
        assert slot_locked is not None and slot_locked["room_id"] == "home_kitchen"

        # 3. unlocked user_interaction without matching revision -> reverts room_id and falls back to character_states.activity_text
        await db.execute_write(
            "UPDATE schedule_slots SET locked_by_user = 0 WHERE character_id = 'char_a' AND local_date = ? AND hour = 11",
            (target_date,),
        )
        await db.execute_write(
            "UPDATE character_states SET activity_text = '在卧室窝在床头看书' WHERE character_id = 'char_a'"
        )
        assert (
            await svc.retain_character_in_room_for_active_slot(
                "char_a", "home_char_a_bedroom", only_if_source="user_interaction", now=fixed_now
            )
            is True
        )
        slot_reverted = await get_active_slot_for_time(db, "char_a", target_date, 11, 10)
        assert slot_reverted is not None
        assert slot_reverted["room_id"] == "home_char_a_bedroom"
        assert slot_reverted["activity"] == "在卧室窝在床头看书"
    finally:
        await db.close()


@_SKIP_WITHOUT_FASTAPI
def test_http_in_person_chat_send_cancels_departure_walk_idempotently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastAPI E2E: POST /api/chat/send cancels user_interaction departure walk once (idempotent with start_send_turn) and ignores empty 400."""
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    monkeypatch.setenv("RP_TOWN_DATA_DIR", str(tmp_path / "case4c_http"))
    monkeypatch.setenv("RP_TOWN_PASSWORD", TEST_PASSWORD)
    monkeypatch.setenv("RP_TOWN_WALK_SECONDS_PER_HOP", "0.30")
    app = create_app()

    with TestClient(app) as client:
        container = app.state.container
        login = client.post(
            "/api/auth/login",
            json={"password": TEST_PASSWORD, "device_name": "guard-pytest", "issue_token": True},
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['token']}"}

        # [STUB: LLM]
        stub_llm = _StubLLM(chat_reply="嗯嗯，那我就不下楼啦，陪你待着。")
        container.llm_client = stub_llm
        container.turn_orchestrator.llm_client = stub_llm
        container.schedule_service.llm_client = stub_llm

        broadcasts: list[tuple[str, dict[str, Any]]] = []
        orig_broadcast = container.ws_hub.broadcast

        async def _spy_broadcast(event_type: str, payload: dict[str, Any]) -> Any:
            broadcasts.append((event_type, dict(payload)))
            return await orig_broadcast(event_type, payload)

        container.ws_hub.broadcast = _spy_broadcast  # type: ignore[method-assign]

        def _run_portal(coro_fn: Callable[[], Any]) -> Any:
            portal = getattr(client, "portal", None)
            assert portal is not None
            return portal.call(coro_fn)

        live_now = get_local_now("Asia/Shanghai")
        today_str = live_now.strftime("%Y-%m-%d")
        cur_hour = live_now.hour

        async def _seed() -> None:
            now_iso = utc_now_iso()
            async with container.db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                    VALUES ('char_a', '林晚', '温柔室友', '你是林晚。', '{}', 0, 1, ?, ?)
                    """,
                    (now_iso, now_iso),
                )
                await conn.execute(
                    """
                    INSERT INTO character_states (
                      character_id, room_id, activity_text, activity_basis,
                      sleep_state, input_epoch, mood_updated_at, updated_at
                    )
                    VALUES ('char_a', 'home_char_a_bedroom', '在卧室刚睡醒赖床', 'planned', 'awake', 1, ?, ?)
                    """,
                    (now_iso, now_iso),
                )
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', ?, ?, 0, 60, 'home_kitchen', '下楼找吃的', '', '[]', 'modified', NULL, 'user_interaction', 0, ?)
                    """,
                    (today_str, cur_hour, now_iso),
                )
            await container.db.set_config("user_room_id", "home_char_a_bedroom")

        _run_portal(_seed)

        walk = _run_portal(
            lambda: container.transit_service.start_walk(
                "char_a",
                "home_char_a_bedroom",
                "home_kitchen",
                target_activity="下楼找吃的",
                source="user_interaction",
            )
        )
        assert walk is not None
        broadcasts.clear()

        # Empty message returns 400 and does NOT cancel walk
        bad_empty = client.post(
            "/api/chat/send",
            json={
                "channel": "in_person",
                "room_key": "room:home_char_a_bedroom",
                "room_id": "home_char_a_bedroom",
                "visible_char_ids": [],
                "content": "",
            },
            headers=headers,
        )
        assert bad_empty.status_code == 400
        assert container.transit_service.get_transit("char_a") is not None

        # Non-empty in-person chat cancels departure walk exactly once & keeps char_a in bedroom
        resp = client.post(
            "/api/chat/send",
            json={
                "channel": "in_person",
                "room_key": "room:home_char_a_bedroom",
                "room_id": "home_char_a_bedroom",
                "visible_char_ids": [],
                "content": "我抱你下楼好不好，先别自己跑",
            },
            headers=headers,
        )
        assert resp.status_code == 200
        assert container.transit_service.get_transit("char_a") is None

        cancel_frames = [p for et, p in broadcasts if et == "character.walk_cancelled"]
        assert len(cancel_frames) == 1
        assert cancel_frames[0]["character_id"] == "char_a"
        assert cancel_frames[0]["reason"] == "in_person_chat_retained"

        async def _verify_db() -> tuple[str | None, str | None]:
            st = await container.db.fetchone(
                "SELECT room_id FROM character_states WHERE character_id = 'char_a'"
            )
            slot = await get_active_slot_for_time(
                container.db, "char_a", today_str, cur_hour, live_now.minute
            )
            return (
                str(st["room_id"]) if st else None,
                str(slot["room_id"]) if slot else None,
            )

        state_room, slot_room = _run_portal(_verify_db)
        assert state_room == "home_char_a_bedroom"
        assert slot_room == "home_char_a_bedroom"
