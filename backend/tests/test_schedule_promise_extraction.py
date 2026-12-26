"""Comprehensive unit & integration tests for schedule_revisor user-promise extraction,
Gate 1 / Gate 1.5 / `has_future_schedule_time_cue` coverage, 0ms fallback recovery,
pure-reminder persistence (`should_revise=false`), cancellation, and fault isolation.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult, LLMStreamChunk
from app.llm.decision_client import DecisionAnswer, DecisionResult
from app.prompt.composer import PromptComposer
from app.world import schedule_service as schedule_service_mod
from app.world.promise_service import (
    USER_PROMISES_CONFIG_KEY,
    list_pending_user_promises,
    normalize_promise_item,
    upsert_user_promises,
)
from app.world.schedule_service import (
    ScheduleService,
    _match_reply_schedule_revision_trigger,
    _match_schedule_revision_trigger,
    has_future_schedule_time_cue,
    needs_schedule_revision,
)

TZ = ZoneInfo("Asia/Shanghai")


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


class _StubRevisorLLM:
    """Explicit [STUB: LLM] returning queued JSON payloads and recording prompts."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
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
        **kwargs: Any,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
                "kwargs": kwargs,
            }
        )
        payload = self._responses.pop(0) if self._responses else {"should_revise": False, "revisions": []}
        return LLMResult(
            content=json.dumps(payload, ensure_ascii=False),
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_promise_stub_{len(self.calls)}",
        )


class _StubDecisionClient:
    """Explicit [STUB: DecisionClient] capturing standalone Gate 1.5 questions."""

    def __init__(self, answers: dict[str, DecisionAnswer], *, trace_id: str = "tr_gate15_stub") -> None:
        self._answers = answers
        self._trace_id = trace_id
        self.calls: list[dict[str, Any]] = []

    async def is_active(self, purpose: str = "decision_default") -> bool:
        return True

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
        timeout_s: float = 3.5,
        character_id: str | None = None,
        task: str | None = None,
    ) -> DecisionResult:
        self.calls.append(
            {
                "purpose": purpose,
                "state": state,
                "questions": questions,
                "timeout_s": timeout_s,
                "character_id": character_id,
                "task": task,
            }
        )
        return DecisionResult(
            answers=self._answers,
            trace_id=self._trace_id,
            model_id="test-decision-model",
            provider_id="prov_dec_test",
            protocol="openai_chat",
        )


async def _seed_timeline_message(
    db: Database,
    *,
    msg_id: int,
    channel: str,
    room_key: str,
    sender_type: str,
    sender_id: str,
    content: str,
    visible_char_ids: list[str] | None = None,
    recalled_at: str | None = None,
) -> int:
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO timeline_messages (
              id, seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json, recalled_at, created_at
            )
            VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, '[]', ?, ?)
            """,
            (
                msg_id,
                msg_id,
                channel,
                room_key,
                sender_type,
                sender_id,
                json.dumps(visible_char_ids or ["char_a"]),
                content,
                recalled_at,
                now_iso,
            ),
        )
    return msg_id


async def _setup_db_and_schedule(
    tmp_path: Path,
    *,
    local_date: str = "2026-12-01",
    char_a_room: str = "home_living",
    user_room: str = "home_living",
) -> tuple[Settings, Database, _RecordingWSHub]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="TestPassword!123")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    ws_hub = _RecordingWSHub()

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_a', '林晚', '温和室友', '林晚设定', '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_b', '苏禾', '元气画手', '苏禾设定', '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, sleep_state, input_epoch, mood_updated_at, updated_at)
            VALUES ('char_a', ?, '在客厅看杂志', 'planned', 'awake', 1, ?, ?)
            """,
            (char_a_room, now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, sleep_state, input_epoch, mood_updated_at, updated_at)
            VALUES ('char_b', 'home_char_b_bedroom', '在卧室画草图', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO system_config (key, value_json, updated_at)
            VALUES ('user_room_id', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (json.dumps(user_room), now_iso),
        )
        for h in range(24):
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES ('char_a', ?, ?, 0, 60, 'home_living', ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                """,
                (local_date, h, f"{h}点居家日常", now_iso),
            )

    return settings, db, ws_hub


# ---------------------------------------------------------------------------
# 1. Gate 1 & has_future_schedule_time_cue positive + negative (negation guard)
# ---------------------------------------------------------------------------


def test_gate1_and_future_time_cue_allow_promise_notify_and_reject_negations() -> None:
    rooms = ("客厅", "厨房", "卧室")

    # Positive user promise cues without explicit time/place keywords must pass Gate 1
    for phrase in (
        "煮好叫我一声",
        "做好了发消息通知我",
        "洗完衣服记得提醒我",
        "开饭了喊我吃饭",
        "别忘了发消息给我",
    ):
        assert _match_schedule_revision_trigger(phrase, rooms) == "user_promise_notify", phrase
        assert needs_schedule_revision(phrase, rooms) is True, phrase
        assert has_future_schedule_time_cue(phrase, "") is True, phrase

    # Character reply promising later notification even alongside immediate <move> to kitchen
    assert _match_reply_schedule_revision_trigger("煮好叫你", rooms) == "user_promise_notify"
    assert _match_reply_schedule_revision_trigger("做好了我发消息通知你", rooms) == "user_promise_notify"
    assert needs_schedule_revision("嗯好呀", rooms, reply_content="煮好发消息叫你") is True
    assert has_future_schedule_time_cue("去厨房做饭吧", "好我这就下楼去做饭，煮好叫你") is True
    assert has_future_schedule_time_cue("做好叫我", "好我这就去") is True

    # Negative guards: negations, rhetorical questions, nicknames, past tense, pure immediate summon
    for neg_phrase in (
        "不用叫我",
        "别叫我",
        "不用提醒我",
        "别发消息叫我",
        "你叫我干嘛",
        "大家都叫我小明",
        "刚才已经提醒我了",
        "哈哈今天天气真好",
    ):
        assert _match_schedule_revision_trigger(neg_phrase, rooms) is None, neg_phrase
        assert needs_schedule_revision(neg_phrase, rooms) is False, neg_phrase
        assert has_future_schedule_time_cue(neg_phrase, "") is False, neg_phrase

    # Explicit user cancellation must not be overridden by reply_text
    assert needs_schedule_revision("不用叫我", rooms, reply_content="好那我煮好叫你吧") is False
    assert has_future_schedule_time_cue("不用叫我", "好那我煮好叫你吧") is False

    # Character reply negation / inner-monologue-only promise thoughts / pure immediate summons must NOT trigger
    assert _match_reply_schedule_revision_trigger("做好了我就不叫你了", rooms) is None
    assert _match_reply_schedule_revision_trigger("你记得叫我起床", rooms) is None
    assert has_future_schedule_time_cue("好呀", "【煮好叫你】嗯") is False
    assert has_future_schedule_time_cue("现在过来一下", "好我这就过来") is False


# ---------------------------------------------------------------------------
# 2. Standalone Gate 1.5 prompt alignment with post_turn_decision.py
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_standalone_gate15_includes_promise_notify_criteria(tmp_path: Path) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        # [STUB: DecisionClient] & [STUB: LLM]
        decision_stub = _StubDecisionClient(
            answers={
                "should_revise_schedule": DecisionAnswer(type="noul", noul=0.91),
                "revision_timing": DecisionAnswer(type="choice", choice="future"),
                "should_revise_outfit": DecisionAnswer(type="noul", noul=0.05),
            },
            trace_id="tr_g15_promise",
        )
        llm_stub = _StubRevisorLLM(
            [
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "20:30",
                            "purpose": "发消息提醒用户吃药",
                            "target_room_id": "",
                        }
                    ],
                }
            ]
        )
        svc = ScheduleService(
            db=db,
            settings=settings,
            llm_client=llm_stub,
            ws_hub=ws_hub,
            decision_client=decision_stub,
        )
        now_dt = datetime(2026, 12, 1, 20, 0, tzinfo=TZ)
        res = await svc.revise_from_interaction(
            "char_a",
            "半小时后提醒我吃药",
            reply_content="好呀，到点我发消息提醒你",
            channel="phone",
            now=now_dt,
        )

        assert len(decision_stub.calls) == 1
        q_map = decision_stub.calls[0]["questions"]
        assert "登记未来约定提醒" in q_map["should_revise_schedule"].instructions
        assert "主动发消息叫/喊/提醒" in q_map["should_revise_schedule"].instructions
        assert "不要选 none" in q_map["revision_timing"].instructions
        assert "约定" in q_map["revision_timing"].criteria["future"]
        assert "约定" in q_map["revision_timing"].criteria["both"]

        assert len(llm_stub.calls) == 1
        assert "promises" in llm_stub.calls[0]["messages"][0]["content"]
        assert len(res["promises"]) == 1
        assert res["promises"][0]["trigger_local_time"] == "20:30"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Explicit promises persistence (schedule revision + promise + room_key)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_explicit_promises_persisted_with_schedule_revision_and_source_room_key(tmp_path: Path) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        # [STUB: LLM]
        llm_stub = _StubRevisorLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": "2026-12-01",
                            "hour": 17,
                            "timing": "now",
                            "start_minute": 30,
                            "duration_minutes": 30,
                            "room_id": "home_kitchen",
                            "activity": "在厨房准备晚餐食材",
                            "detail_note": "清洗切配晚餐蔬菜与配料",
                            "companion_with": [],
                            "reason": "答应用户下楼准备晚饭",
                        },
                        {
                            "local_date": "2026-12-01",
                            "hour": 18,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 30,
                            "room_id": "home_kitchen",
                            "activity": "烹制晚餐",
                            "detail_note": "完成晚餐烹制并准备发消息叫用户下楼",
                            "companion_with": [],
                            "reason": "继续完成晚饭并在做好后通知用户",
                        },
                    ],
                    "promises": [
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "18:30",
                            "purpose": "晚饭做好后发消息叫用户下楼吃饭",
                            "target_room_id": "home_kitchen",
                        }
                    ],
                    "cancel_promises": False,
                },
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "21:00",
                            "purpose": "发消息叫用户休息",
                            "target_room_id": "invalid_room_xyz",
                        }
                    ],
                },
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "22:00",
                            "purpose": "睡前发消息提醒用户关窗",
                            "target_room_id": "",
                        }
                    ],
                },
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)

        trig_id = await _seed_timeline_message(
            db,
            msg_id=201,
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            content="晚饭煮好记得发消息叫我下楼",
        )
        reply_id = await _seed_timeline_message(
            db,
            msg_id=202,
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            content="好我这就下楼去做饭，煮好叫你",
        )

        # Case 3a: phone channel -> resolved_source_room_key = phone:dm:char_a
        res = await svc.revise_from_interaction(
            "char_a",
            "晚饭煮好记得发消息叫我下楼",
            reply_content="好我这就下楼去做饭，煮好叫你",
            trigger_message_id=trig_id,
            reply_message_id=reply_id,
            channel="phone",
            now=now_dt,
        )

        # Verify revisor system_prompt advertises promises / cancel_promises schema & rules
        sys_prompt = llm_stub.calls[0]["system_prompt"]
        assert '"promises"' in sys_prompt
        assert '"cancel_promises"' in sys_prompt
        assert "18:30" in sys_prompt

        assert res["revised"] is True
        assert len(res["applied"]) == 2
        assert res["applied"][1]["detail_note"] == "完成晚餐烹制并准备发消息叫用户下楼"
        assert res["cancel_promises"] is False
        assert len(res["promises"]) == 1
        p0 = res["promises"][0]
        assert p0["local_date"] == "2026-12-01"
        assert p0["trigger_local_time"] == "18:30"
        assert p0["purpose"] == "晚饭做好后发消息叫用户下楼吃饭"
        assert p0["target_room_id"] == "home_kitchen"
        assert p0["source_room_key"] == "phone:dm:char_a"
        assert p0["source_message_id"] == 201
        assert p0["reply_message_id"] == 202
        assert p0["source"] == "revisor"

        # Case 3b: explicit room_key takes precedence & invalid target_room_id is sanitized to None
        res_explicit_rk = await svc.revise_from_interaction(
            "char_a",
            "晚上9点记得发消息叫我休息",
            reply_content="好的",
            channel="phone",
            current_room_id="home_living",
            room_key="room:custom_room_key",
            now=now_dt,
        )
        assert len(res_explicit_rk["promises"]) == 1
        assert res_explicit_rk["promises"][0]["source_room_key"] == "room:custom_room_key"
        assert res_explicit_rk["promises"][0]["target_room_id"] is None

        # Case 3c: in_person with current_room_id -> room:{explicit_room_id}
        res_in_person = await svc.revise_from_interaction(
            "char_a",
            "晚上10点提醒我关窗",
            reply_content="好的我记着",
            channel="in_person",
            current_room_id="home_living",
            now=now_dt,
        )
        assert len(res_in_person["promises"]) == 1
        assert res_in_person["promises"][0]["source_room_key"] == "room:home_living"

        pending = await list_pending_user_promises(db, character_id="char_a")
        assert [p["trigger_local_time"] for p in pending] == ["18:30", "21:00", "22:00"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Pure reminder without room/schedule revision (`should_revise=false`)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pure_reminder_persists_even_when_should_revise_is_false(tmp_path: Path) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        # [STUB: LLM]
        llm_stub = _StubRevisorLLM(
            [
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "20:20",
                            "purpose": "发消息提醒用户吃药",
                            "target_room_id": "",
                        }
                    ],
                }
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)
        now_dt = datetime(2026, 12, 1, 20, 10, tzinfo=TZ)

        res = await svc.revise_from_interaction(
            "char_a",
            "10分钟后提醒我吃药",
            reply_content="没问题，20:20准时发消息提醒你",
            channel="phone",
            now=now_dt,
        )

        assert res["revised"] is False
        assert res["skipped_reason"] is None
        assert res["applied"] == []
        assert res["cancel_promises"] is False
        assert len(res["promises"]) == 1
        assert res["promises"][0]["trigger_local_time"] == "20:20"
        assert res["promises"][0]["purpose"] == "发消息提醒用户吃药"
        assert res["promises"][0]["target_room_id"] is None
        # No empty schedule.updated broadcast when slots & outfit did not change
        assert not any(et == "schedule.updated" for et, _ in ws_hub.events)

        pending = await list_pending_user_promises(db, character_id="char_a")
        assert len(pending) == 1
        assert pending[0]["trigger_local_time"] == "20:20"

        # Fence 1 protection: recalled trigger message must block pure-reminder persistence
        recalled_id = await _seed_timeline_message(
            db,
            msg_id=250,
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            content="15分钟后提醒我喝水",
            recalled_at=utc_now_iso(),
        )
        res_recalled = await svc.revise_from_interaction(
            "char_a",
            "15分钟后提醒我喝水",
            reply_content="好的",
            trigger_message_id=recalled_id,
            channel="phone",
            now=now_dt,
        )
        assert res_recalled["skipped_reason"] == "trigger_message_recalled"
        assert len(await list_pending_user_promises(db, character_id="char_a")) == 1
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. 0ms fallback recovery when LLM omits `promises` but records it in detail_note
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_zero_ms_fallback_extracts_exact_end_time_1830_from_detail_note(tmp_path: Path) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        # [STUB: LLM] omits `promises` completely, while writing notify intent in 17:30..18:00 & 18:00..18:30
        llm_stub = _StubRevisorLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": "2026-12-01",
                            "hour": 17,
                            "timing": "now",
                            "start_minute": 30,
                            "duration_minutes": 30,
                            "room_id": "home_kitchen",
                            "activity": "在厨房备菜煮晚饭",
                            "detail_note": "准备晚餐，做好后发消息叫用户下楼",
                            "companion_with": [],
                            "reason": "开始准备晚餐",
                        },
                        {
                            "local_date": "2026-12-01",
                            "hour": 18,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 30,
                            "room_id": "home_kitchen",
                            "activity": "完成晚餐烹制",
                            "detail_note": "完成晚餐烹制并准备发消息叫用户下楼",
                            "companion_with": [],
                            "reason": "18:30 完成晚饭并叫用户",
                        },
                    ],
                },
                # Second call: ordinary schedule revision without any notify cue -> must NOT create fallback promise
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": "2026-12-01",
                            "hour": 19,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "home_living",
                            "activity": "在客厅看电影",
                            "detail_note": "挑一部轻松的喜剧片看",
                            "companion_with": ["user"],
                            "reason": "晚上一起看电影",
                        }
                    ],
                },
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)

        trig_id = await _seed_timeline_message(
            db,
            msg_id=301,
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            content="煮好晚饭叫我下楼",
        )
        reply_id = await _seed_timeline_message(
            db,
            msg_id=302,
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            content="好我这就下楼去厨房做饭，煮好叫你",
        )

        res = await svc.revise_from_interaction(
            "char_a",
            "煮好晚饭叫我下楼",
            reply_content="好我这就下楼去厨房做饭，煮好叫你",
            trigger_message_id=trig_id,
            reply_message_id=reply_id,
            channel="phone",
            now=now_dt,
        )

        assert res["revised"] is True
        assert len(res["applied"]) == 2
        assert len(res["promises"]) == 1
        fb = res["promises"][0]
        assert fb["local_date"] == "2026-12-01"
        assert fb["trigger_local_time"] == "18:30"
        assert fb["purpose"] == "完成晚餐烹制并准备发消息叫用户下楼"
        assert fb["target_room_id"] == "home_kitchen"
        assert fb["source"] == "fallback_revision"
        assert fb["source_room_key"] == "phone:dm:char_a"
        assert fb["source_message_id"] == 301
        assert fb["reply_message_id"] == 302

        # Ordinary schedule revision with no notify cue adds 0 promises
        res_plain = await svc.revise_from_interaction(
            "char_a",
            "晚上7点在客厅一起看电影吧",
            reply_content="好呀，晚上7点见",
            channel="phone",
            now=now_dt,
        )
        assert res_plain["revised"] is True
        assert res_plain["promises"] == []

        pending = await list_pending_user_promises(db, character_id="char_a")
        assert len(pending) == 1
        assert pending[0]["trigger_local_time"] == "18:30"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. cancel_promises=true cancels old promises (scoped to target character)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_promises_true_cancels_existing_only_for_target_character(tmp_path: Path) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)
        now_utc = now_dt.astimezone(timezone.utc)

        # Seed pending promises for char_a and char_b
        p_a = normalize_promise_item(
            {"local_date": "2026-12-01", "trigger_time": "19:00", "purpose": "叫用户吃晚饭"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
        )
        p_b = normalize_promise_item(
            {"local_date": "2026-12-01", "trigger_time": "19:30", "purpose": "提醒用户看画展"},
            character_id="char_b",
            tz=TZ,
            now_utc=now_utc,
        )
        assert p_a is not None and p_b is not None
        await upsert_user_promises(db, character_id="char_a", new_promises=[p_a], now_utc=now_utc)
        await upsert_user_promises(db, character_id="char_b", new_promises=[p_b], now_utc=now_utc)

        # [STUB: LLM] First call returns string "false" (must NOT cancel); second returns True
        llm_stub = _StubRevisorLLM(
            [
                {"should_revise": False, "revisions": [], "cancel_promises": "false"},
                {"should_revise": False, "revisions": [], "cancel_promises": True},
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)

        res_no_cancel = await svc.revise_from_interaction(
            "char_a",
            "晚上7点我可能会晚点吃",
            reply_content="好呀没关系",
            now=now_dt,
        )
        assert res_no_cancel["skipped_reason"] == "no_revision_needed"
        assert len(await list_pending_user_promises(db, character_id="char_a")) == 1

        res_cancel = await svc.revise_from_interaction(
            "char_a",
            "今晚不用叫我吃晚饭了，我自己定了闹钟",
            reply_content="好的，那我就不发消息打扰你啦",
            now=now_dt,
        )
        assert res_cancel["revised"] is False
        assert res_cancel["skipped_reason"] is None
        assert res_cancel["cancel_promises"] is True
        assert res_cancel["promises"] == []

        assert await list_pending_user_promises(db, character_id="char_a") == []
        pending_b = await list_pending_user_promises(db, character_id="char_b")
        assert len(pending_b) == 1
        assert pending_b[0]["purpose"] == "提醒用户看画展"

        # Verify stored status in system_config is explicitly cancelled_by_user
        raw_cfg = await db.get_config(USER_PROMISES_CONFIG_KEY)
        assert isinstance(raw_cfg, list)
        rec_a = next(item for item in raw_cfg if item["character_id"] == "char_a")
        assert rec_a["status"] == "cancelled_by_user"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. Invalid promise filtering (with warning) & persistence error isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invalid_promises_warn_and_upsert_error_is_isolated(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)

        # [STUB: LLM]
        llm_stub = _StubRevisorLLM(
            [
                # Call 1: mixed invalid + valid promises alongside valid revision
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": "2026-12-01",
                            "hour": 18,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 30,
                            "room_id": "home_kitchen",
                            "activity": "在厨房热汤",
                            "detail_note": "热好汤端上桌",
                            "companion_with": [],
                            "reason": "热汤",
                        }
                    ],
                    "promises": [
                        "PRIVATE_RAW_STRING_88412",
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "16:00",
                            "purpose": "PRIVATE_SECRET_MEDICAL_NOTE_99123",
                            "PRIVATE_DICT_KEY_88891": "PRIVATE_DICT_VAL_111",
                        },
                        {"local_date": "2026-12-01", "trigger_time": "18:30", "purpose": ""},
                        {"local_date": "2026-12-01", "trigger_time": "18:30", "purpose": "汤热好后叫用户喝汤"},
                    ],
                },
                # Call 2: upsert raises error -> schedule revision must still succeed & broadcast
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": "2026-12-01",
                            "hour": 19,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "home_living",
                            "activity": "在客厅听音乐",
                            "detail_note": "",
                            "companion_with": ["user"],
                            "reason": "晚上听音乐",
                        }
                    ],
                    "promises": [
                        {"local_date": "2026-12-01", "trigger_time": "19:00", "purpose": "到点叫用户听音乐"}
                    ],
                },
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)

        with caplog.at_level(logging.WARNING, logger="app.world.schedule_service"):
            res1 = await svc.revise_from_interaction(
                "char_a",
                "18:30 汤热好叫我",
                reply_content="好呀热好叫你",
                channel="phone",
                now=now_dt,
            )

        assert res1["revised"] is True
        assert len(res1["applied"]) == 1
        assert len(res1["promises"]) == 1
        assert res1["promises"][0]["purpose"] == "汤热好后叫用户喝汤"
        warn_msgs = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("non-dict promise" in m and "item_type=str" in m for m in warn_msgs)
        assert any("invalid promise" in m and "field_count=4" in m and "keys=" not in m for m in warn_msgs)
        joined_warns = "\n".join(warn_msgs)
        assert "PRIVATE_RAW_STRING_88412" not in joined_warns
        assert "PRIVATE_SECRET_MEDICAL_NOTE_99123" not in joined_warns
        assert "PRIVATE_DICT_KEY_88891" not in joined_warns
        assert "PRIVATE_DICT_VAL_111" not in joined_warns

        # Now inject a failure into upsert_user_promises [STUB: upsert_user_promises]
        async def _boom(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            raise RuntimeError("PRIVATE_EXCEPTION_DETAIL_77311")

        monkeypatch.setattr(schedule_service_mod, "upsert_user_promises", _boom)
        ws_hub.events.clear()
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="app.world.schedule_service"):
            res2 = await svc.revise_from_interaction(
                "char_a",
                "晚上7点叫我听音乐",
                reply_content="好呀",
                channel="phone",
                now=now_dt,
            )

        assert res2["revised"] is True
        assert len(res2["applied"]) == 1
        assert res2["promises"] == []
        assert any(et == "schedule.updated" for et, _ in ws_hub.events)
        assert any(
            "failed persisting user promises" in r.message and "err_type=RuntimeError" in r.message
            for r in caplog.records
        )
        assert all("PRIVATE_EXCEPTION_DETAIL_77311" not in r.message for r in caplog.records)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 8. P1: Verbal cancel without time words gates on pending promises & Gate 1.5
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_verbal_cancel_without_time_words_gates_on_pending_promise_and_aligns_gate15(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)
        now_utc = now_dt.astimezone(timezone.utc)

        # [STUB: DecisionClient] & [STUB: LLM]
        decision_stub = _StubDecisionClient(
            answers={
                "should_revise_schedule": DecisionAnswer(type="noul", noul=0.92),
                "revision_timing": DecisionAnswer(type="choice", choice="future"),
                "should_revise_outfit": DecisionAnswer(type="noul", noul=0.04),
            },
            trace_id="tr_g15_cancel",
        )
        llm_stub = _StubRevisorLLM(
            [
                {"should_revise": False, "revisions": [], "cancel_promises": True},
                {"should_revise": False, "revisions": [], "cancel_promises": True},
            ]
        )
        svc = ScheduleService(
            db=db,
            settings=settings,
            llm_client=llm_stub,
            ws_hub=ws_hub,
            decision_client=decision_stub,
        )

        # 8a. No pending promise -> "不用叫我了" (no time/place words) is 0ms blocked at Gate 1 (0 LLM / 0 Decision)
        res_empty = await svc.revise_from_interaction(
            "char_a",
            "不用叫我了",
            reply_content="好的呀",
            channel="phone",
            now=now_dt,
        )
        assert res_empty["revised"] is False
        assert res_empty["skipped_reason"] == "no_schedule_intent"
        assert len(decision_stub.calls) == 0
        assert len(llm_stub.calls) == 0

        # Seed pending promises for char_a and char_b
        p_a = normalize_promise_item(
            {"local_date": "2026-12-01", "trigger_time": "19:00", "purpose": "晚饭煮好叫用户下楼"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
        )
        p_b = normalize_promise_item(
            {"local_date": "2026-12-01", "trigger_time": "19:30", "purpose": "提醒用户看画展"},
            character_id="char_b",
            tz=TZ,
            now_utc=now_utc,
        )
        assert p_a is not None and p_b is not None
        await upsert_user_promises(db, character_id="char_a", new_promises=[p_a], now_utc=now_utc)
        await upsert_user_promises(db, character_id="char_b", new_promises=[p_b], now_utc=now_utc)

        # 8b. Pending promise exists -> "不用叫我了" passes Gate 1 (user_promise_cancel),
        #     passes standalone Gate 1.5 with has_pending_promise=True guidance, and cancels via Gate 2
        res_cancel = await svc.revise_from_interaction(
            "char_a",
            "不用叫我了",
            reply_content="好的，那我就不发消息啦",
            channel="phone",
            now=now_dt,
        )
        assert res_cancel["revised"] is False
        assert res_cancel["skipped_reason"] is None
        assert res_cancel["cancel_promises"] is True
        assert res_cancel["promises"] == []

        assert len(decision_stub.calls) == 1
        d_call = decision_stub.calls[0]
        assert "user_promise_cancel" in d_call["state"]
        assert "待履行约定提醒" in d_call["state"]
        q_sched = d_call["questions"]["should_revise_schedule"].instructions
        q_timing = d_call["questions"]["revision_timing"].instructions
        q_criteria = d_call["questions"]["revision_timing"].criteria
        assert "当前存在待履行的提醒约定" in q_sched
        assert "取消/不用再叫" in q_sched
        assert "用户明确拒绝提醒" not in q_sched
        assert "取消/不用再叫" in q_timing
        assert "明确拒绝提醒" not in q_criteria["none"]
        assert "取消或不用再叫既有待履行提醒" in q_criteria["future"]

        assert len(llm_stub.calls) == 1
        assert llm_stub.calls[0]["manifest"]["gate1_trigger"] == "user_promise_cancel"
        assert "cancel_promises=true" in llm_stub.calls[0]["messages"][0]["content"]

        assert await list_pending_user_promises(db, character_id="char_a") == []
        assert len(await list_pending_user_promises(db, character_id="char_b")) == 1

        # 8c. Time-worded cancellation ("今晚不用提醒我了") with pending promise also feeds has_pending_promise=True to Gate 1.5
        p_a2 = normalize_promise_item(
            {"local_date": "2026-12-01", "trigger_time": "21:00", "purpose": "提醒用户喝水"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
        )
        assert p_a2 is not None
        await upsert_user_promises(db, character_id="char_a", new_promises=[p_a2], now_utc=now_utc)

        res_cancel_timed = await svc.revise_from_interaction(
            "char_a",
            "今晚不用提醒我喝水了",
            reply_content="好哒",
            channel="phone",
            now=now_dt,
        )
        assert res_cancel_timed["cancel_promises"] is True
        assert len(decision_stub.calls) == 2
        assert "当前存在待履行的提醒约定" in decision_stub.calls[1]["questions"]["should_revise_schedule"].instructions
        assert await list_pending_user_promises(db, character_id="char_a") == []
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 9. P2: 0ms fallback passes custom user_persona.name (ignoring default pronoun)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fallback_uses_custom_user_persona_name_and_ignores_default_pronoun(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)
        now_iso = utc_now_iso()

        # Set a custom user display name in system_config.user_persona
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES ('user_persona', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (json.dumps({"name": "林小羽", "description": ""}, ensure_ascii=False), now_iso),
            )

        # [STUB: LLM] omits `promises`; first segment mentions custom user name, second continues in same room
        llm_stub = _StubRevisorLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": "2026-12-01",
                            "hour": 17,
                            "timing": "now",
                            "start_minute": 30,
                            "duration_minutes": 30,
                            "room_id": "home_kitchen",
                            "activity": "在厨房准备晚餐",
                            "detail_note": "备菜炖汤，做好后叫林小羽下楼吃饭",
                            "companion_with": [],
                            "reason": "准备晚餐",
                        },
                        {
                            "local_date": "2026-12-01",
                            "hour": 18,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 30,
                            "room_id": "home_kitchen",
                            "activity": "大火收汁装盘",
                            "detail_note": "把热菜摆上餐桌",
                            "companion_with": [],
                            "reason": "继续完成烹饪",
                        },
                    ],
                },
                # Second call under default pronoun user_persona={"name": "你"}:
                # detail_note "给你端一杯热牛奶" must NOT falsely trigger fallback reminder
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": "2026-12-01",
                            "hour": 19,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 30,
                            "room_id": "home_kitchen",
                            "activity": "热牛奶",
                            "detail_note": "给你端一杯热牛奶",
                            "companion_with": [],
                            "reason": "准备热牛奶",
                        }
                    ],
                },
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)

        res_custom = await svc.revise_from_interaction(
            "char_a",
            "晚饭煮好叫我一声",
            reply_content="好我这就去做饭，煮好叫你",
            channel="phone",
            now=now_dt,
        )
        assert res_custom["revised"] is True
        assert len(res_custom["promises"]) == 1
        assert res_custom["promises"][0]["trigger_local_time"] == "18:30"
        assert res_custom["promises"][0]["source"] == "fallback_revision"
        assert "林小羽" in res_custom["promises"][0]["purpose"]

        # Switch user_persona back to generic default "你" -> _load_user_display_name returns ""
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                UPDATE system_config SET value_json = ?, updated_at = ?
                WHERE key = 'user_persona'
                """,
                (json.dumps({"name": "你", "description": ""}, ensure_ascii=False), now_iso),
            )
        assert await svc._load_user_display_name() == ""

        res_default = await svc.revise_from_interaction(
            "char_a",
            "晚上7点热好牛奶叫我",
            reply_content="好呀热好叫你",
            channel="phone",
            now=now_dt,
        )
        assert res_default["revised"] is True
        assert res_default["promises"] == []
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 10. P1-05: Prompt injects pending promise IDs, targeted cancel_promise_ids,
#     and explicit replaces_promise_id rescheduling without double firing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_injects_pending_ids_targeted_cancel_and_explicit_reschedule(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)
        now_utc = now_dt.astimezone(timezone.utc)

        p_med = normalize_promise_item(
            {"local_date": "2026-12-01", "trigger_time": "18:00", "purpose": "提醒用户按时吃药"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
        )
        p_meet = normalize_promise_item(
            {"local_date": "2026-12-01", "trigger_time": "18:10", "purpose": "提醒用户参加线上会议"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
        )
        p_sleep = normalize_promise_item(
            {"local_date": "2026-12-01", "trigger_time": "22:00", "purpose": "提醒用户早点休息"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
        )
        assert p_med is not None and p_meet is not None and p_sleep is not None
        saved_seed = await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[p_med, p_meet, p_sleep],
            now_utc=now_utc,
        )
        assert len(saved_seed) == 3
        med_id = next(p["id"] for p in saved_seed if "吃药" in p["purpose"])
        meet_id = next(p["id"] for p in saved_seed if "会议" in p["purpose"])
        sleep_id = next(p["id"] for p in saved_seed if "休息" in p["purpose"])

        # [STUB: LLM]
        # Call 1: targeted cancel of only med_id (should_revise=false, cancel_promises=false)
        # Call 2: explicit reschedule of meet_id from 18:10 -> 20:00 via replaces_promise_id
        llm_stub = _StubRevisorLLM(
            [
                {
                    "should_revise": False,
                    "revisions": [],
                    "cancel_promise_ids": [med_id],
                    "cancel_promises": False,
                },
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "20:00",
                            "purpose": "发消息提醒用户参加晚间线上会议",
                            "target_room_id": "",
                            "replaces_promise_id": meet_id,
                        }
                    ],
                },
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)

        # 10a. Targeted cancel without time words -> passes Gate 1 via pending cancel probe,
        #      injects all existing pending promise IDs into user_prompt, cancels ONLY med_id
        res_cancel_one = await svc.revise_from_interaction(
            "char_a",
            "不用提醒我吃药了",
            reply_content="好的，吃药那个我取消掉，其他的还帮你记着",
            channel="phone",
            now=now_dt,
        )
        assert res_cancel_one["revised"] is False
        assert res_cancel_one["skipped_reason"] is None
        assert res_cancel_one["cancel_promises"] is True
        assert res_cancel_one["cancel_promise_ids"] == [med_id]
        assert res_cancel_one["promises"] == []

        sys_prompt = llm_stub.calls[0]["system_prompt"]
        user_prompt_1 = llm_stub.calls[0]["messages"][0]["content"]
        assert '"replaces_promise_id"' in sys_prompt
        assert '"cancel_promise_ids"' in sys_prompt
        assert f"promise_id={med_id}" in user_prompt_1
        assert f"promise_id={meet_id}" in user_prompt_1
        assert f"promise_id={sleep_id}" in user_prompt_1

        pending_after_cancel = await list_pending_user_promises(db, character_id="char_a")
        assert {p["id"] for p in pending_after_cancel} == {meet_id, sleep_id}

        # 10b. Explicit cross-hour reschedule (18:10 -> 20:00) via replaces_promise_id
        res_resched = await svc.revise_from_interaction(
            "char_a",
            "把开会提醒改到晚上8点吧",
            reply_content="好的，20:00我再提醒你开会",
            channel="phone",
            now=now_dt,
        )
        assert res_resched["revised"] is False
        assert res_resched["skipped_reason"] is None
        assert len(res_resched["promises"]) == 1
        new_meet_id = res_resched["promises"][0]["id"]
        assert res_resched["promises"][0]["trigger_local_time"] == "20:00"

        pending_after_resched = await list_pending_user_promises(db, character_id="char_a")
        assert {p["id"] for p in pending_after_resched} == {new_meet_id, sleep_id}
        assert [p["trigger_local_time"] for p in pending_after_resched] == ["20:00", "22:00"]

        # Verify old records transitioned cleanly in system_config
        raw_cfg = await db.get_config(USER_PROMISES_CONFIG_KEY)
        assert isinstance(raw_cfg, list)
        by_id = {item["id"]: item for item in raw_cfg}
        assert by_id[med_id]["status"] == "cancelled_by_user"
        assert by_id[meet_id]["status"] == "superseded"
        assert by_id[sleep_id]["status"] == "pending"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 11. P1-04: Immediate <move> tag does NOT swallow verbal cancel or reschedule
#     when character has pending promises (real TurnOrchestrator.send_turn)
# ---------------------------------------------------------------------------


class _StubStreamingChatLLM:
    """Explicit [STUB: ChatLLM] streaming queued replies (with optional <move> tags)."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.call_count = 0

    async def stream_chat(self, **_kwargs: Any) -> Any:
        self.call_count += 1
        text = self._replies.pop(0) if self._replies else "好呀"
        yield LLMStreamChunk(kind="content", delta=text)
        yield LLMStreamChunk(
            kind="done",
            result=LLMResult(
                content=text,
                thought_content="",
                raw_reasoning="",
                trace_id=f"tr_chat_stub_{self.call_count}",
                provider_id="stub_chat",
                model_id="stub-chat",
            ),
        )


@pytest.mark.asyncio
async def test_move_tag_keeps_schedule_revisor_on_verbal_cancel_and_reschedule_when_pending(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(
        tmp_path,
        char_a_room="home_living",
        user_room="home_my_bedroom",
    )
    try:
        # Place character in home_living with a full schedule for today's wall-clock local date
        # so real apply_immediate_chat_move succeeds cleanly.
        now_local = datetime.now(TZ)
        today_str = now_local.strftime("%Y-%m-%d")
        now_utc = now_local.astimezone(timezone.utc)
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute("DELETE FROM schedule_slots WHERE character_id = 'char_a'")
            for h in range(24):
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', ?, ?, 0, 60, 'home_living', ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                    """,
                    (today_str, h, f"{h}点日常", now_iso),
                )

        # Ensure instant move without walk timer delay in this unit test
        await db.set_config("transit_walk_seconds_per_hop", 0.0)

        revisor_llm = _StubRevisorLLM(
            [
                {"should_revise": False, "revisions": [], "cancel_promises": True},
                {"should_revise": False, "revisions": []},
            ]
        )
        sched_svc = ScheduleService(db=db, settings=settings, llm_client=revisor_llm, ws_hub=ws_hub)

        revisor_calls: list[dict[str, Any]] = []
        orig_revise = sched_svc.revise_from_interaction

        async def _spy_revise(char_id: str, user_text: str, **kwargs: Any) -> dict[str, Any]:
            revisor_calls.append({"char_id": char_id, "user_text": user_text, "kwargs": kwargs})
            return await orig_revise(char_id, user_text, **kwargs)

        sched_svc.revise_from_interaction = _spy_revise  # type: ignore[method-assign]

        timeline = TimelineService(db=db, settings=settings)
        composer = PromptComposer(db=db, settings=settings, timeline_service=timeline)
        chat_llm = _StubStreamingChatLLM(
            [
                "好，我这就去厨房 <move to=\"home_kitchen\"/>",
                "好，我先去厨房 <move to=\"home_kitchen\"/>",
                "好，我这就去厨房，提醒帮你改一下 <move to=\"home_kitchen\"/>",
            ]
        )
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=chat_llm,
            prompt_composer=composer,
            timeline_service=timeline,
            schedule_service=sched_svc,
            ws_hub=ws_hub,
        )

        # 11a. No pending promise + immediate <move> + verbal cancel -> schedule_revisor IS skipped
        async for _evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="不用叫我了，你先去厨房吧",
        ):
            pass
        await orch.flush_post_turn_tasks()
        st_after_a = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_after_a is not None and st_after_a["room_id"] == "home_kitchen"
        assert len(revisor_calls) == 0

        # Reset char_a back to home_living and seed a pending promise in the future
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        future_local = now_local.replace(second=0, microsecond=0)
        from datetime import timedelta

        future_dt = future_local + timedelta(hours=2)
        p_pending = normalize_promise_item(
            {
                "local_date": future_dt.strftime("%Y-%m-%d"),
                "trigger_time": future_dt.strftime("%H:%M"),
                "purpose": "做好晚饭发消息叫用户",
            },
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
        )
        assert p_pending is not None
        await upsert_user_promises(db, character_id="char_a", new_promises=[p_pending], now_utc=now_utc)
        assert len(await list_pending_user_promises(db, character_id="char_a")) == 1

        # 11b. Pending promise exists + immediate <move> + verbal cancel -> schedule_revisor NOT skipped,
        #      runs and cancels pending promise!
        async for _evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="不用叫我了，你先去厨房吧",
        ):
            pass
        await orch.flush_post_turn_tasks()
        st_after_b = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_after_b is not None and st_after_b["room_id"] == "home_kitchen"
        assert len(revisor_calls) == 1
        assert await list_pending_user_promises(db, character_id="char_a") == []

        # 11c. Pending promise exists + immediate <move> + verbal reschedule cue -> NOT skipped
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        p_pending2 = normalize_promise_item(
            {
                "local_date": future_dt.strftime("%Y-%m-%d"),
                "trigger_time": future_dt.strftime("%H:%M"),
                "purpose": "到点提醒用户吃药",
            },
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
        )
        assert p_pending2 is not None
        await upsert_user_promises(db, character_id="char_a", new_promises=[p_pending2], now_utc=now_utc)

        # Gate 1 candidate helper also allows reschedule cue ONLY when pending promise exists
        cands_with_pending = await orch._detect_schedule_gate1_candidates(
            specs=[{"char_id": "char_a", "user_text": "把提醒延后一下", "reply_content": "好的"}],
            channel="phone",
        )
        assert cands_with_pending == ["char_a"]
        cands_without_pending = await orch._detect_schedule_gate1_candidates(
            specs=[{"char_id": "char_b", "user_text": "把提醒延后一下", "reply_content": "好的"}],
            channel="phone",
        )
        assert cands_without_pending == []

        async for _evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="把提醒延后一下，你先去厨房吧",
        ):
            pass
        await orch.flush_post_turn_tasks()
        st_after_c = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_after_c is not None and st_after_c["room_id"] == "home_kitchen"
        assert len(revisor_calls) == 2
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 12. Round 3 P1-E: <move> + topic-scoped cancel & relative reschedule cues
#     preserve schedule_revisor and complete targeted cancel/reschedule
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_move_tag_with_topic_cancel_and_relative_reschedule_keeps_revisor(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(
        tmp_path,
        char_a_room="home_living",
        user_room="home_my_bedroom",
    )
    try:
        from datetime import timedelta

        now_local = datetime.now(TZ)
        today_str = now_local.strftime("%Y-%m-%d")
        now_utc = now_local.astimezone(timezone.utc)
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute("DELETE FROM schedule_slots WHERE character_id = 'char_a'")
            for h in range(24):
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', ?, ?, 0, 60, 'home_living', ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                    """,
                    (today_str, h, f"{h}点日常", now_iso),
                )
        await db.set_config("transit_walk_seconds_per_hop", 0.0)

        t1 = (now_local.replace(second=0, microsecond=0) + timedelta(hours=1))
        t2 = (now_local.replace(second=0, microsecond=0) + timedelta(hours=2))
        t3 = (now_local.replace(second=0, microsecond=0) + timedelta(hours=3))
        p_med = normalize_promise_item(
            {"local_date": t1.strftime("%Y-%m-%d"), "trigger_time": t1.strftime("%H:%M"), "purpose": "提醒用户吃药"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
        )
        p_meet = normalize_promise_item(
            {"local_date": t2.strftime("%Y-%m-%d"), "trigger_time": t2.strftime("%H:%M"), "purpose": "提醒用户开会"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
        )
        assert p_med is not None and p_meet is not None
        seeded = await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[p_med, p_meet],
            now_utc=now_utc,
        )
        med_id = next(p["id"] for p in seeded if "吃药" in p["purpose"])
        meet_id = next(p["id"] for p in seeded if "开会" in p["purpose"])

        # [STUB: LLM]
        # 1) Targeted cancel of med_id ("取消吃药的提醒，你先去厨房吧")
        # 2) Targeted cancel of meet_id ("取消开会提醒，你先去厨房吧")
        # 3) Reschedule of newly seeded promise ("把之前那个提醒往后挪一挪，你先去厨房吧")
        revisor_llm = _StubRevisorLLM(
            [
                {"should_revise": False, "revisions": [], "cancel_promise_ids": [med_id], "cancel_promises": False},
                {"should_revise": False, "revisions": [], "cancel_promise_ids": [meet_id], "cancel_promises": False},
                {"should_revise": False, "revisions": []},
            ]
        )
        sched_svc = ScheduleService(db=db, settings=settings, llm_client=revisor_llm, ws_hub=ws_hub)

        revisor_calls: list[dict[str, Any]] = []
        orig_revise = sched_svc.revise_from_interaction

        async def _spy_revise(char_id: str, user_text: str, **kwargs: Any) -> dict[str, Any]:
            revisor_calls.append({"char_id": char_id, "user_text": user_text, "kwargs": kwargs})
            return await orig_revise(char_id, user_text, **kwargs)

        sched_svc.revise_from_interaction = _spy_revise  # type: ignore[method-assign]

        timeline = TimelineService(db=db, settings=settings)
        composer = PromptComposer(db=db, settings=settings, timeline_service=timeline)
        chat_llm = _StubStreamingChatLLM(
            [
                "好，吃药那个取消了，我这就去厨房 <move to=\"home_kitchen\"/>",
                "好，开会提醒也取消，我先去厨房 <move to=\"home_kitchen\"/>",
                "好，晚点帮你挪一下提醒，我先去厨房 <move to=\"home_kitchen\"/>",
            ]
        )
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=chat_llm,
            prompt_composer=composer,
            timeline_service=timeline,
            schedule_service=sched_svc,
            ws_hub=ws_hub,
        )

        # 12a. "取消吃药的提醒，你先去厨房吧" -> <move> applied AND schedule_revisor targeted-cancels med_id only
        async for _evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="取消吃药的提醒，你先去厨房吧",
        ):
            pass
        await orch.flush_post_turn_tasks()
        assert len(revisor_calls) == 1
        pending_after_1 = await list_pending_user_promises(db, character_id="char_a")
        assert [p["id"] for p in pending_after_1] == [meet_id]

        # 12b. "取消开会提醒，你先去厨房吧" -> <move> applied AND schedule_revisor targeted-cancels meet_id
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        async for _evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="取消开会提醒，你先去厨房吧",
        ):
            pass
        await orch.flush_post_turn_tasks()
        assert len(revisor_calls) == 2
        assert await list_pending_user_promises(db, character_id="char_a") == []

        # 12c. "把之前那个提醒往后挪一挪，你先去厨房吧" -> <move> applied AND schedule_revisor kept
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        p_drink = normalize_promise_item(
            {"local_date": t3.strftime("%Y-%m-%d"), "trigger_time": t3.strftime("%H:%M"), "purpose": "提醒用户喝水"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
        )
        assert p_drink is not None
        await upsert_user_promises(db, character_id="char_a", new_promises=[p_drink], now_utc=now_utc)

        async for _evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="把之前那个提醒往后挪一挪，你先去厨房吧",
        ):
            pass
        await orch.flush_post_turn_tasks()
        assert len(revisor_calls) == 3

        # 12d. P1-J: turn_orchestrator bundle exception log must NEVER leak raw exception message
        from app.world import promise_service as promise_service_mod

        async def _boom_pending(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            raise RuntimeError("PRIVATE_ORCH_PENDING_ERR_66102")

        monkeypatch.setattr(promise_service_mod, "list_pending_user_promises", _boom_pending)
        orch.decision_client = _StubDecisionClient(
            answers={
                "sched_rev_0": DecisionAnswer(type="noul", noul=0.1),
                "sched_timing_0": DecisionAnswer(type="choice", choice="none"),
                "sched_outfit_0": DecisionAnswer(type="noul", noul=0.1),
            }
        )
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="app.chat.turn_orchestrator"):
            bundle_task = orch._schedule_room_post_turn_bundle(
                room_key="phone:dm:char_a",
                room_char_ids=["char_a"],
                outcomes=[
                    {
                        "character_id": "char_a",
                        "character_name": "林晚",
                        "content": "好的",
                        "post_turn_spec": {
                            "char_id": "char_a",
                            "room_key": "phone:dm:char_a",
                            "user_text": "明天提醒我喝水",
                            "trigger_message_id": None,
                            "reply_message_id": None,
                            "expected_epoch": 1,
                            "manifest": {},
                            "is_followup": False,
                            "channel": "phone",
                            "reply_content": "好的",
                            "voice_plan": None,
                            "skip_schedule_revisor": False,
                        },
                    }
                ],
                channel="phone",
                allow_auto_image=False,
            )
            if bundle_task is not None:
                await bundle_task
        debug_msgs = [r.message for r in caplog.records if "pending_promise_char_ids" in r.message]
        assert any("err_type=RuntimeError" in m for m in debug_msgs)
        assert all("PRIVATE_ORCH_PENDING_ERR_66102" not in r.message for r in caplog.records)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 13. Round 3 P1-G: Independent same-domain reminders coexist (allow_topic_reschedule=False)
#     while explicit reschedule dialogue enables topic dedupe (allow_topic_reschedule=True)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_independent_same_domain_reminders_coexist_while_reschedule_dedupes(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)

        # [STUB: LLM]
        # 1) Add 18:00 吃药
        # 2) Add independent 22:00 吃药 (no reschedule cue -> allow_topic_reschedule=False -> MUST coexist!)
        # 3) Add 18:30 项目组会议
        # 4) Add independent 21:00 家长会议 (MUST coexist!)
        # 5) Reschedule 项目组会议 to 19:30 WITHOUT replaces_promise_id (reschedule cue -> allow_topic_reschedule=True -> supersedes 18:30 项目组会议 ONLY!)
        llm_stub = _StubRevisorLLM(
            [
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {"local_date": "2026-12-01", "trigger_time": "18:00", "purpose": "提醒用户按时吃药"}
                    ],
                },
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {"local_date": "2026-12-01", "trigger_time": "22:00", "purpose": "提醒用户睡前吃药"}
                    ],
                },
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {"local_date": "2026-12-01", "trigger_time": "18:30", "purpose": "提醒用户参加项目组会议"}
                    ],
                },
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {"local_date": "2026-12-01", "trigger_time": "21:00", "purpose": "提醒用户参加家长会议"}
                    ],
                },
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {"local_date": "2026-12-01", "trigger_time": "19:30", "purpose": "提醒用户参加项目组会议"}
                    ],
                },
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)

        await svc.revise_from_interaction(
            "char_a",
            "晚上6点提醒我吃药",
            reply_content="好呀，18:00提醒你吃药",
            channel="phone",
            now=now_dt,
        )
        await svc.revise_from_interaction(
            "char_a",
            "晚上10点再提醒我吃药",
            reply_content="好呀，22:00也提醒你吃药",
            channel="phone",
            now=now_dt,
        )
        pending_med = await list_pending_user_promises(db, character_id="char_a")
        assert [p["trigger_local_time"] for p in pending_med] == ["18:00", "22:00"]

        await svc.revise_from_interaction(
            "char_a",
            "18:30提醒我参加项目组会议",
            reply_content="好的",
            channel="phone",
            now=now_dt,
        )
        await svc.revise_from_interaction(
            "char_a",
            "晚上9点提醒我参加家长会议",
            reply_content="好的",
            channel="phone",
            now=now_dt,
        )
        pending_four = await list_pending_user_promises(db, character_id="char_a")
        assert [p["trigger_local_time"] for p in pending_four] == ["18:00", "18:30", "21:00", "22:00"]

        # Reschedule 项目组会议 18:30 -> 19:30 without replaces_promise_id:
        # allow_topic_reschedule=True deduplicates 18:30 项目组会议 while keeping 家长会议 & both 吃药 reminders
        await svc.revise_from_interaction(
            "char_a",
            "把项目组会议的提醒改到19点30吧",
            reply_content="好，项目组会议改到19:30提醒你",
            channel="phone",
            now=now_dt,
        )
        pending_final = await list_pending_user_promises(db, character_id="char_a")
        assert [(p["trigger_local_time"], p["purpose"]) for p in pending_final] == [
            ("18:00", "提醒用户按时吃药"),
            ("19:30", "提醒用户参加项目组会议"),
            ("21:00", "提醒用户参加家长会议"),
            ("22:00", "提醒用户睡前吃药"),
        ]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 14. Round 4: Late cancel_promises=true never deletes newer mid-flight promise
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_late_cancel_promises_does_not_delete_newer_promise_created_mid_flight(
    tmp_path: Path,
) -> None:
    import asyncio

    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)
        now_utc = now_dt.astimezone(timezone.utc)

        # Seed timeline messages and an initial pending promise (msg 401)
        await _seed_timeline_message(
            db,
            msg_id=401,
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            content="晚上7点叫我吃晚饭",
        )
        await _seed_timeline_message(
            db,
            msg_id=402,
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            content="不用叫我了",
        )
        await _seed_timeline_message(
            db,
            msg_id=405,
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            content="20点30提醒我吃药",
        )

        p_old = normalize_promise_item(
            {"local_date": "2026-12-01", "trigger_time": "19:00", "purpose": "叫用户吃晚饭"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
            source_message_id=401,
        )
        assert p_old is not None
        saved_old = await upsert_user_promises(db, character_id="char_a", new_promises=[p_old], now_utc=now_utc)
        old_id = saved_old[0]["id"]

        old_llm_entered = asyncio.Event()
        release_old_llm = asyncio.Event()

        class _GatedCancelLLM:
            """[STUB: LLM] Pauses the older cancel turn until the newer turn commits a fresh promise."""

            async def complete(self, **_kwargs: Any) -> LLMResult:
                old_llm_entered.set()
                await asyncio.wait_for(release_old_llm.wait(), timeout=5.0)
                return LLMResult(
                    content=json.dumps(
                        {"should_revise": False, "revisions": [], "cancel_promises": True},
                        ensure_ascii=False,
                    ),
                    thought_content="",
                    raw_reasoning="",
                    trace_id="tr_late_cancel",
                )

        svc_old = ScheduleService(db=db, settings=settings, llm_client=_GatedCancelLLM(), ws_hub=ws_hub)
        svc_new = ScheduleService(
            db=db,
            settings=settings,
            llm_client=_StubRevisorLLM(
                [
                    {
                        "should_revise": False,
                        "revisions": [],
                        "promises": [
                            {"local_date": "2026-12-01", "trigger_time": "20:30", "purpose": "提醒用户按时吃药"}
                        ],
                    }
                ]
            ),
            ws_hub=ws_hub,
        )

        # Start older turn (msg 402) which snapshots baseline_pending_promise_ids={old_id}
        late_task = asyncio.create_task(
            svc_old.revise_from_interaction(
                "char_a",
                "不用叫我了",
                reply_content="好的",
                trigger_message_id=402,
                channel="phone",
                now=now_dt,
            )
        )
        await asyncio.wait_for(old_llm_entered.wait(), timeout=5.0)

        # While older turn is in flight, newer turn (msg 405) creates a fresh promise
        res_new = await svc_new.revise_from_interaction(
            "char_a",
            "20点30提醒我吃药",
            reply_content="好的，20:30准时提醒你吃药",
            trigger_message_id=405,
            channel="phone",
            now=now_dt,
        )
        assert len(res_new["promises"]) == 1
        new_id = res_new["promises"][0]["id"]

        # Release older turn -> cancels ONLY old_id, must NEVER delete new_id!
        release_old_llm.set()
        res_old = await asyncio.wait_for(late_task, timeout=5.0)
        assert res_old["cancel_promises"] is True

        pending = await list_pending_user_promises(db, character_id="char_a")
        assert [p["id"] for p in pending] == [new_id]
        assert pending[0]["trigger_local_time"] == "20:30"

        raw_cfg = await db.get_config(USER_PROMISES_CONFIG_KEY)
        assert isinstance(raw_cfg, list)
        by_id = {item["id"]: item for item in raw_cfg}
        assert by_id[old_id]["status"] == "cancelled_by_user"
        assert by_id[new_id]["status"] == "pending"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 15. Round 4: LLM hallucinated third-party promises are rejected
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_hallucinated_third_party_promises_are_rejected(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)
        llm_stub = _StubRevisorLLM(
            [
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {"local_date": "2026-12-01", "trigger_time": "19:00", "purpose": "小王明天提醒用户吃药"},
                        {"local_date": "2026-12-01", "trigger_time": "19:30", "purpose": "由同事提醒用户吃药"},
                        {"local_date": "2026-12-01", "trigger_time": "20:00", "purpose": "提醒用户按时喝水"},
                    ],
                }
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)

        with caplog.at_level(logging.WARNING, logger="app.world.schedule_service"):
            res = await svc.revise_from_interaction(
                "char_a",
                "晚上8点提醒我喝水",
                reply_content="好呀，晚上8点提醒你喝水",
                channel="phone",
                now=now_dt,
            )

        assert len(res["promises"]) == 1
        assert res["promises"][0]["purpose"] == "提醒用户按时喝水"
        pending = await list_pending_user_promises(db, character_id="char_a")
        assert [p["purpose"] for p in pending] == ["提醒用户按时喝水"]
        assert all("小王" not in r.message and "同事" not in r.message for r in caplog.records)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 16. Round 4: Revisor parse/fallback error logs never leak private sentinels
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_revisor_parse_and_fallback_failure_logs_never_leak_private_sentinels(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)

        class _MalformedRawLLM:
            """[STUB: LLM] Returns truncated JSON containing private reminder sentinels."""

            def __init__(self, raw_outputs: list[str]) -> None:
                self._outputs = list(raw_outputs)
                self.calls = 0

            async def complete(self, **_kwargs: Any) -> LLMResult:
                self.calls += 1
                raw = self._outputs.pop(0)
                return LLMResult(
                    content=raw,
                    thought_content="",
                    raw_reasoning="",
                    trace_id=f"tr_bad_raw_{self.calls}",
                )

        class _RaisingLLM:
            """[STUB: LLM] Raises exceptions whose messages contain private sentinels."""

            async def complete(self, **_kwargs: Any) -> LLMResult:
                raise RuntimeError("PRIVATE_EXC_SENTINEL_3347_SECRET")

        # 16a. Truncated JSON on primary + malformed raw text on utility_default fallback
        malformed_llm = _MalformedRawLLM(
            [
                '{"should_revise": false, "promises": [{"purpose": "PRIVATE_REVISOR_RAW_SENTINEL_1125"',
                'broken fallback output PRIVATE_FALLBACK_RAW_SENTINEL_2236',
            ]
        )
        svc_raw = ScheduleService(db=db, settings=settings, llm_client=malformed_llm, ws_hub=ws_hub)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.world.schedule_service"):
            res_raw = await svc_raw.revise_from_interaction(
                "char_a",
                "晚上8点提醒我吃药",
                reply_content="好的",
                channel="phone",
                now=now_dt,
            )

        assert res_raw["revised"] is False
        assert res_raw["skipped_reason"] == "llm_error"
        assert malformed_llm.calls == 2
        joined_logs = "\n".join(r.message for r in caplog.records)
        assert "err_type=ValueError" in joined_logs
        assert "raw_len=" in joined_logs
        assert "raw_preview=" not in joined_logs
        assert "PRIVATE_REVISOR_RAW_SENTINEL_1125" not in joined_logs
        assert "PRIVATE_FALLBACK_RAW_SENTINEL_2236" not in joined_logs
        assert "PRIVATE_REVISOR_RAW_SENTINEL_1125" not in str(res_raw.get("error") or "")

        # 16b. Raised exception with private message on primary + fallback
        svc_exc = ScheduleService(db=db, settings=settings, llm_client=_RaisingLLM(), ws_hub=ws_hub)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.world.schedule_service"):
            res_exc = await svc_exc.revise_from_interaction(
                "char_a",
                "晚上8点提醒我吃药",
                reply_content="好的",
                channel="phone",
                now=now_dt,
            )

        assert res_exc["skipped_reason"] == "llm_error"
        assert res_exc["error"] == "RuntimeError"
        joined_exc_logs = "\n".join(r.message for r in caplog.records)
        assert "err_type=RuntimeError" in joined_exc_logs
        assert "PRIVATE_EXC_SENTINEL_3347_SECRET" not in joined_exc_logs
        assert "PRIVATE_EXC_SENTINEL_3347_SECRET" not in str(res_exc.get("error") or "")
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 17. Round 5 (P1-01): Late turn 101 (cancel_promises=true + new 11:00 med)
#     arriving after turn 102 (11:10 med) cancels 99, keeps 102, drops 101
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_late_turn_cancel_plus_new_promise_preserves_newer_turn_and_drops_stale(
    tmp_path: Path,
) -> None:
    import asyncio

    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 10, 30, tzinfo=TZ)
        now_utc = now_dt.astimezone(timezone.utc)

        for mid, text in (
            (99, "10点50提醒我吃药"),
            (101, "取消旧提醒，改成11点提醒我吃药"),
            (102, "改到11点10分提醒我吃药"),
        ):
            await _seed_timeline_message(
                db,
                msg_id=mid,
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="user",
                sender_id="user",
                content=text,
            )

        p99 = normalize_promise_item(
            {"local_date": "2026-12-01", "trigger_time": "10:50", "purpose": "提醒用户按时吃药"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
            source_message_id=99,
        )
        assert p99 is not None
        saved_99 = await upsert_user_promises(db, character_id="char_a", new_promises=[p99], now_utc=now_utc)
        id_99 = saved_99[0]["id"]

        turn101_in_llm = asyncio.Event()
        release_turn101 = asyncio.Event()

        class _GatedTurn101LLM:
            """[STUB: LLM] Pauses turn 101 (cancel_promises=true + 11:00 med) until turn 102 commits."""

            async def complete(self, **_kwargs: Any) -> LLMResult:
                turn101_in_llm.set()
                await asyncio.wait_for(release_turn101.wait(), timeout=5.0)
                return LLMResult(
                    content=json.dumps(
                        {
                            "should_revise": False,
                            "revisions": [],
                            "cancel_promises": True,
                            "promises": [
                                {
                                    "local_date": "2026-12-01",
                                    "trigger_time": "11:00",
                                    "purpose": "提醒用户吃药",
                                }
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    thought_content="",
                    raw_reasoning="",
                    trace_id="tr_late_101",
                )

        svc_101 = ScheduleService(db=db, settings=settings, llm_client=_GatedTurn101LLM(), ws_hub=ws_hub)
        svc_102 = ScheduleService(
            db=db,
            settings=settings,
            llm_client=_StubRevisorLLM(
                [
                    {
                        "should_revise": False,
                        "revisions": [],
                        "promises": [
                            {
                                "local_date": "2026-12-01",
                                "trigger_time": "11:10",
                                "purpose": "提醒用户吃药",
                            }
                        ],
                    }
                ]
            ),
            ws_hub=ws_hub,
        )

        # Turn 101 starts first (snapshots baseline={id_99})
        task_101 = asyncio.create_task(
            svc_101.revise_from_interaction(
                "char_a",
                "取消旧提醒，改成11点提醒我吃药",
                reply_content="好的，11点提醒你吃药",
                trigger_message_id=101,
                channel="phone",
                now=now_dt,
            )
        )
        await asyncio.wait_for(turn101_in_llm.wait(), timeout=5.0)

        # Turn 102 completes before turn 101 returns -> creates newer 11:10 med reminder
        res_102 = await svc_102.revise_from_interaction(
            "char_a",
            "改到11点10分提醒我吃药",
            reply_content="好的，改成11:10提醒你吃药",
            trigger_message_id=102,
            channel="phone",
            now=now_dt,
        )
        assert len(res_102["promises"]) == 1
        id_102 = res_102["promises"][0]["id"]

        # Release stale turn 101 -> cancels 99, preserves 102 pending, drops stale 101 11:00 item
        release_turn101.set()
        res_101 = await asyncio.wait_for(task_101, timeout=5.0)
        assert res_101["promises"] == []

        pending = await list_pending_user_promises(db, character_id="char_a")
        assert [p["id"] for p in pending] == [id_102]
        assert pending[0]["trigger_local_time"] == "11:10"

        raw_cfg = await db.get_config(USER_PROMISES_CONFIG_KEY)
        assert isinstance(raw_cfg, list)
        by_id = {item["id"]: item for item in raw_cfg}
        assert by_id[id_99]["status"] in ("cancelled_by_user", "superseded")
        assert by_id[id_102]["status"] == "pending"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 18. Round 5 (P1-03): Short refusal echo, malformed revisions, and invalid
#     replaces_promise_id NEVER leak PRIVACY_CANARY_1632 into logs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_short_refusal_echo_malformed_revisions_and_invalid_replaces_id_zero_canary_leak(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)
        canary = "PRIVACY_CANARY_1632"

        class _EchoRefusalLLM:
            """[STUB: LLM] Returns a short moderation refusal that echoes user text."""

            async def complete(self, **_kwargs: Any) -> LLMResult:
                return LLMResult(
                    content=f"无法响应此请求：请提醒我取药 {canary}",
                    thought_content="",
                    raw_reasoning="",
                    trace_id="tr_echo_refusal",
                )

        svc_ref = ScheduleService(db=db, settings=settings, llm_client=_EchoRefusalLLM(), ws_hub=ws_hub)
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="app.world"):
            res_ref = await svc_ref.revise_from_interaction(
                "char_a",
                "晚上8点提醒我取药",
                reply_content="好的",
                channel="phone",
                now=now_dt,
            )
        assert res_ref["skipped_reason"] == "llm_error"
        all_ref_logs = "\n".join(r.message for r in caplog.records)
        assert "refusal=True" in all_ref_logs
        assert "raw_preview=" not in all_ref_logs
        assert canary not in all_ref_logs

        # Malformed revisions + invalid replaces_promise_id containing canary
        svc_bad = ScheduleService(
            db=db,
            settings=settings,
            llm_client=_StubRevisorLLM(
                [
                    {
                        "should_revise": True,
                        "revisions": [
                            f"malformed_str_{canary}",
                            {"local_date": f"bad_date_{canary}", "hour": 18, "room_id": "home_living"},
                            {"local_date": "2026-12-01", "hour": f"bad_hour_{canary}", "room_id": "home_living"},
                            {
                                "local_date": "2026-12-01",
                                "hour": 18,
                                "timing": "scheduled",
                                "start_minute": "7",
                                "duration_minutes": "20",
                                "room_id": "home_living",
                                "activity": "在客厅看书",
                            },
                            {
                                "local_date": "2026-12-01",
                                "hour": 19,
                                "timing": "scheduled",
                                "start_minute": f"bad_sm_{canary}",
                                "duration_minutes": f"bad_dm_{canary}",
                                "room_id": "home_living",
                                "activity": "在客厅听歌",
                            },
                        ],
                        "promises": [
                            {
                                "local_date": "2026-12-01",
                                "trigger_time": "19:00",
                                "purpose": "提醒用户按时喝水",
                                "replaces_promise_id": canary,
                            }
                        ],
                    }
                ]
            ),
            ws_hub=ws_hub,
        )
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="app.world"):
            await svc_bad.revise_from_interaction(
                "char_a",
                "晚上7点提醒我喝水",
                reply_content="好的",
                channel="phone",
                now=now_dt,
            )

        all_bad_logs = "\n".join(r.message for r in caplog.records)
        assert "item_type=str" in all_bad_logs
        assert "date_len=" in all_bad_logs
        assert "hour_type=str" in all_bad_logs
        assert "sm_type=str" in all_bad_logs
        assert canary not in all_bad_logs
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 19. Codex Final Sign-off (P1-01): Turn 102 commits first (11:10 med);
#     delayed Turn 101 neither sees 102 in prompt nor supersedes 102 even with
#     explicit replaces_promise_id=102_id
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delayed_turn101_filters_newer_turn102_from_prompt_and_cannot_replace_it(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 10, 30, tzinfo=TZ)
        now_utc = now_dt.astimezone(timezone.utc)

        for mid, text in (
            (99, "10点50提醒我吃药"),
            (101, "11点提醒我吃药"),
            (102, "11点10分提醒我吃药"),
        ):
            await _seed_timeline_message(
                db,
                msg_id=mid,
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="user",
                sender_id="user",
                content=text,
            )

        # Seed older turn 99 reminder
        p99 = normalize_promise_item(
            {"local_date": "2026-12-01", "trigger_time": "10:50", "purpose": "提醒用户按时吃药"},
            character_id="char_a",
            tz=TZ,
            now_utc=now_utc,
            source_message_id=99,
        )
        assert p99 is not None
        saved_99 = await upsert_user_promises(db, character_id="char_a", new_promises=[p99], now_utc=now_utc)
        id_99 = saved_99[0]["id"]

        # Turn 102 executes and commits FIRST (11:10 med)
        svc_102 = ScheduleService(
            db=db,
            settings=settings,
            llm_client=_StubRevisorLLM(
                [
                    {
                        "should_revise": False,
                        "revisions": [],
                        "promises": [
                            {
                                "local_date": "2026-12-01",
                                "trigger_time": "11:10",
                                "purpose": "提醒用户吃药",
                                "replaces_promise_id": id_99,
                            }
                        ],
                    }
                ]
            ),
            ws_hub=ws_hub,
        )
        res_102 = await svc_102.revise_from_interaction(
            "char_a",
            "把提醒改到11点10分提醒我吃药",
            reply_content="好的，11:10提醒你吃药",
            trigger_message_id=102,
            channel="phone",
            now=now_dt,
        )
        assert len(res_102["promises"]) == 1
        id_102 = res_102["promises"][0]["id"]

        # Delayed turn 101 enters revisor AFTER turn 102 committed,
        # and stub LLM aggressively tries to return replaces_promise_id=id_102!
        stub_101 = _StubRevisorLLM(
            [
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "11:00",
                            "purpose": "提醒用户吃药",
                            "replaces_promise_id": id_102,
                        }
                    ],
                }
            ]
        )
        svc_101 = ScheduleService(db=db, settings=settings, llm_client=stub_101, ws_hub=ws_hub)
        res_101 = await svc_101.revise_from_interaction(
            "char_a",
            "11点提醒我吃药",
            reply_content="好的，11:00提醒你吃药",
            trigger_message_id=101,
            channel="phone",
            now=now_dt,
        )

        # Prompt sent to delayed turn 101 must NOT expose newer turn 102's promise_id
        assert len(stub_101.calls) == 1
        assert id_102 not in stub_101.calls[0]["messages"][0]["content"]

        # Turn 101 stale replacement is rejected; turn 102 remains pending untouched
        assert res_101["promises"] == []
        pending = await list_pending_user_promises(db, character_id="char_a")
        assert [p["id"] for p in pending] == [id_102]
        assert pending[0]["trigger_local_time"] == "11:10"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 20. Codex Final Sign-off (P1-02): Third-party modal/named actors rejected
#     end-to-end through ScheduleService while self-performed mentions pass
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_third_party_modal_and_named_actor_promises_rejected_end_to_end(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)
        llm_stub = _StubRevisorLLM(
            [
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "18:30",
                            "purpose": "妈妈会打个电话提醒用户吃药",
                        },
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "19:00",
                            "purpose": "周明远提醒用户吃药",
                        },
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "19:30",
                            "purpose": "提醒用户和周明远开会",
                        },
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "20:00",
                            "purpose": "提醒用户给妈妈打电话",
                        },
                    ],
                }
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)

        res = await svc.revise_from_interaction(
            "char_a",
            "晚上7点半和8点记得提醒我",
            reply_content="好的，到点提醒你",
            channel="phone",
            now=now_dt,
        )

        assert [p["purpose"] for p in res["promises"]] == [
            "提醒用户和周明远开会",
            "提醒用户给妈妈打电话",
        ]
        pending = await list_pending_user_promises(db, character_id="char_a")
        assert [(p["trigger_local_time"], p["purpose"]) for p in pending] == [
            ("19:30", "提醒用户和周明远开会"),
            ("20:00", "提醒用户给妈妈打电话"),
        ]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 21. Final P1-01/P1-02: Un-truncated _raw_detail_note blocks 150~600+ char
#     delegation fallback, blocks generic re-delegation, preserves background
#     clause + self-performed reminder
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_long_delegation_detail_note_and_generic_redelegation_end_to_end(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)
        long_filler = "按照公司制定的详细排班与项目协调清单核对全部物料进度与会议记录" * 6  # >180 chars
        long_delegation_note_1 = f"委托我的助理{long_filler}并在结束后提醒用户吃药"
        long_delegation_note_2 = f"先整理房间，{long_filler}之后由同事发消息提醒用户吃药"
        assert len(long_delegation_note_1) > 180
        assert len(long_delegation_note_2) > 180

        llm_stub = _StubRevisorLLM(
            [
                # Call 1: 180+ char delegation in detail_note (LLM omits promises -> 0ms fallback inspects _raw_detail_note!)
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": "2026-12-01",
                            "hour": 18,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 30,
                            "room_id": "home_kitchen",
                            "activity": "在厨房整理",
                            "detail_note": long_delegation_note_1,
                            "companion_with": [],
                            "reason": "安排事项",
                        }
                    ],
                },
                # Call 2: 180+ char delegation where delegatee + "提醒用户吃药" appear AFTER char 120
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": "2026-12-01",
                            "hour": 19,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 30,
                            "room_id": "home_living",
                            "activity": "在客厅整理",
                            "detail_note": long_delegation_note_2,
                            "companion_with": [],
                            "reason": "整理客厅",
                        }
                    ],
                },
                # Call 3: Explicit promises with generic re-delegation vs background clause + self reminder
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "20:00",
                            "purpose": "我请一个人提醒用户吃药",
                        },
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "20:30",
                            "purpose": "我请人修水管，晚点我亲自提醒用户吃药",
                        },
                    ],
                },
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)

        res1 = await svc.revise_from_interaction(
            "char_a",
            "晚上6点半记得提醒我吃药",
            reply_content="好呀",
            channel="phone",
            now=now_dt,
        )
        assert res1["revised"] is True
        assert res1["promises"] == []
        # Public applied dict & DB detail_note stay bounded <= 120 chars and leak no internal keys
        assert len(res1["applied"][0]["detail_note"]) <= 120
        assert "_raw_detail_note" not in res1["applied"][0]

        res2 = await svc.revise_from_interaction(
            "char_a",
            "晚上7点半提醒我吃药",
            reply_content="好呀",
            channel="phone",
            now=now_dt,
        )
        assert res2["revised"] is True
        assert res2["promises"] == []

        res3 = await svc.revise_from_interaction(
            "char_a",
            "晚上8点半记得提醒我吃药",
            reply_content="好呀，晚点我亲自提醒你吃药",
            channel="phone",
            now=now_dt,
        )
        assert [p["purpose"] for p in res3["promises"]] == ["我请人修水管，晚点我亲自提醒用户吃药"]

        pending = await list_pending_user_promises(db, character_id="char_a")
        assert [(p["trigger_local_time"], p["purpose"]) for p in pending] == [
            ("20:30", "我请人修水管，晚点我亲自提醒用户吃药"),
        ]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 22. P1-01-D: ScheduleService Gate 4b forwards custom user_name="小雨"
#     across normalize -> upsert and 0ms fallback -> upsert -> due
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_custom_user_name_xiaoyu_background_clause_persists_explicit_and_fallback(
    tmp_path: Path,
) -> None:
    from app.world.promise_service import list_due_user_promises

    settings, db, ws_hub = await _setup_db_and_schedule(tmp_path)
    try:
        now_dt = datetime(2026, 12, 1, 17, 30, tzinfo=TZ)
        now_iso = utc_now_iso()

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES ('user_persona', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (json.dumps({"name": "小雨", "description": ""}, ensure_ascii=False), now_iso),
            )

        llm_stub = _StubRevisorLLM(
            [
                # Explicit promises path with background delegation clause + self reminder addressing 小雨
                {
                    "should_revise": False,
                    "revisions": [],
                    "promises": [
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "19:00",
                            "purpose": "我请人修水管，晚点我亲自提醒小雨吃药",
                        },
                        {
                            "local_date": "2026-12-01",
                            "trigger_time": "19:30",
                            "purpose": "委托我的助理跟进用户吃药，我联系我妈确认药量",
                        },
                    ],
                },
                # 0ms fallback path with background delegation clause + self reminder addressing 小雨
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": "2026-12-01",
                            "hour": 20,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 30,
                            "room_id": "home_kitchen",
                            "activity": "在厨房煮姜茶",
                            "detail_note": "我请人修水管，晚点我亲自提醒小雨喝姜茶",
                            "companion_with": [],
                            "reason": "煮姜茶并提醒小雨喝",
                        }
                    ],
                },
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_stub, ws_hub=ws_hub)

        res_explicit = await svc.revise_from_interaction(
            "char_a",
            "晚上7点记得提醒我吃药",
            reply_content="好呀，晚点我亲自提醒你吃药",
            channel="phone",
            now=now_dt,
        )
        assert [p["purpose"] for p in res_explicit["promises"]] == ["我请人修水管，晚点我亲自提醒小雨吃药"]

        res_fallback = await svc.revise_from_interaction(
            "char_a",
            "晚上8点半煮好姜茶记得提醒我喝",
            reply_content="好的，8点半煮好我亲自提醒你喝",
            channel="phone",
            now=now_dt,
        )
        assert [p["purpose"] for p in res_fallback["promises"]] == ["我请人修水管，晚点我亲自提醒小雨喝姜茶"]
        assert res_fallback["promises"][0]["trigger_local_time"] == "20:30"
        assert res_fallback["promises"][0]["source"] == "fallback_revision"

        pending = await list_pending_user_promises(db, character_id="char_a")
        assert [(p["trigger_local_time"], p["purpose"]) for p in pending] == [
            ("19:00", "我请人修水管，晚点我亲自提醒小雨吃药"),
            ("20:30", "我请人修水管，晚点我亲自提醒小雨喝姜茶"),
        ]

        due_at_1900 = await list_due_user_promises(
            db,
            character_id="char_a",
            now_utc=datetime(2026, 12, 1, 19, 0, tzinfo=TZ).astimezone(timezone.utc),
        )
        assert [p["purpose"] for p in due_at_1900] == ["我请人修水管，晚点我亲自提醒小雨吃药"]

        due_at_2030 = await list_due_user_promises(
            db,
            character_id="char_a",
            now_utc=datetime(2026, 12, 1, 20, 30, tzinfo=TZ).astimezone(timezone.utc),
        )
        assert [p["purpose"] for p in due_at_2030] == [
            "我请人修水管，晚点我亲自提醒小雨吃药",
            "我请人修水管，晚点我亲自提醒小雨喝姜茶",
        ]
    finally:
        await db.close()
