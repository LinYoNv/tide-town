"""Comprehensive tests for DirectedSceneService, /api/backstage/scenes* API, and TurnOrchestrator wiring.

Uses real SQLite, real v16 migrations, real TimelineService, ScheduleService, RestGate,
WSHub, TurnOrchestrator, and FastAPI TestClient. Only external LLM / Decision / Push I/O
is replaced with explicit stubs ([STUB: LLM/Decision/Push]).
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.llm.decision_client import DecisionAnswer, DecisionResult
from app.main import create_app
from app.proactive.dispatcher import DEFAULT_PROACTIVE_CONFIG, PROACTIVE_CONFIG_KEY, USER_REST_SILENCE_KEY
from app.prompt.composer import PromptComposer
from app.realtime.ws_hub import WSHub
from app.world.directed_scene_service import DirectedSceneService
from app.world.rest_gate import RestGate
from app.world.schedule_service import ScheduleService


# ---------------------------------------------------------------------------
# Explicit test stubs ([STUB: LLM / Decision / Push / Transit / WS])
# ---------------------------------------------------------------------------


class StubLLM:
    """[STUB: LLM] Deterministic async LLM stub with route-resolution & hook support."""

    def __init__(
        self,
        *,
        available_purposes: set[str] | None = None,
        handler: Any = None,
        fail_at: int | None = None,
        during: Any = None,
    ) -> None:
        self.available_purposes = available_purposes
        self.handler = handler
        self.fail_at = fail_at
        self.during = during
        self.calls: list[dict[str, Any]] = []

    async def resolve_route(self, purpose: str) -> Any:
        if self.available_purposes is not None and purpose not in self.available_purposes:
            raise AppError("ERR_MODEL_ROUTE_UNCONFIGURED", f"route {purpose} missing", status_code=400)
        return SimpleNamespace(purpose=purpose)

    async def complete(self, **kwargs: Any) -> LLMResult:
        self.calls.append(kwargs)
        call_num = len(self.calls)
        if self.during is not None:
            await self.during(kwargs, call_num)
        if self.fail_at == call_num:
            raise RuntimeError("stub_llm_offline")
        if self.handler is not None:
            out = self.handler(kwargs, call_num)
            if asyncio.iscoroutine(out):
                out = await out
            if isinstance(out, LLMResult):
                return out
            raw = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
            return LLMResult(
                content=raw,
                thought_content="",
                raw_reasoning="",
                trace_id=f"tr_llm_{call_num}",
            )

        task = (kwargs.get("manifest") or {}).get("source", "")
        cid = kwargs.get("character_id")
        if task == "directed_scene_intent":
            obj: dict[str, Any] = {
                "directed": True,
                "confidence": 0.94,
                "initiator_id": "char_a",
                "target_id": "char_b",
                "transport": "phone",
                "destination_room_id": None,
                "wake_target": False,
            }
        elif task == "directed_scene_report_narrate":
            obj = {"content": "刚才问过苏晴了，对方说正在书店静读区翻画册。"}
        else:
            if cid == "char_a":
                obj = {
                    "thought": "先问问情况",
                    "content": "你现在在忙什么呀？",
                    "continue": True,
                }
            else:
                obj = {
                    "thought": "如实回复一下",
                    "content": "我在书店静读区看画册呢。",
                    "continue": False,
                }
        return LLMResult(
            content=json.dumps(obj, ensure_ascii=False),
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_llm_{call_num}",
        )


class StubDecisionClient:
    """[STUB: Decision] Configurable DecisionClient stub."""

    def __init__(
        self,
        *,
        active: bool = True,
        answers: dict[str, DecisionAnswer] | None = None,
        error: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.active = active
        self.answers = answers or {
            "is_delegation": DecisionAnswer(type="choice", choice="yes", confidence=0.95),
            "target_id": DecisionAnswer(type="choice", choice="char_b", confidence=0.95),
            "transport": DecisionAnswer(type="choice", choice="phone", confidence=0.9),
            "wake_target": DecisionAnswer(type="choice", choice="no", confidence=0.95),
            "initiator_id": DecisionAnswer(type="choice", choice="char_a", confidence=0.95),
        }
        self.error = error
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []

    async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
        return self.active

    async def decide(self, **kwargs: Any) -> DecisionResult:
        self.calls.append(kwargs)
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        requested = kwargs.get("questions") or {}
        ans = {qid: self.answers[qid] for qid in requested if qid in self.answers}
        return DecisionResult(
            answers=ans,
            model_id="stub-decision",
            provider_id="stub-dec-prov",
            protocol="decision_systemone",
            trace_id=f"tr_dec_{len(self.calls)}",
        )


class StubPushDispatcher:
    """[STUB: Push] Tracks external push dispatches with optional delay / failure."""

    def __init__(
        self,
        *,
        ok: bool = True,
        channel: str = "native_ws",
        error: str | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.ok = ok
        self.channel = channel
        self.error = error
        self.delay_s = delay_s
        self.dispatches: list[dict[str, Any]] = []
        self.started_event = asyncio.Event()

    async def dispatch(self, **kwargs: Any) -> SimpleNamespace:
        self.dispatches.append(kwargs)
        self.started_event.set()
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        return SimpleNamespace(
            ok=self.ok,
            delivery_channel=self.channel,
            error=self.error,
        )


class RecordingWSHub:
    """In-memory WS recorder supporting optional online client counts."""

    def __init__(self, *, web_count: int = 0, apk_count: int = 0) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self._web_count = web_count
        self._apk_count = apk_count

    def active_count(self, client_type: str | None = None) -> int:
        if client_type == "web":
            return self._web_count
        if client_type == "android_apk":
            return self._apk_count
        return self._web_count + self._apk_count

    async def broadcast(self, event_type: str, payload: dict[str, Any], **_kw: Any) -> int:
        self.events.append((event_type, dict(payload)))
        return 1


class StubTransitService:
    """[STUB: Transit] Supports instant arrival or blocking walk + cancel_walk tracking."""

    def __init__(self, *, instant: bool = True, hold_walk: bool = False) -> None:
        self.instant = instant
        self.hold_walk = hold_walk
        self.walks: list[dict[str, Any]] = []
        self.cancelled: list[dict[str, Any]] = []
        self._active: dict[str, dict[str, Any]] = {}

    def get_transit(self, char_id: str) -> dict[str, Any] | None:
        return self._active.get(char_id)

    async def start_walk(
        self,
        char_id: str,
        from_room_id: str,
        to_room_id: str,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        rec = {"char_id": char_id, "from": from_room_id, "to": to_room_id, **kwargs}
        self.walks.append(rec)
        if self.instant and not self.hold_walk:
            return None
        payload = {
            "walk_id": f"walk_{len(self.walks)}",
            "character_id": char_id,
            "from_room_id": from_room_id,
            "to_room_id": to_room_id,
            "source": kwargs.get("source"),
        }
        self._active[char_id] = payload
        return payload

    async def cancel_walk(
        self,
        char_id: str,
        *,
        reason: str = "cancelled",
        broadcast: bool = True,
    ) -> dict[str, Any] | None:
        self.cancelled.append({"char_id": char_id, "reason": reason, "broadcast": broadcast})
        return self._active.pop(char_id, None)


# ---------------------------------------------------------------------------
# Real SQLite + v16 migration fixture builder
# ---------------------------------------------------------------------------


async def _init_scene_env(
    tmp_path: Path,
    *,
    llm: StubLLM | None = None,
    decision_client: StubDecisionClient | None = None,
    dispatcher: StubPushDispatcher | None = None,
    ws_hub: RecordingWSHub | None = None,
    transit: StubTransitService | None = None,
    same_room: bool = False,
    sleep_gate_enabled: bool = True,
    extra_chars: int = 0,
) -> tuple[Database, Settings, DirectedSceneService, TimelineService, StubLLM, StubPushDispatcher, RecordingWSHub]:
    cfg = Settings(
        data_dir=tmp_path / "data",
        admin_password="test-password-123",
    )
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)

    now = utc_now_iso()
    chars = [
        (
            "char_a",
            "林小晚",
            '["晚晚"]',
            "温柔细心的画室伙伴",
            "林小晚说话轻柔爱用语气词，关心身边每一个人，习惯直呼好友名字。",
            "home_living",
            1,
        ),
        (
            "char_b",
            "苏晴",
            '["阿晴"]',
            "安静爱看书的书店常客",
            "苏晴冷静理性，喜欢在书店静读区看画册。",
            "home_living" if same_room else "bookstore_reading",
            2,
        ),
    ]
    for idx in range(extra_chars):
        cid = f"char_extra_{idx + 1}"
        chars.append(
            (
                cid,
                f"周明{idx + 1}",
                "[]",
                "小镇邻居",
                f"周明{idx + 1}热心开朗。",
                "cafe_window",
                3 + idx,
            )
        )

    async with db.write_transaction() as conn:
        for cid, name, aliases, bio, persona, rid, order in chars:
            await conn.execute(
                """
                INSERT INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (cid, name, aliases, bio, persona, order, now, now),
            )
            await conn.execute(
                """
                INSERT INTO character_states
                  (character_id, room_id, activity_text, activity_basis, energy,
                   mood_joy, mood_anger, mood_sorrow, mood_fear, mood_updated_at,
                   sleep_state, busy_until, conditions_json, input_epoch, updated_at)
                VALUES (?, ?, '整理笔记', 'confirmed', 80, 6.0, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 0, ?)
                """,
                (cid, rid, now, now),
            )

    await db.set_config("user_room_id", "home_char_a_bedroom")
    await db.set_config("sleep_gate_enabled", sleep_gate_enabled)
    await db.set_config("user_persona", {"name": "阿澈", "description": "住在潮汐小镇的插画师"})
    # Pin non-quiet hours deterministically so push tests never depend on wall-clock hour.
    proactive_cfg = dict(DEFAULT_PROACTIVE_CONFIG)
    proactive_cfg["quiet_start"] = "00:00"
    proactive_cfg["quiet_end"] = "00:00"
    await db.set_config(PROACTIVE_CONFIG_KEY, proactive_cfg)

    timeline = TimelineService(db=db, settings=cfg)
    schedule_svc = ScheduleService(db=db, settings=cfg, llm_client=None)
    rest_gate = RestGate(db=db, settings=cfg)
    llm_stub = llm if llm is not None else StubLLM()
    push_stub = dispatcher if dispatcher is not None else StubPushDispatcher()
    ws_stub = ws_hub if ws_hub is not None else RecordingWSHub()

    svc = DirectedSceneService(
        db=db,
        settings=cfg,
        llm_client=llm_stub,
        decision_client=decision_client,
        timeline_service=timeline,
        schedule_service=schedule_svc,
        rest_gate=rest_gate,
        ws_hub=ws_stub,
        transit_service=transit,
        push_dispatcher=push_stub,
    )
    return db, cfg, svc, timeline, llm_stub, push_stub, ws_stub


# ---------------------------------------------------------------------------
# 1. Intent Recognition: DecisionClient priority, 0 false triggers, Track 2 fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recognize_zero_false_triggers_on_normal_chat(tmp_path: Path) -> None:
    dec = StubDecisionClient(active=True)
    db, _, svc, _, llm, _, _ = await _init_scene_env(tmp_path, decision_client=dec)
    try:
        for text in (
            "早上好",
            "我想问你个事",
            "聊聊今天发生的事吧",
            "告诉你个秘密",
            "今天天气真不错呀",
            "你觉得晚饭吃什么好",
        ):
            spec = await svc.recognize(
                text,
                source_character_ids=["char_a"],
                source_room_key="room:home_living",
            )
            assert spec is None, f"Unexpected trigger on normal chat: {text}"
        assert dec.calls == []
        assert llm.calls == []
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_recognize_decision_model_priority_short_name_and_pronoun_context(tmp_path: Path) -> None:
    dec = StubDecisionClient(active=True)
    db, _, svc, timeline, llm, _, _ = await _init_scene_env(tmp_path, decision_client=dec)
    try:
        # 1) Explicit name + delegation verb -> single parallel decision_client.decide call
        spec = await svc.recognize(
            "你帮我问问苏晴现在在不在书店",
            source_character_ids=["char_a"],
            source_room_key="room:home_living",
        )
        assert spec is not None
        assert spec["initiator_id"] == "char_a"
        assert spec["target_id"] == "char_b"
        assert spec["transport"] == "phone"
        assert spec["wake_target"] is False
        assert len(dec.calls) == 1
        assert set(dec.calls[0]["questions"].keys()) == {"is_delegation", "target_id", "transport", "wake_target"}
        assert llm.calls == []  # Track 2 never invoked when decision model is active

        # 1b) Alias match ("阿晴") and unique given-name short form ("小晚" from "林小晚")
        spec_alias = await svc.recognize(
            "帮我转告阿晴晚上早点回家",
            source_character_ids=["char_a"],
            source_room_key="room:home_living",
        )
        assert spec_alias is not None and spec_alias["target_id"] == "char_b"
        dec_for_a = StubDecisionClient(
            active=True,
            answers={
                "is_delegation": DecisionAnswer(type="choice", choice="yes", confidence=0.95),
                "target_id": DecisionAnswer(type="choice", choice="char_a", confidence=0.95),
                "transport": DecisionAnswer(type="choice", choice="phone", confidence=0.9),
                "wake_target": DecisionAnswer(type="choice", choice="no", confidence=0.95),
            },
        )
        svc.decision_client = dec_for_a
        spec_short = await svc.recognize(
            "你帮我问问小晚今天画完没",
            source_character_ids=["char_b"],
            source_room_key="room:bookstore_reading",
        )
        assert spec_short is not None and spec_short["target_id"] == "char_a"
        svc.decision_client = dec
        dec_calls_before_ctx = len(dec.calls)

        # 2) Context visibility isolation: invisible message mentioning 苏晴 must NOT trigger pronoun match
        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_b"],  # NOT visible to char_a!
            content="苏晴刚才还在看画册呢",
        )
        spec_hidden = await svc.recognize(
            "帮我问问她",
            source_character_ids=["char_a"],
            source_room_key="room:home_living",
        )
        assert spec_hidden is None
        assert len(dec.calls) == dec_calls_before_ctx

        # 3) Visible recent context mentioning 苏晴 + strong pronoun delegation -> enters decision model
        vis_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="刚才想起苏晴还没回消息",
        )
        cur_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="你帮我问问她",
        )
        spec_pronoun = await svc.recognize(
            "你帮我问问她",
            source_character_ids=["char_a"],
            source_room_key="room:home_living",
            source_message_id=cur_msg["id"],
        )
        assert spec_pronoun is not None
        assert spec_pronoun["target_id"] == "char_b"
        assert len(dec.calls) == dec_calls_before_ctx + 1
        # Verify source_message_id itself was excluded from recent context while earlier visible msg was included
        assert vis_msg["content"] in dec.calls[-1]["state"]
        assert "【近期对话上下文" in dec.calls[-1]["state"]
        ctx_section = dec.calls[-1]["state"].split("【用户最新消息】")[0]
        assert "你帮我问问她" not in ctx_section
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_recognize_group_chat_protection_and_decision_failure_quiet(tmp_path: Path) -> None:
    dec = StubDecisionClient(active=True)
    db, _, svc, _, llm, _, _ = await _init_scene_env(tmp_path, decision_client=dec)
    try:
        # Normal group banter mentioning another actor must NOT hijack
        assert (
            await svc.recognize(
                "林小晚你帮我问问苏晴今晚吃什么",
                source_character_ids=["char_a", "char_b"],
                source_room_key="phone:group",
            )
            is None
        )
        assert dec.calls == []

        # Explicit private contact in group chat DOES trigger decision model (including initiator_id)
        spec = await svc.recognize(
            "林小晚你私信苏晴问问她回来没",
            source_character_ids=["char_a", "char_b"],
            source_room_key="phone:group",
        )
        assert spec is not None
        assert "initiator_id" in dec.calls[0]["questions"]
        assert spec["initiator_id"] == "char_a"
        assert spec["target_id"] == "char_b"

        # Decision model error/timeout quietly returns None and does NOT invoke Track 2 LLM
        svc.decision_client = StubDecisionClient(active=True, error=TimeoutError("dec_timeout"))
        assert (
            await svc.recognize(
                "你帮我问问苏晴在哪",
                source_character_ids=["char_a"],
                source_room_key="room:home_living",
            )
            is None
        )
        assert llm.calls == []
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_recognize_llm_fallback_when_no_decision_route_and_route_fallback(tmp_path: Path) -> None:
    llm = StubLLM(available_purposes={"chat_main"})
    db, _, svc, timeline, _, _, _ = await _init_scene_env(
        tmp_path,
        llm=llm,
        decision_client=StubDecisionClient(active=False),
    )
    try:
        # Pronoun-only must NOT enter Track 2 LLM fallback
        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="苏晴还没回来呢",
        )
        assert (
            await svc.recognize(
                "帮我问问她",
                source_character_ids=["char_a"],
                source_room_key="room:home_living",
            )
            is None
        )
        assert llm.calls == []

        # Explicit name + delegation verb enters Track 2 and falls back utility_default -> chat_main
        spec = await svc.recognize(
            "麻烦你发消息给苏晴问问在哪",
            source_character_ids=["char_a"],
            source_room_key="room:home_living",
        )
        assert spec is not None
        assert len(llm.calls) == 1
        assert llm.calls[0]["purpose"] == "chat_main"
        assert llm.calls[0]["disable_thinking"] is True
        assert llm.calls[0]["params"]["max_tokens"] == 256
        assert llm.calls[0]["params"]["timeout_s"] == 12.0

        # Neither utility_default nor chat_main configured -> quiet skip
        llm.available_purposes = set()
        assert (
            await svc.recognize(
                "麻烦你发消息给苏晴问问在哪",
                source_character_ids=["char_a"],
                source_room_key="room:home_living",
            )
            is None
        )
    finally:
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 2. Explicit phone isolation, zero directive leak to B, and no system_event
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_explicit_phone_same_room_not_mutated_and_zero_directive_leak_to_b(tmp_path: Path) -> None:
    directive_secret = "SECRET_DIRECTIVE_XYZ_9981_悄悄问问画册价格"
    llm = StubLLM(available_purposes={"utility_default"})
    db, _, svc, timeline, _, dispatcher, ws = await _init_scene_env(
        tmp_path,
        llm=llm,
        same_room=True,
    )
    try:
        # Bump input_epoch mid-scene to prove cross-channel epoch bumps do NOT kill peer phone chat
        async def bump_epoch(_kw: dict[str, Any], n: int) -> None:
            if n == 2:
                await db.execute_write(
                    "UPDATE character_states SET input_epoch = input_epoch + 5 WHERE character_id IN ('char_a', 'char_b')"
                )

        llm.during = bump_epoch

        res = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive=directive_secret,
            transport="phone",
            run_async=False,
        )
        await svc.flush_push_tasks()
        res = await svc.get_scene(res["scene_id"])

        # Explicit phone stays phone even when A and B are in the same room!
        assert res["transport"] == "phone"
        assert res["room_id"] is None
        assert res["status"] == "completed"
        assert res["report_status"] == "sent"
        assert len(res["messages"]) == 2

        for idx, msg in enumerate(res["messages"]):
            assert msg["channel"] == "phone"
            assert msg["room_key"] == f"phone:peer:{res['scene_id']}"
            assert msg["room_id"] is None
            meta = msg["metadata"]
            assert meta["directed_scene_id"] == res["scene_id"]
            assert meta["directed_transport"] == "phone"
            assert meta["directed_role"] == ("initiator" if idx == 0 else "target")
            assert meta["directed_peer_name"] == ("苏晴" if idx == 0 else "林小晚")
            assert meta["directed_user_present"] is False

        # Dialogue LLM fell back backstage -> utility_default
        assert llm.calls[0]["purpose"] == "utility_default"
        assert llm.calls[1]["purpose"] == "utility_default"

        # Information isolation: target B NEVER sees directive verbatim or raw world_id/input_epoch!
        a_prompt_blob = llm.calls[0]["system_prompt"] + llm.calls[0]["messages"][0]["content"]
        b_prompt_blob = llm.calls[1]["system_prompt"] + llm.calls[1]["messages"][0]["content"]
        assert directive_secret in a_prompt_blob
        assert directive_secret not in b_prompt_blob
        assert "input_epoch" not in b_prompt_blob
        assert "world_id" not in b_prompt_blob

        # Zero system_event messages written anywhere
        sys_rows = await db.fetchall("SELECT id FROM timeline_messages WHERE sender_type = 'system_event'")
        assert sys_rows == []

        # Zero unused backstage.directed.created events
        assert not any(ev == "backstage.directed.created" for ev, _ in ws.events)

        # Report message persisted with metadata & single message.new broadcast + proactive_records
        report = res["report_message"]
        assert report is not None
        assert report["room_key"] == "phone:dm:char_a"
        assert report["is_proactive"] is True
        assert report["metadata"]["directed_scene_id"] == res["scene_id"]
        assert report["metadata"]["directed_report"] is True
        msg_new_events = [(ev, p) for ev, p in ws.events if ev == "message.new"]
        assert len(msg_new_events) == 1
        assert msg_new_events[0][1]["message_id"] == report["id"]

        pro_rows = await db.fetchall("SELECT * FROM proactive_records WHERE intent = 'directed_scene_report'")
        assert len(pro_rows) == 1
        assert len(dispatcher.dispatches) == 1

        # Locks and cancel events cleaned up after terminal completion
        assert res["scene_id"] not in svc._locks
        assert res["scene_id"] not in svc._scene_cancel_events
    finally:
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 3. Same-room in_person real-time message.new & witness suppression
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_in_person_broadcasts_message_new_and_witness_suppresses_report(tmp_path: Path) -> None:
    db, _, svc, timeline, llm, dispatcher, ws = await _init_scene_env(
        tmp_path,
        same_room=True,
        extra_chars=1,
    )
    try:
        # Put extra character char_extra_1 in home_living ASLEEP to verify sleep audience isolation
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living', sleep_state = 'asleep' WHERE character_id = 'char_extra_1'"
        )
        # User is in the SAME room as A and B
        await db.set_config("user_room_id", "home_living")

        res = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="当面问问画册怎么样",
            transport="auto",
            run_async=False,
        )
        assert res["transport"] == "in_person"
        assert res["room_id"] == "home_living"
        assert res["status"] == "completed"
        assert res["report_status"] == "withheld"
        assert "就在现场" in res["report_reason"]
        assert res["report_message"] is None
        assert len(dispatcher.dispatches) == 0
        # Only 2 dialogue LLM calls; NO report LLM call!
        assert len(llm.calls) == 2

        # Every in_person turn broadcast message.new to room:home_living AND excluded asleep char_extra_1
        msg_new_events = [p for ev, p in ws.events if ev == "message.new"]
        assert len(msg_new_events) == 2
        assert all(p["room_key"] == "room:home_living" for p in msg_new_events)
        for m in res["messages"]:
            assert m["channel"] == "in_person"
            assert m["room_key"] == "room:home_living"
            assert m["metadata"]["directed_user_present"] is True
            assert "char_extra_1" not in m["visible_char_ids"]
            assert set(m["visible_char_ids"]) == {"char_a", "char_b"}
    finally:
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 4. Move transport: peer_interaction source, missing schedule tolerance, cancel/timeout cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_move_uses_peer_interaction_allows_empty_schedule_and_respects_lock(tmp_path: Path) -> None:
    transit = StubTransitService(instant=True)
    db, _, svc, _, _, _, _ = await _init_scene_env(tmp_path, transit=transit)
    try:
        # 1) No schedule_slots at all -> MUST succeed without 409!
        res = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="去书店找苏晴聊聊",
            transport="move",
            destination_room_id="bookstore_reading",
            report_policy="never",
            run_async=False,
        )
        assert res["status"] == "completed"
        assert res["report_status"] == "withheld"
        assert res["report_reason"] == "按策略无需转告"
        assert len(transit.walks) == 1
        assert transit.walks[0]["source"] == "peer_interaction"

        # 2) Move char_a back and insert a locked schedule_slot -> locked slot must block move
        await db.execute_write("UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'")
        now_local = datetime.now(timezone.utc).astimezone(ZoneInfo("Asia/Shanghai"))
        await db.execute_write(
            """
            INSERT INTO schedule_slots
              (character_id, local_date, hour, start_minute, duration_minutes,
               room_id, activity, detail_note, companion_with_json, status,
               execution_receipt, source, locked_by_user, updated_at)
            VALUES ('char_a', ?, ?, 0, 60, 'home_living', '固定安排', '', '[]', 'planned', NULL, 'manual', 1, ?)
            """,
            (now_local.date().isoformat(), now_local.hour, utc_now_iso()),
        )
        locked_res = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="再去书店找苏晴",
            transport="move",
            destination_room_id="bookstore_reading",
            run_async=False,
        )
        assert locked_res["status"] == "failed"
        assert "锁定" in locked_res["error"]
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_move_cancels_walk_cleanly_on_timeout_and_cancel(tmp_path: Path) -> None:
    transit = StubTransitService(instant=False, hold_walk=True)
    db, _, svc, _, _, _, _ = await _init_scene_env(tmp_path, transit=transit)
    svc._move_timeout_s = 0.25
    try:
        # 1) Timeout cancels walk cleanly
        timed_out = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="走过去书店找苏晴",
            transport="move",
            run_async=False,
        )
        assert timed_out["status"] == "failed"
        assert transit.get_transit("char_a") is None
        assert any(c["char_id"] == "char_a" and "timeout" in c["reason"] for c in transit.cancelled)

        # 2) Explicit cancel_scene during walk cancels walk cleanly
        svc._move_timeout_s = 10.0
        started = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="再次走过去找苏晴",
            transport="move",
            run_async=True,
        )
        for _ in range(30):
            if transit.get_transit("char_a") is not None:
                break
            await asyncio.sleep(0.02)
        assert transit.get_transit("char_a") is not None
        cancelled = await svc.cancel_scene(started["scene_id"])
        assert cancelled["status"] == "cancelled"
        assert transit.get_transit("char_a") is None
    finally:
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 5. Sleep gate: blocks before move/turn 0, explicit wake, and sleep_gate_enabled=False
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sleep_gate_waits_before_move_and_turn0_without_polluting_visible(tmp_path: Path) -> None:
    transit = StubTransitService(instant=True)
    db, _, svc, _, llm, _, ws = await _init_scene_env(
        tmp_path,
        transit=transit,
        sleep_gate_enabled=True,
    )
    try:
        await db.execute_write("UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = 'char_b'")
        res = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="去书店看看苏晴",
            transport="move",
            wake_target=False,
            run_async=False,
        )
        assert res["status"] == "waiting"
        assert res["messages"] == []  # NO turn 0 spoken!
        assert llm.calls == []
        assert transit.walks == []  # A was NOT moved!
        a_state = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert a_state["room_id"] == "home_living"
        # No timeline message containing asleep char_b
        all_msgs = await db.fetchall("SELECT id FROM timeline_messages")
        assert all_msgs == []

        # Explicit wake_target=True wakes B BEFORE turn 0 and broadcasts standard character.woke_up
        await svc.cancel_scene(res["scene_id"])
        woke_res = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="去叫醒苏晴问问画册",
            transport="move",
            wake_target=True,
            report_policy="never",
            run_async=False,
        )
        assert woke_res["status"] == "completed"
        b_state = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = 'char_b'")
        assert b_state["sleep_state"] == "awake"
        hold = await db.get_config("in_person_manual_wake_timestamps", {})
        assert "char_b" in hold
        woke_events = [p for ev, p in ws.events if ev == "character.woke_up"]
        assert len(woke_events) == 1
        for req_key in ("character_id", "character_name", "unread_count", "unread_rooms", "unread_messages", "catching_up"):
            assert req_key in woke_events[0]
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_sleep_gate_disabled_allows_asleep_target(tmp_path: Path) -> None:
    db, _, svc, _, _, _, _ = await _init_scene_env(tmp_path, sleep_gate_enabled=False)
    try:
        await db.execute_write("UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = 'char_b'")
        res = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="发消息问问苏晴在哪",
            transport="phone",
            wake_target=False,
            report_policy="never",
            run_async=False,
        )
        assert res["status"] == "completed"
        assert len(res["messages"]) == 2
    finally:
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 6. Authentic persona report, fallback template (last reply), and external push gating
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_report_passes_real_persona_and_fallback_uses_last_target_reply(tmp_path: Path) -> None:
    turn_counter = {"b": 0}

    def multi_turn_handler(kw: dict[str, Any], _n: int) -> dict[str, Any]:
        task = (kw.get("manifest") or {}).get("source", "")
        cid = kw.get("character_id")
        if task == "directed_scene_report_narrate":
            raise RuntimeError("narrate_unavailable")
        if cid == "char_a":
            return {"thought": "再确认一下", "content": "真的吗，那什么时候回来？", "continue": True}
        turn_counter["b"] += 1
        if turn_counter["b"] == 1:
            return {"thought": "先答第一句", "content": "第一条回复：我刚到书店。", "continue": True}
        return {"thought": "再给明确时间", "content": "最后一条回复：大概五点回客厅。", "continue": False}

    llm = StubLLM(handler=multi_turn_handler)
    db, _, svc, _, _, _, _ = await _init_scene_env(tmp_path, llm=llm)
    try:
        res = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="问问苏晴几点回来",
            transport="phone",
            max_turns=4,
            run_async=False,
        )
        await svc.flush_push_tasks()
        res = await svc.get_scene(res["scene_id"])

        assert res["status"] == "completed"
        assert len(res["messages"]) == 4

        # Inspect report prompt sent to LLM before fallback
        rep_call = [c for c in llm.calls if (c.get("manifest") or {}).get("source") == "directed_scene_report_narrate"][0]
        assert "林小晚说话轻柔爱用语气词" in rep_call["system_prompt"]
        assert "阿澈" in rep_call["system_prompt"]
        assert "保持你真实的人设口吻" in rep_call["system_prompt"]

        # Fallback template must be transport-aware (phone) and use target's LAST valid reply without '她'
        report_content = res["report_message"]["content"]
        assert "发消息" in report_content
        assert "最后一条回复：大概五点回客厅" in report_content
        assert "第一条回复" not in report_content
        assert "她" not in report_content
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_report_external_push_gates_and_nonblocking_async_push(tmp_path: Path) -> None:
    # 1) Proactive disabled -> saves in-app report + message.new, skips external push
    db, _, svc, _, _, dispatcher, ws = await _init_scene_env(tmp_path)
    try:
        cfg_disabled = dict(DEFAULT_PROACTIVE_CONFIG)
        cfg_disabled["enabled"] = False
        await db.set_config(PROACTIVE_CONFIG_KEY, cfg_disabled)

        r1 = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="问问苏晴近况",
            transport="phone",
            run_async=False,
        )
        await svc.flush_push_tasks()
        assert r1["report_message"] is not None
        assert dispatcher.dispatches == []
        assert any(ev == "message.new" for ev, _ in ws.events)

        # 2) User rest silence active -> skips external push
        cfg_on = dict(DEFAULT_PROACTIVE_CONFIG)
        cfg_on["quiet_start"] = "00:00"
        cfg_on["quiet_end"] = "00:00"
        await db.set_config(PROACTIVE_CONFIG_KEY, cfg_on)
        future_iso = (datetime.now(timezone.utc) + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        await db.set_config(USER_REST_SILENCE_KEY, {"until": future_iso, "reason": "user_rest_dnd"})

        r2 = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="再问问苏晴近况",
            transport="phone",
            run_async=False,
        )
        await svc.flush_push_tasks()
        assert r2["report_message"] is not None
        assert dispatcher.dispatches == []

        # 3) Quiet hours active -> skips external push
        await db.set_config(USER_REST_SILENCE_KEY, None)
        local_now = datetime.now(timezone.utc).astimezone(ZoneInfo("Asia/Shanghai"))
        q_start = (local_now - timedelta(hours=1)).strftime("%H:%M")
        q_end = (local_now + timedelta(hours=1)).strftime("%H:%M")
        cfg_quiet = dict(cfg_on)
        cfg_quiet["quiet_start"] = q_start
        cfg_quiet["quiet_end"] = q_end
        await db.set_config(PROACTIVE_CONFIG_KEY, cfg_quiet)

        r3 = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="问问苏晴明早安排",
            transport="phone",
            run_async=False,
        )
        await svc.flush_push_tasks()
        assert r3["report_message"] is not None
        assert dispatcher.dispatches == []

        # 3b) Per-character proactive switch disabled -> skips external push
        cfg_char_off = dict(cfg_on)
        cfg_char_off["character_enabled"] = {"char_a": False}
        await db.set_config(PROACTIVE_CONFIG_KEY, cfg_char_off)
        r3b = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="问问苏晴下午安排",
            transport="phone",
            run_async=False,
        )
        await svc.flush_push_tasks()
        assert r3b["report_message"] is not None
        assert dispatcher.dispatches == []

        # 3c) Active web chat in target DM -> skips external push without disturbing phone
        await db.set_config(PROACTIVE_CONFIG_KEY, cfg_on)
        ws._web_count = 1
        ws._apk_count = 0
        r3c = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="在私聊里委托问问苏晴",
            transport="phone",
            source_room_key="phone:dm:char_a",
            run_async=False,
        )
        await svc.flush_push_tasks()
        assert r3c["report_message"] is not None
        assert dispatcher.dispatches == []
        ws._web_count = 0

        # 4) Allowed push with slow dispatcher -> _report does NOT block; push failure updates status cleanly
        await db.set_config(PROACTIVE_CONFIG_KEY, cfg_on)
        slow_fail_push = StubPushDispatcher(
            ok=False,
            channel="ntfy",
            error="ntfy HTTP 502: bad gateway",
            delay_s=0.25,
        )
        svc.push_dispatcher = slow_fail_push
        t0 = asyncio.get_running_loop().time()
        r4 = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="问问苏晴几点回来",
            transport="phone",
            run_async=False,
        )
        elapsed = asyncio.get_running_loop().time() - t0
        # Returned before slow 0.25s push completed!
        assert elapsed < 0.22
        assert r4["status"] == "completed"
        assert r4["report_message"] is not None

        await svc.flush_push_tasks()
        after = await svc.get_scene(r4["scene_id"])
        assert after["report_status"] == "failed"
        assert "ntfy 通知失败（HTTP 502）" in after["report_reason"]
    finally:
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 7. Cancel semantics, character/world cleanup, poll_once, and recover()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_completed_noop_and_character_world_cancel(tmp_path: Path) -> None:
    db, _, svc, _, _, _, ws = await _init_scene_env(tmp_path, extra_chars=1)
    try:
        # 1) cancel_scene never overwrites completed
        done = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="问问苏晴在哪",
            transport="phone",
            report_policy="never",
            run_async=False,
        )
        assert done["status"] == "completed"
        still_done = await svc.cancel_scene(done["scene_id"])
        assert still_done["status"] == "completed"

        # 2) cancel_scenes_for_character cancels waiting/running scenes involving char_b only
        await db.execute_write("UPDATE character_states SET sleep_state = 'asleep' WHERE character_id IN ('char_b', 'char_extra_1')")
        w1 = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="等苏晴醒了问一下",
            transport="phone",
            run_async=False,
        )
        assert w1["status"] == "waiting"

        cancelled_count = await svc.cancel_scenes_for_character("char_b", reason="角色已禁用")
        assert cancelled_count == 1
        w1_after = await svc.get_scene(w1["scene_id"])
        assert w1_after["status"] == "cancelled"
        assert w1_after["report_status"] == "withheld"
        assert w1_after["error"] == "角色已禁用"
        assert (await svc.get_scene(done["scene_id"]))["status"] == "completed"

        # 3) cancel_scenes_for_world cancels active scenes in that world only
        w2 = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_extra_1",
            directive="等邻居醒了问一下",
            transport="phone",
            run_async=False,
        )
        assert w2["status"] == "waiting"
        ws.events.clear()
        world_cancelled = await svc.cancel_scenes_for_world("tide_town", reason="世界切换")
        assert world_cancelled == 1
        assert (await svc.get_scene(w2["scene_id"]))["status"] == "cancelled"
        assert any(
            ev == "backstage.directed.updated" and p["scene_id"] == w2["scene_id"] and p["status"] == "cancelled"
            for ev, p in ws.events
        )
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_poll_once_readonly_precheck_no_pingpong_and_no_limit3_starvation(tmp_path: Path) -> None:
    db, _, svc, _, llm, _, ws = await _init_scene_env(tmp_path, extra_chars=4)
    try:
        # Make char_extra_1, 2, 3 asleep; char_b awake
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id IN ('char_extra_1', 'char_extra_2', 'char_extra_3')"
        )
        now_dt = datetime.now(timezone.utc)
        future_exp = (now_dt + timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        past_exp = (now_dt - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        fixed_ts = "2026-01-01T00:00:00.000000Z"

        # Insert 3 asleep waiting scenes, 1 expired waiting scene, and a 4th awake waiting scene (past old LIMIT 3!)
        async with db.write_transaction() as conn:
            for idx, (sid, target, exp) in enumerate(
                [
                    ("scene_sleep_1", "char_extra_1", future_exp),
                    ("scene_sleep_2", "char_extra_2", future_exp),
                    ("scene_sleep_3", "char_extra_3", future_exp),
                    ("scene_expired", "char_extra_4", past_exp),
                    ("scene_awake_4", "char_b", future_exp),
                ]
            ):
                created = f"2026-01-01T00:00:0{idx}.000000Z"
                await conn.execute(
                    """
                    INSERT INTO directed_scenes
                      (scene_id, world_id, initiator_id, target_id, transport, room_id,
                       directive, status, report_status, report_policy, report_reason,
                       wake_target, source_message_id, source_room_key, report_message_id,
                       error, payload_json, created_at, updated_at, expires_at)
                    VALUES (?, 'tide_town', 'char_a', ?, 'phone', NULL,
                            '问一下情况', 'waiting', 'pending', 'never', '',
                            0, NULL, NULL, NULL, '', '{"max_turns":2}', ?, ?, ?)
                    """,
                    (sid, target, created, fixed_ts, exp),
                )

        ws.events.clear()
        launched = await svc.poll_once()
        assert launched == 1  # ONLY scene_awake_4 was launched!
        if "scene_awake_4" in svc._active_tasks:
            await svc._active_tasks["scene_awake_4"]

        # Expired scene marked failed with updated_at refreshed
        exp_row = await db.fetchone("SELECT status, updated_at FROM directed_scenes WHERE scene_id = 'scene_expired'")
        assert exp_row["status"] == "failed"
        assert exp_row["updated_at"] != fixed_ts

        # Sleeping scenes had ZERO DB writes (updated_at unchanged) and ZERO WS events!
        for sid in ("scene_sleep_1", "scene_sleep_2", "scene_sleep_3"):
            srow = await db.fetchone("SELECT status, updated_at FROM directed_scenes WHERE scene_id = ?", (sid,))
            assert srow["status"] == "waiting"
            assert srow["updated_at"] == fixed_ts
            assert not any(p.get("scene_id") == sid for _, p in ws.events)

        # 4th scene (past old LIMIT 3) completed!
        awake_row = await db.fetchone("SELECT status FROM directed_scenes WHERE scene_id = 'scene_awake_4'")
        assert awake_row["status"] == "completed"
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_recover_marks_running_failed_and_compensates_pending_report(tmp_path: Path) -> None:
    db, _, svc, timeline, _, _, _ = await _init_scene_env(tmp_path)
    try:
        old_ts = "2026-01-01T00:00:00.000000Z"
        future_exp = (datetime.now(timezone.utc) + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, room_id,
                   directive, status, report_status, report_policy, report_reason,
                   wake_target, source_message_id, source_room_key, report_message_id,
                   error, payload_json, created_at, updated_at, expires_at)
                VALUES
                  ('scene_crashed', 'tide_town', 'char_a', 'char_b', 'phone', NULL,
                   '问一下', 'running', 'pending', 'auto', '', 0, NULL, NULL, NULL, '', '{}', ?, ?, ?),
                  ('scene_orphan_rep', 'tide_town', 'char_a', 'char_b', 'phone', NULL,
                   '问苏晴在哪', 'completed', 'pending', 'auto', '', 0, NULL, NULL, NULL, '', '{}', ?, ?, ?)
                """,
                (old_ts, old_ts, future_exp, old_ts, old_ts, future_exp),
            )

        # Persist B's peer message for scene_orphan_rep so report compensation has real dialogue to relay
        await timeline.append_message(
            channel="phone",
            room_key="phone:peer:scene_orphan_rep",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="我在书店整理画集呢。",
            metadata={
                "directed_scene_id": "scene_orphan_rep",
                "directed_transport": "phone",
                "directed_role": "target",
                "directed_peer_name": "林小晚",
                "directed_user_present": False,
            },
        )

        # disable_scheduler=True -> does NOT spawn _worker poller, still recovers & compensates
        await svc.recover(disable_scheduler=True)
        assert svc._worker is None

        crashed = await db.fetchone("SELECT status, report_status, updated_at FROM directed_scenes WHERE scene_id = 'scene_crashed'")
        assert crashed["status"] == "failed"
        assert crashed["report_status"] == "withheld"
        assert crashed["updated_at"] != old_ts

        if "scene_orphan_rep" in svc._active_tasks:
            await svc._active_tasks["scene_orphan_rep"]
        await svc.flush_push_tasks()

        orphan = await svc.get_scene("scene_orphan_rep")
        assert orphan["report_status"] == "sent"
        assert orphan["report_message"] is not None
    finally:
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 8. Tag stripping & empty/broken-output protection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tag_sanitization_strips_thought_and_rejects_empty_or_meta_output(tmp_path: Path) -> None:
    # 1) Content with <thought>, <voice>, <pc_meta>, <move> gets cleanly stripped and thought extracted
    def tagged_handler(kw: dict[str, Any], _n: int) -> str:
        cid = kw.get("character_id")
        if cid == "char_a":
            return '<thought>先打个招呼</thought>{"content": "嗨<voice>你好</voice><pc_meta>secret</pc_meta><move>x</move>", "continue": true}'
        return '{"thought": "<think>回一句</think>心里想", "content": "我在看书呢[SILENT]", "continue": false}'

    db, _, svc, _, _, _, _ = await _init_scene_env(tmp_path, llm=StubLLM(handler=tagged_handler))
    try:
        res = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="打个招呼",
            transport="phone",
            report_policy="never",
            run_async=False,
        )
        assert res["status"] == "completed"
        assert res["messages"][0]["content"] == "嗨"
        assert res["messages"][0]["thought_content"] == "先打个招呼"
        assert res["messages"][1]["content"] == "我在看书呢"
        assert res["messages"][1]["thought_content"] == "心里想"

        # 2) Content that becomes empty after stripping tags MUST fail (no blank bubble saved!)
        svc.llm_client = StubLLM(handler=lambda _kw, _n: '{"content": "<thought>纯思考</thought>[SILENT]", "continue": false}')
        empty_res = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="测试空消息",
            transport="phone",
            report_policy="never",
            run_async=False,
        )
        assert empty_res["status"] == "failed"
        assert empty_res["messages"] == []

        # 3) Meta-label line ("思考：...") or broken JSON fragment MUST NOT be misparsed as dialogue!
        for bad_raw in ("思考：我该怎么回答呢", '{"content": "截断的 JSON'):
            svc.llm_client = StubLLM(handler=lambda _kw, _n, r=bad_raw: r)
            bad_res = await svc.create_scene(
                initiator_id="char_a",
                target_id="char_b",
                directive="测试异常结构",
                transport="phone",
                report_policy="never",
                run_async=False,
            )
            assert bad_res["status"] == "failed"
            assert bad_res["messages"] == []
    finally:
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 9. TurnOrchestrator async non-blocking delegation + AppError graceful fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_turn_orchestrator_nonblocking_delegation_followup_safe_and_apperror_fallback(tmp_path: Path) -> None:
    gate_event = asyncio.Event()

    class SlowTurnLLM(StubLLM):
        async def complete(self, **kwargs: Any) -> LLMResult:
            if (kwargs.get("manifest") or {}).get("source") == "directed_scene_turn":
                await gate_event.wait()
            return await super().complete(**kwargs)

        async def stream_chat(self, **kwargs: Any):
            from app.llm.client import LLMStreamChunk

            yield LLMStreamChunk(kind="content", delta="普通聊天回复收到啦")
            yield LLMStreamChunk(
                kind="done",
                result=LLMResult(
                    content="普通聊天回复收到啦",
                    thought_content="",
                    raw_reasoning="",
                    trace_id="tr_normal_chat",
                ),
            )

    llm = SlowTurnLLM()
    dec = StubDecisionClient(active=True)
    db, cfg, svc, timeline, _, _, ws = await _init_scene_env(
        tmp_path,
        llm=llm,
        decision_client=dec,
    )
    try:
        await db.set_config("user_room_id", "home_living")
        composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)
        orch = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=llm,
            prompt_composer=composer,
            timeline_service=timeline,
            ws_hub=ws,
            decision_client=dec,
            directed_scene_service=svc,
        )

        # 1) Delegation returns SSE directed_scene + done IMMEDIATELY without waiting for slow scene turns!
        events: list[dict[str, Any]] = []
        async for evt in orch.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_a"],
            content="你帮我问问苏晴在哪",
        ):
            events.append(evt)

        event_types = [e["type"] for e in events]
        assert "directed_scene" in event_types
        assert "done" in event_types
        ds_evt = next(e for e in events if e["type"] == "directed_scene")
        done_evt = next(e for e in events if e["type"] == "done")
        sid = ds_evt["scene"]["scene_id"]
        assert done_evt["directed_scene_id"] == sid
        assert ds_evt["initiator_name"] == "林小晚"
        assert ds_evt["target_name"] == "苏晴"
        # Room lock is already released while background scene is still running!
        assert not orch._get_room_lock("room:home_living").locked()

        # 2) Sending a follow-up normal message does NOT kill the background scene;
        #    AND sending a second delegation while busy triggers AppError -> graceful fallback to normal chat!
        fallback_events: list[dict[str, Any]] = []
        async for evt in orch.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_a"],
            content="再帮我问问苏晴今晚吃什么",
        ):
            fallback_events.append(evt)

        assert not any(e["type"] == "error" for e in fallback_events)
        assert any(
            e["type"] == "character_done" and "普通聊天回复收到啦" in str(e.get("content") or "")
            for e in fallback_events
        )
        # Original background scene was NOT cancelled by the follow-up user turn!
        still_running = await svc.get_scene(sid)
        assert still_running["status"] == "running"

        # Release background scene and verify it completes cleanly
        gate_event.set()
        if sid in svc._active_tasks:
            await svc._active_tasks[sid]
        await svc.flush_push_tasks()
        finished = await svc.get_scene(sid)
        assert finished["status"] == "completed"
        assert finished["report_status"] == "sent"
    finally:
        gate_event.set()
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 10. HTTP API contract: auth, 201 async/wait, extra='forbid', detail, cancel
# ---------------------------------------------------------------------------


def test_http_backstage_scenes_api_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")

    async def _seed() -> Settings:
        db, cfg, svc, _, _, _, _ = await _init_scene_env(tmp_path)
        await svc.shutdown()
        await db.close()
        return cfg

    cfg = asyncio.run(_seed())
    app = create_app(cfg)
    with TestClient(app) as client:
        # Auth required on all endpoints
        assert client.get("/api/backstage/scenes").status_code == 401
        assert client.post("/api/backstage/scenes", json={}).status_code == 401

        login = client.post("/api/auth/login", json={"password": cfg.admin_password})
        assert login.status_code == 200

        app.state.container.directed_scene_service.llm_client = StubLLM()
        app.state.container.directed_scene_service.push_dispatcher = StubPushDispatcher()

        # extra='forbid' rejects unknown body fields with 422
        bad = client.post(
            "/api/backstage/scenes",
            json={
                "initiator_id": "char_a",
                "target_id": "char_b",
                "directive": "问问苏晴在哪",
                "unexpected_field": 123,
            },
        )
        assert bad.status_code == 422

        # POST /api/backstage/scenes?wait=true returns 201 + DirectedSceneDetail
        created = client.post(
            "/api/backstage/scenes",
            params={"wait": "true"},
            json={
                "initiator_id": "char_a",
                "target_id": "char_b",
                "directive": "问问苏晴现在在书店干嘛",
                "transport": "phone",
                "report_policy": "always",
            },
        )
        assert created.status_code == 201
        body = created.json()
        assert body["status"] == "completed"
        assert isinstance(body["messages"], list) and len(body["messages"]) == 2
        assert all(m is not None for m in body["messages"])
        assert body["report_message"] is not None

        # GET /api/backstage/scenes with status filter
        listed = client.get("/api/backstage/scenes", params={"limit": 10, "status": "completed"})
        assert listed.status_code == 200
        assert len(listed.json()["scenes"]) == 1
        assert listed.json()["scenes"][0]["scene_id"] == body["scene_id"]

        # GET /api/backstage/scenes/{scene_id}
        detail = client.get(f"/api/backstage/scenes/{body['scene_id']}")
        assert detail.status_code == 200
        assert detail.json()["scene_id"] == body["scene_id"]

        # POST /api/backstage/scenes/{scene_id}/cancel on completed stays completed
        cancel_resp = client.post(f"/api/backstage/scenes/{body['scene_id']}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "completed"

        # Default POST /api/backstage/scenes (wait=false) returns 201 immediately asynchronously
        async_created = client.post(
            "/api/backstage/scenes",
            json={
                "initiator_id": "char_a",
                "target_id": "char_b",
                "directive": "再问问苏晴晚上吃什么",
                "transport": "phone",
                "report_policy": "never",
            },
        )
        assert async_created.status_code == 201
        assert async_created.json()["scene_id"].startswith("scene_")


@pytest.mark.asyncio
async def test_report_deferred_when_initiator_asleep_and_delivered_after_wake(tmp_path: Path) -> None:
    db, _, svc, _, llm, _, _ = await _init_scene_env(tmp_path, sleep_gate_enabled=True)
    try:
        # Put initiator A to sleep right after turn 2 finishes (before _report runs)
        async def sleep_a_after_b(_kw: dict[str, Any], n: int) -> None:
            if n == 2:
                await db.execute_write("UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = 'char_a'")

        llm.during = sleep_a_after_b
        res = await svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="问问苏晴下午有没有空",
            transport="phone",
            run_async=False,
        )
        assert res["status"] == "completed"
        assert res["report_status"] == "pending"
        assert res["report_message"] is None
        # No LLM call wasted on report while initiator is asleep!
        assert len(llm.calls) == 2

        # Poll while A is still asleep -> still pending, 0 extra LLM calls
        assert await svc.poll_once() == 0
        assert len(llm.calls) == 2

        # Wake A -> poll_once schedules report compensation and delivers report!
        await db.execute_write("UPDATE character_states SET sleep_state = 'awake' WHERE character_id = 'char_a'")
        launched = await svc.poll_once()
        assert launched == 1
        if res["scene_id"] in svc._active_tasks:
            await svc._active_tasks[res["scene_id"]]
        await svc.flush_push_tasks()
        final = await svc.get_scene(res["scene_id"])
        assert final["report_status"] == "sent"
        assert final["report_message"] is not None
    finally:
        await svc.shutdown()
        await db.close()
