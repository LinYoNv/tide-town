"""Unit & integration tests for Wave 2 semantic sleep-wake & phone emergency break-in decisions.

Covers:
1. Single-source export ``rest_gate.is_sleep_closing_message``;
2. In-person sleeping room semantic disambiguation (0ms awake room, 0ms emergency fast path,
   0ms do-not-wake fast path, ambiguous quiet care ``苏晴，晚安，好好睡吧`` kept asleep,
   ambiguous playful wake ``太阳晒屁股啦小懒虫`` woken, multi-sleeper selective ``wake_c{i}``,
   mixed-room normal chat 0ms TTFT, timeout/unconfigured seamless fallback to 0ms regex);
3. Phone sleeping emergency break-in decision (0ms awake/disabled, genuine non-keyword emergency
   ``我下楼崴脚动不了了`` wakes at ``>= 0.78``, figurative joke ``笑得肚子疼死了`` blocked at
   ``< 0.78``, exact threshold boundary, ``phone:group`` multi-sleeper deduplicated to MAX 1
   decision request per message including on timeout fallback);
4. End-to-end real ``DecisionClient`` + SQLite v15 ``decision_default`` route + ``httpx.MockTransport``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest

from app.chat import turn_orchestrator as to_mod
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator, _RoomGenerationRun
from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult, LLMStreamChunk
from app.llm.decision_client import DecisionAnswer, DecisionClient, DecisionResult
from app.llm.wire_inspector import WireInspector
from app.prompt.composer import PromptComposer
from app.world import rest_gate as rg_mod
from app.world.encounter_service import RoomEncounterService
from app.world.rest_gate import (
    MANUAL_WAKE_HOLD_CONFIG_KEY,
    RestGate,
    _is_sleep_closing_message,
    is_sleep_closing_message,
)


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any], **_kwargs: Any) -> int:
        self.events.append((event_type, dict(payload)))
        return 1

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]


class _StubChatLLM:
    """[STUB: LLM] Deterministic instant streaming chat stub."""

    def __init__(self, reply: str = "唔…怎么啦，我醒了。") -> None:
        self.reply = reply
        self.stream_calls: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        *,
        character_id: str | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[LLMStreamChunk]:
        idx = len(self.stream_calls) + 1
        self.stream_calls.append({"idx": idx, "character_id": character_id})
        yield LLMStreamChunk(kind="content", delta=self.reply)
        yield LLMStreamChunk(
            kind="done",
            result=LLMResult(
                content=self.reply,
                thought_content="",
                raw_reasoning="",
                trace_id=f"tr_sleep_chat_{idx}",
                provider_id="stub",
                model_id="stub-chat",
            ),
        )


class _StubDecisionClient:
    """[STUB: DecisionClient] Deterministic async decision mock."""

    def __init__(
        self,
        *,
        active: bool = True,
        answers_factory: Any = None,
        delay_s: float = 0.0,
        raise_exc: Exception | None = None,
    ) -> None:
        self.active = active
        self.answers_factory = answers_factory
        self.delay_s = delay_s
        self.raise_exc = raise_exc
        self.calls: list[dict[str, Any]] = []

    async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
        return self.active

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
        timeout_s: float | None = None,
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        task: str | None = None,
        **_kwargs: Any,
    ) -> DecisionResult:
        record = {
            "purpose": purpose,
            "state": state,
            "questions": dict(questions),
            "timeout_s": timeout_s,
            "manifest": dict(manifest or {}),
            "character_id": character_id,
            "task": task,
        }
        self.calls.append(record)
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.raise_exc is not None:
            raise self.raise_exc
        answers = self.answers_factory(questions, record) if callable(self.answers_factory) else {}
        return DecisionResult(
            answers=answers,
            model_id="stub-decision-sleep",
            provider_id="stub_dec",
            protocol="decision_gemini",
            trace_id=f"tr_sleep_dec_{len(self.calls)}",
        )


async def _setup_sleep_env(
    tmp_path: Path,
    *,
    char_states: dict[str, tuple[str, str, str]],
    decision_client: Any = None,
    sleep_gate_enabled: bool = True,
    user_room_id: str = "home_living",
) -> dict[str, Any]:
    """Create real SQLite v15 DB, RestGate, TimelineService, PromptComposer, and TurnOrchestrator.

    ``char_states`` maps ``char_id -> (name, room_id, sleep_state)``.
    """
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    now = utc_now_iso()
    for idx, (cid, (name, room_id, sleep_state)) in enumerate(char_states.items()):
        await db.execute_write(
            """
            INSERT INTO characters (id, name, persona_text, enabled, sort_order, created_at, updated_at)
            VALUES (?, ?, ?, 1, ?, ?, ?)
            """,
            (cid, name, f"你是{name}。", idx, now, now),
        )
        await db.execute_write(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
              mood_updated_at, sleep_state, busy_until, conditions_json,
              input_epoch, updated_at
            )
            VALUES (?, ?, '睡觉' , 'planned', 60, 6.0, 6.0, 6.0, 6.0, ?, ?, NULL, '[]', 1, ?)
            """,
            (cid, room_id, now, sleep_state, now),
        )
    await db.set_config("sleep_gate_enabled", sleep_gate_enabled)
    await db.set_config("user_room_id", user_room_id)
    await db.set_config("phone_debounce_enabled", False)

    ws_hub = _RecordingWSHub()
    timeline = TimelineService(db=db, settings=cfg)
    composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)
    rest_gate = RestGate(db=db, settings=cfg, decision_client=decision_client)
    llm = _StubChatLLM()
    orchestrator = TurnOrchestrator(
        db=db,
        settings=cfg,
        llm_client=llm,
        prompt_composer=composer,
        timeline_service=timeline,
        rest_gate=rest_gate,
        ws_hub=ws_hub,
        decision_client=decision_client,
    )
    return {
        "db": db,
        "cfg": cfg,
        "ws_hub": ws_hub,
        "timeline": timeline,
        "rest_gate": rest_gate,
        "llm": llm,
        "orchestrator": orchestrator,
    }


async def _sleep_state_of(db: Database, char_id: str) -> str:
    row = await db.fetchone(
        "SELECT sleep_state FROM character_states WHERE character_id = ?",
        (char_id,),
    )
    assert row is not None
    return str(row["sleep_state"])


def test_rest_gate_exports_single_source_is_sleep_closing_message() -> None:
    """Verify public alias is_sleep_closing_message points directly to _is_sleep_closing_message."""
    assert is_sleep_closing_message is _is_sleep_closing_message
    assert is_sleep_closing_message("晚安，早点睡吧") is True
    assert is_sleep_closing_message("还没睡吗？别直接睡了") is False


@pytest.mark.asyncio
async def test_in_person_awake_room_and_deterministic_fast_paths_zero_decision_calls(
    tmp_path: Path,
) -> None:
    """Awake room, strong emergency, and strong do-not-wake guard all run in 0ms with 0 decision calls."""
    dc = _StubDecisionClient(active=True)

    # 1. Awake room -> 0 decision calls
    env_awake = await _setup_sleep_env(
        tmp_path / "awake",
        char_states={"char_a": ("苏晴", "home_living", "awake")},
        decision_client=dc,
    )
    try:
        vis, speakers, notices = await env_awake["orchestrator"]._evaluate_in_person_sleep_isolation(
            room_id="home_living",
            room_key="room:home_living",
            present_char_ids=["char_a"],
            content="苏晴，晚安，好好睡吧",
        )
        assert vis == ["char_a"]
        assert speakers == ["char_a"]
        assert notices == []
        assert len(dc.calls) == 0
    finally:
        await env_awake["db"].close()

    # 2. Sleeping room + strong do-not-wake guard -> 0 decision calls, stays asleep
    env_sleep = await _setup_sleep_env(
        tmp_path / "sleep",
        char_states={"char_a": ("苏晴", "home_living", "asleep")},
        decision_client=dc,
    )
    try:
        vis, speakers, notices = await env_sleep["orchestrator"]._evaluate_in_person_sleep_isolation(
            room_id="home_living",
            room_key="room:home_living",
            present_char_ids=["char_a"],
            content="嘘，别吵醒苏晴，让她继续睡吧",
        )
        assert vis == []
        assert speakers == []
        assert len(notices) == 1
        assert await _sleep_state_of(env_sleep["db"], "char_a") == "asleep"
        assert len(dc.calls) == 0

        # 3. Sleeping room + strong emergency keyword -> 0 decision calls, wakes immediately
        vis2, speakers2, notices2 = await env_sleep["orchestrator"]._evaluate_in_person_sleep_isolation(
            room_id="home_living",
            room_key="room:home_living",
            present_char_ids=["char_a"],
            content="救命！着火了快醒醒",
        )
        assert vis2 == ["char_a"]
        assert speakers2 == ["char_a"]
        assert notices2 == []
        assert await _sleep_state_of(env_sleep["db"], "char_a") == "awake"
        assert len(dc.calls) == 0
    finally:
        await env_sleep["db"].close()


@pytest.mark.asyncio
async def test_in_person_sleep_semantic_quiet_care_vs_playful_wake(tmp_path: Path) -> None:
    """Ambiguous '苏晴，晚安，好好睡吧' stays asleep; '太阳晒屁股啦小懒虫' wakes up via 1 decision call."""
    def _answers(_q: dict[str, Any], call: dict[str, Any]) -> dict[str, DecisionAnswer]:
        assert call["task"] == "in_person_sleep_wake"
        assert call["timeout_s"] == pytest.approx(2.5)
        if "晚安" in call["state"]:
            return {"sleep_wake_action": DecisionAnswer(type="choice", choice="quiet_care_keep_asleep")}
        return {"sleep_wake_action": DecisionAnswer(type="choice", choice="wake_named_or_all")}

    dc = _StubDecisionClient(active=True, answers_factory=_answers)
    env = await _setup_sleep_env(
        tmp_path,
        char_states={"char_a": ("苏晴", "home_living", "asleep")},
        decision_client=dc,
    )
    try:
        # 1. Ambiguous quiet goodnight with vocative name (regex would false-wake!) -> decision keeps asleep
        vis1, spk1, notices1 = await env["orchestrator"]._evaluate_in_person_sleep_isolation(
            room_id="home_living",
            room_key="room:home_living",
            present_char_ids=["char_a"],
            content="苏晴，晚安，好好睡吧",
        )
        assert len(dc.calls) == 1
        assert vis1 == []
        assert spk1 == []
        assert len(notices1) == 1
        assert await _sleep_state_of(env["db"], "char_a") == "asleep"

        # 2. Ambiguous playful wake (regex would miss!) -> decision wakes sleeping character
        vis2, spk2, notices2 = await env["orchestrator"]._evaluate_in_person_sleep_isolation(
            room_id="home_living",
            room_key="room:home_living",
            present_char_ids=["char_a"],
            content="太阳晒屁股啦小懒虫",
        )
        assert len(dc.calls) == 2
        assert vis2 == ["char_a"]
        assert spk2 == ["char_a"]
        assert notices2 == []
        assert await _sleep_state_of(env["db"], "char_a") == "awake"
        wake_holds = await env["db"].get_config(MANUAL_WAKE_HOLD_CONFIG_KEY, {})
        assert "char_a" in wake_holds
    finally:
        await env["db"].close()


@pytest.mark.asyncio
async def test_in_person_multi_sleeper_selective_wake_and_mixed_room_zero_ttft(
    tmp_path: Path,
) -> None:
    """Multi-sleeper room wakes ONLY selected wake_c{i}; mixed-room normal chat incurs 0 decision calls."""
    def _answers(questions: dict[str, Any], _call: dict[str, Any]) -> dict[str, DecisionAnswer]:
        assert "wake_c0" in questions and "wake_c1" in questions
        return {
            "sleep_wake_action": DecisionAnswer(type="choice", choice="wake_named_or_all"),
            "wake_c0": DecisionAnswer(type="noul", noul=0.91),
            "wake_c1": DecisionAnswer(type="noul", noul=0.08),
        }

    dc = _StubDecisionClient(active=True, answers_factory=_answers)
    env = await _setup_sleep_env(
        tmp_path / "multi",
        char_states={
            "char_a": ("苏晴", "home_living", "asleep"),
            "char_b": ("林雪", "home_living", "asleep"),
        },
        decision_client=dc,
    )
    try:
        # Multi-sleeper global do-not-wake ("嘘，别吵醒苏晴和林雪") -> 0ms fast path, 0 decision calls!
        vis0, spk0, notices0 = await env["orchestrator"]._evaluate_in_person_sleep_isolation(
            room_id="home_living",
            room_key="room:home_living",
            present_char_ids=["char_a", "char_b"],
            content="嘘，别吵醒苏晴和林雪",
        )
        assert len(dc.calls) == 0
        assert vis0 == [] and spk0 == [] and len(notices0) == 2

        vis, spk, notices = await env["orchestrator"]._evaluate_in_person_sleep_isolation(
            room_id="home_living",
            room_key="room:home_living",
            present_char_ids=["char_a", "char_b"],
            content="苏晴，太阳晒屁股啦，林雪昨晚熬夜就先让她多睡会儿吧",
        )
        assert len(dc.calls) == 1
        assert vis == ["char_a"]
        assert spk == ["char_a"]
        assert [n["character_id"] for n in notices] == ["char_b"]
        assert await _sleep_state_of(env["db"], "char_a") == "awake"
        assert await _sleep_state_of(env["db"], "char_b") == "asleep"
    finally:
        await env["db"].close()

    # Mixed room: normal chat with awake peer does NOT call decision model (0ms TTFT)
    dc_mixed = _StubDecisionClient(active=True)
    env_mixed = await _setup_sleep_env(
        tmp_path / "mixed",
        char_states={
            "char_a": ("苏晴", "home_living", "awake"),
            "char_b": ("林雪", "home_living", "asleep"),
        },
        decision_client=dc_mixed,
    )
    try:
        for everyday_text in (
            "苏晴，中午我们吃拉面还是盖饭？",
            "苏晴，这个看起来不错呀",
            "听起来挺好的，我们就这样定吧",
            "我想起来一件事要跟你说",
            "你笑起来真好看",
            "说起来今天天气挺舒服的",
            "拿起来看看这个杯子",
        ):
            vis, spk, notices = await env_mixed["orchestrator"]._evaluate_in_person_sleep_isolation(
                room_id="home_living",
                room_key="room:home_living",
                present_char_ids=["char_a", "char_b"],
                content=everyday_text,
            )
            assert vis == ["char_a"]
            assert spk == ["char_a"]
            assert notices == []
            assert len(dc_mixed.calls) == 0, f"Mixed-room everyday text wrongly triggered decision: {everyday_text!r}"
            assert await _sleep_state_of(env_mixed["db"], "char_b") == "asleep"
    finally:
        await env_mixed["db"].close()


@pytest.mark.asyncio
async def test_in_person_sleep_decision_timeout_falls_back_to_0ms_regex(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Timeout or exception in in-person sleep decision logs WARNING and seamlessly falls back to 0ms regex."""
    monkeypatch.setattr(to_mod, "_IN_PERSON_SLEEP_DECISION_TIMEOUT_S", 0.2)
    dc_timeout = _StubDecisionClient(active=True, delay_s=0.6)
    env = await _setup_sleep_env(
        tmp_path,
        char_states={"char_a": ("苏晴", "home_living", "asleep")},
        decision_client=dc_timeout,
    )
    try:
        with caplog.at_level(logging.WARNING, logger=to_mod.logger.name):
            # Fallback to 0ms regex: "苏晴醒醒" still wakes up cleanly despite decision timeout!
            vis, spk, notices = await env["orchestrator"]._evaluate_in_person_sleep_isolation(
                room_id="home_living",
                room_key="room:home_living",
                present_char_ids=["char_a"],
                content="苏晴醒醒，该吃早饭了",
            )
        assert len(dc_timeout.calls) == 1
        assert vis == ["char_a"]
        assert spk == ["char_a"]
        assert notices == []
        assert await _sleep_state_of(env["db"], "char_a") == "awake"
        assert any("timed out" in r.getMessage() for r in caplog.records)
    finally:
        await env["db"].close()


@pytest.mark.asyncio
async def test_phone_sleep_emergency_decision_genuine_vs_joke_and_threshold(
    tmp_path: Path,
) -> None:
    """Genuine non-keyword emergency wakes (>= 0.78); joke with '疼死了' blocked (< 0.78); awake is 0 calls."""
    noul_holder = {"val": 0.06}

    def _answers(questions: dict[str, Any], call: dict[str, Any]) -> dict[str, DecisionAnswer]:
        assert "is_genuine_emergency" in questions
        assert call["task"] == "phone_sleep_emergency"
        return {"is_genuine_emergency": DecisionAnswer(type="noul", noul=noul_holder["val"])}

    dc = _StubDecisionClient(active=True, answers_factory=_answers)
    env = await _setup_sleep_env(
        tmp_path,
        char_states={
            "char_awake": ("苏晴", "home_kitchen", "awake"),
            "char_asleep": ("林雪", "home_bath", "asleep"),
        },
        decision_client=dc,
    )
    try:
        rg: RestGate = env["rest_gate"]

        # 1. Awake character -> 0 decision calls
        res_awake = await rg.evaluate_phone_message("char_awake", "哈哈笑得肚子疼死了")
        assert res_awake["action"] == "reply_now"
        assert len(dc.calls) == 0

        # 2. Joke with 0ms keyword "疼死了" -> decision returns 0.06 < 0.78 -> stays asleep!
        noul_holder["val"] = 0.06
        res_joke = await rg.evaluate_phone_message("char_asleep", "哈哈哈哈笑得肚子疼死了")
        assert res_joke["action"] == "defer_asleep"
        assert len(dc.calls) == 1
        assert await _sleep_state_of(env["db"], "char_asleep") == "asleep"

        # 3. Just below 0.78 threshold (0.77) -> still blocked
        noul_holder["val"] = 0.77
        res_below = await rg.evaluate_phone_message("char_asleep", "我有点不舒服")
        assert res_below["action"] == "defer_asleep"
        assert await _sleep_state_of(env["db"], "char_asleep") == "asleep"

        # 4. Genuine non-keyword emergency "下楼崴脚动不了" at 0.91 >= 0.78 -> wakes & sets wake hold!
        noul_holder["val"] = 0.91
        res_real = await rg.evaluate_phone_message("char_asleep", "我下楼崴脚动不了了，能来扶我一下吗")
        assert res_real["action"] == "wake_and_reply"
        assert res_real["reason"] == "emergency_decision"
        assert await _sleep_state_of(env["db"], "char_asleep") == "awake"
        wake_holds = await env["db"].get_config(MANUAL_WAKE_HOLD_CONFIG_KEY, {})
        assert "char_asleep" in wake_holds
    finally:
        await env["db"].close()


@pytest.mark.asyncio
async def test_phone_group_multi_sleeper_deduplicates_emergency_decision_to_one_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """In phone:group with multiple sleeping residents, emergency decision runs AT MOST ONCE per message."""
    dc_real = _StubDecisionClient(
        active=True,
        answers_factory=lambda _q, _c: {
            "is_genuine_emergency": DecisionAnswer(type="noul", noul=0.92),
        },
    )
    env = await _setup_sleep_env(
        tmp_path / "group_ok",
        char_states={
            "char_a": ("苏晴", "home_kitchen", "awake"),
            "char_b": ("林雪", "home_char_a_bedroom", "asleep"),
            "char_c": ("夏梨", "home_char_b_bedroom", "asleep"),
        },
        decision_client=dc_real,
    )
    try:
        events: list[dict[str, Any]] = []
        async for evt in env["orchestrator"].send_turn(
            channel="phone",
            room_key="phone:group",
            visible_char_ids=["char_a", "char_b", "char_c"],
            content="我下楼崴脚动不了了，谁能下来扶我一下",
        ):
            events.append(evt)
        await env["orchestrator"].flush_post_turn_tasks(timeout=5.0)

        # Exactly 1 emergency decision call for the entire 3-person group (2 sleepers)!
        emerg_calls = [c for c in dc_real.calls if c["task"] == "phone_sleep_emergency"]
        assert len(emerg_calls) == 1
        assert await _sleep_state_of(env["db"], "char_b") == "awake"
        assert await _sleep_state_of(env["db"], "char_c") == "awake"
        woke_ws = [p["character_id"] for p in env["ws_hub"].by_type("character.woke_up")]
        assert set(woke_ws) == {"char_b", "char_c"}
    finally:
        await env["db"].close()

    # Timeout fallback in phone:group with 2 sleepers -> ALSO at most 1 decision attempt, falls back to 0ms keywords!
    monkeypatch.setattr(rg_mod, "DEFAULT_PHONE_EMERGENCY_DECISION_TIMEOUT_S", 0.2)
    dc_timeout = _StubDecisionClient(active=True, delay_s=0.6)
    env_to = await _setup_sleep_env(
        tmp_path / "group_timeout",
        char_states={
            "char_b": ("林雪", "home_char_a_bedroom", "asleep"),
            "char_c": ("夏梨", "home_char_b_bedroom", "asleep"),
        },
        decision_client=dc_timeout,
    )
    try:
        with caplog.at_level(logging.WARNING, logger=rg_mod.logger.name):
            async for _ in env_to["orchestrator"].send_turn(
                channel="phone",
                room_key="phone:group",
                visible_char_ids=["char_b", "char_c"],
                content="我发烧到39度了，救命",
            ):
                pass
            await env_to["orchestrator"].flush_post_turn_tasks(timeout=5.0)

        emerg_calls_to = [c for c in dc_timeout.calls if c["task"] == "phone_sleep_emergency"]
        assert len(emerg_calls_to) == 1
        # Both fell back to 0ms emergency keywords ("发烧"/"救命") and woke up cleanly!
        assert await _sleep_state_of(env_to["db"], "char_b") == "awake"
        assert await _sleep_state_of(env_to["db"], "char_c") == "awake"
        assert any("timed out" in r.getMessage() for r in caplog.records)
    finally:
        await env_to["db"].close()


@pytest.mark.asyncio
async def test_real_decision_client_wire_e2e_sleep_and_phone_emergency(tmp_path: Path) -> None:
    """Real DecisionClient + v15 decision_default route + httpx.MockTransport end-to-end test."""
    wire_requests: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_requests.append({"url": str(request.url), "body": body})
        questions = body.get("questions") or {}
        answers: dict[str, Any] = {}
        if "is_genuine_emergency" in questions:
            answers["is_genuine_emergency"] = {"type": "noul", "noul": 0.89}
        if "sleep_wake_action" in questions:
            answers["sleep_wake_action"] = {"type": "choice", "choice": "quiet_care_keep_asleep"}
        return httpx.Response(
            200,
            json={
                "answers": answers,
                "usage": {"input_tokens": 120, "output_tokens": 12, "total_tokens": 132},
            },
        )

    cfg = Settings(data_dir=tmp_path / "wire_data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    try:
        secrets = SecretManager(cfg.secret_path)
        wire_inspector = WireInspector(db=db, settings=cfg)
        now = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO providers (id, name, protocol, base_url, api_key_enc, enabled, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                "prov_dec_real",
                "Test Decision",
                "decision_gemini",
                "https://decision.example.test/v1beta",
                secrets.encrypt("dummy-test-key"),
                now,
                now,
            ),
        )
        await db.execute_write(
            """
            UPDATE model_routes
            SET provider_id = ?, model_id = ?, updated_at = ?
            WHERE purpose = 'decision_default'
            """,
            ("prov_dec_real", "gemini-decision-2", now),
        )
        await db.execute_write(
            """
            INSERT INTO characters (id, name, persona_text, enabled, sort_order, created_at, updated_at)
            VALUES ('char_a', '苏晴', '你是苏晴。', 1, 0, ?, ?)
            """,
            (now, now),
        )
        await db.execute_write(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
              mood_updated_at, sleep_state, busy_until, conditions_json,
              input_epoch, updated_at
            )
            VALUES ('char_a', 'home_living', '熟睡', 'planned', 60, 6.0, 6.0, 6.0, 6.0, ?, 'asleep', NULL, '[]', 1, ?)
            """,
            (now, now),
        )
        await db.set_config("sleep_gate_enabled", True)

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        dc = DecisionClient(
            db=db,
            settings=cfg,
            secrets=secrets,
            wire_inspector=wire_inspector,
            http_client=http_client,
        )
        try:
            rest_gate = RestGate(db=db, settings=cfg, decision_client=dc)
            timeline = TimelineService(db=db, settings=cfg)
            composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)
            orch = TurnOrchestrator(
                db=db,
                settings=cfg,
                llm_client=_StubChatLLM(),
                prompt_composer=composer,
                timeline_service=timeline,
                rest_gate=rest_gate,
                decision_client=dc,
            )

            # 1. In-person quiet goodnight stays asleep via real DecisionClient
            vis, spk, notices = await orch._evaluate_in_person_sleep_isolation(
                room_id="home_living",
                room_key="room:home_living",
                present_char_ids=["char_a"],
                content="苏晴，晚安，好好睡吧",
            )
            assert vis == [] and spk == [] and len(notices) == 1
            assert await _sleep_state_of(db, "char_a") == "asleep"

            # 2. Phone genuine non-keyword emergency wakes via real DecisionClient
            phone_res = await rest_gate.evaluate_phone_message("char_a", "我下楼崴脚动不了了")
            assert phone_res["action"] == "wake_and_reply"
            assert phone_res["reason"] == "emergency_decision"
            assert await _sleep_state_of(db, "char_a") == "awake"

            assert len(wire_requests) == 2
            traces = await db.fetchall("SELECT purpose, manifest_json, status FROM llm_call_traces ORDER BY id ASC")
            tasks = [json.loads(r["manifest_json"]).get("task") for r in traces]
            assert "in_person_sleep_wake" in tasks
            assert "phone_sleep_emergency" in tasks
            assert all(r["status"] == "ok" for r in traces)
        finally:
            await dc.aclose()
            await http_client.aclose()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p1_5_concurrent_sleeping_room_messages_preserve_order_and_never_cancel_newer_turn(
    tmp_path: Path,
) -> None:
    """[P1-5] Concurrent A (slow sleep decision) + B (0ms emergency wake) preserve timeline order,
    never cancel newer B, and recheck latest sleep_state after async decision return."""
    started_a = asyncio.Event()

    class _SlowDecisionClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
            return True

        async def decide(
            self,
            *,
            purpose: str,
            state: str,
            questions: dict[str, Any],
            task: str | None = None,
            cancel_event: asyncio.Event | None = None,
            **_kwargs: Any,
        ) -> DecisionResult:
            self.calls.append({"task": task, "state": state, "cancel_event": cancel_event})
            if task == "in_person_sleep_wake":
                started_a.set()
                await asyncio.sleep(2.0)
                return DecisionResult(
                    answers={"sleep_wake_action": DecisionAnswer(type="choice", choice="quiet_care_keep_asleep")},
                    model_id="stub-dec",
                    provider_id="stub",
                    protocol="decision_gemini",
                    trace_id="tr_slow_a",
                )
            return DecisionResult(
                answers={},
                model_id="stub-dec",
                provider_id="stub",
                protocol="decision_gemini",
                trace_id="tr_other",
            )

    dc = _SlowDecisionClient()
    env = await _setup_sleep_env(
        tmp_path / "concurrent_in_person",
        char_states={"char_a": ("苏晴", "home_living", "asleep")},
        decision_client=dc,
    )
    try:
        orch: TurnOrchestrator = env["orchestrator"]

        async def _collect_send(content: str) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            async for evt in orch.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=["char_a"],
                content=content,
            ):
                out.append(evt)
            return out

        t0 = time.monotonic()
        task_a = asyncio.create_task(_collect_send("苏晴，晚安，好好睡吧"))
        await asyncio.wait_for(started_a.wait(), timeout=2.0)
        # B arrives while A is awaiting slow remote sleep decision; B is 0ms emergency fast path!
        task_b = asyncio.create_task(_collect_send("救命！着火了快醒醒"))
        events_a, events_b = await asyncio.wait_for(asyncio.gather(task_a, task_b), timeout=3.0)
        elapsed = time.monotonic() - t0
        await orch.flush_post_turn_tasks(timeout=5.0)

        # Must NOT stall B for A's 2.0s slow HTTP wait!
        assert elapsed < 1.2, f"Newer emergency message B stalled behind A's slow HTTP wait: {elapsed:.2f}s"

        # A was superseded cleanly; B was NOT cancelled and produced char_a's reply!
        assert any(e.get("type") == "user_saved" for e in events_a)
        assert any(e.get("type") == "superseded" for e in events_a)
        assert not any(e.get("type") == "character_done" for e in events_a)

        assert any(e.get("type") == "user_saved" for e in events_b)
        assert not any(e.get("type") == "superseded" for e in events_b)
        assert any(e.get("type") == "character_done" and e.get("character_id") == "char_a" for e in events_b)
        assert await _sleep_state_of(env["db"], "char_a") == "awake"

        # Timeline order strictly preserved: seq(A) < seq(B) < seq(reply)
        rows = await env["db"].fetchall(
            "SELECT seq, sender_type, content FROM timeline_messages WHERE room_key = 'room:home_living' ORDER BY seq ASC"
        )
        assert len(rows) == 3
        assert rows[0]["sender_type"] == "user" and rows[0]["content"] == "苏晴，晚安，好好睡吧"
        assert rows[1]["sender_type"] == "user" and rows[1]["content"] == "救命！着火了快醒醒"
        assert rows[2]["sender_type"] == "character"
        assert int(rows[0]["seq"]) < int(rows[1]["seq"]) < int(rows[2]["seq"])

        # Defense-in-depth: _register_room_turn refuses stale ingress_seq preemption
        run_new = _RoomGenerationRun(run_id="run_new", room_key="room:fence_test", channel="in_person", kind="send")
        run_old = _RoomGenerationRun(run_id="run_old", room_key="room:fence_test", channel="in_person", kind="send")
        _, active_new = orch._register_room_turn("room:fence_test", run_new, ingress_seq=5)
        prev_for_old, stale_turn = orch._register_room_turn("room:fence_test", run_old, ingress_seq=3)
        assert prev_for_old is None
        assert not active_new.cancel_event.is_set()
        assert run_old.superseded is True
        assert stale_turn.cancel_event.is_set()
    finally:
        await env["db"].close()

    # Part 2: Post-decision sleep_state recheck — if char_a wakes externally while decision is in flight,
    # stale pre-HTTP asleep snapshot MUST NOT hide message or emit defer_asleep!
    env_recheck = await _setup_sleep_env(
        tmp_path / "recheck_sleep_state",
        char_states={"char_a": ("苏晴", "home_living", "asleep")},
    )
    try:
        class _WakeMidflightDecisionClient:
            async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
                return True

            async def decide(self, **_kwargs: Any) -> DecisionResult:
                # External manual/schedule wake happens while remote decision is in flight
                await env_recheck["db"].execute_write(
                    "UPDATE character_states SET sleep_state = 'awake' WHERE character_id = 'char_a'"
                )
                return DecisionResult(
                    answers={"sleep_wake_action": DecisionAnswer(type="choice", choice="quiet_care_keep_asleep")},
                    model_id="stub-dec",
                    provider_id="stub",
                    protocol="decision_gemini",
                    trace_id="tr_recheck",
                )

        env_recheck["orchestrator"].set_decision_client(_WakeMidflightDecisionClient())
        vis, speakers, notices = await env_recheck["orchestrator"]._evaluate_in_person_sleep_isolation(
            room_id="home_living",
            room_key="room:home_living",
            present_char_ids=["char_a"],
            content="苏晴，晚安，好好睡吧",
        )
        assert vis == ["char_a"]
        assert speakers == ["char_a"]
        assert notices == []
    finally:
        await env_recheck["db"].close()

    # Part 3: Phone concurrent A (slow emergency decision) + B (newer real emergency) preserves order & never cancels B
    phone_started_a = asyncio.Event()

    class _PhoneRaceDecisionClient:
        async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
            return True

        async def decide(self, *, state: str = "", task: str | None = None, **_kwargs: Any) -> DecisionResult:
            if task == "phone_sleep_emergency":
                if "笑得肚子疼死了" in state:
                    phone_started_a.set()
                    await asyncio.sleep(2.0)
                    return DecisionResult(
                        answers={"is_genuine_emergency": DecisionAnswer(type="noul", noul=0.05)},
                        model_id="stub-dec",
                        provider_id="stub",
                        protocol="decision_gemini",
                        trace_id="tr_phone_a",
                    )
                return DecisionResult(
                    answers={"is_genuine_emergency": DecisionAnswer(type="noul", noul=0.95)},
                    model_id="stub-dec",
                    provider_id="stub",
                    protocol="decision_gemini",
                    trace_id="tr_phone_b",
                )
            return DecisionResult(
                answers={},
                model_id="stub-dec",
                provider_id="stub",
                protocol="decision_gemini",
                trace_id="tr_phone_other",
            )

    env_phone = await _setup_sleep_env(
        tmp_path / "concurrent_phone",
        char_states={"char_a": ("苏晴", "home_kitchen", "asleep")},
        decision_client=_PhoneRaceDecisionClient(),
        user_room_id="home_living",
    )
    try:
        orch_p: TurnOrchestrator = env_phone["orchestrator"]

        async def _collect_phone(content: str) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            async for evt in orch_p.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content=content,
            ):
                out.append(evt)
            return out

        t0 = time.monotonic()
        p_a = asyncio.create_task(_collect_phone("哈哈笑得肚子疼死了"))
        await asyncio.wait_for(phone_started_a.wait(), timeout=2.0)
        p_b = asyncio.create_task(_collect_phone("我下楼崴脚动不了了，快来扶我"))
        ev_pa, ev_pb = await asyncio.wait_for(asyncio.gather(p_a, p_b), timeout=3.0)
        elapsed_p = time.monotonic() - t0
        await orch_p.flush_post_turn_tasks(timeout=5.0)

        assert elapsed_p < 1.2
        assert any(e.get("type") == "superseded" for e in ev_pa)
        assert not any(e.get("type") == "superseded" for e in ev_pb)
        assert any(e.get("type") == "character_done" and e.get("character_id") == "char_a" for e in ev_pb)
        assert await _sleep_state_of(env_phone["db"], "char_a") == "awake"

        prows = await env_phone["db"].fetchall(
            "SELECT seq, sender_type, content FROM timeline_messages WHERE room_key = 'phone:dm:char_a' ORDER BY seq ASC"
        )
        assert len(prows) == 3
        assert prows[0]["content"] == "哈哈笑得肚子疼死了"
        assert prows[1]["content"] == "我下楼崴脚动不了了，快来扶我"
        assert prows[2]["sender_type"] == "character"
        assert int(prows[0]["seq"]) < int(prows[1]["seq"]) < int(prows[2]["seq"])
    finally:
        await env_phone["db"].close()


@pytest.mark.asyncio
async def test_p2_7_user_speech_cancels_inflight_encounter_decision_before_sleep_wait(
    tmp_path: Path,
) -> None:
    """[P2-7] User speech cancels in-flight RoomEncounterService decision IMMEDIATELY at L4544
    before async deep-sleep decision wait (not delayed until post-persist L4708)."""
    daytime_now = datetime(2026, 4, 15, 14, 0, tzinfo=timezone(timedelta(hours=8)))
    enc_dec_started = asyncio.Event()
    enc_cancel_holder: dict[str, asyncio.Event | None] = {"ev": None}
    cancelled_before_sleep_decision = {"flag": False}

    class _CoordinatedDecisionClient:
        async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
            return True

        async def decide(
            self,
            *,
            task: str | None = None,
            cancel_event: asyncio.Event | None = None,
            **_kwargs: Any,
        ) -> DecisionResult:
            if task == "room_encounter_gate":
                enc_cancel_holder["ev"] = cancel_event
                enc_dec_started.set()
                assert cancel_event is not None
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=2.0)
                    raise asyncio.CancelledError
                except asyncio.TimeoutError:
                    return DecisionResult(
                        answers={"should_greet": DecisionAnswer(type="noul", noul=0.95)},
                        model_id="stub-dec",
                        provider_id="stub",
                        protocol="decision_gemini",
                        trace_id="tr_enc",
                    )
            if task == "in_person_sleep_wake":
                # Verify encounter decision cancel_event was ALREADY set BEFORE deep-sleep wait finishes
                # (and well before L4708 notify_user_room_message)!
                ev = enc_cancel_holder["ev"]
                cancelled_before_sleep_decision["flag"] = bool(ev is not None and ev.is_set())
                await asyncio.sleep(0.25)
                return DecisionResult(
                    answers={"sleep_wake_action": DecisionAnswer(type="choice", choice="quiet_care_keep_asleep")},
                    model_id="stub-dec",
                    provider_id="stub",
                    protocol="decision_gemini",
                    trace_id="tr_sleep",
                )
            return DecisionResult(
                answers={},
                model_id="stub-dec",
                provider_id="stub",
                protocol="decision_gemini",
                trace_id="tr_other",
            )

    dc = _CoordinatedDecisionClient()
    env = await _setup_sleep_env(
        tmp_path / "p2_7_encounter_cancel",
        char_states={
            "char_a": ("苏晴", "home_living", "asleep"),
            "char_b": ("林雪", "home_living", "awake"),
        },
        decision_client=dc,
    )
    try:
        orch: TurnOrchestrator = env["orchestrator"]
        encounter_turn_calls: list[Any] = []

        class _EncOrchProxy:
            def is_room_busy(self, room_key: str) -> bool:
                return orch.is_room_busy(room_key)

            async def run_room_encounter_turn(self, ctx: Any) -> dict[str, Any]:
                encounter_turn_calls.append(ctx)
                return {"status": "replied", "spoken": True}

            def cancel_room_encounters(self, room_id_or_key: str, *, reason: str = "user_left_room") -> int:
                return orch.cancel_room_encounters(room_id_or_key, reason=reason)

        enc_svc = RoomEncounterService(
            db=env["db"],
            turn_orchestrator=_EncOrchProxy(),
            decision_client=dc,
            debounce_seconds=0.0,
            now_fn=lambda: daytime_now,
        )
        orch.set_encounter_service(enc_svc)

        # Unit check: cancel_pending_room_decision sets & clears cancel_event WITHOUT resetting unanswered count
        probe_ev = asyncio.Event()
        enc_svc._room_decision_cancel_events["home_living"] = {probe_ev}
        enc_svc._unanswered_casual_count_by_room["home_living"] = 2
        enc_svc.cancel_pending_room_decision("home_living")
        assert probe_ev.is_set()
        assert "home_living" not in enc_svc._room_decision_cancel_events
        assert enc_svc._unanswered_casual_count_by_room["home_living"] == 2
        enc_svc._unanswered_casual_count_by_room["home_living"] = 0

        class _ArrivalEvt:
            def __init__(self) -> None:
                self.character_id = "char_b"
                self.from_room_id = "home_kitchen"
                self.to_room_id = "home_living"
                self.source = "schedule"
                self.walk_id = "w_p2_7"
                self.early_arrival = False
                self.arrived_at = daytime_now.timestamp() - 2.0

        enc_svc._pending_by_room["home_living"] = [enc_svc._normalize_arrival_event(_ArrivalEvt())]
        flush_task = asyncio.create_task(enc_svc._flush_room_encounters("home_living"))
        await asyncio.wait_for(enc_dec_started.wait(), timeout=2.0)

        # Now user speaks in home_living mentioning sleeping char_a (triggers 0.25s sleep decision).
        async for _ in orch.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_a", "char_b"],
            content="苏晴，晚安，好好睡吧",
        ):
            pass
        await orch.flush_post_turn_tasks(timeout=5.0)

        flush_res = await asyncio.wait_for(flush_task, timeout=2.0)
        assert cancelled_before_sleep_decision["flag"] is True
        assert flush_res["triggered"] == []
        assert encounter_turn_calls == []
    finally:
        await env["db"].close()
