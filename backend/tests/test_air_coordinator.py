"""Comprehensive tests for M3-Step1 AirCoordinator (M3-01, M3-02, M3-03) on pure decision models:
- Single-character 0-overhead bypass & empty room handling
- Room-level asyncio.Lock serialization (same room serial, distinct rooms parallel)
- Shared blackboard strict co-visibility isolation, recalled exclusion, limit=8, 240s presence window
- M3-01: 0ms Level 1 (@mention), Level 2 (group wake words), Level 3 (data-driven alias order),
  plus strict sequential execution proving character A sees character B's complete reply
- M3-02: Dual-route concurrent decision-model race (5s slow vs 0.05s fast -> <0.6s & slow cancelled),
  invalid-decision/error failover to second route, all-timeout/error/unconfigured fallback_recent + warning log,
  real DecisionClient + WireInspector + MockTransport integration (decision_systemone & decision_gemini),
  single-route degradation, and zero fallback to chat_main / utility_default
- Zero-bubble silence & cancellation handling (cancelled empty-target turn & initial [SILENT] swallow)
- M3-03: Controlled followup chain (max_bot_chain=1 cap, max_bot_chain=99 hard-clamped to 4,
  2-character anti-ping-pong protection, initial_followup=True, [SILENT] bubble swallow +
  immediate termination, self-mention safety, human turn chain reset)
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

import app.chat.air_coordinator as air_mod
from app.chat.air_coordinator import (
    DECISION_PROTOCOLS,
    DEFAULT_FOLLOWUP_JUDGE_TIMEOUT_S,
    DEFAULT_INITIAL_MAX_TARGETS,
    DEFAULT_JUDGE_TIMEOUT_S,
    DEFAULT_MAX_BOT_CHAIN,
    MAX_BOT_CHAIN_HARD_LIMIT,
    AirCoordinator,
    AirDecision,
    CharacterProfile,
    SharedBlackboard,
    build_followup_decision_request,
    build_initial_air_decision_request,
    candidate_option_key,
    candidate_speak_question_key,
    clamp_max_bot_chain,
    interpret_followup_decision,
    interpret_initial_air_decision,
    is_silent_reply,
    match_alias_mentions,
    truncate_short_bio,
)
from app.chat.timeline_service import TimelineService
from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.decision_client import DecisionAnswer, DecisionClient, DecisionResult
from app.llm.wire_inspector import WireInspector
from app.prompt.composer import PromptComposer

_ASCII_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class _ForbidChatLLMStub:
    """[STUB: Canary LLMClient] Fails immediately if AirCoordinator ever calls ordinary chat LLM."""

    def __init__(self) -> None:
        self.complete_calls: list[dict[str, Any]] = []
        self.resolve_calls: list[str] = []

    async def resolve_route(self, purpose: str) -> Any:
        self.resolve_calls.append(purpose)
        raise AssertionError(f"AirCoordinator must NEVER call llm_client.resolve_route({purpose!r})")

    async def complete(self, **kwargs: Any) -> Any:
        self.complete_calls.append(kwargs)
        raise AssertionError(f"AirCoordinator must NEVER call llm_client.complete(): {kwargs!r}")


async def _setup_env(
    tmp_path: Path,
) -> tuple[Settings, Database, SecretManager, WireInspector, _ForbidChatLLMStub, TimelineService, PromptComposer]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="AirTestPassword!1")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)
    canary_llm = _ForbidChatLLMStub()
    timeline = TimelineService(db=db, settings=settings)
    composer = PromptComposer(db=db, settings=settings, timeline_service=timeline)

    now_iso = utc_now_iso()
    long_bio_a = "温和细腻的室友，热爱手冲咖啡与旧书店。" + ("喜欢在雨天听黑胶唱片并写手账记录生活点滴。" * 8)
    assert len(long_bio_a) > 120

    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO providers
              (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
            VALUES (?, ?, 'openai_chat', ?, ?, 1, '["main-rp-model"]', 1, ?, ?)
            """,
            ("prov_main", "Main RP", "http://main-rp.test/v1", secrets.encrypt("sk-main"), now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO providers
              (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
            VALUES (?, ?, 'openai_chat', ?, ?, 0, '["util-chat-model"]', 1, ?, ?)
            """,
            ("prov_util", "Utility Chat", "http://util.test/v1", secrets.encrypt("sk-util"), now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO providers
              (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
            VALUES (?, ?, 'decision_systemone', ?, ?, 0, '["jev-latest"]', 1, ?, ?)
            """,
            ("prov_judge_a", "Decision SystemOne A", "http://judge-a.test/v1", secrets.encrypt("sk-ja"), now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO providers
              (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
            VALUES (?, ?, 'decision_gemini', ?, ?, 0, '["gemini-decision-preview"]', 1, ?, ?)
            """,
            (
                "prov_judge_b",
                "Decision Gemini B",
                "http://judge-b.test/v1beta",
                secrets.encrypt("sk-jb"),
                now_iso,
                now_iso,
            ),
        )

        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_main', model_id = 'main-rp-model', updated_at = ? WHERE purpose = 'chat_main'",
            (now_iso,),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_util', model_id = 'util-chat-model', updated_at = ? WHERE purpose = 'utility_default'",
            (now_iso,),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_judge_a', model_id = 'jev-latest', updated_at = ? WHERE purpose = 'air_judge_a'",
            (now_iso,),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_judge_b', model_id = 'gemini-decision-preview', updated_at = ? WHERE purpose = 'air_judge_b'",
            (now_iso,),
        )

        # Two characters: char_a (sort_order=0) and char_b (sort_order=1)
        await conn.execute(
            """
            INSERT INTO characters
              (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES
              ('char_a', '角色A', '["林晚", "晚晚", "Al"]', ?, '你是角色A（林晚）。', 0, 1, ?, ?),
              ('char_b', '角色B', '["苏晴", "晴晴", "Bea"]', '元气直率的咖啡师室友，爱接梗吐槽。', '你是角色B（苏晴）。', 1, 1, ?, ?)
            """,
            (long_bio_a, now_iso, now_iso, now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, mood_updated_at, updated_at)
            VALUES
              ('char_a', 'home_living', '在客厅看书', ?, ?),
              ('char_b', 'home_living', '在客厅泡咖啡', ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso),
        )

    return settings, db, secrets, wire, canary_llm, timeline, composer


class RecordingStubDecisionClient:
    """[STUB: DecisionClient] Controllable async stub for testing exact decision call counts, latency, and cancellation."""

    def __init__(
        self,
        handlers: dict[str, Any] | None = None,
        *,
        routes: dict[str, dict[str, Any] | None] | None = None,
    ) -> None:
        self.handlers = handlers or {}
        self.routes: dict[str, dict[str, Any] | None] = (
            dict(routes)
            if routes is not None
            else {
                "air_judge_a": {
                    "provider_id": "prov_judge_a",
                    "provider_key_id": None,
                    "model_id": "jev-latest",
                    "protocol": "decision_systemone",
                    "enabled": 1,
                },
                "air_judge_b": {
                    "provider_id": "prov_judge_b",
                    "provider_key_id": None,
                    "model_id": "gemini-decision-preview",
                    "protocol": "decision_gemini",
                    "enabled": 1,
                },
            }
        )
        self.resolve_calls: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self.cancelled_purposes: list[str] = []
        self.cancel_events: dict[str, asyncio.Event] = {}

    async def resolve_decision_route(self, purpose: str) -> dict[str, Any] | None:
        self.resolve_calls.append(purpose)
        return self.routes.get(purpose)

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
        timeout_s: float = DEFAULT_JUDGE_TIMEOUT_S,
        cancel_event: asyncio.Event | None = None,
        manifest: dict[str, Any] | None = None,
        allow_fallback: bool = True,
    ) -> DecisionResult:
        self.calls.append(
            {
                "purpose": purpose,
                "state": state,
                "questions": questions,
                "timeout_s": timeout_s,
                "manifest": manifest,
                "allow_fallback": allow_fallback,
            }
        )
        if cancel_event is not None:
            self.cancel_events[purpose] = cancel_event

        handler = self.handlers.get(purpose)
        if handler is None:
            raise RuntimeError(f"Unexpected decision call for purpose={purpose}")
        try:
            return await handler(
                purpose=purpose,
                state=state,
                questions=questions,
                timeout_s=timeout_s,
                cancel_event=cancel_event,
                manifest=manifest,
            )
        except asyncio.CancelledError:
            self.cancelled_purposes.append(purpose)
            raise


# ---------------------------------------------------------------------------
# 1. Single-character 0-overhead bypass & pure helpers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_character_bypass_zero_judge_calls(tmp_path: Path) -> None:
    settings, db, _, _, canary_llm, timeline, _ = await _setup_env(tmp_path)
    try:
        stub = RecordingStubDecisionClient()
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub,
        )

        dec_empty = await coord.decide_speakers("room:empty", "有人吗", [])
        assert dec_empty == AirDecision(
            targets=[],
            followup=False,
            level="single_bypass",
            reason="no_present_characters",
            judge_trace_ids=[],
            fallback_used=False,
        )

        dec_single = await coord.decide_speakers("phone:dm:char_a", "今天过得怎么样", ["char_a"])
        assert dec_single.targets == ["char_a"]
        assert dec_single.level == "single_bypass"
        assert dec_single.followup is False
        assert dec_single.fallback_used is False
        assert dec_single.judge_trace_ids == []

        # Duplicate single ID also bypasses with zero judge overhead.
        dec_dup = await coord.decide_speakers("room:home_living", "咖啡好苦", ["char_a", "char_a"])
        assert dec_dup.targets == ["char_a"]
        assert dec_dup.level == "single_bypass"

        assert len(stub.calls) == 0
        assert len(canary_llm.complete_calls) == 0

        # High-level turn helper also runs single character directly without judge or followup.
        seen_calls: list[tuple[str, bool]] = []

        async def gen(char_id: str, is_followup: bool = False) -> str:
            seen_calls.append((char_id, is_followup))
            return "角色B不在哦，只有我陪你。"

        result = await coord.run_multi_character_turn(
            room_key="phone:dm:char_a",
            user_message="聊聊吧",
            present_characters=["char_a"],
            generate_for_char=gen,
        )
        assert result.decision.level == "single_bypass"
        assert seen_calls == [("char_a", False)]
        assert result.bot_chain_count == 0
        assert len(stub.calls) == 0
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


def test_pure_helpers_silent_clamp_and_decision_protocol() -> None:
    # Exact [SILENT] detection (ignoring surrounding whitespace only)
    assert is_silent_reply("[SILENT]") is True
    assert is_silent_reply("  [SILENT]\n\t ") is True
    assert is_silent_reply("") is False
    assert is_silent_reply(None) is False
    assert is_silent_reply("我不会[SILENT]的") is False
    assert is_silent_reply("[silent]") is False

    # Pure decision constants & hard clamp max_bot_chain into [0, 4]
    assert DECISION_PROTOCOLS == frozenset({"decision_systemone", "decision_gemini"})
    assert DEFAULT_JUDGE_TIMEOUT_S == 6.0
    assert DEFAULT_FOLLOWUP_JUDGE_TIMEOUT_S == 6.0
    assert DEFAULT_INITIAL_MAX_TARGETS == 2
    assert DEFAULT_MAX_BOT_CHAIN == 2
    assert MAX_BOT_CHAIN_HARD_LIMIT == 4
    assert not hasattr(air_mod, "DEFAULT_JUDGE_MAX_TOKENS")
    assert not hasattr(air_mod, "DEFAULT_FOLLOWUP_JUDGE_MAX_TOKENS")

    assert clamp_max_bot_chain(None) == 2
    assert clamp_max_bot_chain(True) == 2  # bools fall back to default
    assert clamp_max_bot_chain(-10) == 0
    assert clamp_max_bot_chain(0) == 0
    assert clamp_max_bot_chain(1) == 1
    assert clamp_max_bot_chain(2) == 2
    assert clamp_max_bot_chain(3) == 3
    assert clamp_max_bot_chain(4) == 4
    assert clamp_max_bot_chain(99) == 4

    # short_bio <= 120 chars
    assert len(truncate_short_bio("a" * 200)) == 120

    # Initial decision request builder: ASCII key compliance even with non-ASCII / >64-char / "STOP" IDs
    weird_id = "角色/超长ID-" + ("z" * 70)
    profiles = [
        CharacterProfile(id=weird_id, name="角色A", short_bio="长简介" * 50, sort_order=0, presence_status="在场"),
        CharacterProfile(id="STOP", name="角色B", short_bio="元气咖啡师", sort_order=1, presence_status="旁听"),
        CharacterProfile(id="char_c", name="角色C", short_bio="冷静观察者", sort_order=2, presence_status="在场"),
    ]
    board = SharedBlackboard(
        room_key="room:home_living",
        visible_char_ids=[p.id for p in profiles],
        entries=[],
        participants=[p.to_participant_dict() for p in profiles],
        formatted_text="[10:00:00] 角色A(在场): 早安。",
        latest_seq=1,
    )
    state, questions = build_initial_air_decision_request(
        board,
        profiles,
        "这咖啡有点苦",
        trigger_context="用户刚走进客厅",
    )
    assert "room:home_living" in state
    assert "用户刚走进客厅" in state
    assert "这咖啡有点苦" in state
    assert ("长简介" * 50) not in state
    assert set(questions.keys()) == {"primary_speaker", "speak_0", "speak_1", "speak_2", "allow_followup"}
    for q_key, q_spec in questions.items():
        assert _ASCII_KEY_RE.match(q_key)
        for opt_key in q_spec.get("criteria", {}):
            assert _ASCII_KEY_RE.match(opt_key)
    assert list(questions["primary_speaker"]["criteria"].keys()) == [
        candidate_option_key(0),
        candidate_option_key(1),
        candidate_option_key(2),
    ]
    assert questions[candidate_speak_question_key(0)]["type"] == "noul"
    assert questions["allow_followup"]["type"] == "noul"

    # Initial decision interpreter: single speaker, anti-spam cap <= 2, Gemini list probs, fallback & malformed rejection
    cids = ["char_a", "char_b", "char_c"]
    assert interpret_initial_air_decision({}, []) == ([], False, "no_candidates")

    targets_single, fu_single, reason_single = interpret_initial_air_decision(
        {
            "primary_speaker": {"type": "choice", "choice": "c1", "probabilities": {"c0": 0.15, "c1": 0.80, "c2": 0.05}},
            "speak_0": {"type": "noul", "noul": 0.30},
            "speak_1": {"type": "noul", "noul": 0.90},
            "speak_2": {"type": "noul", "noul": 0.45},
            "allow_followup": {"type": "noul", "noul": 0.72},
        },
        cids,
    )
    assert targets_single == ["char_b"]
    assert fu_single is True
    assert "char_b" in reason_single and "0.80" in reason_single

    # Anti-spam hard bound: all 3 >= 0.62 -> strictly <= 2 (primary + highest calibrated secondary)
    targets_cap, fu_cap, _ = interpret_initial_air_decision(
        {
            "primary_speaker": DecisionAnswer(type="choice", choice="c0", probabilities=[0.52, 0.22, 0.26]),
            "speak_0": DecisionAnswer(type="noul", noul=0.92),
            "speak_1": DecisionAnswer(type="noul", noul=0.70),
            "speak_2": DecisionAnswer(type="noul", noul=0.86),
            "allow_followup": DecisionAnswer(type="noul", noul=0.54),
        },
        cids,
    )
    assert targets_cap == ["char_a", "char_c"]
    assert len(targets_cap) == 2
    assert fu_cap is False

    # Invalid/hallucinated primary_speaker falls back to highest speak_i.noul
    targets_fb, fu_fb, reason_fb = interpret_initial_air_decision(
        {
            "primary_speaker": {"type": "choice", "choice": "ghost_option"},
            "speak_0": {"type": "noul", "noul": 0.40},
            "speak_1": {"type": "noul", "noul": 0.83},
            "speak_2": {"type": "noul", "noul": 0.60},
            "allow_followup": {"type": "noul", "noul": 0.55},
        },
        cids,
    )
    assert targets_fb == ["char_b"]
    assert fu_fb is True
    assert "from_speak=0.83" in reason_fb

    # Empty, malformed, or completely unresolvable answers MUST raise ValueError (enables route failover)
    for bad_answers in (
        {},
        {"primary_speaker": {"choice": "ghost_only"}},
        {"primary_speaker": {"choice": "ghost_only"}, "speak_0": {"noul": "not-a-float"}},
        {"primary_speaker": {"choice": "ghost_only"}, "speak_0": {"noul": float("nan")}},
        {"primary_speaker": {"choice": "ghost_only"}, "speak_0": {"noul": True}},
    ):
        with pytest.raises(ValueError):
            interpret_initial_air_decision(bad_answers, cids)

    # Followup decision builder & interpreter: filters last_speaker, STOP, threshold override, anti-self-consecutive
    fu_state, fu_questions = build_followup_decision_request(
        "room:home_living",
        [{"sender_name": "用户", "content": "咖啡好苦"}],
        "char_a",
        "这豆子偏深烘。",
        [
            CharacterProfile(id="char_a", name="角色A", short_bio="沉稳室友"),
            CharacterProfile(id="char_b", name="角色B", short_bio="元气咖啡师"),
            CharacterProfile(id="char_c", name="角色C", short_bio="冷静观察者"),
        ],
        bot_chain_count=0,
        max_bot_chain=2,
        last_speaker_name="角色A",
    )
    assert set(fu_questions.keys()) == {"should_followup", "next_speaker", "followup_style"}
    assert list(fu_questions["next_speaker"]["criteria"].keys()) == ["c0", "c1", "STOP"]
    assert "角色A" not in fu_questions["next_speaker"]["criteria"]["c0"]
    assert "当前第0跳 / 上限2跳" in fu_state

    assert interpret_followup_decision(
        {
            "should_followup": {"noul": 0.92},
            "next_speaker": {"choice": "STOP", "probabilities": {"c0": 0.1, "c1": 0.1, "STOP": 0.8}},
            "followup_style": {"choice": "banter"},
        },
        ["char_b", "char_c"],
        "char_a",
    )[:2] == (None, "stop")

    # Low should_followup + high choice_p >= 0.68 overrides to select peer
    assert interpret_followup_decision(
        {
            "should_followup": DecisionAnswer(type="noul", noul=0.40),
            "next_speaker": DecisionAnswer(type="choice", choice="c1", probabilities=[0.12, 0.75, 0.13]),
            "followup_style": DecisionAnswer(type="choice", choice="answer"),
        },
        ["char_b", "char_c"],
        "char_a",
    )[:2] == ("char_c", "answer")

    # Anti-self-consecutive & ineligible target hard block
    for bad_choice, elig in (
        ("char_a", ["char_b", "char_c"]),
        ("c0", ["char_a", "char_b"]),
        ("char_ghost", ["char_b", "char_c"]),
        ("c9", ["char_b", "char_c"]),
    ):
        nxt, st, _ = interpret_followup_decision(
            {
                "should_followup": {"noul": 0.99},
                "next_speaker": {"choice": bad_choice, "probabilities": {bad_choice: 0.99}},
                "followup_style": {"choice": "banter"},
            },
            elig,
            "char_a",
        )
        assert (nxt, st) == (None, "stop")


# ---------------------------------------------------------------------------
# 2. M3-01: 0ms rules (Level 1 / Level 2 / Level 3) & strict sequential handoff
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_01_zero_ms_rules_ordering_and_edge_cases(tmp_path: Path) -> None:
    settings, db, _, _, canary_llm, timeline, _ = await _setup_env(tmp_path)
    try:
        stub = RecordingStubDecisionClient()
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub,
        )
        present = ["char_a", "char_b"]

        # Level 1: @角色B -> ONLY char_b, 0 judge calls
        dec1 = await coord.decide_speakers("room:home_living", "@角色B 你好", present)
        assert dec1.targets == ["char_b"]
        assert dec1.level == "level1_at_mention"
        assert dec1.fallback_used is False

        # Level 1: full-width ＠ + alias order (@晴晴 before @晚晚 -> B then A)
        dec1_multi = await coord.decide_speakers("room:home_living", "＠晴晴 和 @晚晚 过来看看", present)
        assert dec1_multi.targets == ["char_b", "char_a"]
        assert dec1_multi.level == "level1_at_mention"

        # Level 1 takes precedence over Level 2 group word & Level 3 plain mention
        dec1_prec = await coord.decide_speakers("room:home_living", "@角色B 你觉得角色A和大家怎么看", present)
        assert dec1_prec.targets == ["char_b"]
        assert dec1_prec.level == "level1_at_mention"
        # Zero judge calls even with active decision routes on Level 1!
        assert len(stub.calls) == 0

        # Level 2 & Level 3 0ms rules apply when no decision routes are configured (Scheme A fallback).
        stub_rules = RecordingStubDecisionClient(routes={"air_judge_a": None, "air_judge_b": None})
        coord_rules = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub_rules,
        )

        # Level 2: 你们俩都在干嘛 -> both by sort_order [char_a, char_b], 0 judge calls
        dec2 = await coord_rules.decide_speakers("room:home_living", "你们俩都在干嘛", present)
        assert dec2.targets == ["char_a", "char_b"]
        assert dec2.level == "level2_group_wake"

        # Level 2: configurable custom group wake words via system_config
        await db.set_config("air_group_wake_words", ["全员集合", "everyone"])
        dec2_cfg = await coord_rules.decide_speakers("room:home_living", "全员集合开饭啦", present)
        assert dec2_cfg.targets == ["char_a", "char_b"]
        assert dec2_cfg.level == "level2_group_wake"
        dec2_en = await coord_rules.decide_speakers("room:home_living", "Hey everyone!", present)
        assert dec2_en.targets == ["char_a", "char_b"]
        assert dec2_en.level == "level2_group_wake"
        # Reset config to default
        await db.set_config("air_group_wake_words", [])

        # Level 3: 角色B 和 角色A 过来一下 -> strictly B first, A second!
        dec3 = await coord_rules.decide_speakers("room:home_living", "角色B 和 角色A 过来一下", present)
        assert dec3.targets == ["char_b", "char_a"]
        assert dec3.level == "level3_alias_mention"

        # Level 3: pure data-driven aliases in reverse order
        dec3_alias = await coord_rules.decide_speakers("room:home_living", "晴晴，帮我叫晚晚下楼", present)
        assert dec3_alias.targets == ["char_b", "char_a"]
        assert dec3_alias.level == "level3_alias_mention"

        # Level 3: ASCII word boundary safety ("Al" must NOT match inside "Also", MUST match "Hey Al!")
        dec3_ascii = await coord_rules.decide_speakers("room:home_living", "Hey Al, good morning!", present)
        assert dec3_ascii.targets == ["char_a"]
        assert dec3_ascii.level == "level3_alias_mention"

        # Negative ASCII boundary check: "Also" must NOT trigger alias "Al" (falls through to Level 4)
        profiles_ab = [
            CharacterProfile(id="char_a", name="角色A", aliases=["林晚", "晚晚", "Al"], sort_order=0),
            CharacterProfile(id="char_b", name="角色B", aliases=["苏晴", "晴晴", "Bea"], sort_order=1),
        ]
        assert match_alias_mentions("Also good morning, beach time!", profiles_ab) == []

        # Longest-match overlap safety: "小晚晴" must NOT falsely match "小晚"
        overlap_profiles = [
            CharacterProfile(id="char_short", name="小晚", sort_order=0),
            CharacterProfile(id="char_long", name="小晚晴", sort_order=1),
        ]
        dec_overlap = await coord_rules.decide_speakers("room:home_living", "小晚晴帮我拿一下杯子", overlap_profiles)
        assert dec_overlap.targets == ["char_long"]
        assert dec_overlap.level == "level3_alias_mention"

        # Zero judge calls across all 0ms rule matches!
        assert len(stub.calls) == 0
        assert len(stub_rules.calls) == 0
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_m3_01_sequential_execution_second_speaker_sees_first_reply(tmp_path: Path) -> None:
    """Verify M3-01: '角色B 和 角色A 过来一下' runs strictly B -> A sequentially,
    and when A builds its real PromptComposer context & reads blackboard, B's complete
    reply is 100% present.
    """
    settings, db, _, _, canary_llm, timeline, composer = await _setup_env(tmp_path)
    try:
        stub = RecordingStubDecisionClient(routes={"air_judge_a": None, "air_judge_b": None})
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub,
        )

        room_key = "room:home_living"
        present = ["char_a", "char_b"]
        user_text = "角色B 和 角色A 过来一下"

        await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=present,
            content=user_text,
        )

        lifecycle_log: list[str] = []
        a_saw_prompt_messages: list[str] = []
        a_saw_blackboard_text: str = ""
        unique_b_reply = "我来啦！刚才在煮耶加雪菲手冲_UNIQUE_B_COMPLETE"
        unique_a_reply = "听到苏晴说在煮手冲了，我也马上过来！"

        async def generate_for_char(char_id: str, is_followup: bool = False) -> dict[str, Any]:
            nonlocal a_saw_blackboard_text
            lifecycle_log.append(f"start:{char_id}:{is_followup}")

            # Build real PromptComposer context right as this character starts generating!
            composed = await composer.build(
                character_id=char_id,
                channel="in_person",
                room_id="home_living",
                room_key=room_key,
            )
            if char_id == "char_a":
                a_saw_prompt_messages.extend(str(m.get("content", "")) for m in composed.messages)
                board = await coord.build_shared_blackboard(room_key, present)
                a_saw_blackboard_text = board.formatted_text

            # Simulate generation latency on char_b to prove char_a does NOT start concurrently.
            if char_id == "char_b":
                await asyncio.sleep(0.06)
                reply = unique_b_reply
            else:
                reply = unique_a_reply

            saved = await timeline.append_message(
                channel="in_person",
                room_key=room_key,
                room_id="home_living",
                sender_type="character",
                sender_id=char_id,
                visible_char_ids=present,
                content=reply,
            )
            lifecycle_log.append(f"end:{char_id}:{is_followup}")
            return saved

        result = await coord.run_multi_character_turn(
            room_key=room_key,
            user_message=user_text,
            present_characters=present,
            generate_for_char=generate_for_char,
            channel="in_person",
            room_id="home_living",
            allow_banter=False,
            followup_mode="rule",
        )

        assert result.decision.level == "level3_alias_mention"
        assert result.decision.targets == ["char_b", "char_a"]
        assert result.spoken_character_ids == ["char_b", "char_a"]
        # Strictly sequential: char_b must fully finish BEFORE char_a even starts!
        assert lifecycle_log == [
            "start:char_b:False",
            "end:char_b:False",
            "start:char_a:False",
            "end:char_a:False",
        ]
        # Character A MUST see character B's full reply in BOTH real PromptComposer messages and blackboard!
        assert any(unique_b_reply in msg for msg in a_saw_prompt_messages)
        assert unique_b_reply in a_saw_blackboard_text
        # Zero air_judge decision/LLM calls!
        assert len(stub.calls) == 0
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Room lock serialization & shared blackboard isolation + 240s presence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_room_lock_serializes_same_room_but_allows_parallel_rooms(tmp_path: Path) -> None:
    settings, db, _, _, canary_llm, timeline, _ = await _setup_env(tmp_path)
    try:
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=RecordingStubDecisionClient(),
        )

        assert coord.get_room_lock("room:a") is coord.get_room_lock("room:a")
        assert coord.get_room_lock("room:a") is not coord.get_room_lock("room:b")

        events: list[str] = []

        async def slow_gen(tag: str):
            async def _gen(char_id: str, is_followup: bool = False) -> str:
                events.append(f"enter:{tag}:{char_id}")
                await asyncio.sleep(0.05)
                events.append(f"exit:{tag}:{char_id}")
                return f"{tag} reply"
            return _gen

        # Two concurrent turns on the SAME room_key must serialize without interleaving.
        await asyncio.gather(
            coord.run_multi_character_turn(
                room_key="room:home_living",
                user_message="@角色A 第一句",
                present_characters=["char_a", "char_b"],
                generate_for_char=await slow_gen("t1"),
            ),
            coord.run_multi_character_turn(
                room_key="room:home_living",
                user_message="@角色B 第二句",
                present_characters=["char_a", "char_b"],
                generate_for_char=await slow_gen("t2"),
            ),
        )
        assert events in (
            ["enter:t1:char_a", "exit:t1:char_a", "enter:t2:char_b", "exit:t2:char_b"],
            ["enter:t2:char_b", "exit:t2:char_b", "enter:t1:char_a", "exit:t1:char_a"],
        )

        # Two concurrent turns on DIFFERENT rooms run in parallel (< 0.09s total vs 0.10s serial).
        t0 = time.monotonic()
        await asyncio.gather(
            coord.run_multi_character_turn(
                room_key="room:home_living",
                user_message="@角色A 左边",
                present_characters=["char_a", "char_b"],
                generate_for_char=await slow_gen("r1"),
            ),
            coord.run_multi_character_turn(
                room_key="phone:group",
                user_message="@角色B 右边",
                present_characters=["char_a", "char_b"],
                generate_for_char=await slow_gen("r2"),
            ),
        )
        assert (time.monotonic() - t0) < 0.095
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_shared_blackboard_strict_isolation_limit_and_presence_window(tmp_path: Path) -> None:
    settings, db, _, _, _, timeline, _ = await _setup_env(tmp_path)
    try:
        coord = AirCoordinator(db=db, settings=settings, timeline_service=timeline)
        room_key = "room:home_living"
        present = ["char_a", "char_b"]

        # Private 1v1 messages in the SAME room_key (must NEVER leak to shared blackboard!)
        await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="绝密暗号_ONLY_A_蓝草莓糖",
        )
        await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_b"],
            content="绝密暗号_ONLY_B_芒果布丁",
        )

        # 10 co-visible messages + 1 recalled co-visible message
        recalled_msg = await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=present,
            content="已撤回消息_SHOULD_NOT_APPEAR",
        )
        await timeline.recall_message(recalled_msg["id"], recall_pair=False)

        base_now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
        co_msg_ids: list[int] = []
        for idx in range(1, 11):
            sender_type = "user" if idx % 2 == 1 else "character"
            sender_id = "user" if sender_type == "user" else ("char_a" if idx == 2 else "char_b")
            m = await timeline.append_message(
                channel="in_person",
                room_key=room_key,
                room_id="home_living",
                sender_type=sender_type,
                sender_id=sender_id,
                visible_char_ids=present,
                content=f"同场公开消息_{idx}",
            )
            co_msg_ids.append(m["id"])

        # Backdate message timestamps precisely to verify 240s presence boundary:
        # char_a last spoke 300s ago -> "旁听"; char_b last spoke 60s ago -> "在场"
        t_a = (base_now - timedelta(seconds=300)).strftime("%Y-%m-%dT%H:%M:%S.000000Z")
        t_b = (base_now - timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%S.000000Z")
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE timeline_messages SET created_at = ? WHERE sender_id = 'char_a'",
                (t_a,),
            )
            await conn.execute(
                "UPDATE timeline_messages SET created_at = ? WHERE sender_id = 'char_b'",
                (t_b,),
            )

        board = await coord.build_shared_blackboard(room_key, present, limit=8, now_utc=base_now)

        # Exactly latest 8 co-visible messages in chronological seq ASC order
        assert len(board.entries) == 8
        assert [e["content"] for e in board.entries] == [f"同场公开消息_{i}" for i in range(3, 11)]
        assert [e["seq"] for e in board.entries] == sorted(e["seq"] for e in board.entries)

        # Strict isolation: ZERO private or recalled content in entries or formatted_text
        assert "绝密暗号_ONLY_A" not in board.formatted_text
        assert "绝密暗号_ONLY_B" not in board.formatted_text
        assert "已撤回消息_SHOULD_NOT_APPEAR" not in board.formatted_text

        # Presence status: char_a (300s > 240s) -> 旁听; char_b (60s <= 240s) -> 在场
        status_by_id = {p["id"]: p["presence_status"] for p in board.participants}
        assert status_by_id == {"char_a": "旁听", "char_b": "在场"}
        assert all(len(p["short_bio"]) <= 120 for p in board.participants)

        # Exact 240s boundary test: 240.0s -> 在场, 241.0s -> 旁听
        at_240 = base_now + timedelta(seconds=180)  # char_b was at -60s => delta = 240s
        board_240 = await coord.build_shared_blackboard(room_key, present, limit=8, now_utc=at_240)
        assert {p["id"]: p["presence_status"] for p in board_240.participants}["char_b"] == "在场"

        at_241 = base_now + timedelta(seconds=181)  # delta = 241s
        board_241 = await coord.build_shared_blackboard(room_key, present, limit=8, now_utc=at_241)
        assert {p["id"]: p["presence_status"] for p in board_241.participants}["char_b"] == "旁听"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. M3-02: Dual-route decision race, invalid failover, timeout/legacy fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_02_dual_judge_race_fast_wins_and_cancels_slow(tmp_path: Path) -> None:
    settings, db, _, _, canary_llm, timeline, _ = await _setup_env(tmp_path)
    try:
        async def slow_judge(**kwargs: Any) -> DecisionResult:
            await asyncio.sleep(5.0)
            return DecisionResult(
                answers={
                    "primary_speaker": DecisionAnswer(type="choice", choice="c0", probabilities={"c0": 0.9, "c1": 0.1}),
                    "speak_0": DecisionAnswer(type="noul", noul=0.9),
                    "speak_1": DecisionAnswer(type="noul", noul=0.1),
                    "allow_followup": DecisionAnswer(type="noul", noul=0.2),
                },
                model_id="jev-latest",
                provider_id="prov_judge_a",
                protocol="decision_systemone",
                trace_id="tr_slow_a",
            )

        async def fast_judge(**kwargs: Any) -> DecisionResult:
            await asyncio.sleep(0.05)
            return DecisionResult(
                answers={
                    "primary_speaker": DecisionAnswer(type="choice", choice="c1", probabilities=[0.14, 0.86]),
                    "speak_0": DecisionAnswer(type="noul", noul=0.22),
                    "speak_1": DecisionAnswer(type="noul", noul=0.88),
                    "allow_followup": DecisionAnswer(type="noul", noul=0.72),
                },
                model_id="gemini-decision-preview",
                provider_id="prov_judge_b",
                protocol="decision_gemini",
                trace_id="tr_fast_b",
            )

        stub = RecordingStubDecisionClient({"air_judge_a": slow_judge, "air_judge_b": fast_judge})
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub,
            hedge_delay_s=0.0,
        )

        t0 = time.monotonic()
        decision = await coord.decide_speakers(
            "room:home_living",
            "这咖啡怎么这么苦呀",
            ["char_a", "char_b"],
        )
        elapsed = time.monotonic() - t0

        assert elapsed < 0.6, f"Expected race to finish in <0.6s, took {elapsed:.3f}s"
        assert decision.targets == ["char_b"]
        assert decision.followup is True
        assert decision.level == "level4_judge"
        assert decision.fallback_used is False
        assert decision.judge_trace_ids == ["tr_fast_b"]
        assert len(canary_llm.complete_calls) == 0

        # Verify BOTH decision routes were dispatched concurrently and the slow branch WAS cancelled!
        called_purposes = {c["purpose"] for c in stub.calls}
        assert called_purposes == {"air_judge_a", "air_judge_b"}
        assert "air_judge_a" in stub.cancelled_purposes
        assert stub.cancel_events["air_judge_a"].is_set() is True

        # Verify structured decision payload constraints (ASCII keys, state contents, bio <= 120 chars)
        for call in stub.calls:
            assert set(call["questions"].keys()) == {
                "primary_speaker",
                "speak_0",
                "speak_1",
                "allow_followup",
                "address_all",
            }
            assert call["questions"]["primary_speaker"]["type"] == "choice"
            assert list(call["questions"]["primary_speaker"]["criteria"].keys()) == ["c0", "c1"]
            assert call["questions"]["speak_0"]["type"] == "noul"
            assert call["questions"]["speak_1"]["type"] == "noul"
            assert call["questions"]["allow_followup"]["type"] == "noul"
            assert call["questions"]["address_all"]["type"] == "noul"
            state_text = call["state"]
            assert "[c0] 角色A" in state_text and "[c1] 角色B" in state_text
            assert "这咖啡怎么这么苦呀" in state_text
            # Confirm over-long bio of char_a was truncated to <= 120 chars
            bio_line = [ln for ln in state_text.splitlines() if "[c0] 角色A" in ln][0]
            bio_part = bio_line.split("｜", 1)[1]
            assert len(bio_part) <= 120
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_m3_02_first_route_invalid_json_waits_for_second_route(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fast route returning malformed/invalid decision answers triggers warning and failover to 2nd route."""
    settings, db, _, _, canary_llm, timeline, _ = await _setup_env(tmp_path)
    try:
        async def bad_fast(**kwargs: Any) -> DecisionResult:
            await asyncio.sleep(0.02)
            # Hallucinated primary_speaker + missing speak_* scores -> interpret_initial_air_decision raises ValueError
            return DecisionResult(
                answers={
                    "primary_speaker": DecisionAnswer(type="choice", choice="ghost_key"),
                },
                model_id="jev-latest",
                provider_id="prov_judge_a",
                protocol="decision_systemone",
                trace_id="tr_invalid_a",
            )

        async def good_second(**kwargs: Any) -> DecisionResult:
            await asyncio.sleep(0.08)
            return DecisionResult(
                answers={
                    "primary_speaker": DecisionAnswer(type="choice", choice="c0", probabilities=[0.83, 0.17]),
                    "speak_0": DecisionAnswer(type="noul", noul=0.89),
                    "speak_1": DecisionAnswer(type="noul", noul=0.25),
                    "allow_followup": DecisionAnswer(type="noul", noul=0.20),
                },
                model_id="gemini-decision-preview",
                provider_id="prov_judge_b",
                protocol="decision_gemini",
                trace_id="tr_valid_b",
            )

        stub = RecordingStubDecisionClient({"air_judge_a": bad_fast, "air_judge_b": good_second})
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub,
        )

        with caplog.at_level(logging.WARNING, logger="app.chat.air_coordinator"):
            decision = await coord.decide_speakers(
                "room:home_living",
                "今天书店新到了什么书",
                ["char_a", "char_b"],
            )

        assert decision.targets == ["char_a"]
        assert decision.level == "level4_judge"
        assert decision.fallback_used is False
        assert "tr_valid_b" in decision.judge_trace_ids
        assert "tr_invalid_a" in decision.judge_trace_ids
        assert any("failed/invalid" in rec.message for rec in caplog.records)
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_m3_02_both_timeout_and_errors_trigger_fallback_recent_with_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, _, _, canary_llm, timeline, _ = await _setup_env(tmp_path)
    try:
        room_key = "room:home_living"
        present = ["char_a", "char_b"]

        # char_a spoke earlier, char_b spoke most recently -> fallback_recent MUST pick char_b
        await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=present,
            content="我先说一句",
        )
        await asyncio.sleep(0.01)
        await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=present,
            content="我刚刚说完话",
        )

        async def always_slow(**kwargs: Any) -> DecisionResult:
            await asyncio.sleep(5.0)
            return DecisionResult(
                answers={},
                model_id="jev-latest",
                provider_id="prov_judge_a",
                protocol="decision_systemone",
                trace_id="tr_never",
            )

        stub = RecordingStubDecisionClient({"air_judge_a": always_slow, "air_judge_b": always_slow})
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub,
            judge_timeout_s=0.2,
            hedge_delay_s=0.0,
        )

        t0 = time.monotonic()
        with caplog.at_level(logging.WARNING, logger="app.chat.air_coordinator"):
            decision = await coord.decide_speakers(room_key, "嗯？", present)
        elapsed = time.monotonic() - t0

        assert elapsed < 0.7
        assert decision.targets == ["char_b"]
        assert decision.level == "fallback_recent"
        assert decision.fallback_used is True
        assert set(stub.cancelled_purposes) == {"air_judge_a", "air_judge_b"}
        assert any("fallback_recent=char_b" in rec.message for rec in caplog.records)

        # In a brand-new room with NO speaking history, fallback_recent selects first by sort_order (char_a).
        caplog.clear()

        async def always_fail(**kwargs: Any) -> DecisionResult:
            raise RuntimeError("upstream 503 boom")

        stub_err = RecordingStubDecisionClient({"air_judge_a": always_fail, "air_judge_b": always_fail})
        coord_err = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub_err,
        )

        with caplog.at_level(logging.WARNING, logger="app.chat.air_coordinator"):
            dec_fresh = await coord_err.decide_speakers("room:cafe_bar", "随便聊聊", present)

        assert dec_fresh.targets == ["char_a"]
        assert dec_fresh.level == "fallback_recent"
        assert dec_fresh.fallback_used is True
        assert any("fallback_recent=char_a" in rec.message for rec in caplog.records)
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_m3_02_real_llm_client_wire_inspector_and_single_route_degradation(tmp_path: Path) -> None:
    """[STUB: HTTP upstream] Real DecisionClient + WireInspector + MockTransport (trust_env=False):
    1) Dual-route concurrent race across `decision_systemone` (air_judge_a) and `decision_gemini` (air_judge_b);
    2) Single-route degradation when air_judge_b is cleared;
    3) Legacy `openai_chat` bound on air_judge_a is ignored with 0 HTTP calls;
    4) `chat_main` and `utility_default` receive strictly 0 calls across all scenarios.
    """
    settings, db, secrets, wire, canary_llm, timeline, _ = await _setup_env(tmp_path)
    http_client: httpx.AsyncClient | None = None
    try:
        phase = {"mode": "dual_race"}
        seen_urls: list[str] = []
        systemone_calls = 0
        gemini_calls = 0
        forbidden_calls = 0

        async def _mock_http(request: httpx.Request) -> httpx.Response:
            nonlocal systemone_calls, gemini_calls, forbidden_calls
            url_str = str(request.url)
            seen_urls.append(url_str)

            # Ordinary chat / utility routes must NEVER be hit by AirCoordinator
            if "main-rp.test" in url_str or "util.test" in url_str or "/chat/completions" in url_str:
                forbidden_calls += 1
                return httpx.Response(500, text="chat_main / utility_default must NEVER be called for air_judge")

            body = json.loads(request.content.decode("utf-8"))

            if url_str == "http://judge-a.test/v1/systemone":
                systemone_calls += 1
                assert request.headers.get("authorization") == "Bearer sk-ja"
                assert body["model"] == "jev-latest"
                assert "state" in body and "questions" in body
                assert set(body["questions"].keys()) == {
                    "primary_speaker",
                    "speak_0",
                    "speak_1",
                    "allow_followup",
                    "address_all",
                }
                if phase["mode"] == "dual_race":
                    await asyncio.sleep(2.0)
                return httpx.Response(
                    200,
                    json={
                        "model": "jev-latest",
                        "answers": {
                            "primary_speaker": {
                                "type": "choice",
                                "choice": "c0",
                                "probabilities": {"c0": 0.85, "c1": 0.15},
                            },
                            "speak_0": {"type": "noul", "noul": 0.90},
                            "speak_1": {"type": "noul", "noul": 0.20},
                            "allow_followup": {"type": "noul", "noul": 0.25},
                            "address_all": {"type": "noul", "noul": 0.10},
                        },
                        "usage": {"input_tokens": 96, "output_tokens": 0},
                    },
                )

            if url_str == "http://judge-b.test/v1beta/decisions":
                gemini_calls += 1
                assert request.headers.get("x-goog-api-key") == "sk-jb"
                assert body["model"] == "gemini-decision-preview"
                assert "input" in body and "questions" in body
                assert set(body["questions"].keys()) == {
                    "primary_speaker",
                    "speak_0",
                    "speak_1",
                    "allow_followup",
                    "address_all",
                }
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "primary_speaker": {
                                "type": "choice",
                                "choice": "c1",
                                "probabilities": {"c0": 0.18, "c1": 0.82},
                            },
                            "speak_0": {"type": "noul", "noul": 0.24},
                            "speak_1": {"type": "noul", "noul": 0.89},
                            "allow_followup": {"type": "noul", "noul": 0.30},
                            "address_all": {"type": "noul", "noul": 0.12},
                        },
                        "usage": {"initialInputTokens": 88, "totalInputTokens": 92},
                    },
                )

            return httpx.Response(404, json={"error": f"unexpected url {url_str}"})

        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_mock_http),
            trust_env=False,
        )
        decision_client = DecisionClient(
            db=db,
            settings=settings,
            secrets=secrets,
            wire_inspector=wire,
            http_client=http_client,
        )
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=decision_client,
            hedge_delay_s=0.0,
        )

        # 1. Dual-route concurrent race: slow SystemOne (air_judge_a) vs fast Gemini Decisions (air_judge_b)
        t0 = time.monotonic()
        dec = await coord.decide_speakers("room:home_living", "这杯美式好苦", ["char_a", "char_b"])
        elapsed = time.monotonic() - t0

        assert elapsed < 0.8
        assert dec.targets == ["char_b"]
        assert dec.followup is False
        assert dec.level == "level4_judge"
        assert dec.fallback_used is False
        assert len(dec.judge_trace_ids) >= 1
        assert forbidden_calls == 0

        # Verify WireInspector persisted trace under air_judge_b (decision_gemini) with redacted key
        trace = await wire.get_trace(dec.judge_trace_ids[0])
        assert trace is not None
        assert trace["purpose"] == "air_judge_b"
        assert trace["provider_id"] == "prov_judge_b"
        assert trace["model_id"] == "gemini-decision-preview"
        assert trace["wire_request"]["protocol"] == "decision_gemini"
        assert trace["wire_request"]["url"] == "http://judge-b.test/v1beta/decisions"
        assert "这杯美式好苦" in trace["wire_request"]["body"]["input"]
        assert trace["wire_request"]["headers"].get("x-goog-api-key") != "sk-jb"

        # 2. Single-route degradation: clear air_judge_b -> only air_judge_a (SystemOne) is called!
        phase["mode"] = "single_route"
        systemone_calls = 0
        gemini_calls = 0
        await db.execute_write(
            "UPDATE model_routes SET provider_id = NULL, model_id = NULL WHERE purpose = 'air_judge_b'"
        )
        dec_single_route = await coord.decide_speakers("room:home_living", "外面下雨了", ["char_a", "char_b"])
        assert dec_single_route.targets == ["char_a"]
        assert dec_single_route.level == "level4_judge"
        assert systemone_calls == 1
        assert gemini_calls == 0
        assert forbidden_calls == 0

        trace_a = await wire.get_trace(dec_single_route.judge_trace_ids[0])
        assert trace_a is not None
        assert trace_a["purpose"] == "air_judge_a"
        assert trace_a["provider_id"] == "prov_judge_a"
        assert trace_a["model_id"] == "jev-latest"
        assert trace_a["wire_request"]["protocol"] == "decision_systemone"
        assert trace_a["wire_request"]["url"] == "http://judge-a.test/v1/systemone"
        assert trace_a["wire_request"]["headers"].get("Authorization") != "Bearer sk-ja"

        # 3. Legacy `openai_chat` bound to air_judge_a -> rejected cleanly, 0 HTTP calls, fallback_recent!
        systemone_calls = 0
        gemini_calls = 0
        await db.execute_write(
            "UPDATE model_routes SET provider_id = 'prov_util', model_id = 'util-chat-model' WHERE purpose = 'air_judge_a'"
        )
        dec_legacy = await coord.decide_speakers("room:home_living", "窗台有点凉", ["char_a", "char_b"])
        assert dec_legacy.level == "fallback_recent"
        assert dec_legacy.fallback_used is True
        assert dec_legacy.targets == ["char_a"]
        assert systemone_calls == 0
        assert gemini_calls == 0
        assert forbidden_calls == 0
        assert len(canary_llm.complete_calls) == 0
    finally:
        if http_client is not None:
            await http_client.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 5. Zero-bubble silence & cancellation guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_level5_silent_judge_decision_emits_zero_bubbles(tmp_path: Path) -> None:
    """Verify zero-bubble paths under pure decision models:
    1) Pre-cancelled turn returns empty targets (level='cancelled'), 0 decision calls, 0 speaker invocations;
    2) Level 4 selected speaker returning `[SILENT]` has its bubble swallowed cleanly (0 persisted messages, 0 followups).
    """
    settings, db, _, _, canary_llm, timeline, _ = await _setup_env(tmp_path)
    try:
        async def pick_a_no_followup(**kwargs: Any) -> DecisionResult:
            return DecisionResult(
                answers={
                    "primary_speaker": DecisionAnswer(type="choice", choice="c0", probabilities={"c0": 0.72, "c1": 0.28}),
                    "speak_0": DecisionAnswer(type="noul", noul=0.45),
                    "speak_1": DecisionAnswer(type="noul", noul=0.20),
                    "allow_followup": DecisionAnswer(type="noul", noul=0.10),
                },
                model_id="jev-latest",
                provider_id="prov_judge_a",
                protocol="decision_systemone",
                trace_id="tr_silent_turn",
            )

        stub = RecordingStubDecisionClient({"air_judge_a": pick_a_no_followup, "air_judge_b": pick_a_no_followup})
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub,
        )

        # 1. Pre-cancelled turn -> empty targets, generate_for_char NEVER invoked
        called_when_cancelled = False

        async def gen_never(char_id: str, is_followup: bool = False) -> str:
            nonlocal called_when_cancelled
            called_when_cancelled = True
            return "不该触发"

        pre_cancel = asyncio.Event()
        pre_cancel.set()
        res_cancel = await coord.run_multi_character_turn(
            room_key="room:home_living",
            user_message="（只是顺手放下钥匙）",
            present_characters=["char_a", "char_b"],
            generate_for_char=gen_never,
            cancel_event=pre_cancel,
        )
        assert res_cancel.decision.targets == []
        assert res_cancel.decision.level == "cancelled"
        assert res_cancel.decision.fallback_used is False
        assert called_when_cancelled is False
        assert res_cancel.outcomes == []
        assert res_cancel.visible_replies == []
        assert len(stub.calls) == 0

        # 2. Level 4 decision picks char_a, char_a chooses `[SILENT]` -> zero visible bubbles, zero persisted rows
        gen_calls: list[tuple[str, bool]] = []

        async def gen_silent(char_id: str, is_followup: bool = False) -> str:
            gen_calls.append((char_id, is_followup))
            return "  [SILENT] \n"

        res_silent = await coord.run_multi_character_turn(
            room_key="room:home_living",
            user_message="（只是顺手放下钥匙）",
            present_characters=["char_a", "char_b"],
            generate_for_char=gen_silent,
            persist_if_missing=True,
            followup_mode="rule",
        )
        assert res_silent.decision.level == "level4_judge"
        assert res_silent.decision.targets == ["char_a"]
        assert gen_calls == [("char_a", False)]
        assert len(res_silent.outcomes) == 1
        assert res_silent.outcomes[0].silent is True
        assert res_silent.visible_replies == []
        assert res_silent.spoken_character_ids == []
        assert res_silent.bot_chain_count == 0
        assert await timeline.list_messages(room_key="room:home_living") == []
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. M3-03: Controlled followup chain, hard cap 4, anti-ping-pong, [SILENT] swallow & reset
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_03_followup_chain_cap_1_and_human_reset(tmp_path: Path) -> None:
    settings, db, _, _, canary_llm, timeline, _ = await _setup_env(tmp_path)
    try:
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=RecordingStubDecisionClient(),
        )
        room_key = "room:home_living"
        present = ["char_a", "char_b"]

        call_order: list[tuple[str, bool]] = []
        b_saw_a_reply = False

        async def gen(char_id: str, is_followup: bool = False) -> dict[str, Any]:
            nonlocal b_saw_a_reply
            call_order.append((char_id, is_followup))
            if char_id == "char_a":
                text = "我觉得不错呀，角色B你觉得呢？"
            else:
                board = await coord.build_shared_blackboard(room_key, present)
                b_saw_a_reply = "角色B你觉得呢" in board.formatted_text
                # B intentionally mentions A to test anti-loop termination at max_bot_chain=1!
                text = "我也赞成！角色A你再多讲两句吧！"
            return await timeline.append_message(
                channel="in_person",
                room_key=room_key,
                room_id="home_living",
                sender_type="character",
                sender_id=char_id,
                visible_char_ids=present,
                content=text,
            )

        res = await coord.run_multi_character_turn(
            room_key=room_key,
            user_message="@角色A 你怎么看",
            present_characters=present,
            generate_for_char=gen,
            max_bot_chain=1,
            followup_mode="rule",
        )

        # A speaks initially -> mentions B -> B follows up -> B mentions A -> FORCIBLY STOPPED!
        assert call_order == [("char_a", False), ("char_b", True)]
        assert res.spoken_character_ids == ["char_a", "char_b"]
        assert res.bot_chain_count == 1
        assert b_saw_a_reply is True

        # Next human message resets bot_chain_count back to 0 so followup works again.
        call_order.clear()
        res2 = await coord.run_multi_character_turn(
            room_key=room_key,
            user_message="@角色A 再聊聊吧",
            present_characters=present,
            generate_for_char=gen,
            max_bot_chain=1,
            followup_mode="rule",
        )
        assert call_order == [("char_a", False), ("char_b", True)]
        assert res2.bot_chain_count == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_m3_03_silent_reply_swallows_bubble_and_stops_chain(tmp_path: Path) -> None:
    settings, db, _, _, canary_llm, timeline, _ = await _setup_env(tmp_path)
    try:
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=RecordingStubDecisionClient(),
        )
        room_key = "room:home_living"
        present = ["char_a", "char_b"]

        calls: list[tuple[str, bool]] = []

        async def gen(char_id: str, is_followup: bool = False) -> str:
            calls.append((char_id, is_followup))
            if char_id == "char_a":
                return "晴晴要不要也说一句？"
            # Followup speaker chooses [SILENT] (with whitespace) -> MUST be swallowed and stop chain!
            return "  [SILENT]\n"

        res = await coord.run_multi_character_turn(
            room_key=room_key,
            user_message="@角色A 晚上吃什么",
            present_characters=present,
            generate_for_char=gen,
            max_bot_chain=3,
            persist_if_missing=True,
            followup_mode="rule",
        )

        assert calls == [("char_a", False), ("char_b", True)]
        assert res.spoken_character_ids == ["char_a"]
        assert len(res.visible_replies) == 1
        assert res.outcomes[1].silent is True
        assert res.outcomes[1].message is None

        # Confirm [SILENT] was NEVER persisted into timeline_messages!
        msgs = await timeline.list_messages(room_key=room_key)
        assert len(msgs) == 1
        assert msgs[0]["sender_id"] == "char_a"
        assert "[SILENT]" not in msgs[0]["content"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_m3_03_max_bot_chain_99_hard_clamped_to_4_and_2char_no_ping_pong(tmp_path: Path) -> None:
    settings, db, _, _, _, timeline, _ = await _setup_env(tmp_path)
    try:
        now_iso = utc_now_iso()
        extra_chars = [
            ("char_c", "角色C", '["小C"]', "冷静观察的室友C", "你是角色C。", 2),
            ("char_d", "角色D", '["小D"]', "爱画画的室友D", "你是角色D。", 3),
            ("char_e", "角色E", '["小E"]', "爱做甜点的室友E", "你是角色E。", 4),
            ("char_f", "角色F", '["小F"]', "爱听黑胶的室友F", "你是角色F。", 5),
        ]
        async with db.write_transaction() as conn:
            for cid, name, aliases_json, bio, persona, sort_ord in extra_chars:
                await conn.execute(
                    """
                    INSERT INTO characters
                      (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (cid, name, aliases_json, bio, persona, sort_ord, now_iso, now_iso),
                )
                await conn.execute(
                    """
                    INSERT INTO character_states
                      (character_id, room_id, activity_text, mood_updated_at, updated_at)
                    VALUES (?, 'home_living', '在客厅聊天', ?, ?)
                    """,
                    (cid, now_iso, now_iso),
                )

        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=_ForbidChatLLMStub(),
            timeline_service=timeline,
            decision_client=RecordingStubDecisionClient(),
        )
        room_key = "room:home_living"
        present_6 = ["char_a", "char_b", "char_c", "char_d", "char_e", "char_f"]
        next_mention_map = {
            "char_a": "角色B接球！",
            "char_b": "角色C接球！",
            "char_c": "角色D接球！",
            "char_d": "角色E接球！",
            "char_e": "角色F接球！",
            "char_f": "角色A接球！",
        }

        calls: list[tuple[str, bool]] = []

        async def relay_gen(char_id: str, is_followup: bool = False) -> str:
            calls.append((char_id, is_followup))
            return next_mention_map[char_id]

        # 1. 6-character room with max_bot_chain=99 -> hard-clamped to 4 followups
        #    (1 initial + 4 followups = 5 replies, 0 duplicate speakers, char_f blocked).
        res = await coord.run_multi_character_turn(
            room_key=room_key,
            user_message="@角色A 开始接龙",
            present_characters=present_6,
            generate_for_char=relay_gen,
            max_bot_chain=99,
            persist_if_missing=True,
            followup_mode="rule",
        )

        assert res.bot_chain_count == 4
        assert calls == [
            ("char_a", False),
            ("char_b", True),
            ("char_c", True),
            ("char_d", True),
            ("char_e", True),
        ]
        assert len(res.visible_replies) == 5
        assert res.spoken_character_ids == ["char_a", "char_b", "char_c", "char_d", "char_e"]
        assert len(set(res.spoken_character_ids)) == 5

        # Direct API check on evaluate_followup_speaker with max_bot_chain=99 returns None once at 4
        blocked = await coord.evaluate_followup_speaker(
            room_key,
            "char_e",
            "角色F再来一次！",
            present_6,
            initial_followup=True,
            max_bot_chain=99,
            spoken_ids=set(res.spoken_character_ids),
        )
        assert blocked is None

        # Config-driven air_max_bot_chain=99 in system_config is also hard-clamped to 4!
        await db.set_config("air_max_bot_chain", 99)
        await db.set_config("air_followup_mode", "rule")
        calls.clear()
        res_cfg = await coord.run_multi_character_turn(
            room_key=room_key,
            user_message="@角色A 再来一轮配置测试",
            present_characters=present_6,
            generate_for_char=relay_gen,
            max_bot_chain=None,
            persist_if_missing=True,
        )
        assert res_cfg.bot_chain_count == 4
        assert len(res_cfg.visible_replies) == 5
        assert res_cfg.spoken_character_ids == ["char_a", "char_b", "char_c", "char_d", "char_e"]
        assert len(set(res_cfg.spoken_character_ids)) == 5

        # 2A. 2-character room with air_allow_banter=False: even with max_bot_chain=99 (explicit & config),
        #     strictly 1 turn per speaker (A->B stops immediately, never bounces back to A).
        present_2 = ["char_a", "char_b"]
        calls_2: list[tuple[str, bool]] = []

        async def ping_pong_gen(char_id: str, is_followup: bool = False) -> str:
            calls_2.append((char_id, is_followup))
            return "角色B接球！" if char_id == "char_a" else "角色A接球！"

        await db.set_config("air_allow_banter", False)
        res_2_no_banter = await coord.run_multi_character_turn(
            room_key="room:two_char_guard",
            user_message="@角色A 关闭回嘴测试",
            present_characters=present_2,
            generate_for_char=ping_pong_gen,
            max_bot_chain=99,
            persist_if_missing=True,
            allow_banter=False,
            followup_mode="rule",
        )
        assert res_2_no_banter.bot_chain_count == 1
        assert calls_2 == [("char_a", False), ("char_b", True)]
        assert len(res_2_no_banter.visible_replies) == 2
        assert res_2_no_banter.spoken_character_ids == ["char_a", "char_b"]

        calls_2.clear()
        res_2_no_banter_cfg = await coord.run_multi_character_turn(
            room_key="room:two_char_guard",
            user_message="@角色A 配置关闭回嘴也不允许回嘴",
            present_characters=present_2,
            generate_for_char=ping_pong_gen,
            max_bot_chain=None,
            persist_if_missing=True,
        )
        assert res_2_no_banter_cfg.bot_chain_count == 1
        assert calls_2 == [("char_a", False), ("char_b", True)]
        assert len(res_2_no_banter_cfg.visible_replies) == 2
        assert res_2_no_banter_cfg.spoken_character_ids == ["char_a", "char_b"]

        # 2B. 2-character room with air_allow_banter=True: allows A->B->A banter, strictly caps
        #     each speaker at 2 turns (per_char_cap=2), and NEVER allows consecutive A->A!
        await db.set_config("air_allow_banter", True)
        calls_2.clear()
        res_2_banter_2 = await coord.run_multi_character_turn(
            room_key="room:two_char_banter",
            user_message="@角色A 开启回嘴测试2跳",
            present_characters=present_2,
            generate_for_char=ping_pong_gen,
            max_bot_chain=2,
            persist_if_missing=True,
            allow_banter=True,
            followup_mode="rule",
        )
        assert res_2_banter_2.bot_chain_count == 2
        assert calls_2 == [("char_a", False), ("char_b", True), ("char_a", True)]
        assert res_2_banter_2.spoken_character_ids == ["char_a", "char_b", "char_a"]

        calls_2.clear()
        res_2_banter_cap = await coord.run_multi_character_turn(
            room_key="room:two_char_banter",
            user_message="@角色A 开启回嘴满上限封顶2次",
            present_characters=present_2,
            generate_for_char=ping_pong_gen,
            max_bot_chain=99,
            persist_if_missing=True,
            allow_banter=True,
            followup_mode="rule",
        )
        assert res_2_banter_cap.bot_chain_count == 3
        assert calls_2 == [("char_a", False), ("char_b", True), ("char_a", True), ("char_b", True)]
        assert res_2_banter_cap.spoken_character_ids == ["char_a", "char_b", "char_a", "char_b"]
        assert res_2_banter_cap.spoken_character_ids.count("char_a") == 2
        assert res_2_banter_cap.spoken_character_ids.count("char_b") == 2
        assert all(
            a != b
            for a, b in zip(
                res_2_banter_cap.spoken_character_ids,
                res_2_banter_cap.spoken_character_ids[1:],
            )
        )

        # Negative check: self-mention NEVER causes A->A consecutive turns even with allow_banter=True
        calls_self: list[str] = []

        async def self_mention_gen(char_id: str, is_followup: bool = False) -> str:
            calls_self.append(char_id)
            return "角色A自己说一句，角色A不喊别人。"

        res_no_consec = await coord.run_multi_character_turn(
            room_key="room:two_char_no_consec",
            user_message="@角色A 禁连发测试",
            present_characters=present_2,
            generate_for_char=self_mention_gen,
            max_bot_chain=4,
            persist_if_missing=True,
            allow_banter=True,
            followup_mode="rule",
        )
        assert calls_self == ["char_a"]
        assert res_no_consec.bot_chain_count == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_m3_03_initial_followup_flag_and_self_mention_safety(tmp_path: Path) -> None:
    settings, db, _, _, canary_llm, timeline, _ = await _setup_env(tmp_path)
    try:
        # 1. Decision model returns single target with allow_followup >= 0.55 (followup=True)
        #    -> B chimes in once even if A doesn't name B, and does NOT bounce back to A on hop 1.
        async def judge_with_followup(**kwargs: Any) -> DecisionResult:
            return DecisionResult(
                answers={
                    "primary_speaker": DecisionAnswer(type="choice", choice="c0", probabilities={"c0": 0.85, "c1": 0.15}),
                    "speak_0": DecisionAnswer(type="noul", noul=0.88),
                    "speak_1": DecisionAnswer(type="noul", noul=0.25),
                    "allow_followup": DecisionAnswer(type="noul", noul=0.82),
                },
                model_id="jev-latest",
                provider_id="prov_judge_a",
                protocol="decision_systemone",
                trace_id="tr_fu",
            )

        stub = RecordingStubDecisionClient({"air_judge_a": judge_with_followup, "air_judge_b": judge_with_followup})
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub,
        )

        calls: list[tuple[str, bool]] = []

        async def gen(char_id: str, is_followup: bool = False) -> str:
            calls.append((char_id, is_followup))
            return "嗯，今天的风挺舒服的。"

        res = await coord.run_multi_character_turn(
            room_key="room:home_living",
            user_message="今天天气不错",
            present_characters=["char_a", "char_b"],
            generate_for_char=gen,
            max_bot_chain=3,
            allow_banter=False,
            followup_mode="rule",
        )
        assert calls == [("char_a", False), ("char_b", True)]
        assert res.bot_chain_count == 1
        assert len(canary_llm.complete_calls) == 0

        # 2. Self-mention substring protection: "小晚晴" saying her own name must NOT trigger "小晚"!
        overlap_profiles = [
            CharacterProfile(id="char_short", name="小晚", sort_order=0),
            CharacterProfile(id="char_long", name="小晚晴", sort_order=1),
        ]
        coord.reset_bot_chain("room:overlap")
        nxt = await coord.evaluate_followup_speaker(
            "room:overlap",
            "char_long",
            "我小晚晴自己来泡茶就好啦。",
            overlap_profiles,
            initial_followup=False,
            max_bot_chain=1,
        )
        assert nxt is None
        assert coord.get_bot_chain_count("room:overlap") == 0
    finally:
        await db.close()
