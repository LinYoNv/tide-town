"""Dedicated tests for AirCoordinator migration to specialized decision models
(SystemOne / Jev & Gemini Decisions) with zero ordinary-chat-LLM fallback.

External decision model calls use explicit ``[STUB: DecisionClient]`` doubles
(simulating both ``decision_systemone`` and ``decision_gemini`` response shapes)
paired with a real SQLite database initialized via ``run_migrations``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
import pytest

import app.chat.air_coordinator as air_mod
from app.chat.air_coordinator import (
    DECISION_PROTOCOLS,
    DEFAULT_FOLLOWUP_JUDGE_TIMEOUT_S,
    DEFAULT_JUDGE_TIMEOUT_S,
    AirCoordinator,
    CharacterProfile,
    SharedBlackboard,
    build_followup_decision_request,
    build_initial_air_decision_request,
    candidate_option_key,
    candidate_speak_question_key,
    interpret_followup_decision,
    interpret_initial_air_decision,
)
from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations

ASCII_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

CHAR_A = "char_alpha"
CHAR_B = "char_beta"
CHAR_C = "char_gamma"
THREE_CHARS = [CHAR_A, CHAR_B, CHAR_C]


# ---------------------------------------------------------------------------
# Frozen-contract decision dataclasses & explicit [STUB] test doubles
# ---------------------------------------------------------------------------


@dataclass
class _StubDecisionAnswer:
    """[STUB: DecisionAnswer] Matches frozen contract §1.2."""

    type: str
    noul: float | None = None
    choice: str | None = None
    probabilities: dict[str, float] | list[float] | None = None
    score: float | None = None
    confidence: float | None = None


@dataclass
class _StubDecisionResult:
    """[STUB: DecisionResult] Matches frozen contract §1.2."""

    answers: dict[str, Any]
    model_id: str = "jev-latest"
    provider_id: str = "prov_decision_s1"
    protocol: str = "decision_systemone"
    trace_id: str = "trace-dec-001"
    usage: dict[str, Any] = field(default_factory=lambda: {"input_tokens": 90, "output_tokens": 0})
    latency_ms: int = 18


class _ForbidChatLLMStub:
    """[STUB: Canary LLMClient] Fails immediately if AirCoordinator ever touches ordinary chat LLM."""

    def __init__(self) -> None:
        self.complete_calls: list[dict[str, Any]] = []
        self.resolve_calls: list[str] = []

    async def resolve_route(self, purpose: str) -> Any:
        self.resolve_calls.append(purpose)
        raise AssertionError(f"AirCoordinator must NEVER call llm_client.resolve_route({purpose!r})")

    async def complete(self, **kwargs: Any) -> Any:
        self.complete_calls.append(kwargs)
        raise AssertionError(f"AirCoordinator must NEVER call llm_client.complete(): {kwargs!r}")


class _StubDecisionClient:
    """[STUB: DecisionClient] Duck-typed decision client supporting SystemOne & Gemini responses."""

    def __init__(
        self,
        *,
        routes: dict[str, dict[str, Any] | None] | None = None,
        handler: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        self.routes: dict[str, dict[str, Any] | None] = (
            dict(routes)
            if routes is not None
            else {
                "air_judge_a": {
                    "provider_id": "prov_s1",
                    "provider_key_id": None,
                    "model_id": "jev-latest",
                    "protocol": "decision_systemone",
                    "enabled": 1,
                },
                "air_judge_b": {
                    "provider_id": "prov_gem",
                    "provider_key_id": None,
                    "model_id": "gemini-decision-preview",
                    "protocol": "decision_gemini",
                    "enabled": 1,
                },
            }
        )
        self._handler = handler
        self.resolve_calls: list[str] = []
        self.decide_calls: list[dict[str, Any]] = []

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
    ) -> Any:
        record = {
            "purpose": purpose,
            "state": state,
            "questions": questions,
            "timeout_s": timeout_s,
            "cancel_event": cancel_event,
            "manifest": manifest,
            "allow_fallback": allow_fallback,
        }
        self.decide_calls.append(record)
        if self._handler is None:
            raise RuntimeError("No handler configured on _StubDecisionClient")
        return await self._handler(
            purpose=purpose,
            state=state,
            questions=questions,
            timeout_s=timeout_s,
            cancel_event=cancel_event,
            manifest=manifest,
        )


# ---------------------------------------------------------------------------
# Real SQLite fixture setup
# ---------------------------------------------------------------------------


async def _create_sqlite_env(
    tmp_path: Path,
) -> tuple[Settings, Database, TimelineService, SecretManager]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="DecisionTestPassword!2026")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    timeline = TimelineService(db=db, settings=settings)

    now_iso = utc_now_iso()
    long_bio_a = "沉稳细心的咖啡爱好者，喜欢整理书架。" + ("习惯在傍晚听黑胶并做笔记。" * 10)
    assert len(long_bio_a) > 120

    try:
        async with db.write_transaction() as conn:
            # Insert generic characters (no personal names)
            await conn.execute(
                """
                INSERT OR REPLACE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (CHAR_A, "阿青", '["青青", "Alpha"]', long_bio_a, "测试角色阿青人设。", 1, now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (CHAR_B, "阿白", '["白白", "Beta"]', "活泼爱吐槽的室友，反应很快喜欢接梗。", "测试角色阿白人设。", 2, now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (CHAR_C, "阿橙", '["橙子", "Gamma"]', "冷静理性的观察者，擅长总结和补刀。", "测试角色阿橙人设。", 3, now_iso, now_iso),
            )

            # Insert legacy ordinary-chat providers and bind air_judge_a/b/utility_default to verify
            # AirCoordinator NEVER falls back to ordinary chat models or utility_default.
            await conn.execute(
                """
                INSERT OR REPLACE INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES (?, ?, 'openai_chat', ?, ?, 0, '["legacy-chat-model"]', 1, ?, ?)
                """,
                ("prov_legacy_chat", "Legacy Chat", "http://legacy-chat.test/v1", secrets.encrypt("sk-stub-only"), now_iso, now_iso),
            )
            for purpose in ("air_judge_a", "air_judge_b", "utility_default"):
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO model_routes
                      (purpose, provider_id, model_id, params_json, updated_at)
                    VALUES (?, ?, ?, '{}', ?)
                    """,
                    (purpose, "prov_legacy_chat", "legacy-chat-model", now_iso),
                )
    except Exception:
        await db.close()
        raise

    return settings, db, timeline, secrets


# ---------------------------------------------------------------------------
# 1. Constants & Pure Builder / Interpreter Unit Tests
# ---------------------------------------------------------------------------


def test_decision_constants_and_removed_legacy_max_tokens() -> None:
    assert DECISION_PROTOCOLS == frozenset({"decision_systemone", "decision_gemini"})
    assert DEFAULT_JUDGE_TIMEOUT_S == 6.0
    assert DEFAULT_FOLLOWUP_JUDGE_TIMEOUT_S == 6.0
    assert not hasattr(air_mod, "DEFAULT_JUDGE_MAX_TOKENS")
    assert not hasattr(air_mod, "DEFAULT_FOLLOWUP_JUDGE_MAX_TOKENS")


def test_build_initial_decision_request_ascii_keys_and_bio_truncation() -> None:
    # Include non-ASCII ID, long >64 char ID, and literal "STOP" ID to verify safe key mapping.
    long_weird_id = "角色/特殊-ID-" + ("x" * 80)
    profiles = [
        CharacterProfile(
            id=long_weird_id,
            name="阿青",
            short_bio="很长的简介" * 40,
            sort_order=1,
            presence_status="在场",
        ),
        CharacterProfile(
            id="STOP",
            name="阿白",
            short_bio="爱吐槽的室友",
            sort_order=2,
            presence_status="旁听",
        ),
        CharacterProfile(
            id="char_中文_3",
            name="阿橙",
            short_bio="理性派室友",
            sort_order=3,
            presence_status="在场",
        ),
    ]
    board = SharedBlackboard(
        room_key="in_person:home_living",
        visible_char_ids=[p.id for p in profiles],
        entries=[],
        participants=[p.to_participant_dict() for p in profiles],
        formatted_text="[10:00:00] 阿青(在场): 早安，今天下雨了。",
        latest_seq=5,
    )

    state, questions = build_initial_air_decision_request(
        board,
        profiles,
        "今晚想吃火锅还是拉面？",
        trigger_context="用户刚推门回到客厅",
    )

    assert "in_person:home_living" in state
    assert "用户刚推门回到客厅" in state
    assert "今晚想吃火锅还是拉面？" in state
    # Bio must be truncated to <= 120 chars (not full 200 chars)
    assert ("很长的简介" * 40) not in state
    assert ("很长的简介" * 24) in state

    expected_qkeys = {"primary_speaker", "speak_0", "speak_1", "speak_2", "allow_followup"}
    assert set(questions.keys()) == expected_qkeys
    for q_key, q_spec in questions.items():
        assert ASCII_KEY_RE.match(q_key), f"Non-ASCII question key: {q_key!r}"
        if "criteria" in q_spec:
            for opt_key in q_spec["criteria"]:
                assert ASCII_KEY_RE.match(opt_key), f"Non-ASCII option key: {opt_key!r}"

    assert questions["primary_speaker"]["type"] == "choice"
    assert list(questions["primary_speaker"]["criteria"].keys()) == [
        candidate_option_key(0),
        candidate_option_key(1),
        candidate_option_key(2),
    ]
    assert questions[candidate_speak_question_key(0)]["type"] == "noul"
    assert questions[candidate_speak_question_key(1)]["type"] == "noul"
    assert questions[candidate_speak_question_key(2)]["type"] == "noul"
    assert questions["allow_followup"]["type"] == "noul"


def test_interpret_initial_decision_single_dual_cap_fallback_and_gemini_list_probs() -> None:
    cids = [CHAR_A, CHAR_B, CHAR_C]

    # 1. Single speaker (SystemOne dict format)
    targets, followup, reason = interpret_initial_air_decision(
        {
            "primary_speaker": {"type": "choice", "choice": "c1", "probabilities": {"c0": 0.12, "c1": 0.81, "c2": 0.07}},
            "speak_0": {"type": "noul", "noul": 0.25},
            "speak_1": {"type": "noul", "noul": 0.89},
            "speak_2": {"type": "noul", "noul": 0.40},
            "allow_followup": {"type": "noul", "noul": 0.30},
        },
        cids,
    )
    assert targets == [CHAR_B]
    assert followup is False
    assert CHAR_B in reason and "0.81" in reason and "0.30" in reason

    # 2. High scores across all 3 candidates -> anti-spam strictly caps len(targets) <= 2 (primary + top calibrated secondary)
    targets2, followup2, reason2 = interpret_initial_air_decision(
        {
            "primary_speaker": _StubDecisionAnswer(type="choice", choice="c0", probabilities=[0.55, 0.21, 0.24]),
            "speak_0": _StubDecisionAnswer(type="noul", noul=0.88),
            "speak_1": _StubDecisionAnswer(type="noul", noul=0.71),
            "speak_2": _StubDecisionAnswer(type="noul", noul=0.84),
            "allow_followup": _StubDecisionAnswer(type="noul", noul=0.61),
        },
        cids,
    )
    assert targets2 == [CHAR_A, CHAR_C]
    assert len(targets2) == 2
    assert followup2 is True
    assert CHAR_A in reason2 and CHAR_C in reason2

    # 3. Missing/hallucinated primary_speaker falls back to highest speak_i.noul
    targets3, followup3, reason3 = interpret_initial_air_decision(
        {
            "primary_speaker": {"type": "choice", "choice": "hallucinated_key"},
            "speak_0": {"type": "noul", "noul": 0.31},
            "speak_1": {"type": "noul", "noul": 0.77},
            "speak_2": {"type": "noul", "noul": 0.50},
            "allow_followup": {"type": "noul", "noul": 0.55},
        },
        cids,
    )
    assert targets3 == [CHAR_B]
    assert followup3 is True
    assert "from_speak=0.77" in reason3

    # 4. Empty or completely invalid answers raise ValueError for failover
    with pytest.raises(ValueError):
        interpret_initial_air_decision({}, cids)
    with pytest.raises(ValueError):
        interpret_initial_air_decision({"primary_speaker": {"choice": "ghost"}}, cids)


def test_build_and_interpret_followup_decision_rules_and_invariants() -> None:
    prof_a = CharacterProfile(id=CHAR_A, name="阿青", short_bio="咖啡爱好者")
    prof_b = CharacterProfile(id=CHAR_B, name="阿白", short_bio="爱吐槽的室友")
    prof_c = CharacterProfile(id=CHAR_C, name="阿橙", short_bio="理性观察者")

    # Even if caller mistakenly passes last_speaker_id in eligible_profiles, builder filters it out.
    state, questions = build_followup_decision_request(
        "in_person:home_living",
        [{"sender_name": "用户", "content": "这杯咖啡有点苦"}],
        CHAR_A,
        "我刚换的新豆子，本来就偏深烘嘛。",
        [prof_a, prof_b, prof_c],
        bot_chain_count=0,
        max_bot_chain=2,
        last_speaker_name="阿青",
        speak_counts={CHAR_A: 1},
    )
    assert set(questions.keys()) == {"should_followup", "next_speaker", "followup_style"}
    assert list(questions["next_speaker"]["criteria"].keys()) == ["c0", "c1", "STOP"]
    assert "阿青" not in questions["next_speaker"]["criteria"]["c0"]
    assert "阿白" in questions["next_speaker"]["criteria"]["c0"]
    assert "阿橙" in questions["next_speaker"]["criteria"]["c1"]
    assert set(questions["followup_style"]["criteria"].keys()) == {"banter", "add_on", "answer"}
    for q_key, q_spec in questions.items():
        assert ASCII_KEY_RE.match(q_key)
        for opt_key in q_spec.get("criteria", {}):
            assert ASCII_KEY_RE.match(opt_key)
    assert "当前第0跳 / 上限2跳" in state

    eligible_ids = [CHAR_B, CHAR_C]

    # Case 1: STOP always stops even if should_followup is high
    assert interpret_followup_decision(
        {
            "should_followup": {"type": "noul", "noul": 0.91},
            "next_speaker": {"type": "choice", "choice": "STOP", "probabilities": {"c0": 0.1, "c1": 0.1, "STOP": 0.8}},
            "followup_style": {"type": "choice", "choice": "banter"},
        },
        eligible_ids,
        CHAR_A,
    )[:2] == (None, "stop")

    # Case 2: Low should_followup AND low choice probability -> stop
    assert interpret_followup_decision(
        {
            "should_followup": {"type": "noul", "noul": 0.38},
            "next_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.55, "c1": 0.15, "STOP": 0.30}},
            "followup_style": {"type": "choice", "choice": "banter"},
        },
        eligible_ids,
        CHAR_A,
    )[:2] == (None, "stop")

    # Case 3: Low should_followup (<0.52) BUT strong choice probability (>=0.68) -> override selects peer
    chosen, style, _ = interpret_followup_decision(
        {
            "should_followup": _StubDecisionAnswer(type="noul", noul=0.44),
            "next_speaker": _StubDecisionAnswer(type="choice", choice="c1", probabilities=[0.10, 0.74, 0.16]),
            "followup_style": _StubDecisionAnswer(type="choice", choice="answer"),
        },
        eligible_ids,
        CHAR_A,
    )
    assert (chosen, style) == (CHAR_C, "answer")

    # Case 4: Valid styles banter / add_on / answer + invalid style defaulting to add_on
    for raw_style, expected_style in (
        ("banter", "banter"),
        ("add_on", "add_on"),
        ("answer", "answer"),
        ("unknown_style", "add_on"),
    ):
        c, s, _ = interpret_followup_decision(
            {
                "should_followup": {"type": "noul", "noul": 0.75},
                "next_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.62, "c1": 0.20, "STOP": 0.18}},
                "followup_style": {"type": "choice", "choice": raw_style},
            },
            eligible_ids,
            CHAR_A,
        )
        assert (c, s) == (CHAR_B, expected_style)

    # Case 5: Hard invariant — NEVER return last_speaker_id (direct or positional) or unknown ID
    for bad_choice, test_eligible in (
        (CHAR_A, [CHAR_B, CHAR_C]),
        ("c0", [CHAR_A, CHAR_B]),
        ("char_unknown", [CHAR_B, CHAR_C]),
        ("c9", [CHAR_B, CHAR_C]),
    ):
        c, s, reason = interpret_followup_decision(
            {
                "should_followup": {"type": "noul", "noul": 0.99},
                "next_speaker": {"type": "choice", "choice": bad_choice, "probabilities": {bad_choice: 0.99}},
                "followup_style": {"type": "choice", "choice": "banter"},
            },
            test_eligible,
            CHAR_A,
        )
        assert c is None
        assert s == "stop"
        assert c != CHAR_A
        assert reason


# ---------------------------------------------------------------------------
# 2. Level 1-3 Zero-Decision-Call Rules + Real SQLite Integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_levels_1_to_3_bypass_decision_model_with_zero_calls(tmp_path: Path) -> None:
    """Verify Scheme A 5-level funnel split:
    - With active decision model: ONLY Level 1 (`@mention`) and Level 3.5 (`reply_to`) bypass at 0ms
      with 0 decision calls; Level 2 wake words & Level 3 bare names route to Level 4 with lexical hints.
    - Without active decision model: Level 1, Level 2 (`level2_group_wake`), Level 3 (`level3_alias_mention`),
      and Level 3.5 (`level3_reply_quote`) all run 0ms rules with 0 calls.
    """
    settings, db, timeline, _ = await _create_sqlite_env(tmp_path)
    try:
        canary_llm = _ForbidChatLLMStub()
        room_key = "in_person:home_living"
        reply_to_c = {
            "id": 77,
            "sender_type": "character",
            "sender_id": CHAR_C,
            "sender_name": "阿橙",
            "excerpt": "我刚才把窗关好了。",
            "recalled": False,
        }

        # Part A: Active decision routes configured
        async def _semantic_handler(**kwargs: Any) -> _StubDecisionResult:
            state = kwargs["state"]
            assert "address_all" in kwargs["questions"]
            if "大家都在客厅吗" in state:
                assert "【词法参考线索】" in state and "大家" in state
                return _StubDecisionResult(
                    answers={
                        "primary_speaker": _StubDecisionAnswer(type="choice", choice="c0", probabilities={"c0": 0.4, "c1": 0.35, "c2": 0.25}),
                        "speak_0": _StubDecisionAnswer(type="noul", noul=0.85),
                        "speak_1": _StubDecisionAnswer(type="noul", noul=0.80),
                        "speak_2": _StubDecisionAnswer(type="noul", noul=0.75),
                        "allow_followup": _StubDecisionAnswer(type="noul", noul=0.20),
                        "address_all": _StubDecisionAnswer(type="noul", noul=0.90),
                    },
                    trace_id="trace-sem-wake",
                )
            assert "【词法参考线索】" in state and "橙子（阿橙）" in state and "青青（阿青）" in state
            return _StubDecisionResult(
                answers={
                    "primary_speaker": _StubDecisionAnswer(type="choice", choice="c2", probabilities={"c0": 0.28, "c1": 0.08, "c2": 0.64}),
                    "speak_0": _StubDecisionAnswer(type="noul", noul=0.72),
                    "speak_1": _StubDecisionAnswer(type="noul", noul=0.15),
                    "speak_2": _StubDecisionAnswer(type="noul", noul=0.88),
                    "allow_followup": _StubDecisionAnswer(type="noul", noul=0.25),
                    "address_all": _StubDecisionAnswer(type="noul", noul=0.12),
                },
                trace_id="trace-sem-alias",
            )

        decision_stub = _StubDecisionClient(handler=_semantic_handler)
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=decision_stub,
        )

        # Level 1: @mention -> 0ms hard-pass, 0 decision calls
        d1 = await coord.decide_speakers(room_key, "@阿白 帮我拿一下杯子", THREE_CHARS)
        assert d1.level == "level1_at_mention"
        assert d1.targets == [CHAR_B]

        # Level 3.5: direct reply_to quote -> 0ms hard-pass, 0 decision calls
        d_quote = await coord.decide_speakers(room_key, "谢谢啦，大家也都坐吧", THREE_CHARS, reply_to=reply_to_c)
        assert d_quote.level == "level3_reply_quote"
        assert d_quote.targets == [CHAR_C]
        assert len(decision_stub.decide_calls) == 0

        # Level 2 wake word -> routed to Level 4 with lexical hint + address_all=0.90 -> all 3 wake!
        d2_sem = await coord.decide_speakers(room_key, "大家都在客厅吗？", THREE_CHARS)
        assert d2_sem.level == "level4_judge"
        assert d2_sem.targets == THREE_CHARS
        assert d2_sem.followup is False

        # Level 3 bare names -> routed to Level 4 with lexical hints -> selects [CHAR_C, CHAR_A]
        d3_sem = await coord.decide_speakers(room_key, "橙子和青青帮我看一下这张图", THREE_CHARS)
        assert d3_sem.level == "level4_judge"
        assert d3_sem.targets == [CHAR_C, CHAR_A]
        assert len(decision_stub.decide_calls) == 2

        # Part B: Unconfigured decision routes -> 100% original 0ms Level 1/2/3/3.5 rule funnel
        unconfigured_stub = _StubDecisionClient(routes={"air_judge_a": None, "air_judge_b": None})
        coord_rules = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=unconfigured_stub,
        )
        r1 = await coord_rules.decide_speakers(room_key, "@阿白 帮我拿一下杯子", THREE_CHARS)
        assert r1.level == "level1_at_mention" and r1.targets == [CHAR_B]

        r2 = await coord_rules.decide_speakers(room_key, "大家都在客厅吗？", THREE_CHARS)
        assert r2.level == "level2_group_wake" and r2.targets == THREE_CHARS

        r3 = await coord_rules.decide_speakers(room_key, "橙子和青青帮我看一下这张图", THREE_CHARS)
        assert r3.level == "level3_alias_mention" and r3.targets == [CHAR_C, CHAR_A]

        r35 = await coord_rules.decide_speakers(room_key, "窗户关严了吗？", THREE_CHARS, reply_to=reply_to_c)
        assert r35.level == "level3_reply_quote" and r35.targets == [CHAR_C]

        assert len(unconfigured_stub.decide_calls) == 0
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Level 4 Single/Dual Selection & Dual-Route Concurrent Race
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_level4_single_and_dual_cap_with_systemone_and_gemini_stubs(tmp_path: Path) -> None:
    settings, db, timeline, _ = await _create_sqlite_env(tmp_path)
    try:
        canary_llm = _ForbidChatLLMStub()
        room_key = "in_person:home_living"
        await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="character",
            sender_id=CHAR_A,
            visible_char_ids=THREE_CHARS,
            content="今天的雨下得好大。",
        )

        # Single-speaker decision via SystemOne route
        async def _single_handler(**kwargs: Any) -> _StubDecisionResult:
            assert set(kwargs["questions"].keys()) == {
                "primary_speaker",
                "speak_0",
                "speak_1",
                "speak_2",
                "allow_followup",
                "address_all",
            }
            return _StubDecisionResult(
                answers={
                    "primary_speaker": _StubDecisionAnswer(
                        type="choice",
                        choice="c1",
                        probabilities={"c0": 0.15, "c1": 0.78, "c2": 0.07},
                    ),
                    "speak_0": _StubDecisionAnswer(type="noul", noul=0.22),
                    "speak_1": _StubDecisionAnswer(type="noul", noul=0.86),
                    "speak_2": _StubDecisionAnswer(type="noul", noul=0.31),
                    "allow_followup": _StubDecisionAnswer(type="noul", noul=0.40),
                },
                provider_id="prov_s1",
                protocol="decision_systemone",
                trace_id="trace-s1-single",
            )

        stub_single = _StubDecisionClient(
            routes={
                "air_judge_a": {
                    "provider_id": "prov_s1",
                    "provider_key_id": None,
                    "model_id": "jev-latest",
                    "protocol": "decision_systemone",
                    "enabled": 1,
                },
                "air_judge_b": None,
            },
            handler=_single_handler,
        )
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub_single,
        )

        dec1 = await coord.decide_speakers(room_key, "外面突然起风了", THREE_CHARS)
        assert dec1.level == "level4_judge"
        assert dec1.targets == [CHAR_B]
        assert dec1.followup is False
        assert dec1.fallback_used is False
        assert dec1.judge_trace_ids == ["trace-s1-single"]
        assert len(stub_single.decide_calls) == 1
        assert stub_single.decide_calls[0]["purpose"] == "air_judge_a"

        # Dual high-probability speakers via Gemini route (all 3 high -> capped at <= 2)
        async def _dual_gemini_handler(**kwargs: Any) -> _StubDecisionResult:
            assert "晚饭吃什么" in kwargs["state"]
            return _StubDecisionResult(
                answers={
                    "primary_speaker": _StubDecisionAnswer(
                        type="choice",
                        choice="c2",
                        probabilities=[0.20, 0.25, 0.55],
                    ),
                    "speak_0": _StubDecisionAnswer(type="noul", noul=0.79),
                    "speak_1": _StubDecisionAnswer(type="noul", noul=0.66),
                    "speak_2": _StubDecisionAnswer(type="noul", noul=0.91),
                    "allow_followup": _StubDecisionAnswer(type="noul", noul=0.73),
                },
                model_id="gemini-decision-preview",
                provider_id="prov_gem",
                protocol="decision_gemini",
                trace_id="trace-gem-dual",
            )

        stub_dual = _StubDecisionClient(
            routes={
                "air_judge_a": None,
                "air_judge_b": {
                    "provider_id": "prov_gem",
                    "provider_key_id": None,
                    "model_id": "gemini-decision-preview",
                    "protocol": "decision_gemini",
                    "enabled": 1,
                },
            },
            handler=_dual_gemini_handler,
        )
        coord2 = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub_dual,
        )
        dec2 = await coord2.decide_speakers(room_key, "晚饭吃什么好呢", THREE_CHARS)
        assert dec2.level == "level4_judge"
        assert dec2.targets == [CHAR_C, CHAR_A]
        assert len(dec2.targets) == 2
        assert dec2.followup is True
        assert dec2.judge_trace_ids == ["trace-gem-dual"]
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_level4_dual_route_race_cancels_slow_branch_and_dedupes_identical_routes(
    tmp_path: Path,
) -> None:
    settings, db, timeline, _ = await _create_sqlite_env(tmp_path)
    try:
        canary_llm = _ForbidChatLLMStub()
        room_key = "in_person:home_living"
        slow_cancelled = asyncio.Event()
        slow_cancel_event_seen = False

        async def _race_handler(**kwargs: Any) -> _StubDecisionResult:
            nonlocal slow_cancel_event_seen
            purpose = kwargs["purpose"]
            c_ev: asyncio.Event | None = kwargs["cancel_event"]
            if purpose == "air_judge_a":
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    slow_cancel_event_seen = bool(c_ev and c_ev.is_set())
                    slow_cancelled.set()
                    raise
                return _StubDecisionResult(
                    answers={
                        "primary_speaker": {"type": "choice", "choice": "c0"},
                        "speak_0": {"type": "noul", "noul": 0.9},
                    },
                    trace_id="trace-slow-a",
                )
            await asyncio.sleep(0.03)
            return _StubDecisionResult(
                answers={
                    "primary_speaker": _StubDecisionAnswer(
                        type="choice",
                        choice="c1",
                        probabilities={"c0": 0.1, "c1": 0.85, "c2": 0.05},
                    ),
                    "speak_0": _StubDecisionAnswer(type="noul", noul=0.2),
                    "speak_1": _StubDecisionAnswer(type="noul", noul=0.88),
                    "speak_2": _StubDecisionAnswer(type="noul", noul=0.15),
                    "allow_followup": _StubDecisionAnswer(type="noul", noul=0.60),
                },
                provider_id="prov_gem",
                protocol="decision_gemini",
                trace_id="trace-fast-b",
            )

        stub_race = _StubDecisionClient(handler=_race_handler)
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub_race,
            hedge_delay_s=0.0,
        )

        t0 = time.monotonic()
        dec = await coord.decide_speakers(room_key, "谁去开一下窗户？", THREE_CHARS)
        elapsed = time.monotonic() - t0

        assert elapsed < 0.8, f"Dual race should finish quickly when B wins, took {elapsed:.2f}s"
        assert dec.level == "level4_judge"
        assert dec.targets == [CHAR_B]
        assert dec.followup is True
        assert dec.judge_trace_ids == ["trace-fast-b"]
        assert {c["purpose"] for c in stub_race.decide_calls} == {"air_judge_a", "air_judge_b"}
        assert slow_cancelled.is_set()
        assert slow_cancel_event_seen is True

        # Identical (provider_id, provider_key_id, model_id) on A & B -> deduplicated to 1 call
        same_route = {
            "provider_id": "prov_s1",
            "provider_key_id": "key_1",
            "model_id": "jev-latest",
            "protocol": "decision_systemone",
            "enabled": 1,
        }
        stub_dedupe = _StubDecisionClient(
            routes={"air_judge_a": dict(same_route), "air_judge_b": dict(same_route)},
            handler=lambda **kw: asyncio.sleep(
                0,
                result=_StubDecisionResult(
                    answers={
                        "primary_speaker": {"type": "choice", "choice": "c0"},
                        "speak_0": {"type": "noul", "noul": 0.8},
                        "allow_followup": {"type": "noul", "noul": 0.2},
                    },
                    trace_id="trace-deduped",
                ),
            ),
        )
        coord_dedupe = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub_dedupe,
        )
        dec_dedupe = await coord_dedupe.decide_speakers(room_key, "今天天气不错", THREE_CHARS)
        assert dec_dedupe.targets == [CHAR_A]
        assert [c["purpose"] for c in stub_dedupe.decide_calls] == ["air_judge_a"]
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Followup Decision Routing: STOP, Low Noul, Styles, Last-Speaker Block
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_followup_decision_routing_stop_low_noul_styles_and_self_block(
    tmp_path: Path,
) -> None:
    settings, db, timeline, _ = await _create_sqlite_env(tmp_path)
    try:
        canary_llm = _ForbidChatLLMStub()
        room_key = "in_person:home_living"
        prof_a = CharacterProfile(id=CHAR_A, name="阿青", short_bio="沉稳咖啡爱好者")
        prof_b = CharacterProfile(id=CHAR_B, name="阿白", short_bio="爱吐槽的室友")
        prof_c = CharacterProfile(id=CHAR_C, name="阿橙", short_bio="理性观察者")
        all_profiles = [prof_a, prof_b, prof_c]
        eligible_bc = [prof_b, prof_c]

        queued_results: list[_StubDecisionResult] = [
            # 1. next_speaker == STOP
            _StubDecisionResult(
                answers={
                    "should_followup": _StubDecisionAnswer(type="noul", noul=0.80),
                    "next_speaker": _StubDecisionAnswer(
                        type="choice",
                        choice="STOP",
                        probabilities={"c0": 0.10, "c1": 0.10, "STOP": 0.80},
                    ),
                    "followup_style": _StubDecisionAnswer(type="choice", choice="banter"),
                },
                trace_id="fu-stop",
            ),
            # 2. Low should_followup noul & low choice prob -> stop
            _StubDecisionResult(
                answers={
                    "should_followup": _StubDecisionAnswer(type="noul", noul=0.31),
                    "next_speaker": _StubDecisionAnswer(
                        type="choice",
                        choice="c0",
                        probabilities={"c0": 0.52, "c1": 0.18, "STOP": 0.30},
                    ),
                    "followup_style": _StubDecisionAnswer(type="choice", choice="add_on"),
                },
                trace_id="fu-low-noul",
            ),
            # 3. Select companion with banter (SystemOne)
            _StubDecisionResult(
                answers={
                    "should_followup": _StubDecisionAnswer(type="noul", noul=0.82),
                    "next_speaker": _StubDecisionAnswer(
                        type="choice",
                        choice="c0",
                        probabilities={"c0": 0.76, "c1": 0.14, "STOP": 0.10},
                    ),
                    "followup_style": _StubDecisionAnswer(type="choice", choice="banter"),
                },
                protocol="decision_systemone",
                trace_id="fu-banter",
            ),
            # 4. Select companion with add_on (Gemini list probs)
            _StubDecisionResult(
                answers={
                    "should_followup": _StubDecisionAnswer(type="noul", noul=0.67),
                    "next_speaker": _StubDecisionAnswer(
                        type="choice",
                        choice="c1",
                        probabilities=[0.18, 0.64, 0.18],
                    ),
                    "followup_style": _StubDecisionAnswer(type="choice", choice="add_on"),
                },
                protocol="decision_gemini",
                trace_id="fu-addon",
            ),
            # 5. Select companion with answer
            _StubDecisionResult(
                answers={
                    "should_followup": _StubDecisionAnswer(type="noul", noul=0.79),
                    "next_speaker": _StubDecisionAnswer(
                        type="choice",
                        choice="c0",
                        probabilities={"c0": 0.81, "c1": 0.11, "STOP": 0.08},
                    ),
                    "followup_style": _StubDecisionAnswer(type="choice", choice="answer"),
                },
                trace_id="fu-answer",
            ),
            # 6. Adversarial hallucination returning last_speaker_id -> MUST be blocked
            _StubDecisionResult(
                answers={
                    "should_followup": _StubDecisionAnswer(type="noul", noul=0.95),
                    "next_speaker": _StubDecisionAnswer(
                        type="choice",
                        choice=CHAR_A,
                        probabilities={CHAR_A: 0.95},
                    ),
                    "followup_style": _StubDecisionAnswer(type="choice", choice="banter"),
                },
                trace_id="fu-self-block",
            ),
        ]

        async def _fu_handler(**kwargs: Any) -> _StubDecisionResult:
            assert set(kwargs["questions"].keys()) == {"should_followup", "next_speaker", "followup_style"}
            return queued_results.pop(0)

        stub = _StubDecisionClient(handler=_fu_handler)
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub,
        )

        assert await coord.has_followup_judge_route() is True

        async def _call_fu() -> Any:
            return await coord.decide_followup_speaker(
                room_key=room_key,
                speak_counts={CHAR_A: 1},
                last_speaker_id=CHAR_A,
                eligible_profiles=eligible_bc,
                bot_chain_count=0,
                max_bot_chain=2,
                latest_reply_text="刚冲好一壶手冲，味道还不错。",
                all_profiles=all_profiles,
                allow_banter=True,
                followup_mode="judge",
            )

        r1 = await _call_fu()
        assert (r1.next_char_id, r1.style, r1.path, r1.purpose) == (None, "stop", "judge", "air_judge_b")

        r2 = await _call_fu()
        assert (r2.next_char_id, r2.style, r2.path) == (None, "stop", "judge")

        r3 = await _call_fu()
        assert (r3.next_char_id, r3.style, r3.path, r3.trace_id) == (CHAR_B, "banter", "judge", "fu-banter")

        r4 = await _call_fu()
        assert (r4.next_char_id, r4.style, r4.path, r4.trace_id) == (CHAR_C, "add_on", "judge", "fu-addon")

        r5 = await _call_fu()
        assert (r5.next_char_id, r5.style, r5.path, r5.trace_id) == (CHAR_B, "answer", "judge", "fu-answer")

        r6 = await _call_fu()
        assert r6.next_char_id is None
        assert r6.style == "stop"
        assert "blocked_last_speaker" in r6.reason

        # Verify followup route priority: when air_judge_b is None, falls back to air_judge_a (NOT utility_default)
        stub_only_a = _StubDecisionClient(
            routes={
                "air_judge_a": {
                    "provider_id": "prov_s1",
                    "provider_key_id": None,
                    "model_id": "jev-latest",
                    "protocol": "decision_systemone",
                    "enabled": 1,
                },
                "air_judge_b": None,
            },
            handler=lambda **kw: asyncio.sleep(
                0,
                result=_StubDecisionResult(
                    answers={
                        "should_followup": {"type": "noul", "noul": 0.72},
                        "next_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.8, "STOP": 0.2}},
                        "followup_style": {"type": "choice", "choice": "banter"},
                    },
                    trace_id="fu-from-a",
                ),
            ),
        )
        coord_only_a = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub_only_a,
        )
        r_from_a = await coord_only_a.decide_followup_speaker(
            room_key=room_key,
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=eligible_bc,
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="谁把点心吃完了？",
            all_profiles=all_profiles,
            allow_banter=True,
            followup_mode="judge",
        )
        assert r_from_a.purpose == "air_judge_a"
        assert r_from_a.next_char_id == CHAR_B
        assert r_from_a.style == "banter"
        assert "utility_default" not in stub_only_a.resolve_calls
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. Unconfigured / Legacy Ordinary-Chat Route Safety (Zero Fallback to Chat LLM)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unconfigured_or_legacy_chat_routes_never_call_llm_or_utility_default(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, timeline, _ = await _create_sqlite_env(tmp_path)
    try:
        canary_llm = _ForbidChatLLMStub()
        room_key = "in_person:home_living"
        prof_a = CharacterProfile(id=CHAR_A, name="阿青", short_bio="沉稳")
        prof_b = CharacterProfile(id=CHAR_B, name="阿白", short_bio="活泼")
        prof_c = CharacterProfile(id=CHAR_C, name="阿橙", short_bio="理性")

        await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="character",
            sender_id=CHAR_C,
            visible_char_ids=THREE_CHARS,
            content="我刚整理完桌面。",
        )

        # Case A: decision_client=None (even though SQLite has legacy openai_chat on air_judge_a/b & utility_default)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.chat.air_coordinator"):
            coord_none = AirCoordinator(
                db=db,
                settings=settings,
                llm_client=canary_llm,
                timeline_service=timeline,
                decision_client=None,
            )
            assert await coord_none.has_followup_judge_route() is False

            dec_init = await coord_none.decide_speakers(room_key, "今晚吃点什么？", THREE_CHARS)
            assert dec_init.level == "fallback_recent"
            assert dec_init.fallback_used is True
            assert dec_init.targets == [CHAR_C]

            fu_dec = await coord_none.decide_followup_speaker(
                room_key=room_key,
                speak_counts={CHAR_A: 1},
                last_speaker_id=CHAR_A,
                eligible_profiles=[prof_b, prof_c],
                bot_chain_count=0,
                max_bot_chain=2,
                latest_reply_text="阿白你觉得呢？",
                all_profiles=[prof_a, prof_b, prof_c],
                allow_banter=True,
                followup_mode="judge",
            )
            assert fu_dec.path == "rule_fallback"
            assert fu_dec.next_char_id == CHAR_B
            assert fu_dec.style == "answer"

        assert any("falling back to rule mode" in rec.message for rec in caplog.records)

        # Case B: decision_client resolves routes pointing to legacy ordinary chat protocols -> strictly rejected
        caplog.clear()
        legacy_route_stub = _StubDecisionClient(
            routes={
                "air_judge_a": {
                    "provider_id": "prov_legacy_chat",
                    "provider_key_id": None,
                    "model_id": "legacy-chat-model",
                    "protocol": "openai_chat",
                    "enabled": 1,
                },
                "air_judge_b": {
                    "provider_id": "prov_legacy_gem",
                    "provider_key_id": None,
                    "model_id": "gemini-flash-chat",
                    "protocol": "gemini_native",
                    "enabled": 1,
                },
                "utility_default": {
                    "provider_id": "prov_s1",
                    "provider_key_id": None,
                    "model_id": "jev-latest",
                    "protocol": "decision_systemone",
                    "enabled": 1,
                },
            }
        )
        with caplog.at_level(logging.INFO, logger="app.chat.air_coordinator"):
            coord_legacy = AirCoordinator(
                db=db,
                settings=settings,
                llm_client=canary_llm,
                timeline_service=timeline,
                decision_client=legacy_route_stub,
            )
            assert await coord_legacy.has_followup_judge_route() is False
            dec_init2 = await coord_legacy.decide_speakers(room_key, "窗外好像下雨了", THREE_CHARS)
            assert dec_init2.level == "fallback_recent"
            assert dec_init2.fallback_used is True

            fu_dec2 = await coord_legacy.decide_followup_speaker(
                room_key=room_key,
                speak_counts={CHAR_A: 1},
                last_speaker_id=CHAR_A,
                eligible_profiles=[prof_b, prof_c],
                bot_chain_count=0,
                max_bot_chain=2,
                latest_reply_text="好像没别人要说了。",
                all_profiles=[prof_a, prof_b, prof_c],
                allow_banter=True,
                followup_mode="judge",
            )
            assert fu_dec2.path == "rule_fallback"
            assert fu_dec2.next_char_id is None
            assert fu_dec2.style == "stop"

        # NEVER queried utility_default, NEVER called decide(), NEVER called llm_client.complete()
        assert "utility_default" not in legacy_route_stub.resolve_calls
        assert len(legacy_route_stub.decide_calls) == 0
        assert len(canary_llm.complete_calls) == 0
        assert len(canary_llm.resolve_calls) == 0
        assert any("non-decision protocol" in rec.message for rec in caplog.records)
        assert any("falling back to rule mode" in rec.message for rec in caplog.records)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Cancellation Interruption, Failover & Timeout Zero-Leak Cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_event_interrupts_initial_and_followup_decisions_cleanly(
    tmp_path: Path,
) -> None:
    settings, db, timeline, _ = await _create_sqlite_env(tmp_path)
    try:
        canary_llm = _ForbidChatLLMStub()
        room_key = "in_person:home_living"
        started_initial = asyncio.Event()
        cancelled_initial_count = 0

        async def _blocking_initial(**kwargs: Any) -> _StubDecisionResult:
            nonlocal cancelled_initial_count
            started_initial.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                cancelled_initial_count += 1
                raise
            return _StubDecisionResult(answers={})

        stub_init = _StubDecisionClient(handler=_blocking_initial)
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub_init,
            hedge_delay_s=0.0,
        )

        cancel_ev = asyncio.Event()

        async def _trigger_cancel() -> None:
            await started_initial.wait()
            await asyncio.sleep(0.02)
            cancel_ev.set()

        t0 = time.monotonic()
        canceller = asyncio.create_task(_trigger_cancel())
        dec = await coord.decide_speakers(
            room_key,
            "谁帮我看看外卖到了没",
            THREE_CHARS,
            cancel_event=cancel_ev,
        )
        await canceller
        elapsed = time.monotonic() - t0

        assert elapsed < 0.8
        assert dec.level == "cancelled"
        assert dec.targets == []
        assert cancelled_initial_count == 2
        # Verify zero lingering air-judge-* tasks
        leaked_init = [
            t for t in asyncio.all_tasks() if t.get_name().startswith("air-judge-") and not t.done()
        ]
        assert leaked_init == []

        # Now test followup mid-flight interruption
        started_fu = asyncio.Event()
        cancelled_fu = asyncio.Event()

        async def _blocking_followup(**kwargs: Any) -> _StubDecisionResult:
            started_fu.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                cancelled_fu.set()
                raise
            return _StubDecisionResult(answers={})

        stub_fu = _StubDecisionClient(handler=_blocking_followup)
        coord_fu = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub_fu,
        )
        prof_a = CharacterProfile(id=CHAR_A, name="阿青", short_bio="沉稳")
        prof_b = CharacterProfile(id=CHAR_B, name="阿白", short_bio="活泼")
        fu_cancel_ev = asyncio.Event()

        async def _trigger_fu_cancel() -> None:
            await started_fu.wait()
            await asyncio.sleep(0.02)
            fu_cancel_ev.set()

        t1 = time.monotonic()
        fu_canceller = asyncio.create_task(_trigger_fu_cancel())
        fu_dec = await coord_fu.decide_followup_speaker(
            room_key=room_key,
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="刚看到楼下有快递车。",
            all_profiles=[prof_a, prof_b],
            followup_mode="judge",
            cancel_event=fu_cancel_ev,
        )
        await fu_canceller
        elapsed_fu = time.monotonic() - t1

        assert elapsed_fu < 0.8
        assert fu_dec.path == "cancelled"
        assert fu_dec.next_char_id is None
        assert cancelled_fu.is_set()
        leaked_fu = [
            t
            for t in asyncio.all_tasks()
            if t.get_name().startswith("air-followup-") and not t.done()
        ]
        assert leaked_fu == []

        # Timeout on followup stops safely WITHOUT mutating caller's cancel_event
        untouched_cancel = asyncio.Event()
        fu_timeout_dec = await coord_fu.decide_followup_speaker(
            room_key=room_key,
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="再等一会吧。",
            all_profiles=[prof_a, prof_b],
            followup_mode="judge",
            judge_timeout_s=0.08,
            cancel_event=untouched_cancel,
        )
        assert fu_timeout_dec.path == "judge_fallback_stop"
        assert fu_timeout_dec.reason == "judge_timeout"
        assert fu_timeout_dec.next_char_id is None
        assert untouched_cancel.is_set() is False
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_level4_failover_when_first_route_errors_and_end_to_end_multi_turn(
    tmp_path: Path,
) -> None:
    settings, db, timeline, _ = await _create_sqlite_env(tmp_path)
    try:
        canary_llm = _ForbidChatLLMStub()
        room_key = "in_person:home_living"
        followup_calls = 0

        async def _e2e_handler(**kwargs: Any) -> _StubDecisionResult:
            nonlocal followup_calls
            purpose = kwargs["purpose"]
            questions = kwargs["questions"]
            if "primary_speaker" in questions:
                if purpose == "air_judge_a":
                    raise AppError(
                        "UPSTREAM_ERROR",
                        "Simulated transient decision error",
                        status_code=502,
                        detail={"trace_id": "trace-err-a"},
                    )
                await asyncio.sleep(0.02)
                return _StubDecisionResult(
                    answers={
                        "primary_speaker": _StubDecisionAnswer(
                            type="choice",
                            choice="c0",
                            probabilities={"c0": 0.84, "c1": 0.11, "c2": 0.05},
                        ),
                        "speak_0": _StubDecisionAnswer(type="noul", noul=0.90),
                        "speak_1": _StubDecisionAnswer(type="noul", noul=0.35),
                        "speak_2": _StubDecisionAnswer(type="noul", noul=0.20),
                        "allow_followup": _StubDecisionAnswer(type="noul", noul=0.72),
                    },
                    protocol="decision_gemini",
                    trace_id="trace-win-b",
                )
            # Followup stage: first hop selects CHAR_B with banter, second hop returns STOP
            followup_calls += 1
            if followup_calls == 1:
                return _StubDecisionResult(
                    answers={
                        "should_followup": _StubDecisionAnswer(type="noul", noul=0.81),
                        "next_speaker": _StubDecisionAnswer(
                            type="choice",
                            choice="c0",
                            probabilities={"c0": 0.78, "c1": 0.12, "STOP": 0.10},
                        ),
                        "followup_style": _StubDecisionAnswer(type="choice", choice="banter"),
                    },
                    trace_id="trace-fu-1",
                )
            return _StubDecisionResult(
                answers={
                    "should_followup": _StubDecisionAnswer(type="noul", noul=0.22),
                    "next_speaker": _StubDecisionAnswer(
                        type="choice",
                        choice="STOP",
                        probabilities={"c0": 0.15, "c1": 0.10, "STOP": 0.75},
                    ),
                    "followup_style": _StubDecisionAnswer(type="choice", choice="add_on"),
                },
                trace_id="trace-fu-stop",
            )

        stub = _StubDecisionClient(handler=_e2e_handler)
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=stub,
        )

        generated: list[tuple[str, bool, str | None]] = []

        async def _gen(char_id: str, *, is_followup: bool, followup_style: str | None = None) -> str:
            generated.append((char_id, is_followup, followup_style))
            if char_id == CHAR_A:
                return "今晚我来煮锅汤吧。"
            return "那可得少放点盐哈哈！"

        result = await coord.run_multi_character_turn(
            room_key=room_key,
            user_message="今天好冷，想喝点热乎的",
            present_characters=THREE_CHARS,
            generate_for_char=_gen,
            max_bot_chain=2,
            persist_if_missing=True,
            allow_banter=True,
            followup_mode="judge",
        )

        assert result.decision.level == "level4_judge"
        assert result.decision.targets == [CHAR_A]
        assert result.decision.followup is True
        assert "trace-err-a" in result.decision.judge_trace_ids
        assert "trace-win-b" in result.decision.judge_trace_ids
        assert generated == [
            (CHAR_A, False, None),
            (CHAR_B, True, "banter"),
        ]
        assert result.bot_chain_count == 1
        assert len(canary_llm.complete_calls) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_real_decision_client_wire_integration_systemone_and_gemini(
    tmp_path: Path,
) -> None:
    """Verify AirCoordinator <-> real DecisionClient wire compatibility for both
    `decision_systemone` and `decision_gemini` over `[STUB: HTTP upstream]` MockTransport.
    """
    from app.llm.decision_client import DecisionClient

    settings, db, timeline, secrets = await _create_sqlite_env(tmp_path)
    http_client: httpx.AsyncClient | None = None
    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES (?, ?, 'decision_systemone', ?, ?, 0, '["jev-latest"]', 1, ?, ?)
                """,
                ("prov_real_s1", "SystemOne Stub", "https://s1.example.test/v1", secrets.encrypt("sk-s1-test"), now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES (?, ?, 'decision_gemini', ?, ?, 0, '["gemini-decision-preview"]', 1, ?, ?)
                """,
                ("prov_real_gem", "Gemini Decision Stub", "https://gem.example.test/v1beta", secrets.encrypt("gm-key-test"), now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO model_routes
                  (purpose, provider_id, model_id, params_json, updated_at)
                VALUES ('air_judge_a', 'prov_real_s1', 'jev-latest', '{}', ?)
                """,
                (now_iso,),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO model_routes
                  (purpose, provider_id, model_id, params_json, updated_at)
                VALUES ('air_judge_b', 'prov_real_gem', 'gemini-decision-preview', '{}', ?)
                """,
                (now_iso,),
            )

        seen_requests: list[tuple[str, dict[str, Any]]] = []

        async def _mock_http_handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            url_str = str(request.url)
            seen_requests.append((url_str, payload))
            if url_str.endswith("/systemone"):
                assert "state" in payload and "questions" in payload
                return httpx.Response(
                    200,
                    json={
                        "model": "jev-latest",
                        "answers": {
                            "primary_speaker": {
                                "type": "choice",
                                "choice": "c0",
                                "probabilities": {"c0": 0.70, "c1": 0.24, "c2": 0.06},
                            },
                            "speak_0": {"type": "noul", "noul": 0.88},
                            "speak_1": {"type": "noul", "noul": 0.69},
                            "speak_2": {"type": "noul", "noul": 0.21},
                            "allow_followup": {"type": "noul", "noul": 0.64},
                            "address_all": {"type": "noul", "noul": 0.15},
                        },
                        "usage": {"input_tokens": 110, "output_tokens": 0},
                    },
                )
            if url_str.endswith("/decisions"):
                assert "input" in payload and "questions" in payload
                if "should_followup" in payload["questions"]:
                    return httpx.Response(
                        200,
                        json={
                            "answers": {
                                "should_followup": {"noul": 0.77},
                                "next_speaker": {"choice": "c1", "probabilities": {"c0": 0.15, "c1": 0.72, "STOP": 0.13}},
                                "followup_style": {"choice": "add_on", "probabilities": {"banter": 0.2, "add_on": 0.7, "answer": 0.1}},
                            },
                            "usage": {"initialInputTokens": 85, "totalInputTokens": 95},
                        },
                    )
                await asyncio.sleep(0.2)
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "primary_speaker": {"choice": "c1", "probabilities": {"c0": 0.2, "c1": 0.7, "c2": 0.1}},
                            "speak_0": {"noul": 0.3},
                            "speak_1": {"noul": 0.8},
                            "speak_2": {"noul": 0.2},
                            "allow_followup": {"noul": 0.3},
                            "address_all": {"noul": 0.1},
                        },
                        "usage": {"initialInputTokens": 90, "totalInputTokens": 100},
                    },
                )
            return httpx.Response(404, json={"error": "unexpected url"})

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_http_handler))
        decision_client = DecisionClient(
            db=db,
            settings=settings,
            secrets=secrets,
            http_client=http_client,
        )
        canary_llm = _ForbidChatLLMStub()
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=decision_client,
        )

        # Level 4 initial race: SystemOne (air_judge_a) wins over delayed Gemini (air_judge_b)
        dec = await coord.decide_speakers("in_person:home_living", "今晚想看电影", THREE_CHARS)
        assert dec.level == "level4_judge"
        assert dec.targets == [CHAR_A, CHAR_B]
        assert dec.followup is True
        assert len(dec.judge_trace_ids) >= 1

        # Followup: Gemini (air_judge_b) takes priority and returns CHAR_C with add_on
        prof_a = CharacterProfile(id=CHAR_A, name="阿青", short_bio="沉稳")
        prof_b = CharacterProfile(id=CHAR_B, name="阿白", short_bio="活泼")
        prof_c = CharacterProfile(id=CHAR_C, name="阿橙", short_bio="理性")
        fu = await coord.decide_followup_speaker(
            room_key="in_person:home_living",
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b, prof_c],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="我挑了一部科幻片。",
            all_profiles=[prof_a, prof_b, prof_c],
            followup_mode="judge",
        )
        assert fu.purpose == "air_judge_b"
        assert fu.path == "judge"
        assert fu.next_char_id == CHAR_C
        assert fu.style == "add_on"
        assert fu.trace_id is not None
        assert any(u.endswith("/systemone") for u, _ in seen_requests)
        assert any(u.endswith("/decisions") for u, _ in seen_requests)
        assert len(canary_llm.complete_calls) == 0
    finally:
        if http_client is not None:
            await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_p1_01_air_coordinator_reason_and_logs_never_leak_upstream_errors_or_secrets(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify P1-01 end-to-end across DecisionClient + AirCoordinator:
    1) Upstream HTTP 401 echoing API key & URL userinfo never leaks into AirDecision.reason,
       FollowupDecision.reason, llm_call_traces, or logs;
    2) AirDecision.reason only emits stable machine codes (judge_error(code=...,trace=...) / judge_timeout).
    """
    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector

    settings, db, timeline, secrets = await _create_sqlite_env(tmp_path)
    http_client: httpx.AsyncClient | None = None
    leaked_key = "test-air-secret-key-998877"
    leaked_pwd = "pass123"
    raw_upstream_marker = "RAW_UPSTREAM_SENSITIVE_DETAIL"
    mode = {"behavior": "http_401"}

    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES (?, ?, 'decision_systemone', ?, ?, 0, '["jev-latest"]', 1, ?, ?)
                """,
                (
                    "prov_air_leak",
                    "Air Leak Stub",
                    f"https://u:{leaked_pwd}@api.test/v1",
                    secrets.encrypt(leaked_key),
                    now_iso,
                    now_iso,
                ),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO model_routes
                  (purpose, provider_id, model_id, params_json, updated_at)
                VALUES ('air_judge_a', 'prov_air_leak', 'jev-latest', '{}', ?)
                """,
                (now_iso,),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO model_routes
                  (purpose, provider_id, model_id, params_json, updated_at)
                VALUES ('air_judge_b', NULL, NULL, '{}', ?)
                """,
                (now_iso,),
            )

        async def _mock_http_handler(_request: httpx.Request) -> httpx.Response:
            if mode["behavior"] == "timeout":
                await asyncio.sleep(5.0)
            return httpx.Response(
                401,
                json={
                    "error": {
                        "message": (
                            f"{raw_upstream_marker} invalid key {leaked_key} "
                            f"from https://u:{leaked_pwd}@api.test/v1 (pwd={leaked_pwd})"
                        )
                    }
                },
            )

        wi = WireInspector(db, settings)
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_http_handler))
        decision_client = DecisionClient(
            db=db,
            settings=settings,
            secrets=secrets,
            wire_inspector=wi,
            http_client=http_client,
        )
        canary_llm = _ForbidChatLLMStub()
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=decision_client,
        )

        # 1) Level 4 initial judge fails with 401 echoing key + URL userinfo
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="app"):
            dec = await coord.decide_speakers("in_person:home_living", "今晚吃什么？", THREE_CHARS)

        assert dec.level == "fallback_recent"
        assert dec.fallback_used is True
        assert len(dec.judge_trace_ids) == 1
        tid = dec.judge_trace_ids[0]
        assert dec.reason == f"judge_error(code=ERR_DECISION_UPSTREAM_HTTP,trace={tid})"
        for forbidden in (leaked_key, leaked_pwd, raw_upstream_marker):
            assert forbidden not in dec.reason
        app_log_text = "\n".join(
            rec.getMessage() for rec in caplog.records if rec.name.startswith("app.")
        )
        assert "ERR_DECISION_UPSTREAM_HTTP" in app_log_text
        for forbidden in (leaked_key, leaked_pwd):
            assert forbidden not in app_log_text

        trace = await wi.get_trace(tid)
        assert trace is not None
        trace_dump = json.dumps(trace, ensure_ascii=False)
        for forbidden in (leaked_key, leaked_pwd):
            assert forbidden not in trace_dump

        # 2) Followup judge fails with 401 echoing key + URL userinfo
        caplog.clear()
        prof_a = CharacterProfile(id=CHAR_A, name="角色A", short_bio="沉稳")
        prof_b = CharacterProfile(id=CHAR_B, name="角色B", short_bio="活泼")
        with caplog.at_level(logging.DEBUG, logger="app"):
            fu = await coord.decide_followup_speaker(
                room_key="in_person:home_living",
                speak_counts={CHAR_A: 1},
                last_speaker_id=CHAR_A,
                eligible_profiles=[prof_b],
                bot_chain_count=0,
                max_bot_chain=2,
                latest_reply_text="刚泡好茶。",
                all_profiles=[prof_a, prof_b],
                followup_mode="judge",
            )
        assert fu.path == "judge_fallback_stop"
        assert fu.reason == "judge_error"
        for forbidden in (leaked_key, leaked_pwd, raw_upstream_marker):
            assert forbidden not in fu.reason
        fu_app_log_text = "\n".join(
            rec.getMessage() for rec in caplog.records if rec.name.startswith("app.")
        )
        assert "ERR_DECISION_UPSTREAM_HTTP" in fu_app_log_text
        for forbidden in (leaked_key, leaked_pwd):
            assert forbidden not in fu_app_log_text

        # 3) Level 4 timeout produces stable `judge_timeout` reason
        mode["behavior"] = "timeout"
        dec_timeout = await coord.decide_speakers(
            "in_person:home_living",
            "外面起风了",
            THREE_CHARS,
            judge_timeout_s=0.1,
        )
        assert dec_timeout.level == "fallback_recent"
        assert dec_timeout.reason == "judge_timeout"
        assert len(canary_llm.complete_calls) == 0
    finally:
        if http_client is not None:
            await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_2b_air_coordinator_generic_provider_auto_routing_and_ordinary_chat_guardrail(
    tmp_path: Path,
) -> None:
    """Verify AirCoordinator + real DecisionClient seamlessly auto-route recognized decision models
    configured on generic chat providers (`openai_responses` / `openai_chat`) while strictly
    blocking ordinary chat models (`deepseek-v4.1-flash` / `gemini-4-hydrogen`) into 0ms fallback.
    """
    from app.llm.decision_client import DecisionClient

    settings, db, timeline, secrets = await _create_sqlite_env(tmp_path)
    http_client: httpx.AsyncClient | None = None
    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES (?, ?, 'openai_responses', ?, ?, 0, '["gemini-decision-2","deepseek-v4.1-flash"]', 1, ?, ?)
                """,
                (
                    "prov_generic_resp",
                    "Generic Responses Relay",
                    "https://generic-relay.example.test/v1",
                    secrets.encrypt("sk-generic-resp-test"),
                    now_iso,
                    now_iso,
                ),
            )
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES (?, ?, 'openai_chat', ?, ?, 0, '["Decider-Flash -v1.3","gpt-4o"]', 1, ?, ?)
                """,
                (
                    "prov_generic_chat",
                    "Generic Chat Relay",
                    "https://generic-chat.example.test/v1",
                    secrets.encrypt("sk-generic-chat-test"),
                    now_iso,
                    now_iso,
                ),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO model_routes
                  (purpose, provider_id, model_id, params_json, updated_at)
                VALUES ('air_judge_a', 'prov_generic_resp', 'gemini-decision-2', '{}', ?)
                """,
                (now_iso,),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO model_routes
                  (purpose, provider_id, model_id, params_json, updated_at)
                VALUES ('air_judge_b', 'prov_generic_chat', 'Decider-Flash -v1.3', '{}', ?)
                """,
                (now_iso,),
            )

        seen_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

        async def _mock_handler(request: httpx.Request) -> httpx.Response:
            url_str = str(request.url)
            headers = dict(request.headers)
            payload = json.loads(request.content.decode("utf-8"))
            seen_requests.append((url_str, headers, payload))
            if url_str == "https://generic-relay.example.test/v1beta/decisions":
                assert headers.get("x-goog-api-key") == "sk-generic-resp-test"
                assert "authorization" not in headers
                assert payload["model"] == "gemini-decision-2"
                assert "input" in payload and "state" not in payload
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "primary_speaker": {
                                "choice": "c1",
                                "probabilities": {"c0": 0.12, "c1": 0.81, "c2": 0.07},
                            },
                            "speak_0": {"noul": 0.25},
                            "speak_1": {"noul": 0.88},
                            "speak_2": {"noul": 0.19},
                            "allow_followup": {"noul": 0.72},
                            "address_all": {"noul": 0.18},
                        },
                        "usage": {
                            "total_input_tokens": 146,
                            "input_tokens_by_modality": [{"modality": "TEXT", "token_count": 146}],
                            "total_output_tokens": 0,
                            "total_tokens": 146,
                        },
                    },
                )
            if url_str == "https://generic-chat.example.test/v1/systemone":
                assert headers.get("authorization") == "Bearer sk-generic-chat-test"
                assert "x-goog-api-key" not in headers
                assert payload["model"] == "Decider-Flash -v1.3"
                assert "state" in payload and "input" not in payload
                if "should_followup" in payload["questions"]:
                    return httpx.Response(
                        200,
                        json={
                            "answers": {
                                "should_followup": {"type": "noul", "noul": 0.80},
                                "next_speaker": {
                                    "type": "choice",
                                    "choice": "c0",
                                    "probabilities": {"c0": 0.79, "c1": 0.11, "STOP": 0.10},
                                },
                                "followup_style": {"type": "choice", "choice": "banter"},
                            },
                            "usage": {"input_tokens": 75, "output_tokens": 0},
                        },
                    )
                await asyncio.sleep(0.15)
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "primary_speaker": {"type": "choice", "choice": "c0"},
                            "speak_0": {"type": "noul", "noul": 0.80},
                            "speak_1": {"type": "noul", "noul": 0.20},
                            "speak_2": {"type": "noul", "noul": 0.15},
                            "allow_followup": {"type": "noul", "noul": 0.30},
                            "address_all": {"type": "noul", "noul": 0.10},
                        },
                        "usage": {"input_tokens": 80, "output_tokens": 0},
                    },
                )
            raise AssertionError(f"Unexpected ordinary chat or unknown endpoint called: {url_str}")

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
        decision_client = DecisionClient(
            db=db,
            settings=settings,
            secrets=secrets,
            http_client=http_client,
        )
        canary_llm = _ForbidChatLLMStub()
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=canary_llm,
            timeline_service=timeline,
            decision_client=decision_client,
        )

        # 1) Initial judge uses auto-routed openai_responses -> /v1beta/decisions
        dec = await coord.decide_speakers("in_person:home_living", "今晚吃火锅怎么样？", THREE_CHARS)
        assert dec.level == "level4_judge"
        assert dec.targets == [CHAR_B]
        assert dec.followup is True
        assert any(u == "https://generic-relay.example.test/v1beta/decisions" for u, _, _ in seen_requests)

        # 2) Followup judge uses auto-routed openai_chat + Decider-Flash -v1.3 -> /v1/systemone
        prof_a = CharacterProfile(id=CHAR_A, name="阿青", short_bio="沉稳")
        prof_b = CharacterProfile(id=CHAR_B, name="阿白", short_bio="活泼")
        prof_c = CharacterProfile(id=CHAR_C, name="阿橙", short_bio="理性")
        fu = await coord.decide_followup_speaker(
            room_key="in_person:home_living",
            speak_counts={CHAR_B: 1},
            last_speaker_id=CHAR_B,
            eligible_profiles=[prof_a, prof_c],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="火锅必须配麻酱！",
            all_profiles=[prof_a, prof_b, prof_c],
            followup_mode="judge",
        )
        assert fu.purpose == "air_judge_b"
        assert fu.path == "judge"
        assert fu.next_char_id == CHAR_A
        assert fu.style == "banter"
        assert any(u == "https://generic-chat.example.test/v1/systemone" for u, _, _ in seen_requests)
        assert len(canary_llm.complete_calls) == 0

        # 3) Reverse guardrail: ordinary chat models on generic providers NEVER fire HTTP or chat LLM
        seen_requests.clear()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                UPDATE model_routes
                SET provider_id = 'prov_generic_resp', model_id = 'deepseek-v4.1-flash'
                WHERE purpose = 'air_judge_a'
                """
            )
            await conn.execute(
                """
                UPDATE model_routes
                SET provider_id = 'prov_generic_chat', model_id = 'gpt-4o'
                WHERE purpose = 'air_judge_b'
                """
            )

        dec_fallback = await coord.decide_speakers("in_person:home_living", "外面好像降温了", THREE_CHARS)
        assert dec_fallback.level == "fallback_recent"
        assert dec_fallback.reason == "no_decision_routes_configured"
        assert dec_fallback.fallback_used is True

        fu_fallback = await coord.decide_followup_speaker(
            room_key="in_person:home_living",
            speak_counts={CHAR_B: 1},
            last_speaker_id=CHAR_B,
            eligible_profiles=[prof_a, prof_c],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="记得多穿点外套。",
            all_profiles=[prof_a, prof_b, prof_c],
            followup_mode="judge",
        )
        assert fu_fallback.path == "rule_fallback"
        assert seen_requests == []
        assert len(canary_llm.complete_calls) == 0
    finally:
        if http_client is not None:
            await http_client.aclose()
        await db.close()
