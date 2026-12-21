"""Dedicated Wave 1 v2 unit & integration tests for AirCoordinator refinements:
1. Single-source DECISION_PROTOCOLS import & L1841 DB fallback generic-provider compatibility
2. `decision_default` inheritance & deduplication in `_select_judge_purposes` / `_select_followup_judge_purpose`
3. Reachable `level5_silent` (auto-enabled on `[电视伴看]`, high-threshold guard on normal chat)
4. Secondary concurrent speaker calibration (`speak_i >= 0.62` AND `prob_i >= 0.20`)
5. `allow_followup` 0ms early skip (`initial_low_followup_skip` when hop==0, noul<0.25, no mention, no `?`/`？`)
6. Single-candidate 4-way merged `followup_action` choice + backward-compatible 3-question parser
7. Staggered Hedging (`hedge_delay_s = 0.9` default; happy-path 1 call, delayed hedge, immediate failover, `0.0` instant race)
8. Cross-route followup failover (`air_judge_b` -> distinct `air_judge_a`, skipped when same target)

External decision endpoints use explicit `[STUB]` doubles paired with real SQLite + `run_migrations`.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import pytest

import app.chat.air_coordinator as air_mod
import app.llm.decision_client as dec_mod
from app.chat.air_coordinator import (
    DEFAULT_ADDRESS_ALL_NOUL_THRESHOLD,
    DEFAULT_INITIAL_FOLLOWUP_SKIP_THRESHOLD,
    DEFAULT_INITIAL_SECONDARY_CHOICE_PROB_THRESHOLD,
    DEFAULT_JUDGE_HEDGE_DELAY_S,
    FOLLOWUP_ACTION_QUESTION_KEY,
    INITIAL_SILENT_OPTION_KEY,
    AirCoordinator,
    CharacterProfile,
    SharedBlackboard,
    build_followup_decision_request,
    build_initial_air_decision_request,
    interpret_followup_decision,
    interpret_initial_air_decision,
)
from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.decision_client import DecisionAnswer, DecisionResult

ASCII_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CHAR_A = "char_alpha"
CHAR_B = "char_beta"
CHAR_C = "char_gamma"
THREE_CHARS = [CHAR_A, CHAR_B, CHAR_C]


class _ForbidChatLLM:
    async def complete(self, **kwargs: Any) -> Any:
        raise AssertionError(f"AirCoordinator must NEVER call llm.complete(): {kwargs!r}")


class _StubDecisionClient:
    """[STUB: DecisionClient] Supports custom routes, inheritance simulation, and async handlers."""

    def __init__(
        self,
        *,
        routes: dict[str, dict[str, Any] | None],
        handler: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        self.routes = dict(routes)
        self._handler = handler
        self.resolve_calls: list[str] = []
        self.decide_calls: list[dict[str, Any]] = []
        self.cancelled_purposes: list[str] = []

    async def resolve_decision_route(self, purpose: str) -> dict[str, Any] | None:
        self.resolve_calls.append(purpose)
        return self.routes.get(purpose)

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
        timeout_s: float | None = None,
        cancel_event: asyncio.Event | None = None,
        manifest: dict[str, Any] | None = None,
        allow_fallback: bool = True,
        character_id: str | None = None,
        task: str | None = None,
    ) -> Any:
        call = {
            "purpose": purpose,
            "state": state,
            "questions": questions,
            "timeout_s": timeout_s,
            "cancel_event": cancel_event,
            "manifest": manifest,
            "allow_fallback": allow_fallback,
            "task": task,
            "dispatched_at": time.monotonic(),
        }
        self.decide_calls.append(call)
        if self._handler is None:
            raise RuntimeError(f"Unexpected decide() call for purpose={purpose}")
        try:
            return await self._handler(**call)
        except asyncio.CancelledError:
            self.cancelled_purposes.append(purpose)
            raise


async def _init_env(tmp_path: Path) -> tuple[Settings, Database, TimelineService, SecretManager]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="AirV2TestPassword!2026")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    timeline = TimelineService(db=db, settings=settings)

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for cid, name, aliases, bio, sort_order in (
            (CHAR_A, "阿青", '["青青"]', "沉稳细心的咖啡爱好者", 0),
            (CHAR_B, "阿白", '["白白"]', "活泼爱吐槽的室友", 1),
            (CHAR_C, "阿橙", '["橙子"]', "冷静理性的观察者", 2),
        ):
            await conn.execute(
                """
                INSERT INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (cid, name, aliases, bio, f"你是{name}。", sort_order, now_iso, now_iso),
            )
    return settings, db, timeline, secrets


# ===========================================================================
# 1. Single-Source DECISION_PROTOCOLS & L1841 Generic-Provider DB Fallback Fix
# ===========================================================================


@pytest.mark.asyncio
async def test_single_source_decision_protocols_and_db_fallback_generic_provider_fix(
    tmp_path: Path,
) -> None:
    assert air_mod.DECISION_PROTOCOLS is dec_mod.DECISION_PROTOCOLS
    assert DEFAULT_JUDGE_HEDGE_DELAY_S == 0.9
    assert DEFAULT_INITIAL_SECONDARY_CHOICE_PROB_THRESHOLD == 0.20
    assert DEFAULT_INITIAL_FOLLOWUP_SKIP_THRESHOLD == 0.25

    settings, db, timeline, secrets = await _init_env(tmp_path)
    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES
                  ('prov_generic_oai', 'Generic Relay', 'openai_responses', 'https://relay.example.test/v1', ?, 0, '["gemini-decision-2","gpt-4o"]', 1, ?, ?)
                """,
                (secrets.encrypt("sk-stub-only"), now_iso, now_iso),
            )

        coord = AirCoordinator(db=db, settings=settings, llm_client=_ForbidChatLLM(), timeline_service=timeline)

        # Duck-typed route omitting `protocol` -> DB fallback uses infer_decision_protocol_for_model
        assert (
            await coord._is_valid_decision_route(
                "air_judge_a",
                {"provider_id": "prov_generic_oai", "model_id": "gemini-decision-2"},
            )
            is True
        )
        # Ordinary chat model on the SAME generic provider is still strictly rejected!
        assert (
            await coord._is_valid_decision_route(
                "air_judge_a",
                {"provider_id": "prov_generic_oai", "model_id": "gpt-4o"},
            )
            is False
        )
    finally:
        await db.close()


# ===========================================================================
# 2. decision_default Inheritance & Deduplication
# ===========================================================================


@pytest.mark.asyncio
async def test_route_selection_supports_decision_default_inheritance_and_dedupe(tmp_path: Path) -> None:
    settings, db, timeline, _ = await _init_env(tmp_path)
    try:
        inherited_route = {
            "provider_id": "prov_default",
            "provider_key_id": "k1",
            "model_id": "gemini-decision-2",
            "protocol": "decision_gemini",
            "enabled": 1,
            "inherited": True,
            "resolved_from_purpose": "decision_default",
        }
        # Both A & B inherit identical decision_default -> deduplicated to 1 call
        stub_inherited = _StubDecisionClient(
            routes={"air_judge_a": dict(inherited_route), "air_judge_b": dict(inherited_route)}
        )
        coord_inh = AirCoordinator(
            db=db, settings=settings, llm_client=_ForbidChatLLM(), timeline_service=timeline, decision_client=stub_inherited
        )
        assert await coord_inh._select_judge_purposes() == ["air_judge_a"]
        assert await coord_inh._select_followup_judge_purpose() == "air_judge_b"

        # Stub exposing ONLY `decision_default` (A & B are None) -> cleanly selects `decision_default`
        stub_direct_default = _StubDecisionClient(
            routes={
                "air_judge_a": None,
                "air_judge_b": None,
                "decision_default": {
                    "provider_id": "prov_default",
                    "provider_key_id": None,
                    "model_id": "gemini-decision-2",
                    "protocol": "decision_gemini",
                    "enabled": 1,
                },
            }
        )
        coord_def = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=_ForbidChatLLM(),
            timeline_service=timeline,
            decision_client=stub_direct_default,
        )
        assert await coord_def._select_judge_purposes() == ["decision_default"]
        assert await coord_def._select_followup_judge_purpose() == "decision_default"
    finally:
        await db.close()


# ===========================================================================
# 3. Reachable level5_silent (TV Companion Auto-Enable + Normal High Guard)
# ===========================================================================


@pytest.mark.asyncio
async def test_level5_silent_reachable_on_tv_companion_and_guarded_on_normal_chat(tmp_path: Path) -> None:
    settings, db, timeline, _ = await _init_env(tmp_path)
    try:
        profiles = [
            CharacterProfile(id=CHAR_A, name="阿青", short_bio="咖啡师"),
            CharacterProfile(id=CHAR_B, name="阿白", short_bio="爱吐槽"),
        ]
        board = SharedBlackboard(
            room_key="in_person:home_living",
            visible_char_ids=[CHAR_A, CHAR_B],
            formatted_text="[19:00:00] 阿青(在场): 刚开电视。",
        )

        # Builder: default normal chat omits SILENT; TV companion auto-enables SILENT
        _, q_normal = build_initial_air_decision_request(board, profiles, "今晚吃什么？")
        assert INITIAL_SILENT_OPTION_KEY not in q_normal["primary_speaker"]["criteria"]

        _, q_tv = build_initial_air_decision_request(
            board,
            profiles,
            "",
            trigger_context="[电视伴看] 正在一起看《海岛手记》，画面切到平静的港口空镜。",
        )
        assert INITIAL_SILENT_OPTION_KEY in q_tv["primary_speaker"]["criteria"]
        assert ASCII_KEY_RE.match(INITIAL_SILENT_OPTION_KEY)

        # End-to-end TV companion -> reaches level5_silent with targets=[]
        async def _tv_silent_handler(**kwargs: Any) -> DecisionResult:
            assert INITIAL_SILENT_OPTION_KEY in kwargs["questions"]["primary_speaker"]["criteria"]
            return DecisionResult(
                answers={
                    "primary_speaker": DecisionAnswer(
                        type="choice",
                        choice="SILENT",
                        probabilities={"c0": 0.14, "c1": 0.12, "SILENT": 0.74},
                    ),
                    "speak_0": DecisionAnswer(type="noul", noul=0.18),
                    "speak_1": DecisionAnswer(type="noul", noul=0.15),
                    "allow_followup": DecisionAnswer(type="noul", noul=0.05),
                },
                model_id="gemini-decision-2",
                provider_id="prov_default",
                protocol="decision_gemini",
                trace_id="tr_tv_silent",
            )

        stub_tv = _StubDecisionClient(
            routes={
                "air_judge_a": {
                    "provider_id": "prov_default",
                    "provider_key_id": None,
                    "model_id": "gemini-decision-2",
                    "protocol": "decision_gemini",
                    "enabled": 1,
                },
                "air_judge_b": None,
            },
            handler=_tv_silent_handler,
        )
        coord = AirCoordinator(
            db=db, settings=settings, llm_client=_ForbidChatLLM(), timeline_service=timeline, decision_client=stub_tv
        )
        dec_tv = await coord.decide_speakers(
            "in_person:home_living",
            "",
            [CHAR_A, CHAR_B],
            trigger_context="[电视伴看] 镜头平稳掠过无对白风景空镜。",
        )
        assert dec_tv.level == "level5_silent"
        assert dec_tv.targets == []
        assert dec_tv.followup is False
        assert dec_tv.fallback_used is False
        assert "silent" in dec_tv.reason

        # Normal chat with explicit allow_silent=True: borderline SILENT (p=0.58 < 0.80) MUST NOT swallow user input!
        async def _borderline_silent_handler(**_kwargs: Any) -> DecisionResult:
            return DecisionResult(
                answers={
                    "primary_speaker": DecisionAnswer(
                        type="choice",
                        choice="SILENT",
                        probabilities={"c0": 0.25, "c1": 0.17, "SILENT": 0.58},
                    ),
                    "speak_0": DecisionAnswer(type="noul", noul=0.52),
                    "speak_1": DecisionAnswer(type="noul", noul=0.22),
                    "allow_followup": DecisionAnswer(type="noul", noul=0.10),
                },
                model_id="gemini-decision-2",
                provider_id="prov_default",
                protocol="decision_gemini",
                trace_id="tr_borderline_silent",
            )

        stub_tv._handler = _borderline_silent_handler
        dec_guarded = await coord.decide_speakers(
            "in_person:home_living",
            "（叹了口气）今天有点累啊",
            [CHAR_A, CHAR_B],
            allow_silent=True,
        )
        assert dec_guarded.level == "level4_judge"
        assert dec_guarded.targets == [CHAR_A]

        # Normal chat with explicit allow_silent=True + very confident SILENT (p=0.91, max_speak=0.12) -> level5_silent
        async def _strong_silent_handler(**_kwargs: Any) -> DecisionResult:
            return DecisionResult(
                answers={
                    "primary_speaker": DecisionAnswer(
                        type="choice",
                        choice="SILENT",
                        probabilities={"c0": 0.05, "c1": 0.04, "SILENT": 0.91},
                    ),
                    "speak_0": DecisionAnswer(type="noul", noul=0.12),
                    "speak_1": DecisionAnswer(type="noul", noul=0.09),
                    "allow_followup": DecisionAnswer(type="noul", noul=0.04),
                },
                model_id="gemini-decision-2",
                provider_id="prov_default",
                protocol="decision_gemini",
                trace_id="tr_strong_silent",
            )

        stub_tv._handler = _strong_silent_handler
        dec_strong = await coord.decide_speakers(
            "in_person:home_living",
            "（只是悄悄放下钥匙）",
            [CHAR_A, CHAR_B],
            allow_silent=True,
        )
        assert dec_strong.level == "level5_silent"
        assert dec_strong.targets == []
    finally:
        await db.close()


# ===========================================================================
# 4. Secondary Concurrent Speaker Calibration (prob_i >= 0.20)
# ===========================================================================


def test_secondary_speaker_calibration_requires_both_speak_noul_and_choice_prob() -> None:
    cids = [CHAR_A, CHAR_B, CHAR_C]

    # Secondary has speak_1=0.75 (>=0.62) BUT choice prob_1=0.14 (<0.20) -> suppressed to single speaker!
    targets_single, _, _ = interpret_initial_air_decision(
        {
            "primary_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.80, "c1": 0.14, "c2": 0.06}},
            "speak_0": {"type": "noul", "noul": 0.90},
            "speak_1": {"type": "noul", "noul": 0.75},
            "speak_2": {"type": "noul", "noul": 0.30},
            "allow_followup": {"type": "noul", "noul": 0.30},
        },
        cids,
    )
    assert targets_single == [CHAR_A]

    # Secondary meets exact boundary prob_2=0.20 and speak_2=0.65 -> included as 2nd speaker!
    targets_dual, _, reason_dual = interpret_initial_air_decision(
        {
            "primary_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.68, "c1": 0.12, "c2": 0.20}},
            "speak_0": {"type": "noul", "noul": 0.90},
            "speak_1": {"type": "noul", "noul": 0.85},  # prob 0.12 < 0.20 -> filtered out!
            "speak_2": {"type": "noul", "noul": 0.65},  # prob 0.20 >= 0.20 -> selected!
            "allow_followup": {"type": "noul", "noul": 0.50},
        },
        cids,
    )
    assert targets_dual == [CHAR_A, CHAR_C]
    assert "p=0.20" in reason_dual

    # When probabilities are omitted (None), speak_i >= 0.62 still permits secondary speaker
    targets_no_probs, _, _ = interpret_initial_air_decision(
        {
            "primary_speaker": {"type": "choice", "choice": "c0"},
            "speak_0": {"type": "noul", "noul": 0.88},
            "speak_1": {"type": "noul", "noul": 0.71},
            "speak_2": {"type": "noul", "noul": 0.20},
            "allow_followup": {"type": "noul", "noul": 0.20},
        },
        cids,
    )
    assert targets_no_probs == [CHAR_A, CHAR_B]


# ===========================================================================
# 5. allow_followup 0ms Early Skip (`initial_low_followup_skip`)
# ===========================================================================


@pytest.mark.asyncio
async def test_initial_low_followup_noul_zero_ms_skip_and_guard_counterexamples(tmp_path: Path) -> None:
    settings, db, timeline, _ = await _init_env(tmp_path)
    try:
        prof_a = CharacterProfile(id=CHAR_A, name="阿青", aliases=["青青"], short_bio="沉稳")
        prof_b = CharacterProfile(id=CHAR_B, name="阿白", aliases=["白白"], short_bio="活泼")
        prof_c = CharacterProfile(id=CHAR_C, name="阿橙", aliases=["橙子"], short_bio="理性")
        all_profiles = [prof_a, prof_b, prof_c]

        async def _fu_handler(**kwargs: Any) -> DecisionResult:
            if "primary_speaker" in kwargs["questions"]:
                return DecisionResult(
                    answers={
                        "primary_speaker": DecisionAnswer(
                            type="choice",
                            choice="c0",
                            probabilities={"c0": 0.88, "c1": 0.08, "c2": 0.04},
                        ),
                        "speak_0": DecisionAnswer(type="noul", noul=0.90),
                        "speak_1": DecisionAnswer(type="noul", noul=0.15),
                        "speak_2": DecisionAnswer(type="noul", noul=0.12),
                        "allow_followup": DecisionAnswer(type="noul", noul=0.14),
                    },
                    model_id="gemini-decision-2",
                    provider_id="prov_default",
                    protocol="decision_gemini",
                    trace_id="tr_init_low_fu",
                )
            return DecisionResult(
                answers={
                    "should_followup": DecisionAnswer(type="noul", noul=0.75),
                    "next_speaker": DecisionAnswer(
                        type="choice",
                        choice="c0",
                        probabilities={"c0": 0.80, "c1": 0.10, "STOP": 0.10},
                    ),
                    "followup_style": DecisionAnswer(type="choice", choice="add_on"),
                },
                model_id="gemini-decision-2",
                provider_id="prov_default",
                protocol="decision_gemini",
                trace_id="tr_fu_called",
            )

        stub = _StubDecisionClient(
            routes={
                "air_judge_a": {
                    "provider_id": "prov_default",
                    "provider_key_id": None,
                    "model_id": "gemini-decision-2",
                    "protocol": "decision_gemini",
                    "enabled": 1,
                },
                "air_judge_b": None,
            },
            handler=_fu_handler,
        )
        coord = AirCoordinator(
            db=db, settings=settings, llm_client=_ForbidChatLLM(), timeline_service=timeline, decision_client=stub
        )
        room_key = "in_person:home_living"

        # 1. Explicit followup_noul=0.18 < 0.25 at hop=0, no mention, no ?/？ -> 0ms skip, 0 decision calls!
        dec_skip = await coord.decide_followup_speaker(
            room_key=room_key,
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b, prof_c],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="好的，我已经把杯子放回厨房台面上了。",
            all_profiles=all_profiles,
            followup_mode="judge",
            followup_noul=0.18,
            hop=0,
        )
        assert dec_skip.next_char_id is None
        assert dec_skip.style == "stop"
        assert dec_skip.reason == "initial_low_followup_skip"
        assert dec_skip.latency_ms == 0
        assert len(stub.decide_calls) == 0

        # 2. Reverse counterexamples that MUST NOT early-skip (all call decision judge):
        #    (a) Chinese question mark ？
        d_q_cn = await coord.decide_followup_speaker(
            room_key=room_key,
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b, prof_c],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="要不要顺便热一下牛奶？",
            all_profiles=all_profiles,
            followup_mode="judge",
            followup_noul=0.10,
            hop=0,
        )
        assert d_q_cn.path == "judge" and d_q_cn.next_char_id == CHAR_B

        #    (b) ASCII question mark ?
        d_q_ascii = await coord.decide_followup_speaker(
            room_key=room_key,
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b, prof_c],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="Sounds good?",
            all_profiles=all_profiles,
            followup_mode="judge",
            followup_noul=0.10,
            hop=0,
        )
        assert d_q_ascii.path == "judge"

        #    (c) Plain mention of eligible peer alias ("橙子") without ?
        d_mention = await coord.decide_followup_speaker(
            room_key=room_key,
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b, prof_c],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="刚刚橙子好像也看到那本画册了。",
            all_profiles=all_profiles,
            followup_mode="judge",
            followup_noul=0.10,
            hop=0,
        )
        assert d_mention.path == "judge"

        #    (d) Boundary followup_noul == 0.25 (not < 0.25)
        d_boundary = await coord.decide_followup_speaker(
            room_key=room_key,
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b, prof_c],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="桌面已经收好了。",
            all_profiles=all_profiles,
            followup_mode="judge",
            followup_noul=0.25,
            hop=0,
        )
        assert d_boundary.path == "judge"

        #    (e) hop == 1 (non-initial hop) does NOT skip even with low followup_noul
        d_hop1 = await coord.decide_followup_speaker(
            room_key=room_key,
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b, prof_c],
            bot_chain_count=1,
            max_bot_chain=2,
            latest_reply_text="桌面已经收好了。",
            all_profiles=all_profiles,
            followup_mode="judge",
            followup_noul=0.05,
            hop=1,
        )
        assert d_hop1.path == "judge"
        assert len(stub.decide_calls) == 5

        # 3. End-to-end: decide_speakers records followup_noul=0.14 -> decide_followup_speaker skips at 0ms
        stub.decide_calls.clear()
        init_dec = await coord.decide_speakers(room_key, "嗯嗯知道了", THREE_CHARS)
        assert init_dec.followup_noul == pytest.approx(0.14)
        assert len(stub.decide_calls) == 1

        # Simulate TurnOrchestrator calling decide_followup_speaker without explicit followup_noul kwarg
        fu_auto_skip = await coord.decide_followup_speaker(
            room_key=room_key,
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b, prof_c],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="那就先这样吧。",
            all_profiles=all_profiles,
            followup_mode="judge",
        )
        assert fu_auto_skip.reason == "initial_low_followup_skip"
        assert fu_auto_skip.latency_ms == 0
        assert len(stub.decide_calls) == 1, "Zero followup decision call after low initial allow_followup"
    finally:
        await db.close()


# ===========================================================================
# 6. Single-Candidate 4-Way Merged `followup_action` & Legacy 3-Question Compat
# ===========================================================================


def test_single_candidate_merged_followup_action_and_legacy_3q_compat() -> None:
    prof_a = CharacterProfile(id=CHAR_A, name="阿青", short_bio="沉稳")
    prof_b = CharacterProfile(id=CHAR_B, name="阿白", short_bio="爱吐槽")
    prof_c = CharacterProfile(id=CHAR_C, name="阿橙", short_bio="理性")

    # 2-person room (1 eligible candidate after excluding last_speaker) -> 1 merged choice question
    state_1, q_1 = build_followup_decision_request(
        "in_person:home_living",
        [{"sender_name": "用户", "content": "咖啡好苦"}],
        CHAR_A,
        "深烘豆子本来就带点苦味。",
        [prof_a, prof_b],
        bot_chain_count=0,
        max_bot_chain=2,
        last_speaker_name="阿青",
    )
    assert "阿白" in state_1
    assert set(q_1.keys()) == {FOLLOWUP_ACTION_QUESTION_KEY}
    assert q_1[FOLLOWUP_ACTION_QUESTION_KEY]["type"] == "choice"
    assert list(q_1[FOLLOWUP_ACTION_QUESTION_KEY]["criteria"].keys()) == [
        "STOP",
        "banter",
        "add_on",
        "answer",
    ]
    for opt_key in q_1[FOLLOWUP_ACTION_QUESTION_KEY]["criteria"]:
        assert ASCII_KEY_RE.match(opt_key)

    # Interpret merged 4-way choice
    assert interpret_followup_decision(
        {"followup_action": {"type": "choice", "choice": "STOP", "probabilities": {"STOP": 0.78, "banter": 0.12, "add_on": 0.06, "answer": 0.04}}},
        [CHAR_B],
        CHAR_A,
    )[:2] == (None, "stop")

    for style in ("banter", "add_on", "answer"):
        nxt, st, rsn = interpret_followup_decision(
            {"followup_action": DecisionAnswer(type="choice", choice=style, probabilities=[0.10, 0.35, 0.30, 0.25])},
            [CHAR_B],
            CHAR_A,
        )
        assert (nxt, st) == (CHAR_B, style)
        assert f"judge_{style}" in rsn

    # Guardrails: unknown action, ambiguous multi-candidate list, or self-only eligible -> stop
    assert interpret_followup_decision(
        {"followup_action": {"choice": "hallucinated_style"}},
        [CHAR_B],
        CHAR_A,
    )[:2] == (None, "stop")
    assert interpret_followup_decision(
        {"followup_action": {"choice": "banter"}},
        [CHAR_B, CHAR_C],
        CHAR_A,
    )[:2] == (None, "stop")
    assert interpret_followup_decision(
        {"followup_action": {"choice": "banter"}},
        [CHAR_A],
        CHAR_A,
    )[:2] == (None, "stop")

    # Backward compatibility: legacy 3-question fixture with 1 candidate STILL works seamlessly!
    assert interpret_followup_decision(
        {
            "should_followup": {"type": "noul", "noul": 0.85},
            "next_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.80, "STOP": 0.20}},
            "followup_style": {"type": "choice", "choice": "banter"},
        },
        [CHAR_B],
        CHAR_A,
    )[:2] == (CHAR_B, "banter")

    # Multi-candidate (>=2 eligible) continues using 3-question schema
    _, q_multi = build_followup_decision_request(
        "in_person:home_living",
        [],
        CHAR_A,
        "大家觉得呢",
        [prof_b, prof_c],
        bot_chain_count=0,
        max_bot_chain=2,
    )
    assert set(q_multi.keys()) == {"should_followup", "next_speaker", "followup_style"}


# ===========================================================================
# 7. Staggered Hedging (hedge_delay_s = 0.9 Default, Configurable)
# ===========================================================================


@pytest.mark.asyncio
async def test_staggered_hedging_happy_path_delayed_hedge_and_early_failover(tmp_path: Path) -> None:
    settings, db, timeline, _ = await _init_env(tmp_path)
    try:
        distinct_routes = {
            "air_judge_a": {
                "provider_id": "prov_a",
                "provider_key_id": None,
                "model_id": "jev-latest",
                "protocol": "decision_systemone",
                "enabled": 1,
            },
            "air_judge_b": {
                "provider_id": "prov_b",
                "provider_key_id": None,
                "model_id": "gemini-decision-2",
                "protocol": "decision_gemini",
                "enabled": 1,
            },
        }
        good_a = DecisionResult(
            answers={
                "primary_speaker": DecisionAnswer(type="choice", choice="c0", probabilities={"c0": 0.85, "c1": 0.15}),
                "speak_0": DecisionAnswer(type="noul", noul=0.88),
                "speak_1": DecisionAnswer(type="noul", noul=0.20),
                "allow_followup": DecisionAnswer(type="noul", noul=0.30),
            },
            model_id="jev-latest",
            provider_id="prov_a",
            protocol="decision_systemone",
            trace_id="tr_a",
        )
        good_b = DecisionResult(
            answers={
                "primary_speaker": DecisionAnswer(type="choice", choice="c1", probabilities={"c0": 0.12, "c1": 0.88}),
                "speak_0": DecisionAnswer(type="noul", noul=0.18),
                "speak_1": DecisionAnswer(type="noul", noul=0.90),
                "allow_followup": DecisionAnswer(type="noul", noul=0.35),
            },
            model_id="gemini-decision-2",
            provider_id="prov_b",
            protocol="decision_gemini",
            trace_id="tr_b",
        )

        # (a) Happy path: primary finishes before hedge_delay_s -> backup NEVER launched (1 call total!)
        async def _fast_primary(**kwargs: Any) -> DecisionResult:
            if kwargs["purpose"] == "air_judge_a":
                await asyncio.sleep(0.02)
                return good_a
            raise AssertionError("Backup route should NOT launch when primary returns within hedge_delay_s")

        stub_happy = _StubDecisionClient(routes=distinct_routes, handler=_fast_primary)
        coord_default = AirCoordinator(
            db=db, settings=settings, llm_client=_ForbidChatLLM(), timeline_service=timeline, decision_client=stub_happy
        )
        assert coord_default.hedge_delay_s == 0.9
        dec_happy = await coord_default.decide_speakers("in_person:home_living", "外面下雨了吗", [CHAR_A, CHAR_B])
        assert dec_happy.targets == [CHAR_A]
        assert [c["purpose"] for c in stub_happy.decide_calls] == ["air_judge_a"]

        # (b) Slow primary (> hedge_delay_s=0.12s) -> backup launches after delay, wins & cancels primary!
        async def _slow_primary_fast_backup(**kwargs: Any) -> DecisionResult:
            if kwargs["purpose"] == "air_judge_a":
                await asyncio.sleep(3.0)
                return good_a
            await asyncio.sleep(0.02)
            return good_b

        stub_hedge = _StubDecisionClient(routes=distinct_routes, handler=_slow_primary_fast_backup)
        coord_hedge = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=_ForbidChatLLM(),
            timeline_service=timeline,
            decision_client=stub_hedge,
            hedge_delay_s=0.12,
        )
        t0 = time.monotonic()
        dec_hedge = await coord_hedge.decide_speakers("in_person:home_living", "谁去关一下窗", [CHAR_A, CHAR_B])
        elapsed = time.monotonic() - t0
        assert dec_hedge.targets == [CHAR_B]
        assert dec_hedge.judge_trace_ids == ["tr_b"]
        assert [c["purpose"] for c in stub_hedge.decide_calls] == ["air_judge_a", "air_judge_b"]
        gap = stub_hedge.decide_calls[1]["dispatched_at"] - stub_hedge.decide_calls[0]["dispatched_at"]
        assert gap >= 0.09, f"Expected backup to wait ~0.12s hedge delay, actual gap={gap:.3f}s"
        assert elapsed < 0.8
        assert "air_judge_a" in stub_hedge.cancelled_purposes

        # (c) Primary fails fast (0.01s) -> backup launches IMMEDIATELY without waiting out 0.9s hedge delay!
        async def _fast_error_primary(**kwargs: Any) -> DecisionResult:
            if kwargs["purpose"] == "air_judge_a":
                await asyncio.sleep(0.01)
                raise AppError("ERR_DECISION_NETWORK", "simulated reset", status_code=502)
            await asyncio.sleep(0.01)
            return good_b

        stub_failover = _StubDecisionClient(routes=distinct_routes, handler=_fast_error_primary)
        coord_failover = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=_ForbidChatLLM(),
            timeline_service=timeline,
            decision_client=stub_failover,
            hedge_delay_s=0.9,
        )
        t1 = time.monotonic()
        dec_failover = await coord_failover.decide_speakers("in_person:home_living", "今晚吃什么", [CHAR_A, CHAR_B])
        elapsed_failover = time.monotonic() - t1
        assert dec_failover.targets == [CHAR_B]
        assert elapsed_failover < 0.4, f"Early primary error must NOT wait 0.9s hedge delay (took {elapsed_failover:.2f}s)"
        assert [c["purpose"] for c in stub_failover.decide_calls] == ["air_judge_a", "air_judge_b"]
    finally:
        await db.close()


# ===========================================================================
# 8. Cross-Route Followup Failover (`air_judge_b` -> distinct `air_judge_a`)
# ===========================================================================


@pytest.mark.asyncio
async def test_followup_cross_route_failover_distinct_vs_identical_targets(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, timeline, _ = await _init_env(tmp_path)
    try:
        prof_a = CharacterProfile(id=CHAR_A, name="阿青", short_bio="沉稳")
        prof_b = CharacterProfile(id=CHAR_B, name="阿白", short_bio="爱吐槽")

        # Case 1: Distinct air_judge_b fails -> automatically retries air_judge_a and succeeds!
        async def _b_fails_a_wins(**kwargs: Any) -> DecisionResult:
            if kwargs["purpose"] == "air_judge_b":
                raise AppError("ERR_DECISION_UPSTREAM_HTTP", "HTTP 502", status_code=502)
            return DecisionResult(
                answers={
                    "followup_action": DecisionAnswer(
                        type="choice",
                        choice="banter",
                        probabilities={"STOP": 0.12, "banter": 0.72, "add_on": 0.10, "answer": 0.06},
                    )
                },
                model_id="jev-latest",
                provider_id="prov_a",
                protocol="decision_systemone",
                trace_id="tr_fu_rescue_a",
            )

        stub_distinct = _StubDecisionClient(
            routes={
                "air_judge_b": {
                    "provider_id": "prov_b",
                    "provider_key_id": "kb",
                    "model_id": "gemini-decision-2",
                    "protocol": "decision_gemini",
                    "enabled": 1,
                },
                "air_judge_a": {
                    "provider_id": "prov_a",
                    "provider_key_id": "ka",
                    "model_id": "jev-latest",
                    "protocol": "decision_systemone",
                    "enabled": 1,
                },
            },
            handler=_b_fails_a_wins,
        )
        coord_distinct = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=_ForbidChatLLM(),
            timeline_service=timeline,
            decision_client=stub_distinct,
        )
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.chat.air_coordinator"):
            fu_rescued = await coord_distinct.decide_followup_speaker(
                room_key="in_person:home_living",
                speak_counts={CHAR_A: 1},
                last_speaker_id=CHAR_A,
                eligible_profiles=[prof_b],
                bot_chain_count=0,
                max_bot_chain=2,
                latest_reply_text="我刚泡好一壶茶。",
                all_profiles=[prof_a, prof_b],
                followup_mode="judge",
            )
        assert fu_rescued.path == "judge"
        assert fu_rescued.purpose == "air_judge_a"
        assert fu_rescued.next_char_id == CHAR_B
        assert fu_rescued.style == "banter"
        assert fu_rescued.trace_id == "tr_fu_rescue_a"
        assert [c["purpose"] for c in stub_distinct.decide_calls] == ["air_judge_b", "air_judge_a"]
        assert any("retrying distinct alternate route 'air_judge_a'" in r.message for r in caplog.records)

        # Case 2: Identical (provider_id, provider_key_id, model_id) on A & B -> NO redundant retry (1 call only!)
        same_target = {
            "provider_id": "prov_same",
            "provider_key_id": "k_same",
            "model_id": "gemini-decision-2",
            "protocol": "decision_gemini",
            "enabled": 1,
        }
        stub_same = _StubDecisionClient(
            routes={"air_judge_b": dict(same_target), "air_judge_a": dict(same_target)},
            handler=_b_fails_a_wins,
        )
        coord_same = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=_ForbidChatLLM(),
            timeline_service=timeline,
            decision_client=stub_same,
        )
        fu_stopped = await coord_same.decide_followup_speaker(
            room_key="in_person:home_living",
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="我刚泡好一壶茶。",
            all_profiles=[prof_a, prof_b],
            followup_mode="judge",
        )
        assert fu_stopped.path == "judge_fallback_stop"
        assert fu_stopped.next_char_id is None
        assert [c["purpose"] for c in stub_same.decide_calls] == ["air_judge_b"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_real_decision_client_decision_default_inheritance_tv_silent_and_followup(
    tmp_path: Path,
) -> None:
    """[STUB: HTTP upstream] Real DecisionClient + WireInspector + SQLite v15 `decision_default` integration:
    - Configures ONLY `decision_default` (`air_judge_a`/`air_judge_b` left NULL).
    - Initial TV companion air check deduplicates inherited routes to 1 call, sends `SILENT`, returns `level5_silent`,
      and records `task='air_initial'` + `resolved_from_purpose='decision_default'` in WireInspector.
    - Single-candidate followup inherits `decision_default`, sends merged `followup_action`, and records
      `task='air_followup'` + `resolved_from_purpose='decision_default'`.
    """
    import json
    import httpx
    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector

    settings, db, timeline, secrets = await _init_env(tmp_path)
    wire = WireInspector(db=db, settings=settings)
    seen_wire_requests: list[tuple[str, dict[str, Any]]] = []

    async def _mock_http(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_wire_requests.append((str(request.url), body))
        q_map = body["questions"]
        if "primary_speaker" in q_map:
            assert INITIAL_SILENT_OPTION_KEY in q_map["primary_speaker"]["criteria"]
            return httpx.Response(
                200,
                json={
                    "model": "jev-latest",
                    "answers": {
                        "primary_speaker": {
                            "type": "choice",
                            "choice": INITIAL_SILENT_OPTION_KEY,
                            "probabilities": {"c0": 0.15, "c1": 0.15, INITIAL_SILENT_OPTION_KEY: 0.70},
                        },
                        "speak_0": {"type": "noul", "noul": 0.20},
                        "speak_1": {"type": "noul", "noul": 0.18},
                        "allow_followup": {"type": "noul", "noul": 0.10},
                    },
                    "usage": {"input_tokens": 90, "output_tokens": 0},
                },
            )
        assert set(q_map.keys()) == {FOLLOWUP_ACTION_QUESTION_KEY}
        return httpx.Response(
            200,
            json={
                "model": "jev-latest",
                "answers": {
                    FOLLOWUP_ACTION_QUESTION_KEY: {
                        "type": "choice",
                        "choice": "add_on",
                        "probabilities": {"STOP": 0.12, "banter": 0.08, "add_on": 0.74, "answer": 0.06},
                    }
                },
                "usage": {"input_tokens": 68, "output_tokens": 0},
            },
        )

    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(_mock_http),
        trust_env=False,
    )
    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES ('prov_s1_def', 'SystemOne Default', 'decision_systemone', 'http://s1-def.test/v1', ?, 0, '["jev-latest"]', 1, ?, ?)
                """,
                (secrets.encrypt("sk-s1-def-test"), now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO model_routes
                  (purpose, provider_id, model_id, params_json, updated_at)
                VALUES ('decision_default', 'prov_s1_def', 'jev-latest', '{}', ?)
                """,
                (now_iso,),
            )
            await conn.execute(
                "UPDATE model_routes SET provider_id = NULL, model_id = NULL WHERE purpose IN ('air_judge_a', 'air_judge_b')"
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
            llm_client=_ForbidChatLLM(),
            timeline_service=timeline,
            decision_client=decision_client,
        )

        # Inherited air_judge_a and air_judge_b resolve to the same target -> deduplicated to 1 route
        purposes = await coord._select_judge_purposes()
        assert purposes == ["air_judge_a"]

        # 1. TV companion auto-enables allow_silent -> reaches level5_silent via inherited `decision_default`
        dec = await coord.decide_speakers(
            "in_person:home_living",
            "片头曲响起来了",
            [CHAR_A, CHAR_B],
            trigger_context="[电视伴看] 剧情平稳过场",
        )
        assert dec.level == "level5_silent"
        assert dec.targets == []
        assert len(seen_wire_requests) == 1
        assert len(dec.judge_trace_ids) == 1
        init_trace = await wire.get_trace(dec.judge_trace_ids[0])
        assert init_trace is not None
        assert init_trace["manifest"]["task"] == "air_initial"
        assert init_trace["manifest"]["resolved_from_purpose"] == "decision_default"

        # 2. Single-candidate followup inherits `decision_default`, sends merged `followup_action`
        prof_a = CharacterProfile(id=CHAR_A, name="阿青", short_bio="沉稳")
        prof_b = CharacterProfile(id=CHAR_B, name="阿白", short_bio="活泼")
        fu = await coord.decide_followup_speaker(
            room_key="in_person:home_living",
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="这段配乐真好听。",
            all_profiles=[prof_a, prof_b],
            followup_mode="judge",
            followup_noul=0.70,
        )
        assert fu.path == "judge"
        assert fu.next_char_id == CHAR_B
        assert fu.style == "add_on"
        assert fu.trace_id is not None
        assert len(seen_wire_requests) == 2
        fu_trace = await wire.get_trace(fu.trace_id)
        assert fu_trace is not None
        assert fu_trace["manifest"]["task"] == "air_followup"
        assert fu_trace["manifest"]["resolved_from_purpose"] == "decision_default"
    finally:
        await http_client.aclose()
        await db.close()


# ===========================================================================
# 9. Codex Review Regression Test: P2-2 (No Duplicate Client Fallback in Dual-Route / Failover)
# ===========================================================================


@pytest.mark.asyncio
async def test_p2_2_dual_route_and_followup_failover_disable_client_fallback_single_route_preserves_it(
    tmp_path: Path,
) -> None:
    """[STUB: HTTP upstream] Real DecisionClient + SQLite verification for P2-2:
    1. Dual-route initial race (`air_judge_a` primary=X/fallback=Y, `air_judge_b` primary=Y):
       - Fast failure on X switches immediately to B (0 duplicate Y calls, no 0.9s hedge stall).
       - Slow X failing after hedge launches B does NOT trigger a concurrent duplicate Y call.
    2. Cross-route followup failover (`air_judge_b` primary=Y/fallback=X, `air_judge_a` primary=X/fallback=Y):
       - Y fails -> retries X once via `air_judge_a` (no duplicate X); if both fail -> {Y:1, X:1} (no Y bounce).
    3. Single-route mode (only `decision_default` primary=X/fallback=Y) preserves `allow_fallback=True`
       for both initial and followup calls.
    """
    import json
    import httpx
    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector

    settings, db, timeline, secrets = await _init_env(tmp_path)
    wire = WireInspector(db=db, settings=settings)

    hits: dict[str, int] = {"X": 0, "Y": 0}
    mode: dict[str, Any] = {"x_mode": "503", "y_mode": "ok", "x_delay": 0.0, "y_delay": 0.0}

    async def _mock_http(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        q_map = body["questions"]
        is_x = "route-x.test" in url
        tag = "X" if is_x else "Y"
        hits[tag] += 1

        delay = float(mode["x_delay"] if is_x else mode["y_delay"])
        if delay > 0:
            await asyncio.sleep(delay)

        cur_mode = mode["x_mode"] if is_x else mode["y_mode"]
        if cur_mode == "503":
            return httpx.Response(503, json={"error": {"message": f"{tag} down"}})

        if "primary_speaker" in q_map:
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "answers": {
                        "primary_speaker": {
                            "type": "choice",
                            "choice": "c1" if tag == "Y" else "c0",
                            "probabilities": {"c0": 0.15, "c1": 0.85} if tag == "Y" else {"c0": 0.85, "c1": 0.15},
                        },
                        "speak_0": {"type": "noul", "noul": 0.2 if tag == "Y" else 0.9},
                        "speak_1": {"type": "noul", "noul": 0.9 if tag == "Y" else 0.2},
                        "allow_followup": {"type": "noul", "noul": 0.6},
                        "address_all": {"type": "noul", "noul": 0.12},
                    },
                    "usage": {"input_tokens": 50, "output_tokens": 0},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "answers": {
                    FOLLOWUP_ACTION_QUESTION_KEY: {
                        "type": "choice",
                        "choice": "banter",
                        "probabilities": {"STOP": 0.1, "banter": 0.78, "add_on": 0.07, "answer": 0.05},
                    }
                },
                "usage": {"input_tokens": 40, "output_tokens": 0},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_http), trust_env=False)
    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES
                  ('prov_x', 'Route X', 'decision_systemone', 'http://route-x.test/v1', ?, 0, '["jev-x"]', 1, ?, ?),
                  ('prov_y', 'Route Y', 'decision_gemini', 'http://route-y.test/v1beta', ?, 0, '["gemini-decision-y"]', 1, ?, ?)
                """,
                (
                    secrets.encrypt("sk-x"),
                    now_iso,
                    now_iso,
                    secrets.encrypt("AIzaFakeYKey0001"),
                    now_iso,
                    now_iso,
                ),
            )
            # decision_default: primary=X, fallback=Y; air_judge_a: primary=X (inherits fallback=Y); air_judge_b: primary=Y (fallback=X)
            await conn.execute(
                """
                INSERT OR REPLACE INTO model_routes
                  (purpose, provider_id, model_id, fallback_provider_id, fallback_model_id, params_json, updated_at)
                VALUES
                  ('decision_default', 'prov_x', 'jev-x', 'prov_y', 'gemini-decision-y', '{}', ?),
                  ('air_judge_a', 'prov_x', 'jev-x', NULL, NULL, '{}', ?),
                  ('air_judge_b', 'prov_y', 'gemini-decision-y', 'prov_x', 'jev-x', '{}', ?)
                """,
                (now_iso, now_iso, now_iso),
            )

        decision_client = DecisionClient(
            db=db,
            settings=settings,
            secrets=secrets,
            wire_inspector=wire,
            http_client=http_client,
            circuit_failure_threshold=10,
        )
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=_ForbidChatLLM(),
            timeline_service=timeline,
            decision_client=decision_client,
            hedge_delay_s=0.9,
        )

        # 1a. Dual-route initial race: X fails fast -> immediate failover to air_judge_b (Y) without client-side Y retry!
        hits["X"] = hits["Y"] = 0
        mode.update(x_mode="503", y_mode="ok", x_delay=0.01, y_delay=0.01)
        t0 = time.monotonic()
        dec_fast = await coord.decide_speakers("in_person:home_living", "今晚吃点啥", [CHAR_A, CHAR_B])
        elapsed_fast = time.monotonic() - t0
        assert dec_fast.targets == [CHAR_B]
        assert elapsed_fast < 0.4, f"Fast primary failure must cut over immediately (took {elapsed_fast:.2f}s)"
        assert hits == {"X": 1, "Y": 1}

        # 1b. Dual-route hedging: slow X fails AFTER hedge launched B -> NO concurrent duplicate call to Y!
        hits["X"] = hits["Y"] = 0
        mode.update(x_mode="503", y_mode="ok", x_delay=0.14, y_delay=0.10)
        dec_hedge = await coord.decide_speakers(
            "in_person:home_living",
            "外面风大吗",
            [CHAR_A, CHAR_B],
            hedge_delay_s=0.08,
        )
        assert dec_hedge.targets == [CHAR_B]
        assert hits == {"X": 1, "Y": 1}, f"Expected zero duplicate Y calls under hedging, got {hits}"

        # 2a. Followup cross-route failover: Y (`air_judge_b`) fails -> retries X (`air_judge_a`) once cleanly
        prof_a = CharacterProfile(id=CHAR_A, name="阿青", short_bio="沉稳")
        prof_b = CharacterProfile(id=CHAR_B, name="阿白", short_bio="活泼")
        hits["X"] = hits["Y"] = 0
        mode.update(x_mode="ok", y_mode="503", x_delay=0.0, y_delay=0.0)
        fu_ok = await coord.decide_followup_speaker(
            room_key="in_person:home_living",
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="刚冲好咖啡。",
            all_profiles=[prof_a, prof_b],
            followup_mode="judge",
            followup_noul=0.70,
        )
        assert fu_ok.path == "judge"
        assert fu_ok.purpose == "air_judge_a"
        assert fu_ok.next_char_id == CHAR_B
        assert hits == {"X": 1, "Y": 1}

        # 2b. Followup cross-route failover when BOTH Y and X fail -> strictly 1 call each (no Y->X->Y bounce!)
        hits["X"] = hits["Y"] = 0
        mode.update(x_mode="503", y_mode="503", x_delay=0.0, y_delay=0.0)
        fu_both_fail = await coord.decide_followup_speaker(
            room_key="in_person:home_living",
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="刚冲好咖啡。",
            all_profiles=[prof_a, prof_b],
            followup_mode="judge",
            followup_noul=0.70,
        )
        assert fu_both_fail.path == "judge_fallback_stop"
        assert hits == {"X": 1, "Y": 1}, f"Cross-route failover must not re-hit failed targets: {hits}"

        # 3. Single-route mode (only `decision_default` primary=X, fallback=Y): preserves `allow_fallback=True`!
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE model_routes SET provider_id = NULL, model_id = NULL, fallback_provider_id = NULL, fallback_model_id = NULL "
                "WHERE purpose IN ('air_judge_a', 'air_judge_b')"
            )

        hits["X"] = hits["Y"] = 0
        mode.update(x_mode="503", y_mode="ok", x_delay=0.0, y_delay=0.0)
        dec_single = await coord.decide_speakers("in_person:home_living", "今晚吃点啥", [CHAR_A, CHAR_B])
        assert dec_single.targets == [CHAR_B]
        assert hits == {"X": 1, "Y": 1}

        hits["X"] = hits["Y"] = 0
        fu_single = await coord.decide_followup_speaker(
            room_key="in_person:home_living",
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[prof_b],
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="刚冲好咖啡。",
            all_profiles=[prof_a, prof_b],
            followup_mode="judge",
            followup_noul=0.70,
        )
        assert fu_single.path == "judge"
        assert fu_single.next_char_id == CHAR_B
        assert hits == {"X": 1, "Y": 1}
    finally:
        await http_client.aclose()
        await db.close()


# ===========================================================================
# 10. Scheme A: Level 2/3 Semantic Disambiguation + `address_all` Full-Room Wake
# ===========================================================================


CHAR_D = "char_delta"
FOUR_CHARS = [CHAR_A, CHAR_B, CHAR_C, CHAR_D]


def test_scheme_a_builder_and_interpreter_address_all_and_lexical_hints() -> None:
    assert DEFAULT_ADDRESS_ALL_NOUL_THRESHOLD == 0.72

    profiles = [
        CharacterProfile(id=CHAR_A, name="阿青", aliases=["青青"], short_bio="沉稳咖啡师", sort_order=0, presence_status="在场"),
        CharacterProfile(id=CHAR_B, name="阿白", aliases=["白白"], short_bio="活泼室友", sort_order=1, presence_status="在场"),
        CharacterProfile(id=CHAR_C, name="阿橙", aliases=["橙子"], short_bio="理性观察者", sort_order=2, presence_status="旁听"),
        CharacterProfile(id=CHAR_D, name="阿蓝", aliases=["蓝蓝"], short_bio="温柔厨师", sort_order=3, presence_status="旁听"),
    ]
    board = SharedBlackboard(
        room_key="in_person:home_living",
        visible_char_ids=FOUR_CHARS,
        formatted_text="[18:00:00] 阿青(在场): 刚泡好茶。",
    )

    # Normal multi-char chat enables `address_all` and injects lexical hints when provided
    state_hints, q_hints = build_initial_air_decision_request(
        board,
        profiles,
        "今天公司大家都加班，我觉得白白昨天泡的茶真好喝",
        matched_wake_word="大家",
        matched_alias_names=["白白（阿白）"],
    )
    assert "address_all" in q_hints
    assert q_hints["address_all"]["type"] == "noul"
    assert ASCII_KEY_RE.match("address_all")
    assert "【词法参考线索】" in state_hints
    assert "句中出现词面唤醒词「大家」" in state_hints
    assert "句中出现角色名/别名：白白（阿白）" in state_hints

    # System `trigger_context` (e.g. [电视伴看]) defaults `allow_address_all` to False
    state_tv, q_tv = build_initial_air_decision_request(
        board,
        profiles,
        "",
        trigger_context="[电视伴看] 烟花在夜空中绽放。",
    )
    assert "address_all" not in q_tv
    assert "【词法参考线索】" not in state_tv

    # Explicit `allow_address_all=False` omits `address_all`; single profile omits `address_all`
    _, q_disabled = build_initial_air_decision_request(board, profiles, "我回来了！", allow_address_all=False)
    assert "address_all" not in q_disabled
    _, q_solo = build_initial_air_decision_request(board, [profiles[0]], "我回来了！")
    assert "address_all" not in q_solo

    # Interpreter: address_all >= 0.72 wakes ALL 4 chars (primary first, rest sorted by (-speak_noul, index))
    targets_all, fu_all, reason_all = interpret_initial_air_decision(
        {
            "primary_speaker": {"type": "choice", "choice": "c1", "probabilities": {"c0": 0.25, "c1": 0.45, "c2": 0.15, "c3": 0.15}},
            "speak_0": {"type": "noul", "noul": 0.60},
            "speak_1": {"type": "noul", "noul": 0.91},
            "speak_2": {"type": "noul", "noul": 0.78},
            "speak_3": {"type": "noul", "noul": 0.78},  # tie with c2 -> c2 comes first by index
            "allow_followup": {"type": "noul", "noul": 0.85},
            "address_all": {"type": "noul", "noul": 0.88},
        },
        FOUR_CHARS,
    )
    assert targets_all == [CHAR_B, CHAR_C, CHAR_D, CHAR_A]
    assert fu_all is False
    assert "address_all=0.88" in reason_all
    assert f"primary={CHAR_B}" in reason_all

    # Exact threshold boundary: 0.72 triggers all 4; 0.71 stays capped <= 2 and honors allow_followup
    targets_eq, fu_eq, _ = interpret_initial_air_decision(
        {
            "primary_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.60, "c1": 0.20, "c2": 0.10, "c3": 0.10}},
            "speak_0": {"type": "noul", "noul": 0.85},
            "speak_1": {"type": "noul", "noul": 0.70},
            "speak_2": {"type": "noul", "noul": 0.65},
            "speak_3": {"type": "noul", "noul": 0.60},
            "allow_followup": {"type": "noul", "noul": 0.70},
            "address_all": {"type": "noul", "noul": 0.72},
        },
        FOUR_CHARS,
    )
    assert len(targets_eq) == 4 and targets_eq[0] == CHAR_A and fu_eq is False

    targets_below, fu_below, reason_below = interpret_initial_air_decision(
        {
            "primary_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.60, "c1": 0.20, "c2": 0.10, "c3": 0.10}},
            "speak_0": {"type": "noul", "noul": 0.85},
            "speak_1": {"type": "noul", "noul": 0.70},
            "speak_2": {"type": "noul", "noul": 0.65},
            "speak_3": {"type": "noul", "noul": 0.60},
            "allow_followup": {"type": "noul", "noul": 0.70},
            "address_all": {"type": "noul", "noul": 0.71},
        },
        FOUR_CHARS,
    )
    assert targets_below == [CHAR_A, CHAR_B]
    assert fu_below is True
    assert "address_all=0.71" in reason_below

    # Guard: allow_address_all=False ignores even address_all=0.99
    targets_guard, _, _ = interpret_initial_air_decision(
        {
            "primary_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.70, "c1": 0.15, "c2": 0.10, "c3": 0.05}},
            "speak_0": {"type": "noul", "noul": 0.85},
            "speak_1": {"type": "noul", "noul": 0.40},
            "speak_2": {"type": "noul", "noul": 0.30},
            "speak_3": {"type": "noul", "noul": 0.20},
            "allow_followup": {"type": "noul", "noul": 0.20},
            "address_all": {"type": "noul", "noul": 0.99},
        },
        FOUR_CHARS,
        allow_address_all=False,
    )
    assert targets_guard == [CHAR_A]

    # Guard: accepted SILENT takes precedence over high address_all
    targets_sil, fu_sil, reason_sil = interpret_initial_air_decision(
        {
            "primary_speaker": {
                "type": "choice",
                "choice": INITIAL_SILENT_OPTION_KEY,
                "probabilities": {"c0": 0.10, "c1": 0.10, "c2": 0.05, "c3": 0.05, INITIAL_SILENT_OPTION_KEY: 0.70},
            },
            "speak_0": {"type": "noul", "noul": 0.15},
            "speak_1": {"type": "noul", "noul": 0.12},
            "address_all": {"type": "noul", "noul": 0.95},
        },
        FOUR_CHARS,
        allow_silent=True,
    )
    assert targets_sil == [] and fu_sil is False and "silent" in reason_sil


@pytest.mark.asyncio
async def test_scheme_a_end_to_end_semantic_disambiguation_address_all_and_graceful_fallback(
    tmp_path: Path,
) -> None:
    """Comprehensive integration verification for Scheme A across a 4-character room:
    1. Active decision model + no wake word ("我回来了！" / "开饭啦！") + address_all=0.88 -> all 4 chars wake;
    2. Active decision model + false-positive wake word ("今天公司大家都加班" / "我和朋友两个人吃火锅") -> Level 4 with hint, single speaker;
    3. Active decision model + 3rd-person bare name/alias ("我觉得阿白昨天泡的茶真好喝" / "白白") -> Level 4 with hint, stays on A;
    4. Active decision model + explicit `@mention` & `reply_to` quote -> 0ms hard-pass, 0 decision calls;
    5. Active decision model + `[电视伴看]` trigger_context -> omits `address_all`, never amplifies to all 4;
    6. Unconfigured decision model -> 100% original 0ms Level 2/3/3.5 rule behavior;
    7. Active decision model all routes timeout/fail -> graceful fallback_group_wake / fallback_alias_mention / fallback_recent.
    """
    settings, db, timeline, _ = await _init_env(tmp_path)
    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (CHAR_D, "阿蓝", '["蓝蓝"]', "擅长下厨的温柔室友", "你是阿蓝。", 3, now_iso, now_iso),
            )

        room_key = "in_person:home_living"
        await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="character",
            sender_id=CHAR_A,
            visible_char_ids=FOUR_CHARS,
            content="我刚整理完客厅书架，聊点什么？",
        )

        single_route = {
            "air_judge_a": {
                "provider_id": "prov_default",
                "provider_key_id": None,
                "model_id": "gemini-decision-2",
                "protocol": "decision_gemini",
                "enabled": 1,
            },
            "air_judge_b": None,
        }
        next_answers: list[dict[str, Any]] = []

        async def _scripted_handler(**kwargs: Any) -> DecisionResult:
            assert next_answers, f"Unexpected decide() call: state={kwargs['state']!r}"
            spec = next_answers.pop(0)
            if isinstance(spec, Exception):
                raise spec
            if spec.get("sleep_s"):
                await asyncio.sleep(float(spec["sleep_s"]))
            return DecisionResult(
                answers=spec["answers"],
                model_id="gemini-decision-2",
                provider_id="prov_default",
                protocol="decision_gemini",
                trace_id=spec.get("trace_id", "tr_scheme_a"),
            )

        stub = _StubDecisionClient(routes=single_route, handler=_scripted_handler)
        coord = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=_ForbidChatLLM(),
            timeline_service=timeline,
            decision_client=stub,
        )

        # --- Case 1: No wake word ("我回来了！" / "开饭啦！") + address_all=0.88 -> ALL 4 chars wake ---
        for greeting in ("我回来了！", "开饭啦！"):
            stub.decide_calls.clear()
            stub.resolve_calls.clear()
            next_answers.append(
                {
                    "trace_id": "tr_all_4",
                    "answers": {
                        "primary_speaker": DecisionAnswer(
                            type="choice",
                            choice="c3",
                            probabilities={"c0": 0.20, "c1": 0.25, "c2": 0.15, "c3": 0.40},
                        ),
                        "speak_0": DecisionAnswer(type="noul", noul=0.72),
                        "speak_1": DecisionAnswer(type="noul", noul=0.84),
                        "speak_2": DecisionAnswer(type="noul", noul=0.61),
                        "speak_3": DecisionAnswer(type="noul", noul=0.90),
                        "allow_followup": DecisionAnswer(type="noul", noul=0.75),
                        "address_all": DecisionAnswer(type="noul", noul=0.88),
                    },
                }
            )
            dec_all = await coord.decide_speakers(room_key, greeting, FOUR_CHARS)
            assert dec_all.level == "level4_judge"
            assert dec_all.targets == [CHAR_D, CHAR_B, CHAR_A, CHAR_C]
            assert dec_all.followup is False
            assert dec_all.fallback_used is False
            assert "address_all=0.88" in dec_all.reason
            assert f"primary={CHAR_D}" in dec_all.reason
            assert len(stub.decide_calls) == 1
            assert "address_all" in stub.decide_calls[0]["questions"]
            assert "【词法参考线索】" not in stub.decide_calls[0]["state"]
            # Single route probe per decide_speakers call (air_judge_a + air_judge_b once, NOT twice!)
            assert stub.resolve_calls == ["air_judge_a", "air_judge_b"]

        # --- Case 2: Casual chat falsely containing wake word ("大家" / "两个人") + address_all=0.08 -> NO full-room blast ---
        for casual_msg, expected_word in (
            ("今天公司大家都加班，累死了", "大家"),
            ("我和朋友两个人吃火锅回来", "两个人"),
        ):
            stub.decide_calls.clear()
            next_answers.append(
                {
                    "trace_id": "tr_casual_no_blast",
                    "answers": {
                        "primary_speaker": DecisionAnswer(
                            type="choice",
                            choice="c0",
                            probabilities={"c0": 0.82, "c1": 0.08, "c2": 0.05, "c3": 0.05},
                        ),
                        "speak_0": DecisionAnswer(type="noul", noul=0.88),
                        "speak_1": DecisionAnswer(type="noul", noul=0.22),
                        "speak_2": DecisionAnswer(type="noul", noul=0.14),
                        "speak_3": DecisionAnswer(type="noul", noul=0.18),
                        "allow_followup": DecisionAnswer(type="noul", noul=0.20),
                        "address_all": DecisionAnswer(type="noul", noul=0.08),
                    },
                }
            )
            dec_casual = await coord.decide_speakers(room_key, casual_msg, FOUR_CHARS)
            assert dec_casual.level == "level4_judge"
            assert dec_casual.targets == [CHAR_A]
            assert dec_casual.fallback_used is False
            assert len(stub.decide_calls) == 1
            sent_state = stub.decide_calls[0]["state"]
            assert "【词法参考线索】" in sent_state
            assert f"句中出现词面唤醒词「{expected_word}」" in sent_state

        # --- Case 3: Third-person bare name / alias of B -> Level 4 with hint, stays on conversing A ---
        for third_person_msg, expected_hint in (
            ("我觉得阿白昨天泡的茶真好喝", "句中出现角色名/别名：阿白"),
            ("我觉得白白昨天泡的茶真好喝", "句中出现角色名/别名：白白（阿白）"),
        ):
            stub.decide_calls.clear()
            next_answers.append(
                {
                    "trace_id": "tr_third_person",
                    "answers": {
                        "primary_speaker": DecisionAnswer(
                            type="choice",
                            choice="c0",
                            probabilities={"c0": 0.79, "c1": 0.14, "c2": 0.04, "c3": 0.03},
                        ),
                        "speak_0": DecisionAnswer(type="noul", noul=0.86),
                        "speak_1": DecisionAnswer(type="noul", noul=0.35),
                        "speak_2": DecisionAnswer(type="noul", noul=0.10),
                        "speak_3": DecisionAnswer(type="noul", noul=0.12),
                        "allow_followup": DecisionAnswer(type="noul", noul=0.45),
                        "address_all": DecisionAnswer(type="noul", noul=0.05),
                    },
                }
            )
            dec_3rd = await coord.decide_speakers(room_key, third_person_msg, FOUR_CHARS)
            assert dec_3rd.level == "level4_judge"
            assert dec_3rd.targets == [CHAR_A]
            assert len(stub.decide_calls) == 1
            sent_state = stub.decide_calls[0]["state"]
            assert "【词法参考线索】" in sent_state
            assert expected_hint in sent_state

        # --- Case 4: Explicit `@mention` & `reply_to` quote stay 0ms hard-pass with 0 decision calls ---
        stub.decide_calls.clear()
        dec_at = await coord.decide_speakers(room_key, "@阿白 大家觉得阿青说的对吗", FOUR_CHARS)
        assert dec_at.level == "level1_at_mention"
        assert dec_at.targets == [CHAR_B]

        reply_to_c = {
            "id": 99,
            "sender_type": "character",
            "sender_id": CHAR_C,
            "sender_name": "阿橙",
            "excerpt": "我觉得先喝口热茶比较好",
            "recalled": False,
        }
        dec_quote = await coord.decide_speakers(
            room_key,
            "大家觉得刚才阿青说得对吗",
            FOUR_CHARS,
            reply_to=reply_to_c,
        )
        assert dec_quote.level == "level3_reply_quote"
        assert dec_quote.targets == [CHAR_C]
        assert "用户本轮直接引用了 阿橙 的消息" in dec_quote.reason
        assert len(stub.decide_calls) == 0

        # --- Case 5: `[电视伴看]` trigger_context omits `address_all` & never amplifies to all 4 ---
        stub.decide_calls.clear()
        next_answers.append(
            {
                "trace_id": "tr_tv_no_all",
                "answers": {
                    "primary_speaker": DecisionAnswer(
                        type="choice",
                        choice="c1",
                        probabilities={"c0": 0.12, "c1": 0.72, "c2": 0.08, "c3": 0.04, "SILENT": 0.04},
                    ),
                    "speak_0": DecisionAnswer(type="noul", noul=0.25),
                    "speak_1": DecisionAnswer(type="noul", noul=0.80),
                    "speak_2": DecisionAnswer(type="noul", noul=0.20),
                    "speak_3": DecisionAnswer(type="noul", noul=0.18),
                    "allow_followup": DecisionAnswer(type="noul", noul=0.15),
                    # Even if a quirky provider returned a high address_all, allow_address_all=False MUST block it!
                    "address_all": DecisionAnswer(type="noul", noul=0.95),
                },
            }
        )
        dec_tv = await coord.decide_speakers(
            room_key,
            "",
            FOUR_CHARS,
            trigger_context="[电视伴看] 画面里大家一起举杯庆祝夺冠！",
        )
        assert dec_tv.level == "level4_judge"
        assert dec_tv.targets == [CHAR_B]
        assert len(stub.decide_calls) == 1
        assert "address_all" not in stub.decide_calls[0]["questions"]
        assert "句中出现词面唤醒词" not in stub.decide_calls[0]["state"]

        # --- Case 6: Unconfigured decision model -> 100% original 0ms Level 2 & Level 3 rules ---
        coord_no_dec = AirCoordinator(
            db=db,
            settings=settings,
            llm_client=_ForbidChatLLM(),
            timeline_service=timeline,
            decision_client=None,
        )
        dec_l2_a = await coord_no_dec.decide_speakers(room_key, "大家晚上好！", FOUR_CHARS)
        assert dec_l2_a.level == "level2_group_wake"
        assert dec_l2_a.targets == FOUR_CHARS
        assert dec_l2_a.fallback_used is False

        dec_l2_b = await coord_no_dec.decide_speakers(room_key, "咱们四个拍张合影吧", FOUR_CHARS)
        assert dec_l2_b.level == "level2_group_wake"
        assert dec_l2_b.reason == "group_wake_word:咱们四个"
        assert dec_l2_b.targets == FOUR_CHARS

        dec_l3 = await coord_no_dec.decide_speakers(room_key, "橙子和青青帮我看一下", FOUR_CHARS)
        assert dec_l3.level == "level3_alias_mention"
        assert dec_l3.targets == [CHAR_C, CHAR_A]
        assert dec_l3.fallback_used is False

        # Historic order preserved without decision model: Level 2 still takes precedence over Level 3.5 quote
        dec_l2_over_quote = await coord_no_dec.decide_speakers(
            room_key,
            "大家看这条消息",
            FOUR_CHARS,
            reply_to=reply_to_c,
        )
        assert dec_l2_over_quote.level == "level2_group_wake"
        assert dec_l2_over_quote.targets == FOUR_CHARS

        # --- Case 7: Active decision model ALL routes timeout/fail -> graceful lexical fallback ---
        # 7a. Wake word timeout -> fallback_group_wake (all 4 chars, fallback_used=True)
        stub.decide_calls.clear()
        next_answers.append({"sleep_s": 2.0, "answers": {}})
        dec_fb_wake = await coord.decide_speakers(
            room_key,
            "大家快过来看看阿橙带来的甜点！",
            FOUR_CHARS,
            judge_timeout_s=0.08,
        )
        assert dec_fb_wake.level == "fallback_group_wake"
        assert dec_fb_wake.targets == FOUR_CHARS
        assert dec_fb_wake.fallback_used is True
        assert dec_fb_wake.followup is False
        assert dec_fb_wake.reason == "judge_timeout"

        # 7b. Bare name error -> fallback_alias_mention (ordered hits, fallback_used=True)
        next_answers.append(AppError("ERR_DECISION_NETWORK", "simulated timeout", status_code=504))
        dec_fb_alias = await coord.decide_speakers(
            room_key,
            "蓝蓝和阿白帮我试一下味道",
            FOUR_CHARS,
        )
        assert dec_fb_alias.level == "fallback_alias_mention"
        assert dec_fb_alias.targets == [CHAR_D, CHAR_B]
        assert dec_fb_alias.fallback_used is True
        assert dec_fb_alias.followup is False
        assert "ERR_DECISION_NETWORK" in dec_fb_alias.reason

        # 7c. Plain message error (no wake word / alias) -> fallback_recent
        next_answers.append(AppError("ERR_DECISION_NETWORK", "simulated outage", status_code=503))
        dec_fb_recent = await coord.decide_speakers(room_key, "外面风真大", FOUR_CHARS)
        assert dec_fb_recent.level == "fallback_recent"
        assert dec_fb_recent.targets == [CHAR_A]
        assert dec_fb_recent.fallback_used is True
    finally:
        await db.close()
