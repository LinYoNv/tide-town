"""Dedicated unit & integration tests for Wave 1 PersonaJudge decision-model upgrade,
ProactiveEngine Gate 8a remote-location promotion, and BackgroundLifeScheduler Wave 1 fixes.

Only external decision/LLM/push HTTP boundaries use explicit ``[STUB]`` doubles;
SQLite (``Database`` + ``run_migrations``), ``PersonaJudge``, ``ProactiveEngine``,
``BackgroundLifeScheduler``, ``ScheduleService``, and ``TimelineService`` all execute
real production code.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.llm.decision_client import DecisionAnswer, DecisionResult
from app.proactive.dispatcher import PushDispatcher, save_proactive_config
from app.proactive.engine import (
    ProactiveEngine,
    ProactiveOpportunity,
    build_dedupe_key,
)
from app.proactive.persona_judge import (
    DEFAULT_PERSONA_JUDGE_DECISION_HARD_REJECT_THRESHOLD,
    DEFAULT_PERSONA_JUDGE_MAX_TOKENS,
    PersonaJudge,
    build_persona_judge_decision_request,
    interpret_persona_judge_decision,
)
from app.world.background_life import BackgroundLifeScheduler
from app.world.schedule_service import ScheduleService

SH_TZ = ZoneInfo("Asia/Shanghai")
ASCII_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
TEST_PASSWORD = "PersonaJudgeDecisionPass!2026"
BASE_DATE = "2026-12-21"


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class _StubLLMClient:
    """[STUB: LLMClient] Deterministic text LLM recorder."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any], int], Any] | None = None,
        *,
        db: Database | None = None,
    ) -> None:
        self._handler = handler or (
            lambda _call, _n: {"decision": "send", "score": 88, "reason": "文本兜底审核通过"}
        )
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
        text = json.dumps(outcome, ensure_ascii=False) if isinstance(outcome, dict) else str(outcome)
        return LLMResult(
            content=text,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_llm_{len(self.calls)}",
            provider_id="stub_llm_prov",
            model_id=f"stub_{purpose}",
            latency_ms=10,
        )


class _StubDecisionClient:
    """[STUB: DecisionClient] Matches upgraded DecisionClient contract with task & character_id."""

    def __init__(
        self,
        *,
        route: dict[str, Any] | None | Exception = None,
        handler: Callable[[dict[str, Any], int], Any] | None = None,
        db: Database | None = None,
    ) -> None:
        self._route = (
            route
            if route is not None
            else {
                "purpose": "decision_default",
                "provider_id": "prov_dec_default",
                "provider_key_id": None,
                "model_id": "gemini-decision-2",
                "protocol": "decision_gemini",
                "enabled": 1,
            }
        )
        self._handler = handler
        self.db = db
        self.resolve_calls: list[str] = []
        self.decide_calls: list[dict[str, Any]] = []

    async def resolve_decision_route(self, purpose: str) -> dict[str, Any] | None:
        self.resolve_calls.append(purpose)
        if isinstance(self._route, Exception):
            raise self._route
        if purpose == "decision_default":
            return self._route
        return None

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
    ) -> DecisionResult:
        call = {
            "purpose": purpose,
            "state": state,
            "questions": questions,
            "timeout_s": timeout_s,
            "manifest": manifest,
            "allow_fallback": allow_fallback,
            "character_id": character_id,
            "task": task,
        }
        self.decide_calls.append(call)
        if self._handler is None:
            raise RuntimeError("No handler configured on _StubDecisionClient")
        outcome = self._handler(call, len(self.decide_calls))
        if asyncio.iscoroutine(outcome):
            outcome = await outcome
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, DecisionResult):
            return outcome
        return DecisionResult(
            answers=outcome,
            model_id="gemini-decision-2",
            provider_id="prov_dec_default",
            protocol="decision_gemini",
            trace_id=f"tr_dec_{len(self.decide_calls)}",
            usage={"input_tokens": 120, "output_tokens": 0},
            latency_ms=14,
        )


class _MinimalLegacyDecisionStub:
    """[STUB: Minimal DecisionClient] Exposes ONLY legacy decide(purpose, state, questions) signature."""

    def __init__(self, handler: Callable[[str, str, dict[str, Any]], Any]) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
    ) -> dict[str, Any]:
        self.calls.append({"purpose": purpose, "state": state, "questions": questions})
        res = self._handler(purpose, state, questions)
        if asyncio.iscoroutine(res):
            res = await res
        if isinstance(res, Exception):
            raise res
        return res


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any], **_kw: Any) -> int:
        self.events.append((event_type, payload))
        return 0


def _passing_decision_answers(
    *,
    quality_noul: float = 0.86,
    sleep_noul: float = 0.05,
    repeat_noul: float = 0.08,
    ooc_noul: float = 0.04,
    should_send: str = "send",
) -> dict[str, DecisionAnswer]:
    return {
        "should_send": DecisionAnswer(
            type="choice",
            choice=should_send,
            probabilities={"send": 0.88, "drop": 0.12} if should_send == "send" else {"send": 0.15, "drop": 0.85},
        ),
        "quality_pass": DecisionAnswer(type="noul", noul=quality_noul),
        "violates_sleep_or_schedule": DecisionAnswer(type="noul", noul=sleep_noul),
        "is_repetitive_unanswered": DecisionAnswer(type="noul", noul=repeat_noul),
        "has_unverified_or_remote_ooc": DecisionAnswer(type="noul", noul=ooc_noul),
    }


async def _init_proactive_env(
    tmp_path: Path,
    *,
    llm_handler: Callable[[dict[str, Any], int], Any] | None = None,
    decision_client: Any = None,
    proactive_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    await db.set_config("user_room_id", "home_my_bedroom")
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
          'char_alpha', '林汐', '[]', NULL,
          '温柔细心的同屋室友，喜欢画速写与泡热茶。',
          '<Role_Profile>林汐自然温和，说话贴近日常。</Role_Profile>',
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
        VALUES ('char_alpha', 'home_living', '整理速写本', 'planned', 80, 6.5, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 0, ?)
        """,
        (now_iso, now_iso),
    )

    cfg: dict[str, Any] = {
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
    }
    if proactive_cfg:
        cfg.update(proactive_cfg)
    await save_proactive_config(db, secrets, cfg)

    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"id": "ok"}))
    )
    ws_hub = _RecordingWSHub()
    stub_llm = _StubLLMClient(llm_handler, db=db)
    timeline = TimelineService(db=db, settings=settings)
    schedule_service = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)
    dispatcher = PushDispatcher(db, settings, secrets, ws_hub=ws_hub, http_client=http_client)
    engine = ProactiveEngine(
        db=db,
        settings=settings,
        secrets=secrets,
        timeline_service=timeline,
        dispatcher=dispatcher,
        llm_client=stub_llm,
        decision_client=decision_client,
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
        "engine": engine,
        "scheduler": scheduler,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["http_client"].aclose()
    await env["db"].close()


# ===========================================================================
# 1. Pure 5-Question Builder & Interpreter Unit Tests
# ===========================================================================


def test_build_persona_judge_decision_request_schema_and_ascii_keys() -> None:
    assert DEFAULT_PERSONA_JUDGE_MAX_TOKENS == 256
    assert DEFAULT_PERSONA_JUDGE_DECISION_HARD_REJECT_THRESHOLD == 0.70

    state, questions = build_persona_judge_decision_request("角色名：林汐\n候选草稿：外面风有点凉。")
    assert "林汐" in state
    assert "外面风有点凉" in state
    expected_qids = {
        "should_send",
        "quality_pass",
        "violates_sleep_or_schedule",
        "is_repetitive_unanswered",
        "has_unverified_or_remote_ooc",
    }
    assert set(questions.keys()) == expected_qids
    for qid, spec in questions.items():
        assert ASCII_KEY_RE.match(qid)
        if "criteria" in spec:
            for opt_key in spec["criteria"]:
                assert ASCII_KEY_RE.match(opt_key)
    assert questions["should_send"]["type"] == "choice"
    assert set(questions["should_send"]["criteria"].keys()) == {"send", "drop"}
    for noul_qid in (
        "quality_pass",
        "violates_sleep_or_schedule",
        "is_repetitive_unanswered",
        "has_unverified_or_remote_ooc",
    ):
        assert questions[noul_qid]["type"] == "noul"


def test_interpret_persona_judge_decision_score_mapping_hard_rejects_and_fail_closed() -> None:
    # 1. Pass at boundary: quality_pass=0.70 -> score=70 == min_score=70, risks < 0.70
    v_pass = interpret_persona_judge_decision(
        _passing_decision_answers(quality_noul=0.70, sleep_noul=0.69, repeat_noul=0.69, ooc_noul=0.69),
        min_score=70,
        trace_id="tr_ok",
    )
    assert v_pass.allow is True
    assert v_pass.decision == "send"
    assert v_pass.score == 70
    assert v_pass.source == "decision_persona_judge"
    assert v_pass.trace_id == "tr_ok"
    assert "决策通过" in v_pass.reason

    # 2. Score below threshold: quality_pass=0.69 -> score=69 < 70
    v_low = interpret_persona_judge_decision(
        _passing_decision_answers(quality_noul=0.69),
        min_score=70,
        trace_id="tr_low",
    )
    assert v_low.allow is False
    assert v_low.decision == "drop"
    assert v_low.score == 69
    assert v_low.source == "decision_persona_judge_drop"
    assert "69<70" in v_low.reason

    # 3. Hard reject: violates_sleep_or_schedule >= 0.70 overrides high quality_pass & send
    v_sleep = interpret_persona_judge_decision(
        _passing_decision_answers(quality_noul=0.96, sleep_noul=0.70),
        min_score=70,
    )
    assert v_sleep.allow is False
    assert v_sleep.score == 96
    assert "睡眠" in v_sleep.reason

    # 4. Hard reject: is_repetitive_unanswered >= 0.70
    v_rep = interpret_persona_judge_decision(
        _passing_decision_answers(quality_noul=0.88, repeat_noul=0.75),
        min_score=70,
    )
    assert v_rep.allow is False
    assert "复读" in v_rep.reason

    # 5. Hard reject: has_unverified_or_remote_ooc >= 0.70
    v_ooc = interpret_persona_judge_decision(
        _passing_decision_answers(quality_noul=0.91, ooc_noul=0.82),
        min_score=70,
    )
    assert v_ooc.allow is False
    assert "穿帮" in v_ooc.reason

    # 6. should_send == "drop" rejects even with high quality and low risks
    v_drop = interpret_persona_judge_decision(
        _passing_decision_answers(quality_noul=0.90, should_send="drop"),
        min_score=70,
    )
    assert v_drop.allow is False
    assert "丢弃" in v_drop.reason

    # 7. Combined violations produce deterministic joined Chinese reason
    v_multi = interpret_persona_judge_decision(
        _passing_decision_answers(
            quality_noul=0.50,
            sleep_noul=0.81,
            repeat_noul=0.79,
            ooc_noul=0.74,
            should_send="drop",
        ),
        min_score=70,
    )
    assert v_multi.allow is False
    assert "睡眠" in v_multi.reason and "复读" in v_multi.reason and "穿帮" in v_multi.reason
    assert "50<70" in v_multi.reason

    # 8. Malformed / missing / NaN / bool answers -> strict fail-closed (source="decision_fail_closed")
    for bad_answers in (
        None,
        {},
        {"should_send": {"choice": "maybe"}},
        {"should_send": {"choice": "send"}},  # missing noul questions
        {
            **_passing_decision_answers(),
            "quality_pass": {"noul": True},  # bool rejected
        },
        {
            **_passing_decision_answers(),
            "violates_sleep_or_schedule": {"noul": float("nan")},
        },
        {
            **_passing_decision_answers(),
            "has_unverified_or_remote_ooc": {"noul": 1.5},  # out of range
        },
    ):
        verdict = interpret_persona_judge_decision(bad_answers, min_score=70, trace_id="tr_bad")
        assert verdict.allow is False
        assert verdict.decision == "drop"
        assert verdict.score == 0
        assert verdict.source == "decision_fail_closed"
        assert verdict.trace_id == "tr_bad"


# ===========================================================================
# 2. PersonaJudge Decision-First Path, Fail-Closed, Regex Pre-Guards, Fallback
# ===========================================================================


@pytest.mark.asyncio
async def test_persona_judge_decision_path_preguards_and_fail_closed_matrix(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()

    llm_stub = _StubLLMClient()
    dec_stub = _StubDecisionClient(
        handler=lambda call, _n: _passing_decision_answers(quality_noul=0.84)
    )
    judge = PersonaJudge(
        llm_client=llm_stub,
        settings=settings,
        decision_client=dec_stub,
        timeout_seconds=2.0,
    )

    # (a) 0ms pre-guards fire BEFORE touching decision_client or llm_client
    v_claim = await judge.evaluate(
        character_id="char_alpha",
        character_name="林汐",
        draft="我刚买了奶茶，给你留了一杯！",
        has_execution_receipt=False,
    )
    assert v_claim.allow is False and v_claim.source == "unverified_claim_rule"

    v_remote = await judge.evaluate(
        character_id="char_alpha",
        character_name="林汐",
        draft="外面下雪了，你那边冷不冷呀？",
    )
    assert v_remote.allow is False and v_remote.source == "remote_location_rule"
    assert len(dec_stub.decide_calls) == 0
    assert len(llm_stub.calls) == 0

    # (b) Normal draft routes to decision_default (5 questions, task="persona_judge", character_id) with 0 text LLM calls
    v_ok = await judge.evaluate(
        character_id="char_alpha",
        character_name="林汐",
        draft="窗外起风了，屋里记得添件外套呀。",
        intent="care",
        local_time_text="2026-12-21 15:00",
        sleep_state="awake",
        current_schedule_activity="15:00 整理速写本",
        recent_proactive_messages=["[12-21 10:00] [对方已回复] 早安呀"],
    )
    assert v_ok.allow is True
    assert v_ok.score == 84
    assert v_ok.source == "decision_persona_judge"
    assert len(llm_stub.calls) == 0
    assert len(dec_stub.decide_calls) == 1
    dcall = dec_stub.decide_calls[0]
    assert dcall["purpose"] == "decision_default"
    assert dcall["task"] == "persona_judge"
    assert dcall["character_id"] == "char_alpha"
    assert set(dcall["questions"].keys()) == {
        "should_send",
        "quality_pass",
        "violates_sleep_or_schedule",
        "is_repetitive_unanswered",
        "has_unverified_or_remote_ooc",
    }
    assert "林汐" in dcall["state"]
    assert "2026-12-21 15:00" in dcall["state"]

    # (c) Works even when llm_client=None as long as decision_client has an active route
    judge_no_llm = PersonaJudge(llm_client=None, settings=settings, decision_client=dec_stub)
    v_no_llm = await judge_no_llm.evaluate(
        character_id="char_alpha",
        character_name="林汐",
        draft="傍晚光线挺柔和的，忙完记得歇会儿。",
    )
    assert v_no_llm.allow is True
    assert v_no_llm.source == "decision_persona_judge"

    # (d) Fail-closed matrix: timeout, network AppError, parse error, unexpected RuntimeError
    async def _slow_handler(_call: dict[str, Any], _n: int) -> Any:
        await asyncio.sleep(0.4)
        return _passing_decision_answers()

    for label, handler in (
        ("timeout", _slow_handler),
        (
            "network_app_error",
            lambda _c, _n: AppError(
                "ERR_DECISION_NETWORK",
                "upstream reset",
                status_code=502,
                detail={"trace_id": "tr_net_err"},
            ),
        ),
        ("parse_error", lambda _c, _n: {"should_send": {"choice": "send"}}),
        ("runtime_error", lambda _c, _n: RuntimeError("unexpected decision boom")),
    ):
        err_dc = _StubDecisionClient(handler=handler)
        err_judge = PersonaJudge(
            llm_client=llm_stub,
            settings=settings,
            decision_client=err_dc,
            timeout_seconds=0.06 if label == "timeout" else 1.0,
        )
        verdict = await err_judge.evaluate(
            character_id="char_alpha",
            character_name="林汐",
            draft="晚风好舒服呀，要一起散步吗？",
        )
        assert verdict.allow is False, f"{label} must fail-closed"
        assert verdict.decision == "drop"
        assert verdict.source == "decision_fail_closed"
        assert err_judge.health_stats["consecutive_failures"] == 1
        assert len(llm_stub.calls) == 0, f"{label} must fail-closed, NOT fall back to text LLM"


@pytest.mark.asyncio
async def test_persona_judge_seamless_fallback_to_text_llm_and_legacy_mock_compat(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()

    # Case 1: resolve_decision_route returns None -> seamless fallback to text LLM with default max_tokens=256
    llm1 = _StubLLMClient()
    dc_none = _StubDecisionClient(route=None)
    # Force explicit None route
    dc_none._route = None
    j1 = PersonaJudge(llm_client=llm1, settings=settings, decision_client=dc_none)
    v1 = await j1.evaluate(
        character_id="char_alpha",
        character_name="林汐",
        draft="今天云很好看呀。",
    )
    assert v1.allow is True
    assert v1.source == "persona_judge"
    assert len(llm1.calls) == 1
    assert llm1.calls[0]["purpose"] == "persona_judge"
    assert llm1.calls[0]["params"]["max_tokens"] == 256
    assert llm1.calls[0]["params"]["disable_thinking"] is True
    assert len(dc_none.decide_calls) == 0

    # Case 2: resolve_decision_route raises ERR_DECISION_ROUTE_UNCONFIGURED -> seamless fallback
    llm2 = _StubLLMClient()
    dc_unconf = _StubDecisionClient(
        route=AppError("ERR_DECISION_ROUTE_UNCONFIGURED", "未配置默认决策模型", status_code=400)
    )
    j2 = PersonaJudge(llm_client=llm2, settings=settings, decision_client=dc_unconf)
    v2 = await j2.evaluate(
        character_id="char_alpha",
        character_name="林汐",
        draft="下午茶时间到啦。",
    )
    assert v2.allow is True
    assert v2.source == "persona_judge"
    assert len(llm2.calls) == 1

    # Case 3: Minimal duck-typed mock exposing only decide(purpose, state, questions) -> works!
    llm3 = _StubLLMClient()
    minimal_dc = _MinimalLegacyDecisionStub(
        lambda _p, _s, _q: {"answers": _passing_decision_answers(quality_noul=0.91), "trace_id": "tr_min"}
    )
    j3 = PersonaJudge(llm_client=llm3, settings=settings, decision_client=minimal_dc)
    v3 = await j3.evaluate(
        character_id="char_alpha",
        character_name="林汐",
        draft="晚上想一起看老电影吗？",
    )
    assert v3.allow is True
    assert v3.score == 91
    assert v3.source == "decision_persona_judge"
    assert v3.trace_id == "tr_min"
    assert len(minimal_dc.calls) == 1
    assert len(llm3.calls) == 0

    # Case 4: Minimal mock raising ERR_DECISION_ROUTE_UNCONFIGURED inside decide() -> seamless fallback!
    llm4 = _StubLLMClient()
    minimal_unconf = _MinimalLegacyDecisionStub(
        lambda _p, _s, _q: AppError("ERR_DECISION_ROUTE_UNCONFIGURED", "unconfigured", status_code=400)
    )
    j4 = PersonaJudge(llm_client=llm4, settings=settings, decision_client=minimal_unconf)
    v4 = await j4.evaluate(
        character_id="char_alpha",
        character_name="林汐",
        draft="记得喝点热水哦。",
    )
    assert v4.allow is True
    assert v4.source == "persona_judge"
    assert len(llm4.calls) == 1


# ===========================================================================
# 3. ProactiveEngine Gate 8a Remote-Location Promotion & Decision DI
# ===========================================================================


@pytest.mark.asyncio
async def test_proactive_engine_gate8a_remote_location_skips_db_reservation_and_context_sql(
    tmp_path: Path,
) -> None:
    """Remote-location drafts are intercepted at Gate 8a (0ms) before DB pending reservation & 6 context queries."""
    dec_stub = _StubDecisionClient(
        handler=lambda _c, _n: _passing_decision_answers(quality_noul=0.90)
    )
    env = await _init_proactive_env(tmp_path, decision_client=dec_stub)
    engine: ProactiveEngine = env["engine"]
    db: Database = env["db"]
    stub_llm: _StubLLMClient = env["stub_llm"]

    try:
        assert engine.persona_judge.decision_client is dec_stub

        context_sql_calls = 0
        orig_load_wo = engine._load_weather_and_outfit

        async def _spy_load_wo(*args: Any, **kwargs: Any) -> tuple[str, str]:
            nonlocal context_sql_calls
            context_sql_calls += 1
            return await orig_load_wo(*args, **kwargs)

        engine._load_weather_and_outfit = _spy_load_wo  # type: ignore[method-assign]

        t_1500 = datetime(2026, 12, 21, 15, 0, tzinfo=SH_TZ)
        res_remote = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_alpha",
                intent="care",
                draft="窗外下雪了，你那边冷不冷呀？",
                dedupe_key="remote_gate8a_test_1",
            ),
            now=t_1500,
        )
        assert res_remote.allowed is False
        assert res_remote.action == "blocked"
        assert res_remote.gate == "remote_location_mismatch"
        assert res_remote.reason == "remote_location_mismatch"
        assert res_remote.verdict is not None
        assert res_remote.verdict.source == "remote_location_rule"
        assert res_remote.verdict.score == 15
        assert context_sql_calls == 0, "Gate 8a must intercept BEFORE loading weather/outfit/context SQL"
        assert len(dec_stub.decide_calls) == 0
        assert len(stub_llm.calls) == 0
        pending_cnt = int(
            (await db.fetchone("SELECT COUNT(*) AS cnt FROM proactive_records WHERE status = 'pending'"))["cnt"]
        )
        assert pending_cnt == 0

        # Positive control: clean local draft passes through ProactiveEngine -> DecisionClient (0 text LLM calls!)
        res_ok = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_alpha",
                intent="care",
                draft="外面飘雪了，屋里挺冷的记得多穿点呀。",
                dedupe_key="local_decision_ok_1",
            ),
            now=t_1500,
        )
        assert res_ok.allowed is True
        assert res_ok.action == "sent"
        assert res_ok.verdict is not None
        assert res_ok.verdict.source == "decision_persona_judge"
        assert context_sql_calls == 1
        assert len(dec_stub.decide_calls) == 1
        assert len(stub_llm.calls) == 0
    finally:
        await _close_env(env)


# ===========================================================================
# 4. BackgroundLifeScheduler Wave 1 Fixes (precheck no-retry + disable_thinking)
# ===========================================================================


@pytest.mark.asyncio
async def test_background_life_precheck_blocked_does_not_spam_judged_drop_or_poison_cooldown(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Wave 1 fix L2046-2070 & L1374-1378:
    1) During quiet_hours, repeated run_tick calls write ZERO judged_drop rows and never re-call evaluate_opportunity(draft='');
    2) Boundary cooldown race cannot poison 6h judged_drop_cooldown;
    3) _draft_proactive_message passes disable_thinking=True.
    """
    env = await _init_proactive_env(
        tmp_path,
        llm_handler=lambda call, _n: (
            {"decision": "send", "score": 89, "reason": "自然贴切"}
            if call["purpose"] == "persona_judge"
            else "下午阳光挺舒服的，忙完记得歇会儿呀。"
        ),
        proactive_cfg={
            "enabled": True,
            "quiet_start": "23:30",
            "quiet_end": "08:00",
            "cooldown_minutes": 10,
            "base_interval_minutes": 30,
        },
    )
    db: Database = env["db"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]
    engine: ProactiveEngine = env["engine"]
    stub_llm: _StubLLMClient = env["stub_llm"]

    try:
        # Seed 24h awake slots so quiet_hours (not character_asleep) is the active precheck gate at 01:00
        now_iso = utc_now_iso()
        for hour in range(24):
            await db.execute_write(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES ('char_alpha', ?, ?, 0, 60, 'home_living', '画画整理画册', '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                """,
                (BASE_DATE, hour, now_iso),
            )

        # Seed last user interaction 10 hours before 01:00 to produce an idle_care candidate
        t_0100 = datetime(2026, 12, 21, 1, 0, tzinfo=SH_TZ)
        async with db.write_transaction() as conn:
            seq = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json,
                  is_proactive, recalled_at, created_at
                )
                VALUES (?, 'phone', 'phone:dm:char_alpha', NULL, 'user', 'user', '["char_alpha"]', '回头聊', '[]', 0, NULL, ?)
                """,
                (seq, _utc_iso(t_0100 - timedelta(hours=10))),
            )

        eval_calls = 0
        orig_eval = engine.evaluate_opportunity

        async def _spy_eval(*args: Any, **kwargs: Any) -> Any:
            nonlocal eval_calls
            eval_calls += 1
            return await orig_eval(*args, **kwargs)

        engine.evaluate_opportunity = _spy_eval  # type: ignore[method-assign]

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            tick_1 = await scheduler.run_tick(now=t_0100)
            tick_2 = await scheduler.run_tick(now=t_0100 + timedelta(minutes=30))

        assert tick_1["proactive_sent"] == 0
        assert tick_2["proactive_sent"] == 0
        assert len(tick_1["proactive"]) == 1 and tick_1["proactive"][0]["gate"] == "quiet_hours"
        assert tick_1["proactive"][0]["record_id"] is not None
        assert len(tick_2["proactive"]) == 1 and tick_2["proactive"][0]["gate"] == "quiet_hours"
        assert tick_2["proactive"][0]["record_id"] is not None
        assert eval_calls == 2, "Precheck-blocked opportunity must invoke evaluate_opportunity(draft='') for audit & self-heal"
        assert len(stub_llm.calls) == 0
        audit_rows = await db.fetchall(
            "SELECT id, status, error_text, judge_result_json FROM proactive_records ORDER BY id ASC"
        )
        assert len(audit_rows) == 2
        for row in audit_rows:
            assert row["status"] == "judged_drop"
            assert row["error_text"] == "quiet_hours"
            assert json.loads(row["judge_result_json"])["gate"] == "quiet_hours"
        assert any("recording audit via evaluate_opportunity" in rec.message for rec in caplog.records)

        # Boundary cooldown race: if draft="" passes all pre-gates (e.g. 1ms after quiet_hours/cooldown clears),
        # evaluate_opportunity skips cleanly with gate="empty_precheck_draft" and NEVER poisons 6h judged_drop_cooldown.
        t_1000 = datetime(2026, 12, 21, 10, 0, tzinfo=SH_TZ)
        race_dedupe = build_dedupe_key("idle_care", "char_alpha", local_date=BASE_DATE)
        race_res = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_alpha",
                intent="care",
                draft="   ",
                dedupe_key=race_dedupe,
                event_source="idle_care",
            ),
            now=t_1000,
        )
        assert race_res.allowed is False
        assert race_res.action == "blocked"
        assert race_res.gate == "empty_precheck_draft"
        assert race_res.reason == "empty_precheck_draft"
        assert race_res.record_id is None
        assert len(stub_llm.calls) == 0
        assert int((await db.fetchone("SELECT COUNT(*) AS cnt FROM proactive_records"))["cnt"]) == 2

        # Next tick outside quiet_hours (10:00) on the exact same dedupe_key succeeds cleanly (0 cooldown poison)
        # and _draft_proactive_message passes disable_thinking=True
        tick_ok = await scheduler.run_tick(now=t_1000)
        assert tick_ok["proactive_sent"] == 1
        assert eval_calls == 4  # 2 quiet_hours audits + 1 direct race call + 1 10:00 real send
        draft_call = next(c for c in stub_llm.calls if c["purpose"] == "utility_default")
        assert draft_call["params"].get("disable_thinking") is True
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_persona_judge_real_decision_client_decision_default_wire_and_trace(
    tmp_path: Path,
) -> None:
    """[STUB: HTTP upstream] Real DecisionClient + WireInspector + SQLite v15 `decision_default` integration:
    - Configures `decision_default` with `decision_gemini` -> PersonaJudge sends real 5-question wire body,
      persists trace with purpose='decision_default', character_id='char_alpha', task='persona_judge', and 0 LLM calls.
    - Clears `decision_default` -> seamlessly falls back to text LLM with default safety max_tokens=256.
    """
    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector

    env = await _init_proactive_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    stub_llm: _StubLLMClient = env["stub_llm"]
    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)

    seen_wire_requests: list[tuple[str, dict[str, Any]]] = []

    async def _mock_http(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_wire_requests.append((str(request.url), body))
        assert request.headers.get("x-goog-api-key") == "sk-dec-default-test"
        assert "input" in body and "questions" in body
        assert set(body["questions"].keys()) == {
            "should_send",
            "quality_pass",
            "violates_sleep_or_schedule",
            "is_repetitive_unanswered",
            "has_unverified_or_remote_ooc",
        }
        return httpx.Response(
            200,
            json={
                "answers": {
                    "should_send": {"choice": "send", "probabilities": {"send": 0.91, "drop": 0.09}},
                    "quality_pass": {"noul": 0.88},
                    "violates_sleep_or_schedule": {"noul": 0.04},
                    "is_repetitive_unanswered": {"noul": 0.07},
                    "has_unverified_or_remote_ooc": {"noul": 0.03},
                },
                "usage": {"initialInputTokens": 120, "totalInputTokens": 135},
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
                VALUES ('prov_dec_def', 'Decision Default Gem', 'decision_gemini', 'http://dec-default.test/v1beta', ?, 0, '["gemini-decision-2"]', 1, ?, ?)
                """,
                (secrets.encrypt("sk-dec-default-test"), now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO model_routes
                  (purpose, provider_id, model_id, params_json, updated_at)
                VALUES ('decision_default', 'prov_dec_def', 'gemini-decision-2', '{}', ?)
                """,
                (now_iso,),
            )

        decision_client = DecisionClient(
            db=db,
            settings=settings,
            secrets=secrets,
            wire_inspector=wire,
            http_client=http_client,
        )
        judge = PersonaJudge(
            llm_client=stub_llm,
            settings=settings,
            decision_client=decision_client,
        )

        # 1. Decision path active via real DecisionClient + `decision_default`
        verdict_dec = await judge.evaluate(
            character_id="char_alpha",
            character_name="阿青",
            draft="外面刚停雨，空气凉丝丝的，你那边忙完了吗？",
            intent="care",
        )
        assert verdict_dec.allow is True
        assert verdict_dec.score == 88
        assert verdict_dec.source == "decision_persona_judge"
        assert verdict_dec.trace_id is not None
        assert len(seen_wire_requests) == 1
        assert seen_wire_requests[0][0] == "http://dec-default.test/v1beta/decisions"
        assert len(stub_llm.calls) == 0

        trace = await wire.get_trace(verdict_dec.trace_id)
        assert trace is not None
        assert trace["purpose"] == "decision_default"
        assert trace["character_id"] == "char_alpha"
        assert trace["status"] == "ok"
        assert trace["manifest"]["task"] == "persona_judge"

        # 2. Unconfigure `decision_default` -> seamlessly falls back to text LLM with default max_tokens=256
        await db.execute_write(
            "UPDATE model_routes SET provider_id = NULL, model_id = NULL WHERE purpose IN ('decision_default', 'air_judge_a', 'air_judge_b')"
        )
        verdict_fb = await judge.evaluate(
            character_id="char_alpha",
            character_name="阿青",
            draft="今晚风很舒服。",
            intent="life",
        )
        assert verdict_fb.allow is True
        assert verdict_fb.source == "persona_judge"
        assert len(seen_wire_requests) == 1
        assert len(stub_llm.calls) == 1
        assert stub_llm.calls[0]["params"]["max_tokens"] == 256
    finally:
        await http_client.aclose()
        await _close_env(env)


@pytest.mark.asyncio
async def test_persona_judge_route_resolution_unexpected_errors_fail_closed_vs_disabled_fallback(
    tmp_path: Path,
) -> None:
    """[P1-4] Unexpected route-resolution / DB errors MUST fail-closed (never fall back to text LLM),
    while explicit unconfigured or disabled routes still fall back cleanly to text persona_judge.
    """
    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector

    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()

    # 1. resolve_decision_route raises sqlite3.OperationalError -> strict decision_fail_closed, 0 text LLM calls
    llm_db_err = _StubLLMClient()
    dc_db_err = _StubDecisionClient(route=sqlite3.OperationalError("database is locked"))
    judge_db_err = PersonaJudge(llm_client=llm_db_err, settings=settings, decision_client=dc_db_err)
    v_db = await judge_db_err.evaluate(
        character_id="char_alpha",
        character_name="林汐",
        draft="傍晚光线挺柔和的，记得休息呀。",
    )
    assert v_db.allow is False
    assert v_db.decision == "drop"
    assert v_db.score == 0
    assert v_db.source == "decision_fail_closed"
    assert "OperationalError" in v_db.reason
    assert judge_db_err.health_stats["consecutive_failures"] == 1
    assert len(llm_db_err.calls) == 0
    assert len(dc_db_err.decide_calls) == 0

    # 2. resolve_decision_route raises non-unconfigured AppError -> strict decision_fail_closed, 0 text LLM calls
    llm_app_err = _StubLLMClient()
    dc_app_err = _StubDecisionClient(
        route=AppError(
            "ERR_PROVIDER_SECRET_CORRUPTED",
            "无法解密决策供应商密钥",
            status_code=500,
            detail={"trace_id": "tr_route_secret_err"},
        )
    )
    judge_app_err = PersonaJudge(llm_client=llm_app_err, settings=settings, decision_client=dc_app_err)
    v_app = await judge_app_err.evaluate(
        character_id="char_alpha",
        character_name="林汐",
        draft="窗外微风很舒服。",
    )
    assert v_app.allow is False
    assert v_app.decision == "drop"
    assert v_app.score == 0
    assert v_app.source == "decision_fail_closed"
    assert v_app.trace_id == "tr_route_secret_err"
    assert "ERR_PROVIDER_SECRET_CORRUPTED" in v_app.reason
    assert judge_app_err.health_stats["consecutive_failures"] == 1
    assert len(llm_app_err.calls) == 0

    # 3. has_active_decision_route-only client raising sqlite3.OperationalError -> strict decision_fail_closed
    class _HasOnlyDecisionClient:
        def __init__(self, outcome: bool | Exception) -> None:
            self._outcome = outcome

        async def has_active_decision_route(self, _purpose: str = "decision_default") -> bool:
            if isinstance(self._outcome, Exception):
                raise self._outcome
            return self._outcome

        async def decide(self, **_kwargs: Any) -> Any:
            raise AssertionError("decide() must not be called when route check fails or returns False")

    llm_has_err = _StubLLMClient()
    judge_has_err = PersonaJudge(
        llm_client=llm_has_err,
        settings=settings,
        decision_client=_HasOnlyDecisionClient(sqlite3.OperationalError("disk I/O error")),
    )
    v_has_err = await judge_has_err.evaluate(
        character_id="char_alpha",
        character_name="林汐",
        draft="今天忙完记得早点歇会儿。",
    )
    assert v_has_err.allow is False
    assert v_has_err.decision == "drop"
    assert v_has_err.score == 0
    assert v_has_err.source == "decision_fail_closed"
    assert len(llm_has_err.calls) == 0

    # 4. Reverse controls: explicit disabled route / disabled provider / has_active=False -> fall back to text LLM
    for label, dc_disabled in (
        ("route_enabled_false", _StubDecisionClient(route={"purpose": "decision_default", "enabled": False})),
        ("route_enabled_zero", _StubDecisionClient(route={"purpose": "decision_default", "enabled": 0})),
        (
            "provider_enabled_false",
            _StubDecisionClient(
                route={"purpose": "decision_default", "provider": {"id": "p1", "enabled": False}}
            ),
        ),
        ("has_active_false", _HasOnlyDecisionClient(False)),
        (
            "has_active_unconfigured_app_error",
            _HasOnlyDecisionClient(AppError("ERR_DECISION_ROUTE_UNCONFIGURED", "unconfigured", status_code=400)),
        ),
    ):
        llm_fb = _StubLLMClient()
        j_fb = PersonaJudge(llm_client=llm_fb, settings=settings, decision_client=dc_disabled)
        v_fb = await j_fb.evaluate(
            character_id="char_alpha",
            character_name="林汐",
            draft="今天云很好看呀。",
        )
        assert v_fb.allow is True, f"{label} should fall back to text persona_judge"
        assert v_fb.source == "persona_judge"
        assert len(llm_fb.calls) == 1

    # 5. Real DecisionClient integration: SQLite OperationalError during resolve_decision_route fails closed
    env = await _init_proactive_env(tmp_path / "real_dc_db_err")
    db: Database = env["db"]
    wire = WireInspector(db=db, settings=env["settings"])
    real_dc = DecisionClient(
        db=db,
        settings=env["settings"],
        secrets=env["secrets"],
        wire_inspector=wire,
        http_client=env["http_client"],
    )
    orig_fetchone = db.fetchone

    async def _locked_fetchone(*_args: Any, **_kwargs: Any) -> Any:
        raise sqlite3.OperationalError("database is locked")

    try:
        db.fetchone = _locked_fetchone  # type: ignore[method-assign]
        llm_real_err = _StubLLMClient()
        real_judge = PersonaJudge(
            llm_client=llm_real_err,
            settings=env["settings"],
            decision_client=real_dc,
        )
        v_real = await real_judge.evaluate(
            character_id="char_alpha",
            character_name="林汐",
            draft="晚风好舒服呀。",
        )
        assert v_real.allow is False
        assert v_real.decision == "drop"
        assert v_real.score == 0
        assert v_real.source == "decision_fail_closed"
        assert len(llm_real_err.calls) == 0
    finally:
        db.fetchone = orig_fetchone  # type: ignore[method-assign]
        await _close_env(env)
