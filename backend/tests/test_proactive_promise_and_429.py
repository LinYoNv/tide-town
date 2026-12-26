"""Tests for upstream 429 judged_drop cooldown immunity and first-class `user_promise` channel.

Covers:
1. Task A: Upstream transient fail-closed judge errors (`decision_fail_closed`,
   `fail_closed_parse`, `fail_closed_error`, `fail_closed_timeout`, `fail_closed_upstream`)
   NEVER poison 6h `dedupe_key` cooldown or daily 6/6 `judged_drop_cooldown` cap, while
   real quality/persona/hard-rule rejections STILL trigger both cooldowns.
2. Task B: First-class `user_promise` fulfillment channel:
   - Exempts 6 idle-chitchat anti-spam gates (`quiet_hours`, `recent_chat_cooldown`,
     `judged_drop_cooldown`, `daily_quota`, `unanswered_circuit_breaker`, `backoff_pacing`);
   - Strictly enforces safety gates (`global_switch`, `character_switch`, `user_rest_silence`,
     `character_busy`, `character_asleep`/`character_drowsy`, `same_room_as_user`, `dedupe`);
   - Does NOT consume or pollute normal proactive quota / unanswered stats / daily drop cap /
     pending cancellation on user arrival, while remaining visible in `recent_proactive_summaries`;
   - Gracefully degrades Stage 8 PersonaJudge ONLY on `_UPSTREAM_FAIL_CLOSED_SOURCES` (with
     WARNING log and `source="user_promise_upstream_degraded"`), while still enforcing 0ms
     `remote_location_mismatch` / `unverified_self_claim` and real quality/OOC rejections.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.proactive.dispatcher import (
    USER_REST_SILENCE_KEY,
    PushDispatcher,
    save_proactive_config,
)
from app.proactive.engine import (
    NON_QUOTA_PROACTIVE_INTENTS_SQL,
    STALE_PENDING_PROACTIVE_SECONDS,
    _ACTIVE_RESERVATION_NONCES,
    _UPSTREAM_FAIL_CLOSED_SOURCES,
    _USER_PROMISE_DEGRADABLE_SOURCES,
    ProactiveEngine,
    ProactiveOpportunity,
    _effective_proactive_intent,
    _has_explicit_drop_signal,
    _is_judged_drop_cooldown_trigger,
    _is_user_promise_opp,
)
from app.proactive.persona_judge import (
    PersonaJudge,
    PersonaJudgeVerdict,
    _parse_judge_payload,
    interpret_persona_judge_decision,
)
from app.realtime.ws_hub import WSHub

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "PromiseTestPassword!2026"


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class _StubLLMClient:
    """Deterministic stub for text PersonaJudge fallback."""

    def __init__(
        self,
        *,
        handler: Callable[[dict[str, Any], int], str] | None = None,
        response_text: str | None = None,
        delay_seconds: float = 0.0,
        exc: Exception | None = None,
        on_call: asyncio.Event | None = None,
        release_event: asyncio.Event | None = None,
    ) -> None:
        self.handler = handler
        self.response_text = response_text
        self.delay_seconds = delay_seconds
        self.exc = exc
        self.on_call = on_call
        self.release_event = release_event
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
                "params": params,
            }
        )
        if self.on_call is not None:
            self.on_call.set()
        if self.release_event is not None:
            await asyncio.wait_for(self.release_event.wait(), timeout=5.0)
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.exc is not None:
            raise self.exc
        content = (
            self.handler(self.calls[-1], len(self.calls))
            if self.handler is not None
            else (self.response_text if self.response_text is not None else "")
        )
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"trace_llm_{len(self.calls)}",
            provider_id="prov_test",
            model_id="test-judge-v1",
            latency_ms=10,
        )


class _StubDecisionClient:
    """Deterministic stub for DecisionClient.decide(purpose='decision_default', ...)."""

    def __init__(
        self,
        *,
        handler: Callable[[dict[str, Any], int], dict[str, Any]] | None = None,
        route_active: bool = True,
    ) -> None:
        self.handler = handler
        self.route_active = route_active
        self.calls: list[dict[str, Any]] = []

    async def resolve_decision_route(self, purpose: str = "decision_default") -> dict[str, Any] | None:
        if not self.route_active:
            return None
        return {"purpose": purpose, "enabled": True, "provider": {"enabled": True}}

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        task: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        call = {
            "purpose": purpose,
            "state": state,
            "questions": questions,
            "manifest": manifest,
            "character_id": character_id,
            "task": task,
            "timeout_s": timeout_s,
        }
        self.calls.append(call)
        if self.handler is not None:
            return self.handler(call, len(self.calls))
        return _decision_send_response(trace_id=f"trace_dec_{len(self.calls)}")


def _decision_send_response(
    *,
    quality: float = 0.88,
    trace_id: str = "trace_dec_ok",
) -> dict[str, Any]:
    return {
        "trace_id": trace_id,
        "answers": {
            "should_send": {"choice": "send", "probabilities": {"send": 0.92, "drop": 0.08}},
            "quality_pass": {"noul": quality},
            "violates_sleep_or_schedule": {"noul": 0.05},
            "is_repetitive_unanswered": {"noul": 0.05},
            "has_unverified_or_remote_ooc": {"noul": 0.05},
        },
    }


def _decision_drop_response(
    *,
    quality: float = 0.35,
    trace_id: str = "trace_dec_drop",
) -> dict[str, Any]:
    return {
        "trace_id": trace_id,
        "answers": {
            "should_send": {"choice": "drop", "probabilities": {"send": 0.15, "drop": 0.85}},
            "quality_pass": {"noul": quality},
            "violates_sleep_or_schedule": {"noul": 0.10},
            "is_repetitive_unanswered": {"noul": 0.10},
            "has_unverified_or_remote_ooc": {"noul": 0.10},
        },
    }


async def _init_env(
    tmp_path: Path,
    *,
    llm_client: _StubLLMClient | None = None,
    decision_client: _StubDecisionClient | None = None,
    proactive_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)

    now = utc_now_iso()
    for cid, name, bio, persona, room_id, sort_order in (
        (
            "char_alpha",
            "林知夏",
            "细腻体贴的烘焙师室友，守时可靠。",
            "你是林知夏，说话自然温柔，答应过的事一定会准时做到。",
            "home_char_a_bedroom",
            1,
        ),
        (
            "char_beta",
            "周明远",
            "随性可靠的书店店主，喜欢冲泡手冲咖啡。",
            "你是周明远，语气温和简练，习惯照顾身边人的节奏。",
            "cafe_window",
            2,
        ),
    ):
        await db.execute_write(
            """
            INSERT INTO characters (
              id, name, aliases_json, avatar_url, short_bio, persona_text,
              default_routine_json, tts_provider, tts_voice_id, tts_config_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES (?, ?, '[]', NULL, ?, ?, '{}', 'fish_audio', NULL, '{}', ?, 1, ?, ?)
            """,
            (cid, name, bio, persona, sort_order, now, now),
        )
        await db.execute_write(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
              mood_updated_at, sleep_state, busy_until, conditions_json,
              input_epoch, updated_at
            )
            VALUES (?, ?, '整理备忘录', 'planned', 80, 6.5, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 0, ?)
            """,
            (cid, room_id, now, now),
        )

    captured_ntfy: list[httpx.Request] = []

    def _ntfy_handler(request: httpx.Request) -> httpx.Response:
        captured_ntfy.append(request)
        return httpx.Response(200, json={"id": f"ntfy_{len(captured_ntfy)}"})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_ntfy_handler))
    ws_hub = WSHub()

    cfg_payload: dict[str, Any] = {
        "enabled": True,
        "quiet_start": "23:30",
        "quiet_end": "08:00",
        "intensity": "balanced",
        "daily_limit_per_char": 4,
        "unanswered_pause_after": 2,
        "cooldown_minutes": 10,
        "base_interval_minutes": 120,
        "persona_judge_min_score": 70,
        "ntfy_enabled": True,
        "ntfy_url": "http://127.0.0.1:8415",
        "ntfy_topic": "test_promise_topic",
        "public_base_url": "https://town.example.com",
        "ntfy_token": "tk_test_dummy_token",
        "native_apk_push_enabled": False,
        "ack_timeout_seconds": 0.15,
    }
    if proactive_cfg:
        cfg_payload.update(proactive_cfg)
    await save_proactive_config(db, secrets, cfg_payload)

    stub_llm = llm_client or _StubLLMClient(
        response_text=json.dumps({"decision": "send", "score": 88, "reason": "自然贴合"}, ensure_ascii=False)
    )
    timeline = TimelineService(db=db, settings=settings)
    judge = PersonaJudge(
        llm_client=stub_llm,
        decision_client=decision_client,
        settings=settings,
        timeout_seconds=1.0,
    )
    dispatcher = PushDispatcher(db, settings, secrets, ws_hub=ws_hub, http_client=http_client)
    engine = ProactiveEngine(
        db=db,
        settings=settings,
        secrets=secrets,
        timeline_service=timeline,
        persona_judge=judge,
        dispatcher=dispatcher,
        llm_client=stub_llm,
        decision_client=decision_client,
        ws_hub=ws_hub,
    )
    return {
        "settings": settings,
        "db": db,
        "secrets": secrets,
        "ws_hub": ws_hub,
        "http_client": http_client,
        "captured_ntfy": captured_ntfy,
        "llm": stub_llm,
        "decision": decision_client,
        "timeline": timeline,
        "judge": judge,
        "dispatcher": dispatcher,
        "engine": engine,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["http_client"].aclose()
    await env["db"].close()


async def _seed_proactive_record(
    db: Database,
    *,
    character_id: str = "char_alpha",
    intent: str = "life",
    dedupe_key: str,
    status: str = "judged_drop",
    judge_result: dict[str, Any] | str | None = None,
    error_text: str | None = None,
    created_at: datetime,
    message_id: int | None = None,
) -> int:
    iso = _utc_iso(created_at)
    judge_json = (
        json.dumps(judge_result, ensure_ascii=False)
        if isinstance(judge_result, dict)
        else judge_result
    )
    return await db.execute_write(
        """
        INSERT INTO proactive_records (
          character_id, intent, dedupe_key, status,
          judge_result_json, message_id, delivery_channel,
          fallback_used, error_text, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, NULL, 0, ?, ?, ?)
        """,
        (character_id, intent, dedupe_key, status, judge_json, message_id, error_text, iso, iso),
    )


# ===========================================================================
# 1. Pure Unit Tests: _is_judged_drop_cooldown_trigger & _is_user_promise_opp
# ===========================================================================


def test_is_judged_drop_cooldown_trigger_boundary_matrix() -> None:
    # All 6 upstream/parse fail-closed sources MUST NOT trigger cooldown
    expected_upstream_sources = {
        "decision_fail_closed",
        "decision_fail_closed_parse",
        "fail_closed_parse",
        "fail_closed_error",
        "fail_closed_timeout",
        "fail_closed_upstream",
    }
    assert expected_upstream_sources == set(_UPSTREAM_FAIL_CLOSED_SOURCES)
    assert {"decision_fail_closed", "fail_closed_timeout", "fail_closed_upstream", "fail_closed_error"} == set(
        _USER_PROMISE_DEGRADABLE_SOURCES
    )
    assert "fail_closed_parse" not in _USER_PROMISE_DEGRADABLE_SOURCES
    assert "decision_fail_closed_parse" not in _USER_PROMISE_DEGRADABLE_SOURCES
    for src in sorted(expected_upstream_sources):
        row = {
            "error_text": f"fail_closed: upstream error ({src})",
            "judge_result_json": json.dumps(
                {"allow": False, "decision": "drop", "score": 0, "reason": "HTTP 429", "source": src},
                ensure_ascii=False,
            ),
        }
        assert _is_judged_drop_cooldown_trigger(row) is False, f"{src} must not trigger cooldown"

    # Real quality / persona / hard-rule rejections MUST STILL trigger cooldown
    for real_src in (
        "fail_closed_score",
        "persona_judge_drop",
        "decision_persona_judge_drop",
        "pre_judge_self_claim",
        "pre_judge_remote_location",
        "unverified_claim_rule",
        "remote_location_rule",
        "fail_closed_empty",
    ):
        row = {
            "error_text": "quality rejection",
            "judge_result_json": json.dumps(
                {"allow": False, "decision": "drop", "score": 40, "reason": "OOC", "source": real_src},
                ensure_ascii=False,
            ),
        }
        assert _is_judged_drop_cooldown_trigger(row) is True, f"{real_src} must still trigger cooldown"

    # Bare/manual fixtures without metadata MUST still return True conservatively
    for bare_row in (
        {"error_text": "manual drop", "judge_result_json": None},
        {"error_text": "", "judge_result_json": ""},
        {"error_text": "bad", "judge_result_json": "not-json"},
        {"error_text": "bad", "judge_result_json": "[]"},
    ):
        assert _is_judged_drop_cooldown_trigger(bare_row) is True

    # Transient non-judge gate & user cancellation still return False
    assert _is_judged_drop_cooldown_trigger(
        {"error_text": "cancelled_by_user_message", "judge_result_json": None}
    ) is False
    assert _is_judged_drop_cooldown_trigger(
        {
            "error_text": "quiet_hours",
            "judge_result_json": json.dumps({"gate": "quiet_hours", "source": "gate:quiet_hours"}),
        }
    ) is False


def test_is_user_promise_opp_detection() -> None:
    assert _is_user_promise_opp(
        ProactiveOpportunity(character_id="char_alpha", intent="user_promise", draft="hi", dedupe_key="k1")
    ) is True
    assert _is_user_promise_opp(
        ProactiveOpportunity(
            character_id="char_alpha", intent="custom_reminder", draft="hi", dedupe_key="k2", is_user_promise=True
        )
    ) is True
    assert _is_user_promise_opp(
        ProactiveOpportunity(character_id="char_alpha", intent="life", draft="hi", dedupe_key="k3")
    ) is False
    assert _is_user_promise_opp(
        ProactiveOpportunity(character_id="char_alpha", intent="care", draft="hi", dedupe_key="k4", is_user_promise=False)
    ) is False


# ===========================================================================
# 2. Task A: 6x Upstream 429 (`decision_fail_closed`) NEVER Locks Out Whole Day
# ===========================================================================


@pytest.mark.asyncio
async def test_six_upstream_429_decision_fail_closed_never_triggers_cooldown_or_daily_cap(
    tmp_path: Path,
) -> None:
    """[STUB: DecisionClient] 6x HTTP 429 decision_fail_closed records MUST NOT trigger 6h dedupe_key
    cooldown or 6/6 daily judged_drop_cooldown; once upstream recovers, both same & new keys pass."""
    upstream_healthy = {"ok": False}

    def _dec_handler(_call: dict[str, Any], idx: int) -> dict[str, Any]:
        if not upstream_healthy["ok"]:
            raise AppError(
                "ERR_LLM_UPSTREAM_COOLDOWN",
                "上游模型触发 HTTP 429 限流冷却，请稍后重试",
                status_code=429,
                detail={"trace_id": f"trace_429_{idx}"},
            )
        return _decision_send_response(trace_id=f"trace_recovered_{idx}")

    dec_stub = _StubDecisionClient(handler=_dec_handler)
    env = await _init_env(
        tmp_path,
        decision_client=dec_stub,
        proactive_cfg={"cooldown_minutes": 0, "daily_limit_per_char": 10, "unanswered_pause_after": 10},
    )
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 10, 0, tzinfo=SH_TZ)

        # Trigger 6 real `decision_fail_closed` HTTP 429 failures on the same day (1 repeated key + 5 distinct keys)
        for i in range(6):
            key = "daily_slot:char_alpha:2026-12-24:10" if i == 0 else f"daily_slot:char_alpha:2026-12-24:{10 + i}"
            res_fail = await engine.evaluate_opportunity(
                character_id="char_alpha",
                intent="schedule",
                draft=f"午后阳光挺舒服的，忙完记得歇会儿呀_{i}",
                dedupe_key=key,
                now=t0 + timedelta(minutes=i * 15),
            )
            assert res_fail.allowed is False
            assert res_fail.gate == "persona_judge"
            assert res_fail.reason == "decision_fail_closed"
            assert res_fail.verdict is not None
            assert res_fail.verdict.source == "decision_fail_closed"

        assert len(dec_stub.calls) == 6
        rows = await db.fetchall(
            "SELECT status, judge_result_json FROM proactive_records WHERE character_id = 'char_alpha'"
        )
        assert len(rows) == 6
        assert all(
            r["status"] == "judged_drop"
            and json.loads(r["judge_result_json"])["source"] == "decision_fail_closed"
            for r in rows
        )

        # Upstream recovers 10 min after the 6th 429!
        upstream_healthy["ok"] = True
        t_recover = t0 + timedelta(minutes=85)

        # 1) Exact SAME dedupe_key from the 1st 429 MUST NOT be locked by 6h dedupe_key cooldown!
        same_key = "daily_slot:char_alpha:2026-12-24:10"
        pre_same = await engine.precheck_opportunity(
            character_id="char_alpha",
            intent="schedule",
            dedupe_key=same_key,
            now=t_recover,
        )
        assert pre_same is None, f"Same dedupe_key was falsely locked after 429: {pre_same}"

        res_same = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="schedule",
            draft="午后微风挺舒服的，忙完记得垫垫肚子呀。",
            dedupe_key=same_key,
            now=t_recover,
        )
        assert res_same.allowed is True
        assert res_same.action == "sent"
        assert res_same.verdict is not None
        assert res_same.verdict.source == "decision_persona_judge"

        # 2) Brand-new dedupe_key on the same day MUST NOT be locked by 6/6 daily judged_drop cap!
        t_recover_2 = t_recover + timedelta(hours=3)
        res_new = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="晚风凉下来了，出门记得带件外套。",
            dedupe_key="daily_slot:char_alpha:2026-12-24:17",
            now=t_recover_2,
        )
        assert res_new.allowed is True
        assert res_new.action == "sent"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_text_llm_upstream_fail_closed_sources_also_do_not_trigger_cooldown(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] fail_closed_timeout / fail_closed_parse / fail_closed_error / fail_closed_upstream
    never poison 6h dedupe_key cooldown or daily 6/6 judged_drop cap."""
    env = await _init_env(
        tmp_path,
        proactive_cfg={"cooldown_minutes": 0, "daily_limit_per_char": 10, "unanswered_pause_after": 10},
    )
    try:
        db: Database = env["db"]
        engine: ProactiveEngine = env["engine"]
        t_now = datetime(2026, 12, 24, 15, 0, tzinfo=SH_TZ)

        sources = [
            "decision_fail_closed",
            "fail_closed_parse",
            "fail_closed_error",
            "fail_closed_timeout",
            "fail_closed_upstream",
            "decision_fail_closed",
        ]
        for idx, src in enumerate(sources):
            await _seed_proactive_record(
                db,
                character_id="char_alpha",
                intent="life",
                dedupe_key="shared_key_upstream_test" if idx == 0 else f"upstream_key_{idx}",
                status="judged_drop",
                judge_result={"allow": False, "decision": "drop", "score": 0, "reason": src, "source": src},
                error_text=src,
                created_at=t_now - timedelta(minutes=30 + idx * 5),
            )

        # Neither same key nor new key is blocked
        res = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="下午茶时间到啦，要不要歇五分钟？",
            dedupe_key="shared_key_upstream_test",
            now=t_now,
        )
        assert res.allowed is True
        assert res.action == "sent"
    finally:
        await _close_env(env)


# ===========================================================================
# 3. Task A Reverse Guard: 6x REAL Quality Drops STILL Trigger Cooldown & Daily Cap
# ===========================================================================


@pytest.mark.asyncio
async def test_six_real_quality_drops_still_trigger_dedupe_cooldown_and_daily_cap(
    tmp_path: Path,
) -> None:
    """[STUB: DecisionClient] Real decision_persona_judge_drop & fail_closed_score rejections MUST still
    trigger 6h dedupe_key cooldown and 6/6 daily judged_drop_cooldown cap even amidst many 429 records."""
    dec_stub = _StubDecisionClient(handler=lambda _call, idx: _decision_drop_response(trace_id=f"drop_{idx}"))
    env = await _init_env(
        tmp_path,
        decision_client=dec_stub,
        proactive_cfg={"cooldown_minutes": 0, "daily_limit_per_char": 10, "unanswered_pause_after": 10},
    )
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 9, 0, tzinfo=SH_TZ)

        # 1) Single real decision_persona_judge_drop locks its dedupe_key for 6h
        res_drop_1 = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="系统播报：今天温度适宜。",
            dedupe_key="real_drop_key_0",
            now=t0,
        )
        assert res_drop_1.allowed is False
        assert res_drop_1.gate == "persona_judge"
        assert res_drop_1.reason == "decision_persona_judge_drop"
        assert len(dec_stub.calls) == 1

        # Even if 25 upstream 429 rows land on the same dedupe_key afterwards, the real drop is still caught!
        for j in range(25):
            await _seed_proactive_record(
                db,
                character_id="char_alpha",
                intent="life",
                dedupe_key="real_drop_key_0",
                status="judged_drop",
                judge_result={
                    "allow": False,
                    "decision": "drop",
                    "score": 0,
                    "reason": "HTTP 429",
                    "source": "decision_fail_closed",
                },
                error_text="HTTP 429",
                created_at=t0 + timedelta(minutes=1 + j),
            )

        res_same_locked = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="系统播报：今天温度适宜。",
            dedupe_key="real_drop_key_0",
            now=t0 + timedelta(minutes=45),
        )
        assert res_same_locked.allowed is False
        assert res_same_locked.gate == "judged_drop_cooldown"
        assert res_same_locked.reason == "judged_drop_cooldown"
        assert res_same_locked.detail is not None
        assert res_same_locked.detail["scope"] == "dedupe_key"
        assert len(dec_stub.calls) == 1, "dedupe_key cooldown must prevent extra judge calls"

        # 2) Seed 5 more real drops today (mix of decision_persona_judge_drop, fail_closed_score, persona_judge_drop)
        #    -> total 6 real drops today -> 7th distinct key MUST hit 6/6 character_daily_limit!
        mixed_real_sources = [
            "decision_persona_judge_drop",
            "fail_closed_score",
            "persona_judge_drop",
            "fail_closed_score",
            "decision_persona_judge_drop",
        ]
        for idx, src in enumerate(mixed_real_sources, start=1):
            await _seed_proactive_record(
                db,
                character_id="char_alpha",
                intent="life",
                dedupe_key=f"real_drop_key_{idx}",
                status="judged_drop",
                judge_result={
                    "allow": False,
                    "decision": "drop",
                    "score": 52,
                    "reason": "人设不符",
                    "source": src,
                },
                error_text="人设不符",
                created_at=t0 + timedelta(minutes=50 + idx * 5),
            )

        res_daily_cap = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="全新话题也必须被 6/6 日上限拦住",
            dedupe_key="brand_new_key_7th",
            now=t0 + timedelta(hours=2),
        )
        assert res_daily_cap.allowed is False
        assert res_daily_cap.gate == "judged_drop_cooldown"
        assert res_daily_cap.reason == "judged_drop_cooldown"
        assert res_daily_cap.detail is not None
        assert res_daily_cap.detail["scope"] == "character_daily_limit"
        assert res_daily_cap.detail["daily_judged_drops"] == 6
        assert res_daily_cap.detail["daily_drop_limit"] == 6
        assert len(dec_stub.calls) == 1
    finally:
        await _close_env(env)


# ===========================================================================
# 4. Task B: `user_promise` Exempts All 6 Idle-Chitchat Gates (Normal Blocked)
# ===========================================================================


@pytest.mark.asyncio
async def test_user_promise_exempts_six_chitchat_gates_while_normal_proactive_stays_blocked(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] Verify side-by-side that all 6 chitchat gates block normal proactive messages
    but allow explicit `user_promise` reminders (both precheck_opportunity and evaluate_opportunity)."""
    env = await _init_env(
        tmp_path,
        proactive_cfg={
            "enabled": True,
            "quiet_start": "23:30",
            "quiet_end": "08:00",
            "cooldown_minutes": 10,
            "daily_limit_per_char": 2,
            "unanswered_pause_after": 2,
            "base_interval_minutes": 120,
        },
    )
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]

        # ---- Gate 1: quiet_hours (23:40 local, inside 23:30-08:00) ----
        t_quiet = datetime(2026, 12, 24, 23, 40, tzinfo=SH_TZ)
        normal_q = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="这么晚还没睡吗？",
            dedupe_key="norm_quiet_1",
            now=t_quiet,
        )
        assert normal_q.allowed is False and normal_q.gate == "quiet_hours"

        pre_prom_q = await engine.precheck_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            dedupe_key="promise_quiet_1",
            now=t_quiet,
        )
        assert pre_prom_q is None
        prom_q = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="23点40分啦，你让我这个点提醒你关窗和喝温水的。",
            dedupe_key="promise_quiet_1",
            now=t_quiet,
        )
        assert prom_q.allowed is True and prom_q.action == "sent"

        # ---- Gate 2: recent_chat_cooldown (user chatted 5 min ago, cooldown=10 min) ----
        t_chat = datetime(2026, 12, 25, 12, 0, tzinfo=SH_TZ)
        await engine.on_user_message_arrived("char_alpha", "饭好了叫我下来吃", now=t_chat)
        t_plus5 = t_chat + timedelta(minutes=5)

        normal_cool = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="刚想到一件好玩的事",
            dedupe_key="norm_cool_1",
            now=t_plus5,
        )
        assert normal_cool.allowed is False and normal_cool.gate == "recent_chat_cooldown"

        prom_cool = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="汤熬好端上桌啦，快下来吃饭吧～",
            dedupe_key="promise_cool_1",
            now=t_plus5,
        )
        assert prom_cool.allowed is True and prom_cool.action == "sent"

        # ---- Gate 3: judged_drop_cooldown (6/6 real drops today) ----
        t_day = datetime(2026, 12, 26, 15, 0, tzinfo=SH_TZ)
        for i in range(6):
            await _seed_proactive_record(
                db,
                character_id="char_alpha",
                intent="life",
                dedupe_key=f"day26_real_drop_{i}",
                status="judged_drop",
                judge_result={
                    "allow": False,
                    "decision": "drop",
                    "score": 30,
                    "reason": "OOC",
                    "source": "persona_judge_drop",
                },
                error_text="OOC",
                created_at=t_day - timedelta(minutes=60 - i * 5),
            )
        normal_jdc = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="下午好呀",
            dedupe_key="norm_jdc_1",
            now=t_day,
        )
        assert normal_jdc.allowed is False and normal_jdc.gate == "judged_drop_cooldown"

        prom_jdc = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="三点到啦，提醒你把药按时吃了哦。",
            dedupe_key="promise_jdc_1",
            now=t_day,
        )
        assert prom_jdc.allowed is True and prom_jdc.action == "sent"

        # ---- Gate 4: daily_quota (2/2 used in rolling 24h, also verifies write_transaction re-check!) ----
        t_quota = datetime(2026, 12, 27, 14, 0, tzinfo=SH_TZ)
        for i in range(2):
            await _seed_proactive_record(
                db,
                character_id="char_beta",
                intent="life",
                dedupe_key=f"beta_quota_{i}",
                status="dispatched",
                created_at=t_quota - timedelta(hours=i + 1),
            )
        normal_quota = await engine.evaluate_opportunity(
            character_id="char_beta",
            intent="life",
            draft="今天书店新到了一批书",
            dedupe_key="norm_quota_beta",
            now=t_quota,
        )
        assert normal_quota.allowed is False and normal_quota.gate == "daily_quota"

        prom_quota = await engine.evaluate_opportunity(
            character_id="char_beta",
            intent="user_promise",
            draft="你托我两点提醒你寄快递，别忘啦。",
            dedupe_key="promise_quota_beta",
            now=t_quota,
        )
        assert prom_quota.allowed is True and prom_quota.action == "sent"

        # ---- Gate 5: unanswered_circuit_breaker (2 unanswered >= pause_after=2) ----
        await save_proactive_config(db, env["secrets"], {"daily_limit_per_char": 10})
        normal_cb = await engine.evaluate_opportunity(
            character_id="char_beta",
            intent="life",
            draft="晚上来喝杯手冲吗",
            dedupe_key="norm_cb_beta",
            now=t_quota + timedelta(hours=4),
        )
        assert normal_cb.allowed is False and normal_cb.gate == "unanswered_circuit_breaker"

        prom_cb = await engine.evaluate_opportunity(
            character_id="char_beta",
            intent="user_promise",
            draft="六点啦，说好叫你准备出门的。",
            dedupe_key="promise_cb_beta",
            now=t_quota + timedelta(hours=4),
        )
        assert prom_cb.allowed is True and prom_cb.action == "sent"

        # ---- Gate 6: backoff_pacing (1 unanswered 20 min ago < 120m * 1.35) ----
        t_backoff = datetime(2026, 12, 28, 15, 0, tzinfo=SH_TZ)
        await engine.on_user_message_arrived("char_beta", "中午好", now=t_backoff - timedelta(hours=2))
        await _seed_proactive_record(
            db,
            character_id="char_beta",
            intent="life",
            dedupe_key="beta_backoff_seed",
            status="dispatched",
            created_at=t_backoff - timedelta(minutes=20),
        )
        normal_bo = await engine.evaluate_opportunity(
            character_id="char_beta",
            intent="life",
            draft="店里刚磨了豆子",
            dedupe_key="norm_bo_beta",
            now=t_backoff,
        )
        assert normal_bo.allowed is False and normal_bo.gate == "backoff_pacing"

        # Also test passing is_user_promise=True with a non-"user_promise" intent + respect_interval_pacing=True
        prom_bo = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_beta",
                intent="reminder",
                draft="三点钟了，按约定叫你起来活动下肩膀。",
                dedupe_key="promise_bo_beta",
                is_user_promise=True,
            ),
            respect_interval_pacing=True,
            now=t_backoff,
        )
        assert prom_bo.allowed is True and prom_bo.action == "sent"
    finally:
        await _close_env(env)


# ===========================================================================
# 5. Task B Safety Gates: `user_promise` STILL Respects Sleep / Same-Room / Switches / Rest-Silence / Dedupe
# ===========================================================================


@pytest.mark.asyncio
async def test_user_promise_still_enforces_all_safety_gates(tmp_path: Path) -> None:
    """[STUB: LLMClient] `user_promise` MUST still obey global/character switch, user_rest_silence,
    character_busy, character_asleep/drowsy, same_room_as_user, and 24h dedupe."""
    env = await _init_env(tmp_path)
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 15, 0, tzinfo=SH_TZ)

        # 1) Global switch off -> blocked
        await save_proactive_config(db, env["secrets"], {"enabled": False})
        r_global = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="提醒你喝水啦",
            dedupe_key="safe_global",
            now=t0,
        )
        assert r_global.allowed is False and r_global.gate == "global_switch"
        await save_proactive_config(db, env["secrets"], {"enabled": True})

        # 2) Per-character switch off -> blocked
        await save_proactive_config(db, env["secrets"], {"character_enabled": {"char_alpha": False}})
        r_char = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="提醒你喝水啦",
            dedupe_key="safe_char",
            now=t0,
        )
        assert r_char.allowed is False and r_char.gate == "character_switch"
        await save_proactive_config(db, env["secrets"], {"character_enabled": {"char_alpha": True}})

        # 3) user_rest_silence active -> blocked
        await db.set_config(
            USER_REST_SILENCE_KEY,
            {"until": _utc_iso(t0 + timedelta(hours=2)), "reason": "user_rest_dnd"},
        )
        r_rest = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="提醒你喝水啦",
            dedupe_key="safe_rest",
            now=t0,
        )
        assert r_rest.allowed is False and r_rest.gate == "user_rest_silence"
        await db.set_config(USER_REST_SILENCE_KEY, None)

        # 4) character_busy -> deferred
        await db.execute_write(
            "UPDATE character_states SET busy_until = ? WHERE character_id = 'char_alpha'",
            (_utc_iso(t0 + timedelta(minutes=30)),),
        )
        r_busy = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="提醒你喝水啦",
            dedupe_key="safe_busy",
            now=t0,
        )
        assert r_busy.allowed is False and r_busy.action == "defer" and r_busy.gate == "character_busy"
        await db.execute_write("UPDATE character_states SET busy_until = NULL WHERE character_id = 'char_alpha'")

        # 5a) character_asleep -> deferred
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = 'char_alpha'"
        )
        r_asleep = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="提醒你喝水啦",
            dedupe_key="safe_asleep",
            now=t0,
        )
        assert r_asleep.allowed is False and r_asleep.action == "defer" and r_asleep.gate == "character_asleep"

        # 5b) character_drowsy -> deferred
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'drowsy' WHERE character_id = 'char_alpha'"
        )
        r_drowsy = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="提醒你喝水啦",
            dedupe_key="safe_drowsy",
            now=t0,
        )
        assert r_drowsy.allowed is False and r_drowsy.action == "defer" and r_drowsy.gate == "character_drowsy"
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake' WHERE character_id = 'char_alpha'"
        )

        # 6) same_room_as_user -> deferred
        await db.set_config("user_room_id", "home_char_a_bedroom")
        r_same_room = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="提醒你喝水啦",
            dedupe_key="safe_same_room",
            now=t0,
        )
        assert r_same_room.allowed is False and r_same_room.action == "defer" and r_same_room.gate == "same_room_as_user"
        await db.set_config("user_room_id", "home_living")

        # 7) dedupe -> first send passes, exact same dedupe_key within 24h MUST be blocked!
        r_first = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="三点到啦，记得起来拉伸一下哦。",
            dedupe_key="promise:char_alpha:42",
            now=t0,
        )
        assert r_first.allowed is True and r_first.action == "sent"

        r_dup = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="三点到啦，记得起来拉伸一下哦。",
            dedupe_key="promise:char_alpha:42",
            now=t0 + timedelta(minutes=10),
        )
        assert r_dup.allowed is False and r_dup.gate == "dedupe" and r_dup.reason == "duplicate_dedupe_key"
    finally:
        await _close_env(env)


# ===========================================================================
# 6. Task B Quota/Stats Isolation & Summary Visibility + Pending Protection
# ===========================================================================


@pytest.mark.asyncio
async def test_user_promise_does_not_pollute_normal_quota_or_circuit_breaker_but_stays_in_summaries(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] Sent `user_promise` must NOT occupy normal daily quota, unanswered breaker,
    backoff pacing, or daily drop cap; `on_user_message_arrived` cancels in-flight pending for the
    active character (including `user_promise`) without touching other characters; and
    `recent_proactive_summaries` MUST still include fulfilled `user_promise` to prevent repetition."""
    env = await _init_env(
        tmp_path,
        proactive_cfg={
            "daily_limit_per_char": 1,
            "unanswered_pause_after": 1,
            "cooldown_minutes": 0,
            "base_interval_minutes": 120,
        },
    )
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 14, 0, tzinfo=SH_TZ)

        # Send 2 user_promise messages with no user reply
        for i in range(2):
            res_p = await engine.evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft=f"按约提醒你第 {i + 1} 件事：炖汤快好啦。",
                dedupe_key=f"promise_iso_{i}",
                now=t0 + timedelta(minutes=i * 10),
            )
            assert res_p.allowed is True and res_p.action == "sent"

        # Seed a real OOC judged_drop on intent='user_promise' with daily_drop_limit=1 -> must not eat normal budget
        await db.set_config("proactive_judged_drop_daily_limit", 1)
        await _seed_proactive_record(
            db,
            character_id="char_alpha",
            intent="user_promise",
            dedupe_key="promise_ooc_drop_1",
            status="judged_drop",
            judge_result={"allow": False, "decision": "drop", "score": 20, "reason": "OOC", "source": "persona_judge_drop"},
            error_text="OOC",
            created_at=t0 + timedelta(minutes=15),
        )

        # Unanswered proactive stats MUST ignore user_promise
        unanswered, latest_at = await engine.get_unanswered_proactive_stats_for_character(
            "char_alpha", now=t0 + timedelta(minutes=25)
        )
        assert unanswered == 0
        assert latest_at is None

        # Recent proactive summaries MUST STILL include fulfilled user_promise
        summaries = await engine.get_recent_proactive_summaries_for_character("char_alpha", tz=SH_TZ)
        assert any("炖汤快好啦" in s for s in summaries)

        # Normal proactive (daily_limit=1, unanswered_pause_after=1, daily_drop_limit=1) MUST STILL PASS!
        res_normal = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="窗外晚霞好温柔呀，你有空的时候可以抬头看看。",
            dedupe_key="normal_after_promises_1",
            now=t0 + timedelta(minutes=30),
        )
        assert res_normal.allowed is True and res_normal.action == "sent"

        # on_user_message_arrived cancels active character's pending (both 'life' and 'user_promise'),
        # while leaving another character's pending 'user_promise' untouched!
        life_pending_id = await _seed_proactive_record(
            db,
            character_id="char_alpha",
            intent="life",
            dedupe_key="life_pending_cancel",
            status="pending",
            created_at=t0 + timedelta(minutes=35),
        )
        promise_pending_id = await _seed_proactive_record(
            db,
            character_id="char_alpha",
            intent="user_promise",
            dedupe_key="promise_pending_cancel_active",
            status="pending",
            created_at=t0 + timedelta(minutes=35),
        )
        other_char_promise_id = await _seed_proactive_record(
            db,
            character_id="char_beta",
            intent="user_promise",
            dedupe_key="promise_pending_other_char_keep",
            status="pending",
            created_at=t0 + timedelta(minutes=35),
        )
        arr = await engine.on_user_message_arrived("char_alpha", "我回来啦", now=t0 + timedelta(minutes=36))
        assert life_pending_id in arr["cancelled_pending_ids"]
        assert promise_pending_id in arr["cancelled_pending_ids"]
        assert other_char_promise_id not in arr["cancelled_pending_ids"]
        p_alpha = await db.fetchone("SELECT status, error_text FROM proactive_records WHERE id = ?", (promise_pending_id,))
        assert p_alpha is not None and p_alpha["status"] == "judged_drop"
        assert p_alpha["error_text"] == "cancelled_by_user_message"
        p_beta = await db.fetchone("SELECT status FROM proactive_records WHERE id = ?", (other_char_promise_id,))
        assert p_beta is not None and p_beta["status"] == "pending"
    finally:
        await _close_env(env)


# ===========================================================================
# 7. Task B Stage 8: Anti-Flake Degradation on Upstream 429 + 0ms Guard Retention
# ===========================================================================


@pytest.mark.asyncio
async def test_user_promise_degrades_on_upstream_429_but_blocks_remote_location_and_ooc(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: DecisionClient] `user_promise` gracefully degrades on `decision_fail_closed` (HTTP 429)
    with WARNING log and `source='user_promise_upstream_degraded'`, while still blocking:
    - 0ms `remote_location_mismatch` ("你那边冷不冷")
    - 0ms `unverified_self_claim` ("我刚买了奶茶")
    - real quality/OOC judge drop (`decision_persona_judge_drop`)
    And normal proactive STILL fails closed on `decision_fail_closed`."""
    mode = {"behavior": "429"}

    def _dec_handler(_call: dict[str, Any], idx: int) -> dict[str, Any]:
        if mode["behavior"] == "429":
            raise AppError(
                "ERR_LLM_UPSTREAM_COOLDOWN",
                "上游 429 冷却中",
                status_code=429,
                detail={"trace_id": f"trace_up429_{idx}"},
            )
        if mode["behavior"] == "real_drop":
            return _decision_drop_response(quality=0.30, trace_id=f"trace_ooc_{idx}")
        return _decision_send_response(trace_id=f"trace_ok_{idx}")

    dec_stub = _StubDecisionClient(handler=_dec_handler)
    env = await _init_env(
        tmp_path,
        decision_client=dec_stub,
        proactive_cfg={"persona_judge_min_score": 70, "cooldown_minutes": 0},
    )
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ)

        # Case 1: user_promise hits decision_fail_closed (429) -> WARNING log + degraded send (score=75)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.proactive.engine"):
            res_deg = await engine.evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="六点到啦，说好叫你下楼吃晚饭的，菜都还热着呢。",
                dedupe_key="promise_deg_429_1",
                now=t0,
            )
        assert res_deg.allowed is True
        assert res_deg.action == "sent"
        assert res_deg.message_id is not None
        assert res_deg.verdict is not None
        assert res_deg.verdict.allow is True
        assert res_deg.verdict.decision == "send"
        assert res_deg.verdict.score == 75
        assert res_deg.verdict.source == "user_promise_upstream_degraded"
        assert res_deg.verdict.trace_id == "trace_up429_1"
        assert "0ms硬规则" in res_deg.verdict.reason
        assert any(
            rec.levelno == logging.WARNING and "user_promise" in rec.message and "decision_fail_closed" in rec.message
            for rec in caplog.records
        )
        # P1-08: engine.py degradation warning log MUST NOT leak raw upstream exception text or draft content
        engine_warnings = [rec for rec in caplog.records if rec.name == "app.proactive.engine"]
        assert engine_warnings
        for rec in engine_warnings:
            assert "上游 429 冷却中" not in rec.message
            assert "orig_reason=" not in rec.message
            assert "下楼吃晚饭" not in rec.message
        assert len(env["captured_ntfy"]) == 1

        rec_row = await db.fetchone(
            "SELECT status, judge_result_json, message_id FROM proactive_records WHERE id = ?",
            (res_deg.record_id,),
        )
        assert rec_row is not None
        assert rec_row["status"] == "dispatched"
        assert rec_row["message_id"] == res_deg.message_id
        persisted_judge = json.loads(rec_row["judge_result_json"])
        assert persisted_judge["source"] == "user_promise_upstream_degraded"
        assert persisted_judge["score"] == 75

        # Case 1b: Higher min_score=85 -> degraded score honors max(min_score, 75) == 85
        await save_proactive_config(db, env["secrets"], {"persona_judge_min_score": 85})
        res_deg_85 = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="八点啦，提醒你记得看直播。",
            dedupe_key="promise_deg_429_2",
            now=t0 + timedelta(hours=2),
        )
        assert res_deg_85.allowed is True
        assert res_deg_85.verdict is not None
        assert res_deg_85.verdict.score == 85
        assert res_deg_85.verdict.source == "user_promise_upstream_degraded"
        await save_proactive_config(db, env["secrets"], {"persona_judge_min_score": 70})

        # Case 2 (Reverse Guard): Normal proactive on 429 STILL fails closed (NEVER degraded!)
        res_norm_429 = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="晚风吹着好舒服呀",
            dedupe_key="norm_429_still_blocked",
            now=t0 + timedelta(minutes=5),
        )
        assert res_norm_429.allowed is False
        assert res_norm_429.gate == "persona_judge"
        assert res_norm_429.reason == "decision_fail_closed"
        assert res_norm_429.message_id is None

        # Case 3 (Reverse Guard): user_promise with remote-location weather phrasing STILL blocked at 0ms!
        calls_before_0ms = len(dec_stub.calls)
        res_remote = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="到点提醒你吃药啦，对了你那边冷不冷呀？",
            dedupe_key="promise_remote_blocked",
            now=t0 + timedelta(minutes=10),
        )
        assert res_remote.allowed is False
        assert res_remote.gate == "remote_location_mismatch"
        assert res_remote.reason == "remote_location_mismatch"
        assert res_remote.verdict is not None
        assert res_remote.verdict.source == "remote_location_rule"
        assert len(dec_stub.calls) == calls_before_0ms, "0ms guard must intercept before DecisionClient"

        # Case 4 (Reverse Guard): user_promise with unverified self-claim STILL blocked at 0ms!
        res_claim = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="到点啦！我刚买了热奶茶，快下来喝吧。",
            dedupe_key="promise_claim_blocked",
            has_execution_receipt=False,
            now=t0 + timedelta(minutes=12),
        )
        assert res_claim.allowed is False
        assert res_claim.gate == "unverified_self_claim"
        assert res_claim.reason == "unverified_self_claim"
        assert len(dec_stub.calls) == calls_before_0ms

        # Case 5 (Reverse Guard): user_promise with REAL quality/OOC judge rejection is STILL blocked!
        mode["behavior"] = "real_drop"
        res_ooc = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="系统通知：定时任务已触发。",
            dedupe_key="promise_real_ooc_blocked",
            now=t0 + timedelta(minutes=15),
        )
        assert res_ooc.allowed is False
        assert res_ooc.gate == "persona_judge"
        assert res_ooc.reason == "decision_persona_judge_drop"
        assert res_ooc.message_id is None
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_user_promise_degrades_on_text_llm_timeout_and_error_but_not_parse_error(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] When decision_default is unconfigured:
    - `fail_closed_timeout` and `fail_closed_error` degrade cleanly for `user_promise`;
    - `fail_closed_parse` MUST stay strictly fail-closed (NEVER degraded to send), while still
      not poisoning 6h judged_drop_cooldown!"""
    t0 = datetime(2026, 12, 24, 19, 0, tzinfo=SH_TZ)

    for label, stub_llm, timeout_s in (
        ("timeout", _StubLLMClient(response_text="{}", delay_seconds=0.35), 0.06),
        ("error", _StubLLMClient(exc=RuntimeError("HTTP 429 rate limited")), 1.0),
    ):
        env = await _init_env(tmp_path / f"case_{label}", llm_client=stub_llm)
        try:
            env["judge"].timeout_seconds = timeout_s
            res = await env["engine"].evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="七点到啦，提醒你收阳台衣服哦。",
                dedupe_key=f"promise_text_{label}",
                now=t0,
            )
            assert res.allowed is True, f"user_promise failed to degrade on text {label}: {res}"
            assert res.action == "sent"
            assert res.verdict is not None
            assert res.verdict.source == "user_promise_upstream_degraded"
            assert res.message_id is not None
        finally:
            await _close_env(env)

    # P0-A: `fail_closed_parse` MUST stay fail-closed (NEVER degraded to send)!
    env_parse = await _init_env(
        tmp_path / "case_parse",
        llm_client=_StubLLMClient(response_text="not valid json at all"),
    )
    try:
        res_parse = await env_parse["engine"].evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="七点到啦，提醒你收阳台衣服哦。",
            dedupe_key="promise_text_parse",
            now=t0,
        )
        assert res_parse.allowed is False
        assert res_parse.gate == "persona_judge"
        assert res_parse.reason == "fail_closed_parse"
        assert res_parse.message_id is None
    finally:
        await _close_env(env_parse)


# ===========================================================================
# 8. Audit Fixes: Pre-Stage-9 Rest-Silence, Mid-Flight Cancel, Intent Norm, 429 Storm Window
# ===========================================================================


@pytest.mark.asyncio
async def test_pre_stage9_rechecks_user_rest_silence_during_inflight_user_promise(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] If user enters DND/rest-silence (e.g. via another character's chat or config)
    while a `user_promise` is mid-PersonaJudge, Pre-Stage-9 MUST abort with gate='user_rest_silence',
    action='defer', 0 timeline writes, 0 push; and once silence clears, the SAME dedupe_key succeeds."""
    judge_entered = asyncio.Event()
    judge_release = asyncio.Event()
    slow_llm = _StubLLMClient(
        response_text='{"decision": "send", "score": 91, "reason": "自然贴合"}',
        on_call=judge_entered,
        release_event=judge_release,
    )
    env = await _init_env(tmp_path, llm_client=slow_llm)
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 21, 0, tzinfo=SH_TZ)

        eval_task = asyncio.create_task(
            engine.evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="九点啦，提醒你吃维生素哦。",
                dedupe_key="promise_race_dnd_1",
                now=t0,
            )
        )
        await asyncio.wait_for(judge_entered.wait(), timeout=5.0)

        # User says "晚安，别打扰我" to char_beta -> sets global user_rest_silence_until without
        # cancelling char_alpha's pending row via target_chars! Pre-Stage-9 MUST catch this!
        arr = await engine.on_user_message_arrived(
            "char_beta",
            "晚安我先睡了，别打扰我",
            now=t0 + timedelta(seconds=1),
        )
        assert arr["rest_silence_triggered"] is True
        assert arr["cancelled_pending_ids"] == []
        judge_release.set()

        res = await eval_task
        assert res.allowed is False
        assert res.action == "defer"
        assert res.gate == "user_rest_silence"
        assert res.reason == "user_rest_silence"
        assert res.defer_until is not None
        assert res.detail is not None and res.detail["stage"] == "pre_stage9"
        assert res.message_id is None
        assert len(env["captured_ntfy"]) == 0

        rec = await db.fetchone(
            "SELECT status, error_text, judge_result_json FROM proactive_records WHERE id = ?",
            (res.record_id,),
        )
        assert rec is not None
        assert rec["status"] == "judged_drop"
        assert rec["error_text"] == "user_rest_silence"
        judge_payload = json.loads(rec["judge_result_json"])
        assert judge_payload["source"] == "gate:user_rest_silence"
        assert judge_payload["gate"] == "user_rest_silence"
        assert judge_payload["action"] == "defer"

        tm_cnt = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"])
        assert tm_cnt == 0

        # Once rest-silence clears, the exact SAME dedupe_key succeeds cleanly (not blocked by dedupe/cooldown)!
        await db.set_config(USER_REST_SILENCE_KEY, None)
        slow_llm.on_call = None
        slow_llm.release_event = None
        res_retry = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="九点啦，提醒你吃维生素哦。",
            dedupe_key="promise_race_dnd_1",
            now=t0 + timedelta(minutes=2),
        )
        assert res_retry.allowed is True
        assert res_retry.action == "sent"
        assert len(env["captured_ntfy"]) == 1
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_inflight_user_promise_cancelled_when_user_messages_same_character(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] If user messages char_alpha while char_alpha's `user_promise` is mid-PersonaJudge,
    `on_user_message_arrived` cancels the pending record so it aborts cleanly without DM collision."""
    judge_entered = asyncio.Event()
    judge_release = asyncio.Event()
    slow_llm = _StubLLMClient(
        response_text='{"decision": "send", "score": 90, "reason": "ok"}',
        on_call=judge_entered,
        release_event=judge_release,
    )
    env = await _init_env(tmp_path, llm_client=slow_llm)
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)

        eval_task = asyncio.create_task(
            engine.evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="晚饭做好啦，快下楼吃吧～",
                dedupe_key="promise_race_user_msg_1",
                now=t0,
            )
        )
        await asyncio.wait_for(judge_entered.wait(), timeout=5.0)

        arr = await engine.on_user_message_arrived(
            "char_alpha",
            "饭好了吗？我正下楼呢",
            now=t0 + timedelta(seconds=1),
        )
        assert len(arr["cancelled_pending_ids"]) == 1
        judge_release.set()

        res = await eval_task
        assert res.allowed is False
        assert res.gate == "user_message_arrived"
        assert res.reason == "cancelled_by_user_message"
        assert res.message_id is None
        assert len(env["captured_ntfy"]) == 0
        assert int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"]) == 0
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_custom_intent_with_is_user_promise_canonicalizes_db_intent_and_preserves_quota_isolation(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] ProactiveOpportunity(intent='custom_reminder', is_user_promise=True) MUST persist
    canonical intent='user_promise' in proactive_records so normal daily_quota & unanswered breaker stay isolated."""
    env = await _init_env(
        tmp_path,
        proactive_cfg={
            "daily_limit_per_char": 1,
            "unanswered_pause_after": 1,
            "cooldown_minutes": 0,
            "base_interval_minutes": 120,
        },
    )
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 16, 0, tzinfo=SH_TZ)

        opp = ProactiveOpportunity(
            character_id="char_alpha",
            intent="custom_reminder",
            draft="四点到啦，提醒你把窗户关一下。",
            dedupe_key="custom_promise_norm_1",
            is_user_promise=True,
        )
        assert _effective_proactive_intent(opp) == "user_promise"

        res_p = await engine.evaluate_opportunity(opp, now=t0)
        assert res_p.allowed is True and res_p.action == "sent"
        row = await db.fetchone("SELECT intent, status FROM proactive_records WHERE id = ?", (res_p.record_id,))
        assert row is not None
        assert row["intent"] == "user_promise"
        assert row["status"] == "dispatched"

        # Normal proactive MUST STILL PASS (custom_reminder with is_user_promise=True did NOT consume quota/breaker!)
        unanswered, _ = await engine.get_unanswered_proactive_stats_for_character(
            "char_alpha", now=t0 + timedelta(minutes=15)
        )
        assert unanswered == 0
        res_normal = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="下午茶时间到了，记得歇会儿呀。",
            dedupe_key="normal_after_custom_promise_1",
            now=t0 + timedelta(minutes=15),
        )
        assert res_normal.allowed is True and res_normal.action == "sent"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_prolonged_429_storm_over_120_rows_cannot_evict_real_quality_drop_from_6h_window(
    tmp_path: Path,
) -> None:
    """[STUB: DecisionClient] Even if >120 upstream `decision_fail_closed` rows accumulate on the same
    dedupe_key after a real `persona_judge_drop` inside the 6h window, `_check_judged_drop_cooldown`
    still catches the real drop (`created_at >= cooldown_start` without a small LIMIT) and expires cleanly after 6h."""
    dec_stub = _StubDecisionClient()
    env = await _init_env(
        tmp_path,
        decision_client=dec_stub,
        proactive_cfg={"cooldown_minutes": 0, "daily_limit_per_char": 10, "unanswered_pause_after": 10},
    )
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 10, 0, tzinfo=SH_TZ)
        target_key = "storm_window_key_1"

        # 1) Seed 1 real quality drop at t0
        await _seed_proactive_record(
            db,
            character_id="char_alpha",
            intent="life",
            dedupe_key=target_key,
            status="judged_drop",
            judge_result={
                "allow": False,
                "decision": "drop",
                "score": 32,
                "reason": "OOC 拒发",
                "source": "decision_persona_judge_drop",
            },
            error_text="OOC 拒发",
            created_at=t0,
        )

        # 2) Seed 150 subsequent HTTP 429 `decision_fail_closed` rows on the exact same key within 2.5h
        for i in range(150):
            await _seed_proactive_record(
                db,
                character_id="char_alpha",
                intent="life",
                dedupe_key=target_key,
                status="judged_drop",
                judge_result={
                    "allow": False,
                    "decision": "drop",
                    "score": 0,
                    "reason": "HTTP 429",
                    "source": "decision_fail_closed",
                },
                error_text="HTTP 429",
                created_at=t0 + timedelta(minutes=1 + i),
            )

        # 3) At t0 + 3h (inside 6h window): real drop MUST STILL be caught (0 DecisionClient calls!)
        res_blocked = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="午后好呀",
            dedupe_key=target_key,
            now=t0 + timedelta(hours=3),
        )
        assert res_blocked.allowed is False
        assert res_blocked.gate == "judged_drop_cooldown"
        assert res_blocked.detail is not None and res_blocked.detail["scope"] == "dedupe_key"
        assert len(dec_stub.calls) == 0

        # 4) At t0 + 6h 5m (past 6h window): real drop expired, 150 recent 429s do NOT block -> PASSES!
        res_after = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="傍晚的风挺凉爽的，忙完记得歇会儿。",
            dedupe_key=target_key,
            now=t0 + timedelta(hours=6, minutes=5),
        )
        assert res_after.allowed is True
        assert res_after.action == "sent"
        assert len(dec_stub.calls) == 1
    finally:
        await _close_env(env)


# ===========================================================================
# 9. Codex P0-01 / P0-02 / P0-03(A) / P1-01 / P1-02 / P2-02 Hardening Tests
# ===========================================================================


def test_p0_03_explicit_drop_never_misclassified_as_parse_or_decision_fail_closed() -> None:
    assert "'user_promise'" in NON_QUOTA_PROACTIVE_INTENTS_SQL

    # Text judge: explicit decision="drop" with missing/malformed/out-of-range score -> persona_judge_drop
    for raw_json in (
        '{"decision": "drop", "reason": "严重 OOC"}',
        '{"decision": "drop", "score": "bad", "reason": "人设不符"}',
        '{"decision": "drop", "score": 999, "reason": "出戏"}',
        '{"decision": "drop", "score": true}',
    ):
        v = _parse_judge_payload(raw_json, min_score=70, trace_id="t_txt")
        assert v.allow is False
        assert v.decision == "drop"
        assert v.source == "persona_judge_drop"
        assert _has_explicit_drop_signal(v) is True

    # Decision judge: partial answers containing ANY explicit rejection -> decision_persona_judge_drop
    partial_drop_cases = [
        {"should_send": {"choice": "drop"}},
        {"has_unverified_or_remote_ooc": {"noul": 0.92}},
        {"violates_sleep_or_schedule": {"noul": 0.85}},
        {"is_repetitive_unanswered": {"noul": 0.88}},
        {"quality_pass": {"noul": 0.25}},
        {"should_send": {"choice": "send"}, "quality_pass": {"noul": 0.40}},
    ]
    for answers in partial_drop_cases:
        v = interpret_persona_judge_decision(answers, min_score=70, trace_id="t_dec")
        assert v.allow is False
        assert v.decision == "drop"
        assert v.source == "decision_persona_judge_drop", f"Expected real drop for {answers}, got {v}"

    # Truncated non-JSON & >400-char JSON containing drop MUST be classified as persona_judge_drop directly!
    long_reason = "很长的原因" * 120  # >400 chars
    for truncated_raw in (
        '{"decision":"drop',
        '{"decision":" drop ","score":',
        '{"decision": "drop", "reason": "截断',
        f'{{"reason": "{long_reason}", "decision": "drop"}}',
        f'{{"reason": "{long_reason}", "decision": "drop',
    ):
        broken_v = _parse_judge_payload(truncated_raw, min_score=70, trace_id="t_broken")
        assert broken_v.allow is False
        assert broken_v.source == "persona_judge_drop", f"Expected persona_judge_drop for {truncated_raw[:60]!r}"
        assert _has_explicit_drop_signal(broken_v) is True


@pytest.mark.asyncio
async def test_p0_03_user_promise_never_degrades_explicit_drop_with_missing_fields(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient / DecisionClient] Neither text drop-without-score, nor broken-JSON drop,
    nor partial decision drop can EVER be degraded to send for `user_promise`."""
    t0 = datetime(2026, 12, 24, 19, 30, tzinfo=SH_TZ)

    # 1) Text judge returns explicit drop without score + broken JSON drop
    for label, payload in (
        ("drop_no_score", '{"decision": "drop", "reason": "角色口吻严重违和"}'),
        ("drop_broken_json", '{"decision": "drop", "reason": "半截'),
    ):
        env = await _init_env(tmp_path / label, llm_client=_StubLLMClient(response_text=payload))
        try:
            res = await env["engine"].evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="到点提醒你吃药啦。",
                dedupe_key=f"promise_no_deg_{label}",
                now=t0,
            )
            assert res.allowed is False, f"{label} must never be degraded to send"
            assert res.gate == "persona_judge"
            assert res.message_id is None
        finally:
            await _close_env(env)

    # 2) Decision judge returns partial answer with ooc=0.95 (missing other keys)
    dec_stub = _StubDecisionClient(
        handler=lambda _call, _idx: {
            "trace_id": "t_partial_ooc",
            "answers": {"has_unverified_or_remote_ooc": {"noul": 0.95}},
        }
    )
    env_dec = await _init_env(tmp_path / "partial_dec", decision_client=dec_stub)
    try:
        res_dec = await env_dec["engine"].evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="到点提醒你吃药啦。",
            dedupe_key="promise_no_deg_partial_dec",
            now=t0,
        )
        assert res_dec.allowed is False
        assert res_dec.gate == "persona_judge"
        assert res_dec.reason == "decision_persona_judge_drop"
        assert res_dec.message_id is None
    finally:
        await _close_env(env_dec)


@pytest.mark.asyncio
async def test_p0_02_cancelled_and_stale_pending_reclaimed_and_dedupe_receipt_detail(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] Covers:
    1) asyncio.CancelledError mid-PersonaJudge releases uncommitted pending slot via shield (`task_cancelled`);
    2) Restarted process (`owner_token != _instance_token`) and >180s stale pending are reclaimed cleanly;
    3) Fresh active pending returns dedupe detail with `has_delivery_receipt=False`;
    4) Delivered record returns dedupe detail with `has_delivery_receipt=True` and `existing_message_id`."""
    judge_entered = asyncio.Event()
    judge_release = asyncio.Event()
    stub_llm = _StubLLMClient(
        response_text='{"decision": "send", "score": 90, "reason": "ok"}',
        on_call=judge_entered,
        release_event=judge_release,
    )
    env = await _init_env(tmp_path, llm_client=stub_llm)
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 15, 0, tzinfo=SH_TZ)

        # 1) Task cancelled mid-judge -> pending released cleanly (`task_cancelled`), retry succeeds
        task = asyncio.create_task(
            engine.evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="三点到啦，提醒你喝温水。",
                dedupe_key="promise_cancel_shield_1",
                now=t0,
            )
        )
        await asyncio.wait_for(judge_entered.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        row = await db.fetchone(
            "SELECT status, error_text, message_id FROM proactive_records WHERE dedupe_key = ?",
            ("promise_cancel_shield_1",),
        )
        assert row is not None
        assert row["status"] == "judged_drop"
        assert row["error_text"] == "task_cancelled"
        assert row["message_id"] is None

        # Retry immediately on the SAME dedupe_key succeeds (not blocked by dedupe or cooldown)
        stub_llm.on_call = None
        stub_llm.release_event = None
        res_retry = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="三点到啦，提醒你喝温水。",
            dedupe_key="promise_cancel_shield_1",
            now=t0 + timedelta(seconds=10),
        )
        assert res_retry.allowed is True and res_retry.action == "sent"
        assert res_retry.message_id is not None

        # 4) Duplicate after real delivery -> detail has has_delivery_receipt=True & existing_message_id
        res_dup_delivered = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="三点到啦，提醒你喝温水。",
            dedupe_key="promise_cancel_shield_1",
            now=t0 + timedelta(seconds=20),
        )
        assert res_dup_delivered.allowed is False
        assert res_dup_delivered.gate == "dedupe"
        assert res_dup_delivered.detail is not None
        assert res_dup_delivered.detail["existing_record_id"] == res_retry.record_id
        assert res_dup_delivered.detail["existing_status"] == "dispatched"
        assert res_dup_delivered.detail["existing_message_id"] == res_retry.message_id
        assert res_dup_delivered.detail["has_delivery_receipt"] is True

        # 2a) Orphaned pending from a previous process (`owner_token != _instance_token`, even 2s old) -> reclaimed!
        dead_id = await _seed_proactive_record(
            db,
            character_id="char_alpha",
            intent="user_promise",
            dedupe_key="promise_dead_proc_1",
            status="pending",
            judge_result={"owner_token": "dead_proc_999"},
            created_at=t0 - timedelta(seconds=2),
        )
        res_reclaimed = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="重启后也能顺利提醒你啦。",
            dedupe_key="promise_dead_proc_1",
            now=t0,
        )
        assert res_reclaimed.allowed is True and res_reclaimed.action == "sent"
        dead_row = await db.fetchone("SELECT status, error_text FROM proactive_records WHERE id = ?", (dead_id,))
        assert dead_row is not None and dead_row["status"] == "judged_drop"
        assert dead_row["error_text"] == "stale_pending_reclaimed"

        # 2b) Timed-out pending (> STALE_PENDING_PROACTIVE_SECONDS) from same instance -> reclaimed!
        stale_id = await _seed_proactive_record(
            db,
            character_id="char_alpha",
            intent="user_promise",
            dedupe_key="promise_stale_timeout_1",
            status="pending",
            judge_result={"owner_token": engine._instance_token},
            created_at=t0 - timedelta(seconds=STALE_PENDING_PROACTIVE_SECONDS + 15),
        )
        res_stale_ok = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="超时占位已回收，提醒继续送达。",
            dedupe_key="promise_stale_timeout_1",
            now=t0,
        )
        assert res_stale_ok.allowed is True and res_stale_ok.action == "sent"
        stale_row = await db.fetchone("SELECT status, error_text FROM proactive_records WHERE id = ?", (stale_id,))
        assert stale_row is not None and stale_row["status"] == "judged_drop"
        assert stale_row["error_text"] == "stale_pending_reclaimed"

        # 3) Fresh in-flight pending from THIS instance -> blocked by dedupe with has_delivery_receipt=False!
        fresh_id = await _seed_proactive_record(
            db,
            character_id="char_alpha",
            intent="user_promise",
            dedupe_key="promise_fresh_inflight_1",
            status="pending",
            judge_result={"owner_token": engine._instance_token},
            created_at=t0 - timedelta(seconds=5),
        )
        res_fresh_dup = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="正在飞的同一条提醒。",
            dedupe_key="promise_fresh_inflight_1",
            now=t0,
        )
        assert res_fresh_dup.allowed is False
        assert res_fresh_dup.gate == "dedupe"
        assert res_fresh_dup.detail is not None
        assert res_fresh_dup.detail["existing_record_id"] == fresh_id
        assert res_fresh_dup.detail["existing_status"] == "pending"
        assert res_fresh_dup.detail["existing_message_id"] is None
        assert res_fresh_dup.detail["has_delivery_receipt"] is False
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_p1_02_judge_drop_never_overwrites_concurrent_user_message_cancellation(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] If user speaks mid-judge AND PersonaJudge also drops, `_update_reserved_drop`
    MUST preserve `cancelled_by_user_message` (never overwrite with `persona_judge_drop` or poison cooldown)."""
    judge_entered = asyncio.Event()
    judge_release = asyncio.Event()
    stub_llm = _StubLLMClient(
        response_text='{"decision": "drop", "score": 30, "reason": "略生硬"}',
        on_call=judge_entered,
        release_event=judge_release,
    )
    env = await _init_env(tmp_path, llm_client=stub_llm, proactive_cfg={"cooldown_minutes": 0})
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 16, 0, tzinfo=SH_TZ)

        eval_task = asyncio.create_task(
            engine.evaluate_opportunity(
                character_id="char_alpha",
                intent="life",
                draft="在干嘛呢？",
                dedupe_key="p1_02_race_key",
                now=t0,
            )
        )
        await asyncio.wait_for(judge_entered.wait(), timeout=5.0)
        arr = await engine.on_user_message_arrived("char_alpha", "刚忙完来找你啦", now=t0 + timedelta(seconds=1))
        assert len(arr["cancelled_pending_ids"]) == 1
        judge_release.set()

        res = await eval_task
        assert res.allowed is False
        assert res.gate == "user_message_arrived"
        assert res.reason == "cancelled_by_user_message"

        row = await db.fetchone("SELECT status, error_text, judge_result_json FROM proactive_records WHERE id = ?", (res.record_id,))
        assert row is not None
        assert row["status"] == "judged_drop"
        assert row["error_text"] == "cancelled_by_user_message"
        assert json.loads(row["judge_result_json"])["source"] == "user_message_arrived"

        # Verify cooldown was NOT poisoned by the concurrent drop!
        pre = await engine.precheck_opportunity(
            character_id="char_alpha",
            intent="life",
            dedupe_key="p1_02_race_key",
            now=t0 + timedelta(minutes=10),
        )
        assert pre is None
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_p0_01_p1_01_stage9_atomic_commit_and_all_concurrent_abort_gates(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] Verifies Stage 9 single-transaction atomic validation & commit:
    1) Mid-judge mutations (`global_switch`, `character_switch`, `character_busy`, `pre_commit_check`
       `character_in_transit`, `promise_inactive` cancelled/updated, `promise_recalled`) all abort with
       0 timeline messages written and exact gates;
    2) Happy path with `promise_id` + `promise_expected_updated_at` + `promise_source_message_id` commits
       timeline message + proactive_records.message_id + promise `delivered` atomically in one transaction."""
    from app.world.promise_service import (
        get_user_promise,
        normalize_promise_item,
        update_user_promise_status,
        upsert_user_promises,
    )

    t0 = datetime(2026, 12, 24, 17, 0, tzinfo=SH_TZ)

    async def _seed_promise(
        db: Database,
        *,
        purpose: str,
        trigger_time: str = "17:00",
        source_message_id: int | None = None,
    ) -> dict[str, Any]:
        item = normalize_promise_item(
            {
                "local_date": "2026-12-24",
                "trigger_time": trigger_time,
                "purpose": purpose,
            },
            character_id="char_alpha",
            tz=SH_TZ,
            now_utc=t0 - timedelta(minutes=1),
            source_room_key="phone:dm:char_alpha",
            source_message_id=source_message_id,
        )
        assert item is not None
        saved = await upsert_user_promises(
            db,
            character_id="char_alpha",
            new_promises=[item],
            now_utc=t0 - timedelta(minutes=1),
        )
        assert len(saved) == 1
        return saved[0]

    # Case A: Happy path atomic commit + promise_marked_delivered=True
    env_ok = await _init_env(tmp_path / "ok")
    try:
        db = env_ok["db"]
        engine: ProactiveEngine = env_ok["engine"]
        src_msg = await env_ok["timeline"].append_message(
            channel="phone",
            room_key="phone:dm:char_alpha",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha"],
            content="五点叫我关火",
        )
        prm = await _seed_promise(db, purpose="关火", source_message_id=int(src_msg["id"]))

        res = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="五点到啦，记得去把火关了哦。",
                dedupe_key=f"user_promise:{prm['id']}",
                is_user_promise=True,
                promise_id=prm["id"],
                promise_expected_updated_at=prm["updated_at"],
                promise_source_message_id=int(src_msg["id"]),
                pre_commit_check=lambda: None,
            ),
            now=t0,
        )
        assert res.allowed is True
        assert res.action == "sent"
        assert res.message_id is not None
        assert res.detail == {"promise_marked_delivered": True}

        updated_prm = await get_user_promise(db, prm["id"])
        assert updated_prm is not None
        assert updated_prm["status"] == "delivered"
        assert updated_prm["delivered_message_id"] == res.message_id
    finally:
        await _close_env(env_ok)

    # Case B: All concurrent mid-judge mutations caught inside Stage 9 with 0 timeline messages
    async def _run_mid_judge_mutation(
        label: str,
        mutate_fn: Any,
        *,
        expected_gate: str,
        expected_action: str,
        use_promise: bool = True,
        pre_commit_fn: Callable[[], str | None] | None = None,
        recall_source: bool = False,
    ) -> tuple[Any, Database, dict[str, Any] | None]:
        entered = asyncio.Event()
        release = asyncio.Event()
        stub = _StubLLMClient(
            response_text='{"decision": "send", "score": 92, "reason": "ok"}',
            on_call=entered,
            release_event=release,
        )
        env = await _init_env(tmp_path / label, llm_client=stub)
        db = env["db"]
        engine: ProactiveEngine = env["engine"]
        prm: dict[str, Any] | None = None
        src_id: int | None = None
        try:
            if use_promise:
                if recall_source:
                    src_msg = await env["timeline"].append_message(
                        channel="phone",
                        room_key="phone:dm:char_alpha",
                        sender_type="user",
                        sender_id="user",
                        visible_char_ids=["char_alpha"],
                        content="五点叫我",
                    )
                    src_id = int(src_msg["id"])
                prm = await _seed_promise(db, purpose=f"任务_{label}", source_message_id=src_id)

            opp = ProactiveOpportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="五点到啦，按约提醒你。",
                dedupe_key=f"stage9_mut_{label}",
                is_user_promise=True,
                promise_id=prm["id"] if prm else None,
                promise_expected_updated_at=prm["updated_at"] if prm else None,
                promise_source_message_id=src_id,
                pre_commit_check=pre_commit_fn,
            )
            task = asyncio.create_task(engine.evaluate_opportunity(opp, now=t0))
            await asyncio.wait_for(entered.wait(), timeout=5.0)
            await mutate_fn(env, prm, src_id)
            release.set()

            res = await task
            assert res.allowed is False, f"{label} should abort in Stage 9"
            assert res.gate == expected_gate, f"{label}: expected gate={expected_gate}, got {res.gate}"
            assert res.action == expected_action, f"{label}: expected action={expected_action}, got {res.action}"
            assert res.message_id is None
            assert len(env["captured_ntfy"]) == 0
            # Verify 0 character proactive messages written to timeline_messages
            pro_tm_cnt = int(
                (await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"]
            )
            assert pro_tm_cnt == 0, f"{label} leaked timeline message!"
            if recall_source and prm is not None:
                after_prm = await get_user_promise(db, prm["id"])
                assert after_prm is not None and after_prm["status"] == "cancelled_recalled"
            return res, db, prm
        finally:
            await _close_env(env)

    # 1) global_switch disabled mid-judge
    await _run_mid_judge_mutation(
        "mut_global_off",
        lambda env, _p, _s: save_proactive_config(env["db"], env["secrets"], {"enabled": False}),
        expected_gate="global_switch",
        expected_action="blocked",
    )

    # 2) character_switch disabled mid-judge
    await _run_mid_judge_mutation(
        "mut_char_off",
        lambda env, _p, _s: save_proactive_config(
            env["db"], env["secrets"], {"character_enabled": {"char_alpha": False}}
        ),
        expected_gate="character_switch",
        expected_action="blocked",
    )

    # 3) character_busy set mid-judge
    await _run_mid_judge_mutation(
        "mut_busy",
        lambda env, _p, _s: env["db"].execute_write(
            "UPDATE character_states SET busy_until = ? WHERE character_id = 'char_alpha'",
            (_utc_iso(t0 + timedelta(minutes=20)),),
        ),
        expected_gate="character_busy",
        expected_action="defer",
    )

    # 4) pre_commit_check -> character_in_transit mid-judge
    in_transit = {"active": False}

    async def _start_walk(_env: Any, _p: Any, _s: Any) -> None:
        in_transit["active"] = True

    await _run_mid_judge_mutation(
        "mut_transit",
        _start_walk,
        expected_gate="character_in_transit",
        expected_action="defer",
        pre_commit_fn=lambda: "character_in_transit" if in_transit["active"] else None,
    )

    # 5) promise cancelled mid-judge -> promise_inactive with actual_status='cancelled_by_user'
    res_cancel, _, _ = await _run_mid_judge_mutation(
        "mut_promise_cancelled",
        lambda env, prm, _s: update_user_promise_status(
            env["db"],
            prm["id"],
            status="cancelled_by_user",
            now_utc=t0 + timedelta(seconds=1),
        ),
        expected_gate="promise_inactive",
        expected_action="blocked",
    )
    assert res_cancel.detail is not None
    assert res_cancel.detail["actual_status"] == "cancelled_by_user"

    # 6) promise updated_at changed mid-judge -> promise_inactive
    await _run_mid_judge_mutation(
        "mut_promise_updated",
        lambda env, prm, _s: update_user_promise_status(
            env["db"],
            prm["id"],
            increment_attempts=True,
            now_utc=t0 + timedelta(seconds=1),
        ),
        expected_gate="promise_inactive",
        expected_action="blocked",
    )

    # 7) promise source message recalled mid-judge -> promise_recalled & cancelled_recalled
    await _run_mid_judge_mutation(
        "mut_source_recalled",
        lambda env, _p, src_id: env["db"].execute_write(
            "UPDATE timeline_messages SET recalled_at = ? WHERE id = ?",
            (_utc_iso(t0 + timedelta(seconds=1)), src_id),
        ),
        expected_gate="promise_recalled",
        expected_action="blocked",
        recall_source=True,
    )

    # 8) Atomic rollback check: if mark_user_promise_delivered_in_conn returns False inside Stage 9,
    #    the timeline_messages INSERT is rolled back (0 rows left) and gate='promise_inactive' is returned!
    import app.world.promise_service as _ps_mod

    env_rb = await _init_env(tmp_path / "mut_cas_rollback")
    orig_mark = _ps_mod.mark_user_promise_delivered_in_conn
    try:
        db = env_rb["db"]
        engine = env_rb["engine"]
        prm = await _seed_promise(db, purpose="回滚校验")

        async def _fail_mark(*_args: Any, **_kwargs: Any) -> tuple[bool, dict[str, Any]]:
            return False, {"id": prm["id"], "status": "cancelled_by_user"}

        _ps_mod.mark_user_promise_delivered_in_conn = _fail_mark  # type: ignore[assignment]
        res_rb = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="五点到啦，按约提醒你。",
                dedupe_key=f"stage9_rb_{prm['id']}",
                is_user_promise=True,
                promise_id=prm["id"],
                promise_expected_updated_at=prm["updated_at"],
            ),
            now=t0,
        )
        assert res_rb.allowed is False
        assert res_rb.gate == "promise_inactive"
        assert res_rb.detail is not None and res_rb.detail["actual_status"] == "cancelled_by_user"
        assert res_rb.message_id is None
        tm_cnt = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"])
        assert tm_cnt == 0, "Failed promise delivery CAS MUST rollback timeline_messages insert!"
    finally:
        _ps_mod.mark_user_promise_delivered_in_conn = orig_mark  # type: ignore[assignment]
        await _close_env(env_rb)


# ===========================================================================
# 10. Codex Round 3 Tests: P0-A, P0-B, P1-A, P1-B, P1-C, P1-D, 5.1, 5.2, P1-J
# ===========================================================================


@pytest.mark.asyncio
async def test_r3_p0_a_real_parse_decision_response_partial_drop_vs_parse_fail_closed(
    tmp_path: Path,
) -> None:
    """[REAL parse_decision_response] When production `parse_decision_response` raises
    `ERR_DECISION_PARSE_ERROR` with `partial_answers`:
    - partial `should_send=drop` or high OOC probability -> `decision_persona_judge_drop` (NEVER degraded!);
    - partial missing keys with NO drop signal -> `decision_fail_closed_parse` (NEVER degraded for user_promise,
      yet NEVER triggers 6h judged_drop_cooldown!)."""
    from app.llm.decision_client import parse_decision_response
    from app.proactive.persona_judge import build_persona_judge_decision_request

    _, questions = build_persona_judge_decision_request("测试现场")
    t0 = datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ)

    def _make_real_parse_decision_stub(raw_answers: dict[str, Any]) -> _StubDecisionClient:
        def _handler(_call: dict[str, Any], idx: int) -> dict[str, Any]:
            # Call the REAL production parser! It raises AppError("ERR_DECISION_PARSE_ERROR")
            # carrying detail["partial_answers"].
            try:
                parsed = parse_decision_response(
                    {"answers": raw_answers},
                    expected_questions=questions,
                )
            except AppError as exc:
                detail = dict(exc.detail or {})
                detail["trace_id"] = f"tr_parse_{idx}"
                raise AppError(exc.code, exc.message, status_code=exc.status_code, detail=detail) from exc
            return {"trace_id": f"tr_parse_{idx}", "answers": parsed}

        return _StubDecisionClient(handler=_handler)

    # Case 1: partial response has explicit should_send="drop" (missing other 4 keys) -> decision_persona_judge_drop
    env1 = await _init_env(
        tmp_path / "partial_drop",
        decision_client=_make_real_parse_decision_stub(
            {"should_send": {"type": "choice", "choice": "drop", "probabilities": {"send": 0.1, "drop": 0.9}}}
        ),
    )
    try:
        res1 = await env1["engine"].evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="六点到啦，提醒你喝温水。",
            dedupe_key="r3_p0a_drop",
            now=t0,
        )
        assert res1.allowed is False
        assert res1.gate == "persona_judge"
        assert res1.reason == "decision_persona_judge_drop"
        assert res1.message_id is None
    finally:
        await _close_env(env1)

    # Case 2: partial response has high OOC probability (0.94) and missing other keys -> decision_persona_judge_drop
    env2 = await _init_env(
        tmp_path / "partial_ooc",
        decision_client=_make_real_parse_decision_stub(
            {"has_unverified_or_remote_ooc": {"type": "noul", "noul": 0.94}}
        ),
    )
    try:
        res2 = await env2["engine"].evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="六点到啦，提醒你喝温水。",
            dedupe_key="r3_p0a_ooc",
            now=t0,
        )
        assert res2.allowed is False
        assert res2.gate == "persona_judge"
        assert res2.reason == "decision_persona_judge_drop"
        assert res2.message_id is None
    finally:
        await _close_env(env2)

    # Case 3: partial response has NO drop signal (only should_send="send", missing quality_pass etc.)
    # -> decision_fail_closed_parse (user_promise stays fail-closed AND does NOT lock 6h cooldown!)
    env3 = await _init_env(
        tmp_path / "partial_nodrop",
        decision_client=_make_real_parse_decision_stub(
            {"should_send": {"type": "choice", "choice": "send", "probabilities": {"send": 0.9, "drop": 0.1}}}
        ),
        proactive_cfg={"cooldown_minutes": 0},
    )
    try:
        res3 = await env3["engine"].evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="六点到啦，提醒你喝温水。",
            dedupe_key="r3_p0a_nodrop",
            now=t0,
        )
        assert res3.allowed is False
        assert res3.gate == "persona_judge"
        assert res3.reason == "decision_fail_closed_parse"
        assert res3.message_id is None

        # Verify `decision_fail_closed_parse` does NOT poison 6h judged_drop_cooldown on normal messages either
        res3_norm = await env3["engine"].evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="傍晚阳光不错呀。",
            dedupe_key="r3_p0a_norm_key",
            now=t0,
        )
        assert res3_norm.allowed is False and res3_norm.reason == "decision_fail_closed_parse"
        pre = await env3["engine"].precheck_opportunity(
            character_id="char_alpha",
            intent="life",
            dedupe_key="r3_p0a_norm_key",
            now=t0 + timedelta(minutes=15),
        )
        assert pre is None
    finally:
        await _close_env(env3)


@pytest.mark.asyncio
async def test_r3_p0_b_user_message_version_fence_and_committed_row_protection(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] Verifies P0-B version fence:
    1) `expected_input_epoch` mismatch at reservation aborts immediately with 0 LLM calls;
    2) User message appended mid-judge (bumping timeline seq/input_epoch WITHOUT running
       `on_user_message_arrived`) aborts atomically in Stage 9 with 0 proactive timeline writes;
    3) `on_user_message_arrived` NEVER overwrites a committed record that already has `message_id IS NOT NULL`."""
    t0 = datetime(2026, 12, 24, 17, 0, tzinfo=SH_TZ)

    # 1) expected_input_epoch mismatch between draft and reservation
    env1 = await _init_env(tmp_path / "epoch_reserve")
    try:
        db = env1["db"]
        await db.execute_write("UPDATE character_states SET input_epoch = 5 WHERE character_id = 'char_alpha'")
        res_stale_epoch = await env1["engine"].evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="五点到啦，提醒你喝水。",
                dedupe_key="r3_p0b_epoch_1",
                is_user_promise=True,
                expected_input_epoch=4,
            ),
            now=t0,
        )
        assert res_stale_epoch.allowed is False
        assert res_stale_epoch.gate == "user_message_arrived"
        assert res_stale_epoch.reason == "cancelled_by_user_message"
        assert len(env1["llm"].calls) == 0
    finally:
        await _close_env(env1)

    # 2) User message appended directly into timeline_messages mid-judge (hook NOT called yet!)
    entered = asyncio.Event()
    release = asyncio.Event()
    stub_llm = _StubLLMClient(
        response_text='{"decision": "send", "score": 92, "reason": "ok"}',
        on_call=entered,
        release_event=release,
    )
    env2 = await _init_env(tmp_path / "seq_stage9", llm_client=stub_llm)
    try:
        db = env2["db"]
        engine: ProactiveEngine = env2["engine"]
        task = asyncio.create_task(
            engine.evaluate_opportunity(
                ProactiveOpportunity(
                    character_id="char_alpha",
                    intent="user_promise",
                    draft="五点到啦，提醒你喝水。",
                    dedupe_key="r3_p0b_stage9_seq",
                    is_user_promise=True,
                ),
                now=t0,
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        # User message lands in timeline_messages (bumps seq + input_epoch), WITHOUT calling on_user_message_arrived!
        await env2["timeline"].append_message(
            channel="phone",
            room_key="phone:dm:char_alpha",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha"],
            content="我刚喝过水啦不用提醒了",
            bump_epoch_for=["char_alpha"],
        )
        release.set()

        res = await task
        assert res.allowed is False
        assert res.gate == "user_message_arrived"
        assert res.reason == "cancelled_by_user_message"
        assert res.message_id is None
        pro_cnt = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"])
        assert pro_cnt == 0

        # 3) `on_user_message_arrived` MUST NOT touch a `pending` row that ALREADY has `message_id IS NOT NULL`!
        committed_msg = await env2["timeline"].append_message(
            channel="phone",
            room_key="phone:dm:char_alpha",
            sender_type="character",
            sender_id="char_alpha",
            visible_char_ids=["char_alpha"],
            content="已提交消息",
            is_proactive=True,
        )
        committed_rec_id = await _seed_proactive_record(
            db,
            character_id="char_alpha",
            intent="user_promise",
            dedupe_key="r3_p0b_committed_pending",
            status="pending",
            message_id=int(committed_msg["id"]),
            created_at=t0,
        )
        arr = await engine.on_user_message_arrived("char_alpha", "收到啦", now=t0 + timedelta(seconds=5))
        assert committed_rec_id not in arr["cancelled_pending_ids"]
        row_after = await db.fetchone("SELECT status, message_id FROM proactive_records WHERE id = ?", (committed_rec_id,))
        assert row_after is not None and row_after["status"] == "pending"
        assert row_after["message_id"] == int(committed_msg["id"])
    finally:
        await _close_env(env2)


@pytest.mark.asyncio
async def test_r3_p1_a_commit_time_cancellation_releases_pending_via_nonce(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] If CancelledError hits right as the reservation write_transaction commits
    (before reserved_id is observed by the caller), `reservation_nonce` cleanup releases the pending row."""
    env = await _init_env(tmp_path)
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]
        t0 = datetime(2026, 12, 24, 16, 0, tzinfo=SH_TZ)

        orig_write_tx = db.write_transaction
        injected = {"done": False}

        @asynccontextmanager
        async def _cancel_after_first_commit() -> AsyncIterator[Any]:
            async with orig_write_tx() as conn:
                yield conn
            if not injected["done"]:
                injected["done"] = True
                # Transaction has ALREADY committed the pending INSERT, now simulate COMMIT-time cancel!
                raise asyncio.CancelledError()

        db.write_transaction = _cancel_after_first_commit  # type: ignore[method-assign]
        with pytest.raises(asyncio.CancelledError):
            await engine.evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="四点到啦，提醒你休息一下。",
                dedupe_key="r3_p1a_commit_cancel",
                now=t0,
            )

        db.write_transaction = orig_write_tx  # type: ignore[method-assign]
        assert len(_ACTIVE_RESERVATION_NONCES) == 0

        row = await db.fetchone(
            "SELECT status, error_text, message_id FROM proactive_records WHERE dedupe_key = ?",
            ("r3_p1a_commit_cancel",),
        )
        assert row is not None
        assert row["status"] == "judged_drop"
        assert row["error_text"] == "task_cancelled"
        assert row["message_id"] is None

        # Immediate retry succeeds cleanly!
        res_ok = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="四点到啦，提醒你休息一下。",
            dedupe_key="r3_p1a_commit_cancel",
            now=t0 + timedelta(seconds=5),
        )
        assert res_ok.allowed is True and res_ok.action == "sent"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_r3_p1_b_two_live_engines_never_reclaim_active_reservation_and_cross_pid_guard(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] Verifies P1-B:
    1) Two live ProactiveEngine instances in the same process racing on the same dedupe_key:
       Engine B MUST NOT reclaim Engine A's active reservation (`_ACTIVE_RESERVATION_NONCES`),
       and only 1 message is ever sent;
    2) Cross-PID fresh pending (`pid != os.getpid()`, 5s old) is NOT reclaimed until >180s;
    3) `_update_reserved_drop` on an already reclaimed row returns transient `stale_pending_reclaimed`."""
    entered = asyncio.Event()
    release = asyncio.Event()
    slow_llm = _StubLLMClient(
        response_text='{"decision": "send", "score": 90, "reason": "ok"}',
        on_call=entered,
        release_event=release,
    )
    env = await _init_env(tmp_path, llm_client=slow_llm)
    try:
        db: Database = env["db"]
        engine_a: ProactiveEngine = env["engine"]
        engine_b = ProactiveEngine(
            db=db,
            settings=env["settings"],
            secrets=env["secrets"],
            timeline_service=env["timeline"],
            persona_judge=PersonaJudge(
                llm_client=_StubLLMClient(response_text='{"decision": "send", "score": 90, "reason": "ok"}'),
                settings=env["settings"],
                timeout_seconds=1.0,
            ),
            dispatcher=env["dispatcher"],
            ws_hub=env["ws_hub"],
        )
        assert engine_a._instance_token != engine_b._instance_token
        t0 = datetime(2026, 12, 24, 15, 0, tzinfo=SH_TZ)

        # 1) Engine A holds active reservation mid-judge -> Engine B MUST hit dedupe (NOT reclaim!)
        task_a = asyncio.create_task(
            engine_a.evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="三点啦，起来活动一下。",
                dedupe_key="r3_p1b_dual_engine",
                now=t0,
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=5.0)

        res_b = await engine_b.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="三点啦，起来活动一下。",
            dedupe_key="r3_p1b_dual_engine",
            now=t0 + timedelta(seconds=1),
        )
        assert res_b.allowed is False
        assert res_b.gate == "dedupe"
        assert res_b.detail is not None and res_b.detail["has_delivery_receipt"] is False

        release.set()
        res_a = await task_a
        assert res_a.allowed is True and res_a.action == "sent"
        assert int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"]) == 1

        # 2) Cross-PID fresh pending (5s old) -> NOT reclaimed; >180s -> reclaimed!
        other_pid = os.getpid() + 54321
        await _seed_proactive_record(
            db,
            character_id="char_alpha",
            intent="user_promise",
            dedupe_key="r3_p1b_cross_pid",
            status="pending",
            judge_result={"owner_token": "other_proc_tok", "pid": other_pid, "reservation_nonce": "nonce_other"},
            created_at=t0 - timedelta(seconds=5),
        )
        res_cross_fresh = await engine_b.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="跨进程新鲜占位不应被抢占。",
            dedupe_key="r3_p1b_cross_pid",
            now=t0,
        )
        assert res_cross_fresh.allowed is False and res_cross_fresh.gate == "dedupe"

        res_cross_expired = await engine_b.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="跨进程超时占位应被回收并送达。",
            dedupe_key="r3_p1b_cross_pid",
            now=t0 + timedelta(seconds=STALE_PENDING_PROACTIVE_SECONDS + 20),
        )
        assert res_cross_expired.allowed is True and res_cross_expired.action == "sent"

        # 3) `_update_reserved_drop` on already reclaimed row returns transient defer (`stale_pending_reclaimed`)
        entered2 = asyncio.Event()
        release2 = asyncio.Event()
        drop_llm = _StubLLMClient(
            response_text='{"decision": "drop", "score": 25, "reason": "略生硬"}',
            on_call=entered2,
            release_event=release2,
        )
        engine_c = ProactiveEngine(
            db=db,
            settings=env["settings"],
            secrets=env["secrets"],
            timeline_service=env["timeline"],
            persona_judge=PersonaJudge(llm_client=drop_llm, settings=env["settings"], timeout_seconds=1.0),
            dispatcher=env["dispatcher"],
            ws_hub=env["ws_hub"],
        )
        task_c = asyncio.create_task(
            engine_c.evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="测试被回收后的审核拒发。",
                dedupe_key="r3_p1b_reclaimed_drop",
                now=t0,
            )
        )
        await asyncio.wait_for(entered2.wait(), timeout=5.0)
        await db.execute_write(
            """
            UPDATE proactive_records
            SET status = 'judged_drop', error_text = 'stale_pending_reclaimed'
            WHERE dedupe_key = 'r3_p1b_reclaimed_drop' AND status = 'pending'
            """
        )
        release2.set()
        res_c = await task_c
        assert res_c.allowed is False
        assert res_c.action == "defer"
        assert res_c.gate == "stale_pending_reclaimed"
        assert res_c.reason == "stale_pending_reclaimed"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_r3_p1_c_p1_d_clock_after_lock_sleep_crossing_async_check_and_legacy_append_fail_closed(
    tmp_path: Path,
) -> None:
    """[STUB: LLMClient] Verifies:
    1) P1-C + P1-D: `pre_commit_lock` is acquired strictly BEFORE `db._write_lock`, and `stage9_utc`
       is sampled AFTER acquiring locks (crossing from 14:59 awake into 15:00 sleep slot aborts cleanly!);
    2) 5.1: Async/awaitable `pre_commit_check` is closed immediately and fails closed (`pre_commit_check_invalid`);
    3) 5.2: Legacy `timeline_service.append_message` lacking `conn` kwarg fails closed (`atomic_commit_unsupported`)
       for explicit `user_promise` with `promise_id` (0 timeline writes, 0 calls)."""
    from app.world.promise_service import normalize_promise_item, upsert_user_promises

    # 1) Lock ordering (`pre_commit_lock -> db._write_lock`) + post-lock clock crossing into 15:00 sleep slot
    env1 = await _init_env(tmp_path / "clock_lock")
    try:
        db = env1["db"]
        engine: ProactiveEngine = env1["engine"]
        # Seed 14:00 awake slot and 15:00 deep-sleep slot on 2026-12-24
        now_iso = utc_now_iso()
        for hour, act in ((14, "整理书桌"), (15, "深度睡眠午休")):
            await db.execute_write(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES ('char_alpha', '2026-12-24', ?, 0, 60, 'home_char_a_bedroom', ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                """,
                (hour, act, now_iso),
            )

        events: list[str] = []
        gate_lock = asyncio.Lock()

        @asynccontextmanager
        async def _ordered_pre_commit_lock() -> AsyncIterator[None]:
            # Verify db._write_lock is NOT held when entering pre_commit_lock!
            assert db._write_lock.locked() is False
            events.append("enter_pre_commit_lock")
            async with gate_lock:
                # Simulate wait crossing 14:59:59 -> 15:00:01 while holding/waiting on lock
                await asyncio.sleep(0.05)
                yield
            events.append("exit_pre_commit_lock")

        # Start at 14:59:59.98 so after ~50ms inside pre_commit_lock, stage9_local_dt is 15:00:00+ (asleep!)
        t_1459 = datetime(2026, 12, 24, 14, 59, 59, 980000, tzinfo=SH_TZ)
        res_sleep = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="提醒你午后喝温水啦。",
                dedupe_key="r3_p1c_sleep_cross",
                is_user_promise=True,
                pre_commit_lock=_ordered_pre_commit_lock,
            ),
            now=t_1459,
        )
        assert events == ["enter_pre_commit_lock", "exit_pre_commit_lock"]
        assert res_sleep.allowed is False
        assert res_sleep.action == "defer"
        assert res_sleep.gate == "character_asleep"
        assert res_sleep.message_id is None
    finally:
        await _close_env(env1)

    # 2) Async pre_commit_check -> immediately closed & fail-closed (no deadlock!)
    env2 = await _init_env(tmp_path / "async_check")
    try:
        async def _forbidden_async_check() -> str | None:
            return None

        res_async = await env2["engine"].evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="提醒你喝温水啦。",
                dedupe_key="r3_51_async_check",
                is_user_promise=True,
                pre_commit_check=_forbidden_async_check,  # type: ignore[arg-type]
            ),
            now=datetime(2026, 12, 24, 16, 0, tzinfo=SH_TZ),
        )
        assert res_async.allowed is False
        assert res_async.action == "blocked"
        assert res_async.gate == "pre_commit_check_invalid"
        assert res_async.reason == "pre_commit_check_async_forbidden"
        assert res_async.message_id is None
    finally:
        await _close_env(env2)

    # 3) Legacy timeline_service lacking `conn` kwarg -> fail-closed for promise with promise_id!
    env3 = await _init_env(tmp_path / "legacy_append")
    try:
        db = env3["db"]
        t0 = datetime(2026, 12, 24, 17, 0, tzinfo=SH_TZ)
        item = normalize_promise_item(
            {"local_date": "2026-12-24", "trigger_time": "17:00", "purpose": "原子检查"},
            character_id="char_alpha",
            tz=SH_TZ,
            now_utc=t0 - timedelta(minutes=1),
        )
        assert item is not None
        saved = await upsert_user_promises(db, character_id="char_alpha", new_promises=[item], now_utc=t0 - timedelta(minutes=1))
        prm = saved[0]

        legacy_calls: list[dict[str, Any]] = []

        class _LegacyTimelineStub:
            async def append_message(
                self,
                *,
                channel: str,
                room_key: str,
                room_id: str | None = None,
                sender_type: str,
                sender_id: str,
                visible_char_ids: list[str],
                content: str,
                is_proactive: bool = False,
                trace_id: str | None = None,
            ) -> dict[str, Any]:
                legacy_calls.append({"content": content})
                return {"id": 999}

        env3["engine"].timeline_service = _LegacyTimelineStub()  # type: ignore[assignment]
        res_legacy = await env3["engine"].evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="五点到啦，记得关火。",
                dedupe_key=f"r3_52_legacy_{prm['id']}",
                is_user_promise=True,
                promise_id=prm["id"],
                promise_expected_updated_at=prm["updated_at"],
            ),
            now=t0,
        )
        assert res_legacy.allowed is False
        assert res_legacy.action == "blocked"
        assert res_legacy.gate == "atomic_commit_unsupported"
        assert res_legacy.reason == "timeline_append_missing_conn"
        assert res_legacy.message_id is None
        assert len(legacy_calls) == 0, "Legacy non-atomic append_message MUST NOT be called for promise delivery"
    finally:
        await _close_env(env3)


@pytest.mark.asyncio
async def test_r3_p1_j_persona_judge_and_engine_zero_privacy_sentinel_in_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: LLMClient / DecisionClient] Privacy sentinel in invalid score/decision, exception text,
    judge free-text reason, and user_promise drafts MUST NEVER appear in logs."""
    sentinel = "CallDrLee-5551234-SecretClinic"
    t0 = datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)

    # 1) _parse_judge_payload invalid score & invalid decision MUST NOT embed raw value
    v_bad_dec = _parse_judge_payload(json.dumps({"decision": sentinel, "score": 90}), min_score=70, trace_id="t1")
    v_bad_score = _parse_judge_payload(json.dumps({"decision": "send", "score": sentinel}), min_score=70, trace_id="t2")
    assert sentinel not in v_bad_dec.reason
    assert sentinel not in v_bad_score.reason
    assert "type=str" in v_bad_dec.reason
    assert "type=str" in v_bad_score.reason

    # 2) Decision AppError & RuntimeError & real drop reason on intent="user_promise" -> zero sentinel in caplog
    caplog.clear()
    with caplog.at_level(logging.INFO):
        # 2a: Decision AppError carrying sentinel in exc.message
        dec_err = _StubDecisionClient(
            handler=lambda _c, _i: (_ for _ in ()).throw(
                AppError("ERR_LLM_UPSTREAM_COOLDOWN", f"upstream detail {sentinel}", status_code=429)
            )
        )
        env_a = await _init_env(tmp_path / "priv_a", decision_client=dec_err)
        try:
            await env_a["engine"].evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft=f"六点半啦，记得联系 {sentinel}",
                dedupe_key="r3_priv_a",
                now=t0,
            )
        finally:
            await _close_env(env_a)

        # 2b: Text LLM drop returning sentinel inside judge `reason` + RuntimeError carrying sentinel
        llm_drop = _StubLLMClient(
            response_text=json.dumps({"decision": "drop", "score": 20, "reason": f"包含敏感词 {sentinel}"})
        )
        env_b = await _init_env(tmp_path / "priv_b", llm_client=llm_drop)
        try:
            await env_b["engine"].evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft=f"六点半啦，提醒你 {sentinel}",
                dedupe_key="r3_priv_b",
                now=t0,
            )
        finally:
            await _close_env(env_b)

        llm_exc = _StubLLMClient(exc=RuntimeError(f"upstream crash {sentinel}"))
        env_c = await _init_env(tmp_path / "priv_c", llm_client=llm_exc)
        try:
            await env_c["engine"].evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="六点半啦，提醒你喝温水。",
                dedupe_key="r3_priv_c",
                now=t0,
            )
        finally:
            await _close_env(env_c)

    relevant_logs = [
        rec.getMessage()
        for rec in caplog.records
        if rec.name in ("app.proactive.persona_judge", "app.proactive.engine")
    ]
    assert relevant_logs, "Expected proactive/judge logs to be captured"
    for msg in relevant_logs:
        assert sentinel not in msg, f"Privacy sentinel leaked into log: {msg}"


# ===========================================================================
# 11. Round 3 Final Edge-Case Closure (#1125 / #1127):
#     Real DecisionClient partial-drop vs fallback 429/send,
#     is_parse_failure Plan B degradation block, and timeout debug log redaction
# ===========================================================================


@pytest.mark.asyncio
async def test_r3_final_real_decision_client_primary_partial_drop_vs_fallback_429_and_fallback_send(
    tmp_path: Path,
) -> None:
    """[REAL DecisionClient + MockTransport HTTP] Verifies end-to-end partial explicit-drop protection:
    1) Primary returns partial explicit `drop` + fallback returns HTTP 429:
       - Default PersonaJudge (`fallback_on_partial_answers=False`) short-circuits without calling
         fallback and returns `decision_persona_judge_drop` (0 timeline, 0 push);
       - Defense-in-depth (`fallback_on_partial_answers=True`) actually calls fallback HTTP 429,
         yet `DecisionClient` preserves `partial_answers`/`primary_partial_answers` on the 429
         AppError and `PersonaJudge` STILL returns `decision_persona_judge_drop` (NEVER degrades!).
    2) Primary returns partial explicit `drop` + fallback returns full `send`:
       - Default PersonaJudge short-circuits without calling fallback -> `decision_persona_judge_drop`;
       - Defense-in-depth (`fallback_on_partial_answers=True`) actually calls fallback full `send`,
         yet `DecisionResult.primary_partial_answers` vetoes fallback `send` -> `decision_persona_judge_drop`!
    """
    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector

    t0 = datetime(2026, 12, 24, 19, 0, tzinfo=SH_TZ)

    class _ForceFallbackDecisionClient(DecisionClient):
        """Thin wrapper around REAL DecisionClient to exercise defense-in-depth fallback paths."""

        async def decide(self, *args: Any, **kwargs: Any) -> Any:
            kwargs["fallback_on_partial_answers"] = True
            return await super().decide(*args, **kwargs)

    async def _run_case(
        label: str,
        *,
        fallback_mode: str,
        force_fallback: bool,
        primary_answers: dict[str, Any],
    ) -> tuple[Any, list[str], list[str], int, int]:
        primary_calls: list[str] = []
        fallback_calls: list[str] = []

        def _mock_http(request: httpx.Request) -> httpx.Response:
            url_str = str(request.url)
            if "dec-primary.test" in url_str:
                primary_calls.append(url_str)
                return httpx.Response(200, json={"answers": primary_answers})
            if "dec-fallback.test" in url_str:
                fallback_calls.append(url_str)
                if fallback_mode == "http_429":
                    return httpx.Response(
                        429,
                        json={"error": {"message": "rate limited", "code": 429}},
                    )
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "should_send": {
                                "choice": "send",
                                "probabilities": {"send": 0.96, "drop": 0.04},
                            },
                            "quality_pass": {"noul": 0.95},
                            "violates_sleep_or_schedule": {"noul": 0.02},
                            "is_repetitive_unanswered": {"noul": 0.02},
                            "has_unverified_or_remote_ooc": {"noul": 0.02},
                        }
                    },
                )
            raise AssertionError(f"Unexpected decision URL: {url_str}")

        env = await _init_env(tmp_path / label)
        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_mock_http),
            trust_env=False,
        )
        try:
            db: Database = env["db"]
            settings: Settings = env["settings"]
            secrets: SecretManager = env["secrets"]
            now_iso = utc_now_iso()
            async with db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO providers
                      (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                    VALUES
                      ('prov_dec_primary', 'Primary Decision', 'decision_gemini', 'http://dec-primary.test/v1beta', ?, 0, '["gemini-decision-primary"]', 1, ?, ?),
                      ('prov_dec_fallback', 'Fallback Decision', 'decision_gemini', 'http://dec-fallback.test/v1beta', ?, 0, '["gemini-decision-fallback"]', 1, ?, ?)
                    """,
                    (
                        secrets.encrypt("sk-primary-test"),
                        now_iso,
                        now_iso,
                        secrets.encrypt("sk-fallback-test"),
                        now_iso,
                        now_iso,
                    ),
                )
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO model_routes
                      (purpose, provider_id, model_id, fallback_provider_id, fallback_model_id, params_json, updated_at)
                    VALUES ('decision_default', 'prov_dec_primary', 'gemini-decision-primary', 'prov_dec_fallback', 'gemini-decision-fallback', '{}', ?)
                    """,
                    (now_iso,),
                )

            wire = WireInspector(db=db, settings=settings)
            client_cls = _ForceFallbackDecisionClient if force_fallback else DecisionClient
            decision_client = client_cls(
                db=db,
                settings=settings,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            env["engine"].persona_judge.decision_client = decision_client

            res = await env["engine"].evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="七点到啦，提醒你按时吃晚饭。",
                dedupe_key=f"r3_final_{label}",
                now=t0,
            )
            tm_cnt = int(
                (await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"]
            )
            push_cnt = len(env["captured_ntfy"])
            return res, primary_calls, fallback_calls, tm_cnt, push_cnt
        finally:
            await http_client.aclose()
            await _close_env(env)

    partial_drop_answers = {
        "should_send": {"choice": "drop", "probabilities": {"send": 0.08, "drop": 0.92}},
    }

    # 1A: Primary partial drop + fallback 429, default fallback_on_partial_answers=False
    res_1a, p_1a, fb_1a, tm_1a, push_1a = await _run_case(
        "partial_drop_fb429_default",
        fallback_mode="http_429",
        force_fallback=False,
        primary_answers=partial_drop_answers,
    )
    assert len(p_1a) == 1
    assert len(fb_1a) == 0, "PersonaJudge MUST disable fallback_on_partial_answers by default"
    assert res_1a.allowed is False
    assert res_1a.gate == "persona_judge"
    assert res_1a.reason == "decision_persona_judge_drop"
    assert res_1a.message_id is None
    assert tm_1a == 0 and push_1a == 0

    # 1B: Defense-in-depth — primary partial drop + fallback 429 with fallback_on_partial_answers=True
    res_1b, p_1b, fb_1b, tm_1b, push_1b = await _run_case(
        "partial_drop_fb429_forced",
        fallback_mode="http_429",
        force_fallback=True,
        primary_answers=partial_drop_answers,
    )
    assert len(p_1b) == 1
    assert len(fb_1b) == 1, "Defense-in-depth test MUST actually exercise fallback HTTP 429"
    assert res_1b.allowed is False
    assert res_1b.gate == "persona_judge"
    assert res_1b.reason == "decision_persona_judge_drop"
    assert res_1b.message_id is None
    assert tm_1b == 0 and push_1b == 0

    # 2A: Primary partial drop + fallback full send, default fallback_on_partial_answers=False
    res_2a, p_2a, fb_2a, tm_2a, push_2a = await _run_case(
        "partial_drop_fbsend_default",
        fallback_mode="full_send",
        force_fallback=False,
        primary_answers=partial_drop_answers,
    )
    assert len(p_2a) == 1
    assert len(fb_2a) == 0
    assert res_2a.allowed is False
    assert res_2a.gate == "persona_judge"
    assert res_2a.reason == "decision_persona_judge_drop"
    assert res_2a.message_id is None
    assert tm_2a == 0 and push_2a == 0

    # 2B: Defense-in-depth — primary partial drop + fallback full send with fallback_on_partial_answers=True
    res_2b, p_2b, fb_2b, tm_2b, push_2b = await _run_case(
        "partial_drop_fbsend_forced",
        fallback_mode="full_send",
        force_fallback=True,
        primary_answers=partial_drop_answers,
    )
    assert len(p_2b) == 1
    assert len(fb_2b) == 1, "Defense-in-depth test MUST actually exercise fallback full send"
    assert res_2b.allowed is False
    assert res_2b.gate == "persona_judge"
    assert res_2b.reason == "decision_persona_judge_drop"
    assert res_2b.message_id is None
    assert tm_2b == 0 and push_2b == 0


@pytest.mark.asyncio
async def test_r3_final_non_raising_missing_field_decision_sets_is_parse_failure_and_blocks_promise_degradation(
    tmp_path: Path,
) -> None:
    """[STUB: DecisionClient] Plan B verification (#1127):
    - Non-raising decision response with missing fields (no drop signal) preserves backward-compatible
      `source='decision_fail_closed'` while setting `is_parse_failure=True`;
    - `engine.py` refuses to degrade `user_promise` when `verdict.is_parse_failure` is True
      (0 timeline writes, 0 pushes), while still exempting it from 6h `judged_drop_cooldown`;
    - `_parse_judge_payload` also sets `is_parse_failure=True` on `fail_closed_parse` and `False` on real drops.
    """
    t0 = datetime(2026, 12, 24, 19, 30, tzinfo=SH_TZ)

    # 1) Direct interpreter & text parser flag checks
    v_missing = interpret_persona_judge_decision(
        {"should_send": {"choice": "send", "probabilities": {"send": 0.94, "drop": 0.06}}},
        min_score=70,
        trace_id="tr_missing_fields",
    )
    assert v_missing.allow is False
    assert v_missing.source == "decision_fail_closed"
    assert v_missing.is_parse_failure is True
    assert _has_explicit_drop_signal(v_missing) is True

    v_empty = interpret_persona_judge_decision({}, min_score=70, trace_id="tr_empty")
    assert v_empty.source == "decision_fail_closed"
    assert v_empty.is_parse_failure is True

    v_text_parse = _parse_judge_payload("not valid json", min_score=70, trace_id="tr_bad_json")
    assert v_text_parse.source == "fail_closed_parse"
    assert v_text_parse.is_parse_failure is True

    v_text_drop = _parse_judge_payload(
        '{"decision": "drop", "score": 30, "reason": "ooc"}',
        min_score=70,
        trace_id="tr_text_drop",
    )
    assert v_text_drop.source == "persona_judge_drop"
    assert v_text_drop.is_parse_failure is False

    # 2) End-to-end via ProactiveEngine with a non-raising missing-field decision stub
    missing_stub = _StubDecisionClient(
        handler=lambda _call, idx: {
            "trace_id": f"tr_stub_missing_{idx}",
            "answers": {
                "should_send": {"choice": "send", "probabilities": {"send": 0.95, "drop": 0.05}},
            },
        }
    )
    env = await _init_env(tmp_path, decision_client=missing_stub, proactive_cfg={"cooldown_minutes": 0})
    try:
        db: Database = env["db"]
        engine: ProactiveEngine = env["engine"]

        res_promise = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="user_promise",
            draft="七点半到啦，记得收衣服。",
            dedupe_key="r3_final_missing_promise",
            now=t0,
        )
        assert res_promise.allowed is False
        assert res_promise.gate == "persona_judge"
        assert res_promise.reason == "decision_fail_closed"
        assert res_promise.message_id is None
        assert len(env["captured_ntfy"]) == 0
        tm_cnt = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"])
        assert tm_cnt == 0

        # Still exempt from judged_drop_cooldown on normal proactive messages
        res_norm = await engine.evaluate_opportunity(
            character_id="char_alpha",
            intent="life",
            draft="晚上风挺舒服的。",
            dedupe_key="r3_final_missing_norm",
            now=t0,
        )
        assert res_norm.allowed is False and res_norm.reason == "decision_fail_closed"
        row = await db.fetchone("SELECT * FROM proactive_records WHERE id = ?", (res_norm.record_id,))
        assert row is not None
        assert _is_judged_drop_cooldown_trigger(row) is False
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_r3_final_timeout_config_read_debug_log_sanitizes_exception_text(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[UNIT] `_resolve_effective_timeout_info` MUST log only `err_type=<Class>` without raw exception text."""
    sentinel = "SecretTimeoutCfg-987654-DoNotLog"

    class _FailingDB:
        async def get_config(self, _key: str, _default: Any = None) -> Any:
            raise RuntimeError(f"sensitive db failure {sentinel}")

    class _LLMWithFailingDB:
        db = _FailingDB()

    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    judge = PersonaJudge(llm_client=_LLMWithFailingDB(), settings=settings)

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="app.proactive.persona_judge"):
        timeout_val, is_explicit = await judge._resolve_effective_timeout_info(None)

    assert timeout_val == judge.timeout_seconds
    assert is_explicit is False
    msgs = [rec.getMessage() for rec in caplog.records if rec.name == "app.proactive.persona_judge"]
    assert any("err_type=RuntimeError" in m for m in msgs), f"Expected err_type=RuntimeError in {msgs}"
    for m in msgs:
        assert sentinel not in m, f"Raw exception text leaked into debug log: {m}"


# ===========================================================================
# 12. Codex Final Review P0-01 & P0-02 End-to-End Regression Tests (#1133)
# ===========================================================================


@pytest.mark.asyncio
async def test_codex_final_p0_01_invalid_extra_field_preserves_primary_drop_and_blocks_fallback_send(
    tmp_path: Path,
) -> None:
    """[REAL DecisionClient + PersonaJudge + ProactiveEngine + MockTransport] Codex P0-01:
    When primary decision route returns an explicit drop/violation answer alongside an invalid
    extra field (e.g., `confidence: 95` out of range or `probabilities: "bad"`), strict answer
    validation fails, YET safe primary-signal extraction MUST populate `partial_answers` so:
      1) Fallback route (configured to return full valid `send`) is NEVER called (0 calls);
      2) `PersonaJudge` returns `decision_persona_judge_drop` (`allow=False`);
      3) `user_promise` NEVER degrades to send: 0 timeline writes, 0 ntfy pushes!
    """
    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector

    t0 = datetime(2026, 12, 24, 20, 0, tzinfo=SH_TZ)

    variants: list[tuple[str, dict[str, Any]]] = [
        (
            "bad_confidence",
            {"should_send": {"type": "choice", "choice": "drop", "confidence": 95}},
        ),
        (
            "bad_probabilities",
            {"should_send": {"type": "choice", "choice": "drop", "probabilities": "bad"}},
        ),
        (
            "bad_noul_confidence",
            {"has_unverified_or_remote_ooc": {"type": "noul", "noul": 0.94, "confidence": 95}},
        ),
    ]

    for label, primary_answers in variants:
        primary_calls: list[str] = []
        fallback_calls: list[str] = []

        def _mock_http(
            request: httpx.Request,
            *,
            _p_calls: list[str] = primary_calls,
            _fb_calls: list[str] = fallback_calls,
            _p_answers: dict[str, Any] = primary_answers,
        ) -> httpx.Response:
            url_str = str(request.url)
            if "dec-primary-p01.test" in url_str:
                _p_calls.append(url_str)
                return httpx.Response(200, json={"answers": _p_answers})
            if "dec-fallback-p01.test" in url_str:
                _fb_calls.append(url_str)
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "should_send": {
                                "choice": "send",
                                "probabilities": {"send": 0.96, "drop": 0.04},
                            },
                            "quality_pass": {"noul": 0.96},
                            "violates_sleep_or_schedule": {"noul": 0.01},
                            "is_repetitive_unanswered": {"noul": 0.01},
                            "has_unverified_or_remote_ooc": {"noul": 0.01},
                        }
                    },
                )
            raise AssertionError(f"Unexpected decision URL: {url_str}")

        env = await _init_env(tmp_path / label)
        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_mock_http),
            trust_env=False,
        )
        try:
            db: Database = env["db"]
            settings: Settings = env["settings"]
            secrets: SecretManager = env["secrets"]
            now_iso = utc_now_iso()
            async with db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO providers
                      (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                    VALUES
                      ('prov_p01_primary', 'P01 Primary', 'decision_gemini', 'http://dec-primary-p01.test/v1beta', ?, 0, '["gemini-decision-p01"]', 1, ?, ?),
                      ('prov_p01_fallback', 'P01 Fallback', 'decision_gemini', 'http://dec-fallback-p01.test/v1beta', ?, 0, '["gemini-decision-p01-fb"]', 1, ?, ?)
                    """,
                    (
                        secrets.encrypt("sk-p01-primary"),
                        now_iso,
                        now_iso,
                        secrets.encrypt("sk-p01-fallback"),
                        now_iso,
                        now_iso,
                    ),
                )
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO model_routes
                      (purpose, provider_id, model_id, fallback_provider_id, fallback_model_id, params_json, updated_at)
                    VALUES ('decision_default', 'prov_p01_primary', 'gemini-decision-p01', 'prov_p01_fallback', 'gemini-decision-p01-fb', '{}', ?)
                    """,
                    (now_iso,),
                )

            wire = WireInspector(db=db, settings=settings)
            decision_client = DecisionClient(
                db=db,
                settings=settings,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            env["engine"].persona_judge.decision_client = decision_client

            res = await env["engine"].evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="八点到啦，提醒你收一下晒在阳台的衣服。",
                dedupe_key=f"codex_p01_{label}",
                now=t0,
            )
            assert len(primary_calls) == 1, f"{label}: expected 1 primary call, got {len(primary_calls)}"
            assert len(fallback_calls) == 0, f"{label}: fallback MUST NOT be called on primary partial drop"
            assert res.allowed is False
            assert res.gate == "persona_judge"
            assert res.reason == "decision_persona_judge_drop"
            assert res.message_id is None
            assert len(env["captured_ntfy"]) == 0
            tm_cnt = int(
                (await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"]
            )
            assert tm_cnt == 0, f"{label}: leaked timeline message"

            rec_row = await db.fetchone(
                "SELECT status, judge_result_json FROM proactive_records WHERE id = ?",
                (res.record_id,),
            )
            assert rec_row is not None
            assert rec_row["status"] == "judged_drop"
            assert json.loads(rec_row["judge_result_json"])["source"] == "decision_persona_judge_drop"
        finally:
            await http_client.aclose()
            await _close_env(env)


@pytest.mark.asyncio
async def test_codex_final_p0_02_trace_write_lock_contention_never_timeouts_or_degrades_drop(
    tmp_path: Path,
) -> None:
    """[REAL DecisionClient + WireInspector + PersonaJudge + ProactiveEngine] Codex P0-02:
    When `db._write_lock` is held longer than PersonaJudge's outer `timeout_seconds` (0.45s vs 0.85s),
    bounded trace persistence in `DecisionClient._record_trace_safe` MUST skip waiting for the lock
    rather than letting outer `asyncio.wait_for` time out and convert an explicit `should_send='drop'`
    (or partial `drop`) into `decision_fail_closed` -> `user_promise_upstream_degraded`.
    Also verifies that normal lock-free trace persistence still writes to `wire_inspector`.
    """
    import time

    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector

    t0 = datetime(2026, 12, 24, 20, 30, tzinfo=SH_TZ)
    judge_timeout_s = 0.45
    lock_hold_s = 0.85

    full_drop_payload: dict[str, Any] = {
        "answers": {
            "should_send": {"choice": "drop", "probabilities": {"send": 0.12, "drop": 0.88}},
            "quality_pass": {"noul": 0.30},
            "violates_sleep_or_schedule": {"noul": 0.10},
            "is_repetitive_unanswered": {"noul": 0.15},
            "has_unverified_or_remote_ooc": {"noul": 0.05},
        }
    }
    partial_drop_payload: dict[str, Any] = {
        "answers": {
            "should_send": {"type": "choice", "choice": "drop", "confidence": 95},
        }
    }

    for label, payload in (
        ("full_valid_drop_under_lock", full_drop_payload),
        ("partial_drop_under_lock", partial_drop_payload),
    ):
        env = await _init_env(tmp_path / label)
        db: Database = env["db"]
        settings: Settings = env["settings"]
        secrets: SecretManager = env["secrets"]
        lock_holder_tasks: list[asyncio.Task[None]] = []
        hold_lock_on_http = {"enabled": True}

        async def _mock_http(
            request: httpx.Request,
            *,
            _db: Database = db,
            _payload: dict[str, Any] = payload,
            _tasks: list[asyncio.Task[None]] = lock_holder_tasks,
            _hold_flag: dict[str, bool] = hold_lock_on_http,
        ) -> httpx.Response:
            if _hold_flag["enabled"]:
                lock_acquired = asyncio.Event()

                async def _hold_write_lock() -> None:
                    async with _db._write_lock:
                        lock_acquired.set()
                        await asyncio.sleep(lock_hold_s)

                _tasks.append(asyncio.create_task(_hold_write_lock()))
                await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)
            return httpx.Response(200, json=_payload)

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
                    VALUES ('prov_p02', 'P02 Decision', 'decision_gemini', 'http://dec-p02.test/v1beta', ?, 0, '["gemini-decision-p02"]', 1, ?, ?)
                    """,
                    (secrets.encrypt("sk-p02-test"), now_iso, now_iso),
                )
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO model_routes
                      (purpose, provider_id, model_id, params_json, updated_at)
                    VALUES ('decision_default', 'prov_p02', 'gemini-decision-p02', '{}', ?)
                    """,
                    (now_iso,),
                )

            wire = WireInspector(db=db, settings=settings)
            decision_client = DecisionClient(
                db=db,
                settings=settings,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            judge = PersonaJudge(
                llm_client=env["llm"],
                settings=settings,
                decision_client=decision_client,
                timeout_seconds=judge_timeout_s,
            )
            env["engine"].persona_judge = judge

            # 1) Direct unforgeable proof: hold db._write_lock IN THIS VERY COROUTINE across judge.evaluate
            hold_lock_on_http["enabled"] = False
            async with db._write_lock:
                t_start = time.monotonic()
                direct_verdict = await judge.evaluate(
                    character_id="char_alpha",
                    character_name="林知夏",
                    draft="八点半啦，提醒你整理桌上的账单。",
                    intent="user_promise",
                )
                elapsed = time.monotonic() - t_start
            assert direct_verdict.allow is False
            assert direct_verdict.source == "decision_persona_judge_drop"
            assert elapsed < judge_timeout_s, (
                f"{label}: trace write lock must not stall judge near timeout "
                f"(elapsed={elapsed:.3f}s >= timeout={judge_timeout_s:.3f}s)"
            )

            # 2) Full ProactiveEngine E2E on user_promise while db._write_lock is held > judge_timeout_s
            hold_lock_on_http["enabled"] = True
            res = await env["engine"].evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="八点半啦，提醒你整理桌上的账单。",
                dedupe_key=f"codex_p02_{label}",
                now=t0,
            )
            assert res.allowed is False
            assert res.gate == "persona_judge"
            assert res.reason == "decision_persona_judge_drop"
            assert res.message_id is None
            assert len(env["captured_ntfy"]) == 0
            tm_cnt = int(
                (await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"]
            )
            assert tm_cnt == 0, f"{label}: degraded drop leaked into timeline_messages!"

            rec_row = await db.fetchone(
                "SELECT status, judge_result_json FROM proactive_records WHERE id = ?",
                (res.record_id,),
            )
            assert rec_row is not None
            assert rec_row["status"] == "judged_drop"
            saved_source = json.loads(rec_row["judge_result_json"])["source"]
            assert saved_source == "decision_persona_judge_drop"
            assert saved_source != "user_promise_upstream_degraded"

            for task in lock_holder_tasks:
                await task

            # 3) Lock-free sanity check: trace STILL persists cleanly when db._write_lock is free
            if label == "full_valid_drop_under_lock":
                hold_lock_on_http["enabled"] = False
                clean_verdict = await judge.evaluate(
                    character_id="char_alpha",
                    character_name="林知夏",
                    draft="八点半啦，提醒你整理桌上的账单。",
                    intent="user_promise",
                )
                assert clean_verdict.source == "decision_persona_judge_drop"
                assert clean_verdict.trace_id is not None
                saved_trace = await wire.get_trace(clean_verdict.trace_id)
                assert saved_trace is not None
                assert saved_trace["status"] == "ok"
        finally:
            for task in lock_holder_tasks:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            await http_client.aclose()
            await _close_env(env)


@pytest.mark.asyncio
async def test_codex_signoff_p0_01_overflow_huge_int_preserves_drop_blocks_fallback_and_text_judge_guard(
    tmp_path: Path,
) -> None:
    """[REAL DecisionClient + PersonaJudge + ProactiveEngine + MockTransport] Codex Sign-Off P0-01 (#1140/#1142):
    1) Primary decision route returns huge-int overflow (`10**309`) in `confidence` or `probabilities`
       alongside `should_send.choice='drop'`, while fallback route returns full valid `send`:
       -> `OverflowError` MUST be caught, `partial_answers` extracted, fallback called 0 times,
          `allow=False`, `reason='decision_persona_judge_drop'`, 0 timeline writes, 0 pushes;
    2) `persona_judge.py` `_parse_judge_payload` & `interpret_persona_judge_decision` & `_clamp_timeout_seconds`
       also catch `OverflowError` on `10**309` (`{"decision":"drop","score":10**309}` -> `persona_judge_drop`).
    """
    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector
    from app.proactive.persona_judge import _clamp_timeout_seconds

    huge_int = 10**309
    t0 = datetime(2026, 12, 24, 21, 0, tzinfo=SH_TZ)

    # Part A: persona_judge.py OverflowError hardening (#1142)
    v_ovf_drop = _parse_judge_payload(
        json.dumps({"decision": "drop", "score": huge_int, "reason": "人设不符"}),
        min_score=70,
        trace_id="tr_ovf_drop",
    )
    assert v_ovf_drop.allow is False
    assert v_ovf_drop.source == "persona_judge_drop"
    assert v_ovf_drop.score == 0
    assert v_ovf_drop.is_parse_failure is False

    v_ovf_send = _parse_judge_payload(
        json.dumps({"decision": "send", "score": huge_int, "reason": "ok"}),
        min_score=70,
        trace_id="tr_ovf_send",
    )
    assert v_ovf_send.allow is False
    assert v_ovf_send.source == "fail_closed_parse"
    assert v_ovf_send.is_parse_failure is True

    v_dec_ovf = interpret_persona_judge_decision(
        {
            "should_send": {"choice": "drop", "probabilities": {"drop": huge_int, "send": 0.1}},
            "quality_pass": {"noul": huge_int},
        },
        min_score=70,
        trace_id="tr_dec_ovf",
    )
    assert v_dec_ovf.allow is False
    assert v_dec_ovf.source == "decision_persona_judge_drop"
    assert _clamp_timeout_seconds(huge_int, 25.0) == 25.0

    # Part B: Real DecisionClient + PersonaJudge + ProactiveEngine E2E with 10**309 overflow
    variants: list[tuple[str, dict[str, Any]]] = [
        (
            "overflow_confidence",
            {"should_send": {"type": "choice", "choice": "drop", "confidence": huge_int}},
        ),
        (
            "overflow_probabilities",
            {"should_send": {"type": "choice", "choice": "drop", "probabilities": {"drop": huge_int}}},
        ),
    ]

    for label, primary_answers in variants:
        primary_calls: list[str] = []
        fallback_calls: list[str] = []
        raw_primary_bytes = json.dumps({"answers": primary_answers}).encode("utf-8")

        def _mock_http(
            request: httpx.Request,
            *,
            _p_calls: list[str] = primary_calls,
            _fb_calls: list[str] = fallback_calls,
            _raw_bytes: bytes = raw_primary_bytes,
        ) -> httpx.Response:
            url_str = str(request.url)
            if "dec-primary-ovf.test" in url_str:
                _p_calls.append(url_str)
                return httpx.Response(
                    200,
                    content=_raw_bytes,
                    headers={"content-type": "application/json"},
                )
            if "dec-fallback-ovf.test" in url_str:
                _fb_calls.append(url_str)
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "should_send": {
                                "choice": "send",
                                "probabilities": {"send": 0.96, "drop": 0.04},
                            },
                            "quality_pass": {"noul": 0.96},
                            "violates_sleep_or_schedule": {"noul": 0.01},
                            "is_repetitive_unanswered": {"noul": 0.01},
                            "has_unverified_or_remote_ooc": {"noul": 0.01},
                        }
                    },
                )
            raise AssertionError(f"Unexpected decision URL: {url_str}")

        env = await _init_env(tmp_path / label)
        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_mock_http),
            trust_env=False,
        )
        try:
            db: Database = env["db"]
            settings: Settings = env["settings"]
            secrets: SecretManager = env["secrets"]
            now_iso = utc_now_iso()
            async with db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO providers
                      (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                    VALUES
                      ('prov_ovf_primary', 'OVF Primary', 'decision_gemini', 'http://dec-primary-ovf.test/v1beta', ?, 0, '["gemini-decision-ovf"]', 1, ?, ?),
                      ('prov_ovf_fallback', 'OVF Fallback', 'decision_gemini', 'http://dec-fallback-ovf.test/v1beta', ?, 0, '["gemini-decision-ovf-fb"]', 1, ?, ?)
                    """,
                    (
                        secrets.encrypt("sk-ovf-primary"),
                        now_iso,
                        now_iso,
                        secrets.encrypt("sk-ovf-fallback"),
                        now_iso,
                        now_iso,
                    ),
                )
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO model_routes
                      (purpose, provider_id, model_id, fallback_provider_id, fallback_model_id, params_json, updated_at)
                    VALUES ('decision_default', 'prov_ovf_primary', 'gemini-decision-ovf', 'prov_ovf_fallback', 'gemini-decision-ovf-fb', '{}', ?)
                    """,
                    (now_iso,),
                )

            wire = WireInspector(db=db, settings=settings)
            decision_client = DecisionClient(
                db=db,
                settings=settings,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            env["engine"].persona_judge.decision_client = decision_client

            res = await env["engine"].evaluate_opportunity(
                character_id="char_alpha",
                intent="user_promise",
                draft="九点到啦，提醒你整理书桌。",
                dedupe_key=f"codex_signoff_p01_{label}",
                now=t0,
            )
            assert len(primary_calls) == 1
            assert len(fallback_calls) == 0, f"{label}: fallback MUST NOT run on primary overflow drop"
            assert res.allowed is False
            assert res.gate == "persona_judge"
            assert res.reason == "decision_persona_judge_drop"
            assert res.message_id is None
            assert len(env["captured_ntfy"]) == 0
            tm_cnt = int(
                (await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"]
            )
            assert tm_cnt == 0
        finally:
            await http_client.aclose()
            await _close_env(env)


@pytest.mark.asyncio
async def test_codex_signoff_p0_02_near_deadline_http_delay_under_write_lock_preserves_drop_and_promise_pending(
    tmp_path: Path,
) -> None:
    """[REAL DecisionClient + WireInspector + PersonaJudge + ProactiveEngine + PromiseStore] Codex Sign-Off P0-02 (#1140):
    Under `timeout_seconds=0.45`, `db._write_lock` held for `0.85s`, AND HTTP response delayed by `0.415s`
    (leaving ~35ms before deadline):
    - Primary returns full valid `drop` OR invalid-`confidence` partial `drop`, bound to a real registered promise;
    - `_record_trace_safe` MUST skip waiting on the busy write lock / tight budget in 0ms;
    - Verdict MUST stay `decision_persona_judge_drop` (`allow=False`), 0 timeline writes, 0 pushes,
      and the registered promise row MUST remain `status='pending'` (`delivered_message_id IS NULL`)!
    """
    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector
    from app.world.promise_service import (
        get_user_promise,
        normalize_promise_item,
        upsert_user_promises,
    )

    t0 = datetime(2026, 12, 24, 21, 30, tzinfo=SH_TZ)
    judge_timeout_s = 0.45
    lock_hold_s = 0.85
    http_delay_s = 0.415

    full_drop_payload: dict[str, Any] = {
        "answers": {
            "should_send": {"choice": "drop", "probabilities": {"send": 0.08, "drop": 0.92}},
            "quality_pass": {"noul": 0.25},
            "violates_sleep_or_schedule": {"noul": 0.05},
            "is_repetitive_unanswered": {"noul": 0.12},
            "has_unverified_or_remote_ooc": {"noul": 0.04},
        }
    }
    bad_conf_drop_payload: dict[str, Any] = {
        "answers": {
            "should_send": {"type": "choice", "choice": "drop", "confidence": 95},
        }
    }

    for label, payload in (
        ("near_deadline_full_drop", full_drop_payload),
        ("near_deadline_bad_conf_drop", bad_conf_drop_payload),
    ):
        env = await _init_env(tmp_path / label)
        db: Database = env["db"]
        settings: Settings = env["settings"]
        secrets: SecretManager = env["secrets"]
        lock_holder_tasks: list[asyncio.Task[None]] = []

        async def _mock_http(
            request: httpx.Request,
            *,
            _db: Database = db,
            _payload: dict[str, Any] = payload,
            _tasks: list[asyncio.Task[None]] = lock_holder_tasks,
        ) -> httpx.Response:
            lock_acquired = asyncio.Event()

            async def _hold_write_lock() -> None:
                async with _db._write_lock:
                    lock_acquired.set()
                    await asyncio.sleep(lock_hold_s)

            _tasks.append(asyncio.create_task(_hold_write_lock()))
            await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)
            await asyncio.sleep(http_delay_s)
            return httpx.Response(200, json=_payload)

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
                    VALUES ('prov_p02_tight', 'P02 Tight', 'decision_gemini', 'http://dec-p02-tight.test/v1beta', ?, 0, '["gemini-decision-p02-tight"]', 1, ?, ?)
                    """,
                    (secrets.encrypt("sk-p02-tight"), now_iso, now_iso),
                )
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO model_routes
                      (purpose, provider_id, model_id, params_json, updated_at)
                    VALUES ('decision_default', 'prov_p02_tight', 'gemini-decision-p02-tight', '{}', ?)
                    """,
                    (now_iso,),
                )

            item = normalize_promise_item(
                {
                    "local_date": "2026-12-24",
                    "trigger_time": "21:30",
                    "purpose": f"核对关窗_{label}",
                },
                character_id="char_alpha",
                tz=SH_TZ,
                now_utc=t0 - timedelta(minutes=1),
                source_room_key="phone:dm:char_alpha",
            )
            assert item is not None
            saved_promises = await upsert_user_promises(
                db,
                character_id="char_alpha",
                new_promises=[item],
                now_utc=t0 - timedelta(minutes=1),
            )
            assert len(saved_promises) == 1
            prm = saved_promises[0]

            wire = WireInspector(db=db, settings=settings)
            decision_client = DecisionClient(
                db=db,
                settings=settings,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            env["engine"].persona_judge = PersonaJudge(
                llm_client=env["llm"],
                settings=settings,
                decision_client=decision_client,
                timeout_seconds=judge_timeout_s,
            )

            res = await env["engine"].evaluate_opportunity(
                ProactiveOpportunity(
                    character_id="char_alpha",
                    intent="user_promise",
                    draft="九点半到啦，记得检查一下阳台窗户关好了没。",
                    dedupe_key=f"user_promise:{prm['id']}",
                    is_user_promise=True,
                    promise_id=prm["id"],
                    promise_expected_updated_at=prm["updated_at"],
                ),
                now=t0,
            )
            assert res.allowed is False
            assert res.gate == "persona_judge"
            assert res.reason == "decision_persona_judge_drop"
            assert res.message_id is None
            assert len(env["captured_ntfy"]) == 0

            tm_cnt = int(
                (await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"]
            )
            assert tm_cnt == 0, f"{label}: near-deadline drop degraded and leaked to timeline!"

            prm_after = await get_user_promise(db, prm["id"])
            assert prm_after is not None
            assert prm_after["status"] == "pending"
            assert prm_after["delivered_message_id"] is None

            rec_row = await db.fetchone(
                "SELECT status, judge_result_json FROM proactive_records WHERE id = ?",
                (res.record_id,),
            )
            assert rec_row is not None
            assert rec_row["status"] == "judged_drop"
            assert json.loads(rec_row["judge_result_json"])["source"] == "decision_persona_judge_drop"

            for task in lock_holder_tasks:
                await task
        finally:
            for task in lock_holder_tasks:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            await http_client.aclose()
            await _close_env(env)


@pytest.mark.asyncio
async def test_codex_signoff_p0_01_4301_digit_json_int_preserves_drop_blocks_fallback_and_keeps_promise_pending(
    tmp_path: Path,
) -> None:
    """[REAL DecisionClient + WireInspector + PersonaJudge + ProactiveEngine + PromiseStore] Codex #1149:
    1) Text PersonaJudge `_parse_judge_payload` handles 4301-digit JSON integers (`10**4300`) without
       tripping Python's `int_max_str_digits` ValueError (`drop` -> `persona_judge_drop`, `send` -> `fail_closed_parse`);
    2) Real DecisionClient HTTP byte responses containing 4301-digit integers (`b"1" + b"0" * 4300`) in
       `confidence` or `probabilities.drop` (plus truncated raw JSON explicit drop) alongside `choice="drop"`
       while fallback returns valid `send`, bound to a real registered pending promise:
       -> fallback called 0 times, `allow=False`, `reason="decision_persona_judge_drop"`,
          0 timeline writes, 0 pushes, and promise stays `status="pending"`!
    """
    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector
    from app.world.promise_service import (
        get_user_promise,
        normalize_promise_item,
        upsert_user_promises,
    )

    huge_4301_str = "1" + ("0" * 4300)
    huge_4301_bytes = b"1" + (b"0" * 4300)
    t0 = datetime(2026, 12, 24, 22, 0, tzinfo=SH_TZ)

    # Part A: Text PersonaJudge immunity to 4301-digit integers (positive & negative)
    v_txt_drop = _parse_judge_payload(
        '{"decision": "drop", "score": ' + huge_4301_str + ', "reason": "人设不符"}',
        min_score=70,
        trace_id="tr_4301_drop",
    )
    assert v_txt_drop.allow is False
    assert v_txt_drop.source == "persona_judge_drop"
    assert v_txt_drop.score == 0
    assert v_txt_drop.is_parse_failure is False

    v_txt_send = _parse_judge_payload(
        '{"decision": "send", "score": -' + huge_4301_str + ', "reason": "ok"}',
        min_score=70,
        trace_id="tr_4301_send",
    )
    assert v_txt_send.allow is False
    assert v_txt_send.source == "fail_closed_parse"
    assert v_txt_send.is_parse_failure is True

    # Part B: Real DecisionClient + PersonaJudge + ProactiveEngine + PromiseStore E2E
    raw_variants: list[tuple[str, bytes]] = [
        (
            "digits4301_confidence",
            b'{"answers":{"should_send":{"type":"choice","choice":"drop","confidence":'
            + huge_4301_bytes
            + b"}}}",
        ),
        (
            "digits4301_probabilities",
            b'{"answers":{"should_send":{"type":"choice","choice":"drop","probabilities":{"drop":'
            + huge_4301_bytes
            + b"}}}}",
        ),
        (
            "truncated_raw_drop",
            b'{"answers":{"should_send":{"type":"choice","choice":"drop"',
        ),
    ]

    for label, raw_primary_bytes in raw_variants:
        primary_calls: list[str] = []
        fallback_calls: list[str] = []

        def _mock_http(
            request: httpx.Request,
            *,
            _p_calls: list[str] = primary_calls,
            _fb_calls: list[str] = fallback_calls,
            _raw_bytes: bytes = raw_primary_bytes,
        ) -> httpx.Response:
            url_str = str(request.url)
            if "dec-primary-4301.test" in url_str:
                _p_calls.append(url_str)
                return httpx.Response(
                    200,
                    content=_raw_bytes,
                    headers={"content-type": "application/json"},
                )
            if "dec-fallback-4301.test" in url_str:
                _fb_calls.append(url_str)
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "should_send": {
                                "choice": "send",
                                "probabilities": {"send": 0.96, "drop": 0.04},
                            },
                            "quality_pass": {"noul": 0.96},
                            "violates_sleep_or_schedule": {"noul": 0.01},
                            "is_repetitive_unanswered": {"noul": 0.01},
                            "has_unverified_or_remote_ooc": {"noul": 0.01},
                        }
                    },
                )
            raise AssertionError(f"Unexpected decision URL: {url_str}")

        env = await _init_env(tmp_path / label)
        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_mock_http),
            trust_env=False,
        )
        try:
            db: Database = env["db"]
            settings: Settings = env["settings"]
            secrets: SecretManager = env["secrets"]
            now_iso = utc_now_iso()
            async with db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO providers
                      (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                    VALUES
                      ('prov_4301_primary', '4301 Primary', 'decision_gemini', 'http://dec-primary-4301.test/v1beta', ?, 0, '["gemini-decision-4301"]', 1, ?, ?),
                      ('prov_4301_fallback', '4301 Fallback', 'decision_gemini', 'http://dec-fallback-4301.test/v1beta', ?, 0, '["gemini-decision-4301-fb"]', 1, ?, ?)
                    """,
                    (
                        secrets.encrypt("sk-4301-primary"),
                        now_iso,
                        now_iso,
                        secrets.encrypt("sk-4301-fallback"),
                        now_iso,
                        now_iso,
                    ),
                )
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO model_routes
                      (purpose, provider_id, model_id, fallback_provider_id, fallback_model_id, params_json, updated_at)
                    VALUES ('decision_default', 'prov_4301_primary', 'gemini-decision-4301', 'prov_4301_fallback', 'gemini-decision-4301-fb', '{}', ?)
                    """,
                    (now_iso,),
                )

            item = normalize_promise_item(
                {
                    "local_date": "2026-12-24",
                    "trigger_time": "22:00",
                    "purpose": f"核对门锁_{label}",
                },
                character_id="char_alpha",
                tz=SH_TZ,
                now_utc=t0 - timedelta(minutes=1),
                source_room_key="phone:dm:char_alpha",
            )
            assert item is not None
            saved_promises = await upsert_user_promises(
                db,
                character_id="char_alpha",
                new_promises=[item],
                now_utc=t0 - timedelta(minutes=1),
            )
            assert len(saved_promises) == 1
            prm = saved_promises[0]

            wire = WireInspector(db=db, settings=settings)
            decision_client = DecisionClient(
                db=db,
                settings=settings,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            env["engine"].persona_judge.decision_client = decision_client

            res = await env["engine"].evaluate_opportunity(
                ProactiveOpportunity(
                    character_id="char_alpha",
                    intent="user_promise",
                    draft="十点到啦，记得检查门锁好了没。",
                    dedupe_key=f"user_promise:{prm['id']}",
                    is_user_promise=True,
                    promise_id=prm["id"],
                    promise_expected_updated_at=prm["updated_at"],
                ),
                now=t0,
            )
            assert len(primary_calls) == 1
            assert len(fallback_calls) == 0, f"{label}: fallback MUST NOT run on 4301-digit/truncated primary drop"
            assert res.allowed is False
            assert res.gate == "persona_judge"
            assert res.reason == "decision_persona_judge_drop"
            assert res.message_id is None
            assert len(env["captured_ntfy"]) == 0

            tm_cnt = int(
                (await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"]
            )
            assert tm_cnt == 0, f"{label}: leaked timeline message"

            prm_after = await get_user_promise(db, prm["id"])
            assert prm_after is not None
            assert prm_after["status"] == "pending"
            assert prm_after["delivered_message_id"] is None
        finally:
            await http_client.aclose()
            await _close_env(env)


@pytest.mark.asyncio
async def test_codex_signoff_p0_01_truncated_long_prefix_drop_blocks_fallback_and_keeps_promise_pending(
    tmp_path: Path,
) -> None:
    """[REAL DecisionClient + WireInspector + PersonaJudge + ProactiveEngine + PromiseStore] Codex #1153:
    Verifies O(N) structured JSON lexer scanning on truncated raw responses where huge/complex fields
    PRECEDE `"choice":"drop"` and closing `}` is truncated:
      1) 4301-digit `confidence` prefix + missing closing `}`;
      2) 4301-digit `probabilities` object prefix + missing closing `}`;
      3) 300+ char `reason` string (containing escaped quotes `\\"` and braces `{}`) prefix + missing closing `}`;
    Against fallback returning valid `send` and a real registered pending promise:
    -> fallback 0 calls, `allow=False`, `reason="decision_persona_judge_drop"`, 0 timeline, 0 push, promise `pending`!
    """
    from app.llm.decision_client import DecisionClient
    from app.llm.wire_inspector import WireInspector
    from app.world.promise_service import (
        get_user_promise,
        normalize_promise_item,
        upsert_user_promises,
    )

    huge_4301_bytes = b"1" + (b"0" * 4300)
    long_reason_escaped = b'nested {\\"quote\\":\\"value\\"} ' + (b"r" * 300)
    t0 = datetime(2026, 12, 24, 22, 15, tzinfo=SH_TZ)

    truncated_variants: list[tuple[str, bytes]] = [
        (
            "prefix_4301_confidence_truncated",
            b'{"answers":{"should_send":{"type":"choice","confidence":'
            + huge_4301_bytes
            + b',"choice":"drop"',
        ),
        (
            "prefix_4301_probabilities_truncated",
            b'{"answers":{"should_send":{"type":"choice","probabilities":{"drop":'
            + huge_4301_bytes
            + b',"send":0.01},"choice":"drop"',
        ),
        (
            "prefix_300char_reason_escaped_braces_truncated",
            b'{"answers":{"should_send":{"type":"choice","reason":"'
            + long_reason_escaped
            + b'","choice":"drop"',
        ),
    ]

    for label, raw_primary_bytes in truncated_variants:
        primary_calls: list[str] = []
        fallback_calls: list[str] = []

        def _mock_http(
            request: httpx.Request,
            *,
            _p_calls: list[str] = primary_calls,
            _fb_calls: list[str] = fallback_calls,
            _raw_bytes: bytes = raw_primary_bytes,
        ) -> httpx.Response:
            url_str = str(request.url)
            if "dec-primary-lex.test" in url_str:
                _p_calls.append(url_str)
                return httpx.Response(
                    200,
                    content=_raw_bytes,
                    headers={"content-type": "application/json"},
                )
            if "dec-fallback-lex.test" in url_str:
                _fb_calls.append(url_str)
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "should_send": {
                                "choice": "send",
                                "probabilities": {"send": 0.96, "drop": 0.04},
                            },
                            "quality_pass": {"noul": 0.96},
                            "violates_sleep_or_schedule": {"noul": 0.01},
                            "is_repetitive_unanswered": {"noul": 0.01},
                            "has_unverified_or_remote_ooc": {"noul": 0.01},
                        }
                    },
                )
            raise AssertionError(f"Unexpected decision URL: {url_str}")

        env = await _init_env(tmp_path / label)
        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_mock_http),
            trust_env=False,
        )
        try:
            db: Database = env["db"]
            settings: Settings = env["settings"]
            secrets: SecretManager = env["secrets"]
            now_iso = utc_now_iso()
            async with db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO providers
                      (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                    VALUES
                      ('prov_lex_primary', 'Lex Primary', 'decision_gemini', 'http://dec-primary-lex.test/v1beta', ?, 0, '["gemini-decision-lex"]', 1, ?, ?),
                      ('prov_lex_fallback', 'Lex Fallback', 'decision_gemini', 'http://dec-fallback-lex.test/v1beta', ?, 0, '["gemini-decision-lex-fb"]', 1, ?, ?)
                    """,
                    (
                        secrets.encrypt("sk-lex-primary"),
                        now_iso,
                        now_iso,
                        secrets.encrypt("sk-lex-fallback"),
                        now_iso,
                        now_iso,
                    ),
                )
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO model_routes
                      (purpose, provider_id, model_id, fallback_provider_id, fallback_model_id, params_json, updated_at)
                    VALUES ('decision_default', 'prov_lex_primary', 'gemini-decision-lex', 'prov_lex_fallback', 'gemini-decision-lex-fb', '{}', ?)
                    """,
                    (now_iso,),
                )

            item = normalize_promise_item(
                {
                    "local_date": "2026-12-24",
                    "trigger_time": "22:15",
                    "purpose": f"关窗核对_{label}",
                },
                character_id="char_alpha",
                tz=SH_TZ,
                now_utc=t0 - timedelta(minutes=1),
                source_room_key="phone:dm:char_alpha",
            )
            assert item is not None
            saved_promises = await upsert_user_promises(
                db,
                character_id="char_alpha",
                new_promises=[item],
                now_utc=t0 - timedelta(minutes=1),
            )
            assert len(saved_promises) == 1
            prm = saved_promises[0]

            wire = WireInspector(db=db, settings=settings)
            decision_client = DecisionClient(
                db=db,
                settings=settings,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            env["engine"].persona_judge.decision_client = decision_client

            res = await env["engine"].evaluate_opportunity(
                ProactiveOpportunity(
                    character_id="char_alpha",
                    intent="user_promise",
                    draft="十点一刻啦，记得检查阳台窗户关没关。",
                    dedupe_key=f"user_promise:{prm['id']}",
                    is_user_promise=True,
                    promise_id=prm["id"],
                    promise_expected_updated_at=prm["updated_at"],
                ),
                now=t0,
            )
            assert len(primary_calls) == 1
            assert len(fallback_calls) == 0, f"{label}: fallback MUST NOT run on long-prefix truncated drop"
            assert res.allowed is False
            assert res.gate == "persona_judge"
            assert res.reason == "decision_persona_judge_drop"
            assert res.message_id is None
            assert len(env["captured_ntfy"]) == 0

            tm_cnt = int(
                (await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"]
            )
            assert tm_cnt == 0, f"{label}: leaked timeline message"

            prm_after = await get_user_promise(db, prm["id"])
            assert prm_after is not None
            assert prm_after["status"] == "pending"
            assert prm_after["delivered_message_id"] is None
        finally:
            await http_client.aclose()
            await _close_env(env)
