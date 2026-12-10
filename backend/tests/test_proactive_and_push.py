"""Comprehensive tests for M4-Step1 Proactive Engine, PersonaJudge, PushDispatcher & REST API.

Covers ACCEPTANCE.md M4-04 (all 8 anti-harassment/anti-silly counterexamples),
M4-05 (timeline reinjection & real PromptComposer continuity), and
M5-04 (native APK ACK timeout & offline automatic fallback to ntfy).
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from email.header import decode_header
from pathlib import Path
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.api import proactive as proactive_api
from app.auth.service import AuthService
from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import ENC_PREFIX, SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.proactive.dispatcher import (
    NtfyWebhookChannel,
    PushDispatcher,
    load_proactive_config,
    save_proactive_config,
)
from app.proactive.engine import (
    ProactiveEngine,
    ProactiveOpportunity,
    build_dedupe_key,
    build_proactive_draft_context,
    compute_backoff_multiplier,
    compute_effective_interval_minutes,
    detect_user_rest_silence,
    is_in_quiet_hours,
)
from app.proactive.persona_judge import (
    PersonaJudge,
    detect_unverified_self_claim,
)
from app.prompt.composer import PromptComposer
from app.realtime.ws_hub import WSHub
from app.runtime import AppContainer

TEST_PASSWORD = "ProactiveTestPassword!2026"
SH_TZ = ZoneInfo("Asia/Shanghai")


def _decode_rfc2047(header_value: str) -> str:
    parts = decode_header(header_value)
    out: list[str] = []
    for chunk, charset in parts:
        if isinstance(chunk, bytes):
            out.append(chunk.decode(charset or "utf-8"))
        else:
            out.append(str(chunk))
    return "".join(out)


class _StubLLMClient:
    """Deterministic stub for LLMClient.complete(purpose='persona_judge', ...)."""

    def __init__(
        self,
        *,
        response_text: str | None = None,
        delay_seconds: float = 0.0,
        exc: Exception | None = None,
    ) -> None:
        self.response_text = response_text
        self.delay_seconds = delay_seconds
        self.exc = exc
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
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.exc is not None:
            raise self.exc
        return LLMResult(
            content=self.response_text if self.response_text is not None else "",
            thought_content="",
            raw_reasoning="",
            trace_id=f"trace_pj_{len(self.calls)}",
            provider_id="prov_cheap",
            model_id="cheap-judge-v1",
            latency_ms=12,
        )


class _FakeWebSocket:
    """In-memory fake WebSocket recording sent frames for WSHub tests."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_json(self, data: dict[str, Any]) -> None:
        self.sent.append(data)


async def _init_env(
    tmp_path: Path,
    *,
    llm_client: Any = None,
    ws_hub: WSHub | None = None,
    ntfy_handler: Any = None,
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
            "char_a",
            "小雪",
            "温柔体贴的青梅竹马，喜欢甜点和散步。",
            "你是小雪，温柔自然，喜欢和{{user}}分享日常。",
            "home_char_a_bedroom",
            1,
        ),
        (
            "char_b",
            "林夏",
            "元气毒舌的摄影师室友，热爱咖啡。",
            "你是林夏，直爽爱拍照，经常在咖啡馆待着。",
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
            VALUES (?, ?, '看书', 'planned', 72, 6.2, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 0, ?)
            """,
            (cid, room_id, now, now),
        )

    captured_ntfy: list[httpx.Request] = []

    def _default_ntfy_handler(request: httpx.Request) -> httpx.Response:
        captured_ntfy.append(request)
        return httpx.Response(200, json={"id": "ntfy_ok_1"})

    handler = ntfy_handler or _default_ntfy_handler
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = ws_hub or WSHub()

    await save_proactive_config(
        db,
        secrets,
        {
            "enabled": True,
            "quiet_start": "23:30",
            "quiet_end": "08:00",
            "intensity": "balanced",
            "daily_limit_per_char": 4,
            "unanswered_pause_after": 2,
            "cooldown_minutes": 10,
            "persona_judge_min_score": 70,
            "ntfy_enabled": True,
            "ntfy_url": "http://127.0.0.1:8415",
            "ntfy_topic": "rp_town_private_topic",
            "public_base_url": "https://town.example.com",
            "ntfy_token": "tk_ntfy_secret_1234",
            "native_apk_push_enabled": False,
            "ack_timeout_seconds": 0.15,
        },
    )

    stub_llm = llm_client or _StubLLMClient(
        response_text=json.dumps(
            {"decision": "send", "score": 90, "reason": "自然贴合人设"},
            ensure_ascii=False,
        )
    )
    timeline = TimelineService(db=db, settings=settings)
    judge = PersonaJudge(llm_client=stub_llm, settings=settings, timeout_seconds=1.0)
    dispatcher = PushDispatcher(
        db,
        settings,
        secrets,
        ws_hub=hub,
        http_client=http_client,
    )
    engine = ProactiveEngine(
        db=db,
        settings=settings,
        secrets=secrets,
        timeline_service=timeline,
        persona_judge=judge,
        dispatcher=dispatcher,
        llm_client=stub_llm,
        ws_hub=hub,
    )

    return {
        "settings": settings,
        "db": db,
        "secrets": secrets,
        "ws_hub": hub,
        "http_client": http_client,
        "captured_ntfy": captured_ntfy,
        "llm": stub_llm,
        "timeline": timeline,
        "judge": judge,
        "dispatcher": dispatcher,
        "engine": engine,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["http_client"].aclose()
    await env["db"].close()


def _build_api_test_app(
    tmp_path: Path,
    *,
    ntfy_requests: list[httpx.Request],
    ntfy_status: int = 200,
) -> FastAPI:
    cfg = Settings(
        data_dir=tmp_path / "api_data",
        admin_password=TEST_PASSWORD,
    )

    def _transport_handler(request: httpx.Request) -> httpx.Response:
        ntfy_requests.append(request)
        if ntfy_status == 200:
            return httpx.Response(200, json={"id": "ok"})
        return httpx.Response(ntfy_status, text="upstream rejected")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()
        ws_hub = WSHub()

        now = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO characters (
              id, name, aliases_json, avatar_url, short_bio, persona_text,
              default_routine_json, tts_provider, tts_voice_id, tts_config_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES ('char_a', '小雪', '[]', NULL, '温柔角色', '你是小雪。', '{}', 'fish_audio', NULL, '{}', 1, 1, ?, ?)
            """,
            (now, now),
        )

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_transport_handler))
        dispatcher = PushDispatcher(db, cfg, secrets, ws_hub=ws_hub, http_client=http_client)

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            ws_hub=ws_hub,
        )
        app.state.push_dispatcher = dispatcher
        try:
            yield
        finally:
            await http_client.aclose()
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_api.router)
    app.include_router(proactive_api.router)
    return app


def _login(client: TestClient) -> str:
    resp = client.post(
        "/api/auth/login",
        json={
            "password": TEST_PASSWORD,
            "device_name": "pytest",
            "device_type": "web",
            "issue_token": True,
        },
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert token
    return token


# ===========================================================================
# 1. Pure 0ms Rules: Rest-Silence, Quiet Hours, Backoff/Curve, Unverified Claims
# ===========================================================================


def test_user_rest_silence_detection_positive_and_exclusions() -> None:
    now_utc = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)  # 23:00 Asia/Shanghai

    # Positive triggers
    for text, expected_reason in (
        ("晚安", "user_rest_night_sleep"),
        ("晚安，我先睡了", "user_rest_night_sleep"),
        ("好吧晚安啦", "user_rest_night_sleep"),
        ("你也早点睡，我先睡了", "user_rest_night_sleep"),
        ("午休一会", "user_rest_nap"),
        ("先去午睡30分钟", "user_rest_nap"),
        ("别打扰我", "user_rest_dnd"),
        ("先别打扰我2小时", "user_rest_dnd"),
    ):
        triggered, until_dt, reason = detect_user_rest_silence(text, now_utc)
        assert triggered is True, f"Expected rest silence for {text!r}, got reason={reason}"
        assert until_dt is not None and until_dt > now_utc
        assert reason == expected_reason

    # Strict exclusions: local directives, meta-discussions, third-party reports, negations
    for non_trigger in (
        "别评价这张图",
        "别提那件事",
        "朋友说别打扰他",
        "我室友说她先睡了",
        "老板让我别打扰别人",
        "别打扰我这句话听起来好冷漠",
        "如果我说晚安你会静默吗？",
        "你先睡吧，我还要再加会班",
        "我还没睡呢",
        "今天不午休了",
    ):
        triggered, until_dt, reason = detect_user_rest_silence(non_trigger, now_utc)
        assert triggered is False, f"False positive rest silence on {non_trigger!r} (reason={reason})"
        assert until_dt is None


def test_overnight_quiet_hours_and_pacing_math() -> None:
    # 23:30 - 08:00 overnight quiet hours
    assert is_in_quiet_hours(datetime(2026, 12, 2, 1, 30, tzinfo=SH_TZ), "23:30", "08:00") is True
    assert is_in_quiet_hours(datetime(2026, 12, 1, 23, 45, tzinfo=SH_TZ), "23:30", "08:00") is True
    assert is_in_quiet_hours(datetime(2026, 12, 2, 8, 0, tzinfo=SH_TZ), "23:30", "08:00") is False
    assert is_in_quiet_hours(datetime(2026, 12, 2, 14, 0, tzinfo=SH_TZ), "23:30", "08:00") is False

    # Linear backoff: 1.0 + steps * 0.35
    assert compute_backoff_multiplier(0) == 1.0
    assert compute_backoff_multiplier(1) == 1.35
    assert compute_backoff_multiplier(2) == 1.70

    # Intensity ordering: restrained > balanced > clingy
    i_rest = compute_effective_interval_minutes(19, "restrained", 0)
    i_bal = compute_effective_interval_minutes(19, "balanced", 0)
    i_cling = compute_effective_interval_minutes(19, "clingy", 0)
    assert i_rest > i_bal > i_cling

    # 24h activity curve: evening peak (19:00) shorter interval than deep night (03:00)
    i_night = compute_effective_interval_minutes(3, "balanced", 0)
    assert i_night > i_bal


def test_unverified_self_claim_guard_and_state_trimming() -> None:
    # Must intercept unverified completed real-world action self-claims when has_execution_receipt=False
    for hallucinated in (
        "我刚买了奶茶，给你也留了一杯！",
        "刚拍了照，今天光影超好看～",
        "刚吃完，肚子圆鼓鼓的",
        "刚才去买了热拿铁和可颂",
        "其实我刚买好了草莓蛋糕",
    ):
        reason = detect_unverified_self_claim(hallucinated, has_execution_receipt=False)
        assert reason is not None and "unverified_self_claim" in reason, f"Missed: {hallucinated!r}"
        # Allowed when backed by real execution receipt
        assert detect_unverified_self_claim(hallucinated, has_execution_receipt=True) is None

    # Must NOT falsely block normal invitations, questions, negations, or non-self mentions
    for safe_draft in (
        "你忙完啦？要不要一起吃夜宵",
        "你刚买了奶茶吗？好喝吗",
        "我想去买杯热奶茶，你喝什么呀",
        "我还没吃完午饭呢，忙完再聊",
        "刚才抬头看到晚霞好漂亮，突然想起你了",
    ):
        assert detect_unverified_self_claim(safe_draft, has_execution_receipt=False) is None

    # State trimming: non-care intent must NEVER expose raw physiological numbers (e.g. energy=72)
    fake_state = {
        "activity_text": "在窗边看书",
        "activity_basis": "planned",
        "energy": 72,
        "mood_joy": 6.5,
        "mood_anger": 6.0,
        "mood_sorrow": 6.0,
    }
    ctx_life = build_proactive_draft_context(
        state_row=fake_state,
        intent="life",
        place_name="主角的家",
        room_name="小雪的卧室",
    )
    assert "72" not in ctx_life
    assert "energy" not in ctx_life.lower()
    assert "能量" not in ctx_life


# ===========================================================================
# 2. M4-04 All 8 Anti-Harassment & Anti-Silly Counterexamples
# ===========================================================================


@pytest.mark.asyncio
async def test_m4_04_gate1_switches_and_overnight_quiet_hours(tmp_path: Path) -> None:
    env = await _init_env(tmp_path)
    try:
        engine: ProactiveEngine = env["engine"]

        # 1a: Overnight quiet hours at 01:30 Asia/Shanghai
        at_0130 = datetime(2026, 12, 2, 1, 30, tzinfo=SH_TZ)
        res_quiet = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="半夜睡不着想找你聊聊",
            dedupe_key="quiet_test_1",
            now=at_0130,
        )
        assert res_quiet.allowed is False
        assert res_quiet.reason == "quiet_hours"
        assert res_quiet.record_id is not None

        # Verify persisted in proactive_records
        rec = await env["db"].fetchone("SELECT * FROM proactive_records WHERE id = ?", (res_quiet.record_id,))
        assert rec is not None and rec["status"] == "judged_drop" and rec["error_text"] == "quiet_hours"

        # 1b: Global switch off
        at_1400 = datetime(2026, 12, 2, 14, 0, tzinfo=SH_TZ)
        await save_proactive_config(env["db"], env["secrets"], {"enabled": False})
        res_global_off = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="下午好呀",
            dedupe_key="global_off_1",
            now=at_1400,
        )
        assert res_global_off.allowed is False
        assert res_global_off.reason == "global_disabled"

        # 1c: Per-character switch off
        await save_proactive_config(
            env["db"],
            env["secrets"],
            {"enabled": True, "character_enabled": {"char_a": False}},
        )
        res_char_off = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="下午好呀",
            dedupe_key="char_off_1",
            now=at_1400,
        )
        assert res_char_off.allowed is False
        assert res_char_off.reason == "character_disabled"
        assert len(env["captured_ntfy"]) == 0
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_m4_04_gate2_rest_silence_false_positive_exclusion_and_user_unlock(tmp_path: Path) -> None:
    env = await _init_env(tmp_path)
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]

        # Reverse check first: "别评价这张图" must NOT trigger rest silence
        t_1400 = datetime(2026, 12, 2, 14, 0, tzinfo=SH_TZ)
        arrival_local_cmd = await engine.on_user_message_arrived("char_a", "别评价这张图", now=t_1400)
        assert arrival_local_cmd["rest_silence_triggered"] is False
        assert await db.get_config("user_rest_silence_until") is None

        # After cooldown (15 min later), proactive opportunity should PASS (not blocked by silence!)
        t_1415 = t_1400 + timedelta(minutes=15)
        res_ok = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="你忙完啦？要不要一起去喝下午茶",
            dedupe_key="after_local_cmd_1",
            now=t_1415,
        )
        assert res_ok.allowed is True
        assert res_ok.action == "sent"

        # Positive rest silence: "晚安我先睡了" writes user_rest_silence_until
        t_2200 = datetime(2026, 12, 2, 22, 0, tzinfo=SH_TZ)
        arrival_sleep = await engine.on_user_message_arrived("char_a", "晚安我先睡了", now=t_2200)
        assert arrival_sleep["rest_silence_triggered"] is True
        assert arrival_sleep["rest_silence_until"] is not None

        # 30 minutes later (22:30, outside quiet_hours 23:30-08:00), still blocked by user_rest_silence!
        t_2230 = datetime(2026, 12, 2, 22, 30, tzinfo=SH_TZ)
        res_silenced = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="对了忘记跟你说一件事",
            dedupe_key="during_rest_silence",
            now=t_2230,
        )
        assert res_silenced.allowed is False
        assert res_silenced.reason == "user_rest_silence"

        # Also seed a stale pending record + 2 unanswered records to verify full unlock on next user message
        t_2235_iso = (t_2230 + timedelta(minutes=5)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        pending_id = await db.execute_write(
            """
            INSERT INTO proactive_records (
              character_id, intent, dedupe_key, status,
              judge_result_json, message_id, delivery_channel,
              fallback_used, error_text, created_at, updated_at
            )
            VALUES ('char_a', 'life', 'stale_pending_1', 'pending', NULL, NULL, NULL, 0, NULL, ?, ?)
            """,
            (t_2235_iso, t_2235_iso),
        )
        for i in range(2):
            await db.execute_write(
                """
                INSERT INTO proactive_records (
                  character_id, intent, dedupe_key, status,
                  judge_result_json, message_id, delivery_channel,
                  fallback_used, error_text, created_at, updated_at
                )
                VALUES ('char_a', 'life', ?, 'dispatched', NULL, NULL, 'ntfy', 0, NULL, ?, ?)
                """,
                (f"unanswered_seed_{i}", t_2235_iso, t_2235_iso),
            )

        # User speaks again at 23:00 -> auto-clears rest silence, resets circuit breaker, cancels pending!
        t_2300 = datetime(2026, 12, 2, 23, 0, tzinfo=SH_TZ)
        unlock_res = await engine.on_user_message_arrived("char_a", "我睡不着又醒啦", now=t_2300)
        assert unlock_res["cleared_rest_silence"] is True
        assert pending_id in unlock_res["cancelled_pending_ids"]
        assert await db.get_config("user_rest_silence_until") is None

        pending_row = await db.fetchone("SELECT status, error_text FROM proactive_records WHERE id = ?", (pending_id,))
        assert pending_row is not None
        assert pending_row["status"] == "judged_drop"
        assert pending_row["error_text"] == "cancelled_by_user_message"

        # After cooldown (23:15, still before 23:30 quiet hours), proactive opportunity passes again!
        # Increase daily_limit slightly so earlier seeded rows don't hit quota
        await save_proactive_config(env["db"], env["secrets"], {"daily_limit_per_char": 10})
        t_2315 = datetime(2026, 12, 2, 23, 15, tzinfo=SH_TZ)
        res_unlocked = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="睡不着的话我陪你聊会儿天吧",
            dedupe_key="after_unlock_1",
            now=t_2315,
        )
        assert res_unlocked.allowed is True
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_m4_04_gate3_cooldown_and_conflicting_greeting(tmp_path: Path) -> None:
    env = await _init_env(tmp_path)
    try:
        engine: ProactiveEngine = env["engine"]

        # User speaks at 08:15
        t_0815 = datetime(2026, 12, 2, 8, 15, tzinfo=SH_TZ)
        await engine.on_user_message_arrived("char_a", "早呀今天天气不错", now=t_0815)

        # 3a: 3 minutes later (08:18) -> blocked by recent_chat_cooldown (< 10 min)
        t_0818 = datetime(2026, 12, 2, 8, 18, tzinfo=SH_TZ)
        res_cool = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="刚刚忘了问你早饭想吃什么",
            dedupe_key="cool_test_1",
            now=t_0818,
        )
        assert res_cool.allowed is False
        assert res_cool.action == "defer"
        assert res_cool.reason == "recent_chat_cooldown"

        # 3b: 75 minutes later (09:30, well past 10-min cooldown) -> morning greeting cancelled
        # because user already initiated chat in the morning window!
        t_0930 = datetime(2026, 12, 2, 9, 30, tzinfo=SH_TZ)
        res_greet = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="greeting",
            draft="早安呀，起床了吗？",
            dedupe_key=build_dedupe_key("greeting", "char_a", local_date="2026-12-02", window="morning"),
            now=t_0930,
        )
        assert res_greet.allowed is False
        assert res_greet.reason == "conflicting_greeting_cancelled"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_m4_04_gate4_character_busy_deferral(tmp_path: Path) -> None:
    env = await _init_env(tmp_path)
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]

        t_1400 = datetime(2026, 12, 2, 14, 0, tzinfo=SH_TZ)
        busy_until_iso = (t_1400 + timedelta(minutes=45)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        await db.execute_write(
            "UPDATE character_states SET busy_until = ? WHERE character_id = 'char_a'",
            (busy_until_iso,),
        )

        res_busy = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="待会儿有空一起散步吗",
            dedupe_key="busy_test_1",
            now=t_1400,
        )
        assert res_busy.allowed is False
        assert res_busy.action == "defer"
        assert res_busy.reason == "character_busy"
        assert res_busy.defer_until is not None

        # Once busy_until passes (15:00), allowed!
        t_1500 = datetime(2026, 12, 2, 15, 0, tzinfo=SH_TZ)
        res_after = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="我忙完啦，待会儿有空一起散步吗",
            dedupe_key="busy_test_2",
            now=t_1500,
        )
        assert res_after.allowed is True
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_m4_04_gate5_linear_backoff_and_circuit_breaker(tmp_path: Path) -> None:
    env = await _init_env(tmp_path)
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]

        # 1st proactive message sent at 10:00 (unanswered_count becomes 1)
        t_1000 = datetime(2026, 12, 2, 10, 0, tzinfo=SH_TZ)
        res1 = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="上午阳光真好呀",
            dedupe_key="backoff_1",
            now=t_1000,
        )
        assert res1.allowed is True

        # At 11:00 (only 60 min elapsed), with 1 unanswered -> backoff = 1.35x -> deferred!
        t_1100 = datetime(2026, 12, 2, 11, 0, tzinfo=SH_TZ)
        res_backoff = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="中午想吃点什么呀",
            dedupe_key="backoff_2_early",
            now=t_1100,
        )
        assert res_backoff.allowed is False
        assert res_backoff.action == "defer"
        assert res_backoff.reason == "backoff_interval_not_elapsed"
        assert res_backoff.detail is not None
        assert res_backoff.detail["backoff_multiplier"] == 1.35

        # Wait 4 hours (14:00) -> 2nd proactive message passes -> unanswered_count becomes 2
        t_1400 = datetime(2026, 12, 2, 14, 0, tzinfo=SH_TZ)
        res2 = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="care",
            draft="下午别太累了，记得歇一歇",
            dedupe_key="backoff_2_ok",
            now=t_1400,
        )
        assert res2.allowed is True

        # Wait 5 more hours (19:00) -> unanswered_count == 2 >= unanswered_pause_after (2) -> CIRCUIT BREAKER!
        t_1900 = datetime(2026, 12, 2, 19, 0, tzinfo=SH_TZ)
        res3 = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="晚上一起看部电影吗",
            dedupe_key="backoff_3_tripped",
            now=t_1900,
        )
        assert res3.allowed is False
        assert res3.reason == "unanswered_circuit_breaker"

        rec = await db.fetchone("SELECT status, error_text FROM proactive_records WHERE id = ?", (res3.record_id,))
        assert rec is not None and rec["status"] == "judged_drop" and rec["error_text"] == "unanswered_circuit_breaker"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_m4_04_gate6_daily_quota_including_pending_and_gate7_dedupe(tmp_path: Path) -> None:
    env = await _init_env(tmp_path)
    try:
        engine: ProactiveEngine = env["engine"]
        db: Database = env["db"]

        # Switch intensity to clingy — must STILL respect daily_limit_per_char=4!
        await save_proactive_config(
            db,
            env["secrets"],
            {"intensity": "clingy", "daily_limit_per_char": 4, "unanswered_pause_after": 10},
        )

        t_1500 = datetime(2026, 12, 2, 15, 0, tzinfo=SH_TZ)
        # Seed 2 dispatched + 2 in-flight pending within last 24h -> total 4/4 occupied!
        for idx, st in enumerate(("dispatched", "acked", "pending", "pending")):
            ts_iso = (t_1500 - timedelta(hours=idx + 1)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            await db.execute_write(
                """
                INSERT INTO proactive_records (
                  character_id, intent, dedupe_key, status,
                  judge_result_json, message_id, delivery_channel,
                  fallback_used, error_text, created_at, updated_at
                )
                VALUES ('char_a', 'life', ?, ?, NULL, NULL, NULL, 0, NULL, ?, ?)
                """,
                (f"quota_seed_{idx}", st, ts_iso, ts_iso),
            )

        # Gate 7: Duplicate dedupe_key blocked immediately
        res_dup = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="重复的主题消息",
            dedupe_key="quota_seed_0",
            now=t_1500,
        )
        assert res_dup.allowed is False
        assert res_dup.reason == "duplicate_dedupe_key"

        # Gate 6: New dedupe_key blocked by rolling 24h quota (2 delivered + 2 pending == 4)
        res_quota = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="第5条消息绝不能超发",
            dedupe_key="quota_5th_new",
            now=t_1500,
        )
        assert res_quota.allowed is False
        assert res_quota.reason == "daily_quota_exceeded"
        assert res_quota.detail is not None
        assert res_quota.detail["used_24h"] == 4
        assert res_quota.detail["pending_24h"] == 2

        # Verify test_push does NOT consume char_b's daily quota
        await env["dispatcher"].send_test_push("char_b", "测试一下")
        await env["dispatcher"].send_test_push("char_b", "再测一次")
        await save_proactive_config(db, env["secrets"], {"daily_limit_per_char": 1})
        res_b = await engine.evaluate_opportunity(
            character_id="char_b",
            intent="life",
            draft="咖啡馆今天好安静呀",
            dedupe_key="char_b_real_1",
            now=t_1500,
        )
        assert res_b.allowed is True
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_m4_04_gate8_unverified_claim_and_persona_judge_fail_closed(tmp_path: Path) -> None:
    t_1500 = datetime(2026, 12, 2, 15, 0, tzinfo=SH_TZ)

    # 8a: Unverified self-claim blocked BEFORE calling PersonaJudge LLM (0 LLM calls!)
    env = await _init_env(tmp_path)
    try:
        res_claim = await env["engine"].evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="我刚买了奶茶，要不要分你一半呀",
            dedupe_key="claim_block_1",
            has_execution_receipt=False,
            now=t_1500,
        )
        assert res_claim.allowed is False
        assert res_claim.reason == "unverified_self_claim"
        assert len(env["llm"].calls) == 0
        # No timeline message created
        tm_cnt = await env["db"].fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages")
        assert int(tm_cnt["cnt"]) == 0
    finally:
        await _close_env(env)

    # 8b: PersonaJudge fail-closed matrix (drop, low score, invalid JSON, bool score, exception, timeout)
    fail_cases = [
        ("drop_decision", _StubLLMClient(response_text='{"decision": "drop", "score": 88, "reason": "略显突兀"}')),
        ("low_score", _StubLLMClient(response_text='{"decision": "send", "score": 65, "reason": "勉强及格"}')),
        ("invalid_json", _StubLLMClient(response_text="这根本不是JSON")),
        ("bool_score", _StubLLMClient(response_text='{"decision": "send", "score": true, "reason": "bad"}')),
        ("network_error", _StubLLMClient(exc=RuntimeError("upstream 503 unavailable"))),
        ("timeout", _StubLLMClient(response_text='{"decision": "send", "score": 95, "reason": "ok"}', delay_seconds=0.5)),
    ]

    for idx, (label, stub) in enumerate(fail_cases):
        case_dir = tmp_path / f"fc_{idx}_{label}"
        env_fc = await _init_env(case_dir, llm_client=stub)
        try:
            env_fc["judge"].timeout_seconds = 0.08 if label == "timeout" else 1.0
            res = await env_fc["engine"].evaluate_opportunity(
                character_id="char_a",
                intent="life",
                draft="你忙完啦？要不要一起吃夜宵",
                dedupe_key=f"fc_{label}",
                now=t_1500,
            )
            assert res.allowed is False, f"Fail-closed violated for case={label}"
            assert res.gate == "persona_judge"
            assert res.verdict is not None and res.verdict.allow is False and res.verdict.decision == "drop"
            assert res.message_id is None
            assert len(env_fc["captured_ntfy"]) == 0

            rec = await env_fc["db"].fetchone("SELECT status, judge_result_json FROM proactive_records WHERE id = ?", (res.record_id,))
            assert rec is not None and rec["status"] == "judged_drop"
            assert rec["judge_result_json"] is not None

            tm_cnt = await env_fc["db"].fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages")
            assert int(tm_cnt["cnt"]) == 0
        finally:
            await _close_env(env_fc)


# ===========================================================================
# 3. M4-05 Timeline Reinjection & Real PromptComposer Continuity + Char Isolation
# ===========================================================================


@pytest.mark.asyncio
async def test_m4_05_timeline_reinjection_and_prompt_continuity(tmp_path: Path) -> None:
    env = await _init_env(tmp_path)
    try:
        engine: ProactiveEngine = env["engine"]
        timeline: TimelineService = env["timeline"]
        db: Database = env["db"]

        t_2100 = datetime(2026, 12, 2, 21, 0, tzinfo=SH_TZ)
        proactive_text = "你忙完啦？要不要一起吃夜宵"
        res = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="invitation",
            draft=proactive_text,
            dedupe_key="m4_05_supper_invite",
            now=t_2100,
        )
        assert res.allowed is True
        assert res.message_id is not None
        assert res.message is not None
        assert res.message["channel"] == "phone"
        assert res.message["room_key"] == "phone:dm:char_a"
        assert res.message["sender_type"] == "character"
        assert res.message["sender_id"] == "char_a"
        assert res.message["visible_char_ids"] == ["char_a"]
        assert res.message["is_proactive"] is True
        assert res.message["content"] == proactive_text

        # Strict character isolation: char_b must NOT see char_a's proactive DM
        char_b_hist = await timeline.get_visible_history_for_character("char_b")
        assert all(proactive_text not in m["content"] for m in char_b_hist)

        # User replies "好呀" in phone:dm:char_a
        user_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="好呀",
        )

        # Build next turn's real outbound prompt via PromptComposer
        composer = PromptComposer(db=db, settings=env["settings"], timeline_service=timeline)
        composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )

        # Verify outbound history contains BOTH the proactive message (assistant) and "好呀" (user)
        assistant_texts = [
            str(m["content"]) for m in composed.messages if m.get("role") == "assistant"
        ]
        user_texts = [
            str(m["content"]) for m in composed.messages if m.get("role") == "user"
        ]
        assert any(proactive_text in t for t in assistant_texts)
        assert any("好呀" in t for t in user_texts)
        assert user_msg["id"] > res.message_id
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_in_flight_proactive_cancelled_when_user_speaks_mid_judge(tmp_path: Path) -> None:
    """If user sends a new message while PersonaJudge is still running, abort reinjection & push."""
    slow_llm = _StubLLMClient(
        response_text='{"decision": "send", "score": 92, "reason": "ok"}',
        delay_seconds=0.18,
    )
    env = await _init_env(tmp_path, llm_client=slow_llm)
    try:
        engine: ProactiveEngine = env["engine"]
        t_1600 = datetime(2026, 12, 2, 16, 0, tzinfo=SH_TZ)

        eval_task = asyncio.create_task(
            engine.evaluate_opportunity(
                character_id="char_a",
                intent="life",
                draft="在忙什么呢？",
                dedupe_key="race_cancel_1",
                now=t_1600,
            )
        )
        # Wait until PersonaJudge has started and pending reservation exists
        while not slow_llm.calls:
            await asyncio.sleep(0.01)

        cancel_res = await engine.on_user_message_arrived(
            "char_a",
            "刚忙完回来找你啦",
            now=t_1600 + timedelta(seconds=1),
        )
        assert len(cancel_res["cancelled_pending_ids"]) == 1

        eval_res = await eval_task
        assert eval_res.allowed is False
        assert eval_res.reason == "cancelled_by_user_message"
        assert eval_res.message_id is None
        assert len(env["captured_ntfy"]) == 0

        tm_cnt = await env["db"].fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages")
        assert int(tm_cnt["cnt"]) == 0
    finally:
        await _close_env(env)


# ===========================================================================
# 4. PushDispatcher: Phase 1 ntfy, Phase 2 APK ACK, and M5-04 ACK Timeout Fallback
# ===========================================================================


@pytest.mark.asyncio
async def test_push_dispatcher_phase1_ntfy_headers_and_record(tmp_path: Path) -> None:
    env = await _init_env(tmp_path)
    try:
        hub: WSHub = env["ws_hub"]
        web_ws = _FakeWebSocket()
        hub.register(web_ws, client_type="web")

        t_1600 = datetime(2026, 12, 2, 16, 0, tzinfo=SH_TZ)
        res = await env["engine"].evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="下午茶时间到啦～",
            dedupe_key="push_phase1_1",
            now=t_1600,
        )
        assert res.allowed is True
        assert res.push_result is not None
        assert res.push_result.ok is True
        assert res.push_result.delivery_channel == "ntfy"
        assert res.push_result.status == "dispatched"
        assert res.push_result.fallback_used is False

        # Web WS received broadcast
        assert len(web_ws.sent) == 1
        assert web_ws.sent[0]["type"] == "proactive.push"
        assert web_ws.sent[0]["payload"]["character_id"] == "char_a"

        # ntfy HTTP request verified end-to-end
        assert len(env["captured_ntfy"]) == 1
        req = env["captured_ntfy"][0]
        assert str(req.url) == "http://127.0.0.1:8415/rp_town_private_topic"
        assert req.headers["Authorization"] == "Bearer tk_ntfy_secret_1234"
        assert _decode_rfc2047(req.headers["Title"]) == "小雪"
        assert req.headers["Click"] == "https://town.example.com/phone/char_a"
        assert req.headers["Icon"] == "https://town.example.com/api/characters/char_a/avatar"
        assert req.content.decode("utf-8") == "下午茶时间到啦～"

        rec = await env["db"].fetchone("SELECT * FROM proactive_records WHERE id = ?", (res.record_id,))
        assert rec["status"] == "dispatched"
        assert rec["delivery_channel"] == "ntfy"
        assert int(rec["fallback_used"]) == 0
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_push_dispatcher_phase2_apk_acked_and_m5_04_timeout_fallback(tmp_path: Path) -> None:
    env = await _init_env(tmp_path)
    try:
        db: Database = env["db"]
        hub: WSHub = env["ws_hub"]
        await save_proactive_config(
            db,
            env["secrets"],
            {"native_apk_push_enabled": True, "ack_timeout_seconds": 0.15},
        )

        # Case A: APK online and replies with ACK promptly -> status='acked', ntfy NOT called
        apk_ws = _FakeWebSocket()
        apk_client = hub.register(apk_ws, client_type="android_apk")

        async def _auto_ack() -> None:
            while not apk_ws.sent:
                await asyncio.sleep(0.01)
            msg_id = apk_ws.sent[-1]["payload"]["msg_id"]
            await hub.record_ack(msg_id, client=apk_client)

        ack_task = asyncio.create_task(_auto_ack())
        res_acked = await env["dispatcher"].send_test_push("char_a", "原生推送直达测试")
        await ack_task

        assert res_acked.ok is True
        assert res_acked.delivery_channel == "native_ws"
        assert res_acked.status == "acked"
        assert res_acked.fallback_used is False
        assert len(env["captured_ntfy"]) == 0

        rec_a = await db.fetchone("SELECT * FROM proactive_records WHERE id = ?", (res_acked.record_id,))
        assert rec_a["status"] == "acked"
        assert rec_a["delivery_channel"] == "native_ws"
        assert int(rec_a["fallback_used"]) == 0

        # Case B (M5-04): APK online but NEVER ACKs -> timeout triggers automatic ntfy fallback!
        res_timeout = await env["dispatcher"].send_test_push(
            "char_a",
            "ACK超时降级测试",
            ack_timeout_seconds=0.12,
        )
        assert res_timeout.ok is True
        assert res_timeout.delivery_channel == "ntfy"
        assert res_timeout.status == "fallback_sent"
        assert res_timeout.fallback_used is True
        assert len(env["captured_ntfy"]) == 1
        assert env["captured_ntfy"][0].content.decode("utf-8") == "ACK超时降级测试"

        rec_b = await db.fetchone("SELECT * FROM proactive_records WHERE id = ?", (res_timeout.record_id,))
        assert rec_b["status"] == "fallback_sent"
        assert rec_b["delivery_channel"] == "ntfy"
        assert int(rec_b["fallback_used"]) == 1

        # Case C (M5-04 offline): APK disconnects -> automatic ntfy fallback with fallback_sent + fallback_used=1
        hub.unregister(apk_client)
        res_offline = await env["dispatcher"].send_test_push("char_a", "APK离线降级测试")
        assert res_offline.ok is True
        assert res_offline.delivery_channel == "ntfy"
        assert res_offline.status == "fallback_sent"
        assert res_offline.fallback_used is True
        assert len(env["captured_ntfy"]) == 2

        rec_c = await db.fetchone("SELECT * FROM proactive_records WHERE id = ?", (res_offline.record_id,))
        assert rec_c["status"] == "fallback_sent"
        assert int(rec_c["fallback_used"]) == 1
    finally:
        await _close_env(env)


# ===========================================================================
# 5. REST API: Auth, Config Secret Encryption, Records Pagination, Test-Push
# ===========================================================================


def test_proactive_api_auth_config_encryption_records_and_test_push(tmp_path: Path) -> None:
    ntfy_requests: list[httpx.Request] = []
    app = _build_api_test_app(tmp_path, ntfy_requests=ntfy_requests)
    secret_token = "tk_super_secret_ntfy_9988"

    with TestClient(app) as client:
        # Unauthenticated requests must return 401
        assert client.get("/api/proactive/config").status_code == 401
        assert client.put("/api/proactive/config", json={"enabled": False}).status_code == 401
        assert client.get("/api/proactive/records").status_code == 401
        assert client.post("/api/proactive/test-push", json={}).status_code == 401

        token = _login(client)
        headers = {"Authorization": f"Bearer {token}"}

        # Initial GET config
        r_get = client.get("/api/proactive/config", headers=headers)
        assert r_get.status_code == 200
        cfg0 = r_get.json()
        assert cfg0["enabled"] is True
        assert cfg0["quiet_start"] == "23:30"
        assert cfg0["quiet_end"] == "08:00"
        assert cfg0["has_ntfy_token"] is False
        assert cfg0["ntfy_token_hint"] is None

        # PUT config with secret ntfy_token
        r_put = client.put(
            "/api/proactive/config",
            headers=headers,
            json={
                "enabled": True,
                "quiet_start": "23:45",
                "quiet_end": "07:30",
                "intensity": "restrained",
                "daily_limit_per_char": 3,
                "unanswered_pause_after": 2,
                "cooldown_minutes": 15,
                "persona_judge_min_score": 75,
                "ntfy_enabled": True,
                "ntfy_url": "http://127.0.0.1:8415",
                "ntfy_topic": "my_private_alerts",
                "public_base_url": "https://rp.example.com",
                "ntfy_token": secret_token,
            },
        )
        assert r_put.status_code == 200
        cfg1 = r_put.json()
        assert cfg1["has_ntfy_token"] is True
        assert cfg1["ntfy_token_hint"] == "****9988"
        assert "ntfy_token" not in cfg1
        assert secret_token not in r_put.text

        # Round-trip PUT with GET payload (including read-only fields) keeps encrypted token intact
        cfg1["cooldown_minutes"] = 12
        r_put2 = client.put("/api/proactive/config", headers=headers, json=cfg1)
        assert r_put2.status_code == 200
        assert r_put2.json()["has_ntfy_token"] is True
        assert r_put2.json()["ntfy_token_hint"] == "****9988"
        assert r_put2.json()["cooldown_minutes"] == 12

        # Verify SQLite main + WAL files on disk contain enc:v1: and ZERO plaintext ntfy_token!
        db_dir = tmp_path / "api_data"
        all_db_bytes = b"".join(
            p.read_bytes()
            for p in db_dir.glob("rp_town.db*")
            if p.is_file()
        )
        assert secret_token.encode("utf-8") not in all_db_bytes
        assert ENC_PREFIX.encode("utf-8") in all_db_bytes

        # Invalid config rejected cleanly with 400
        r_bad = client.put("/api/proactive/config", headers=headers, json={"quiet_start": "25:99"})
        assert r_bad.status_code == 400

        # Test push succeeds end-to-end with decrypted token
        r_push = client.post(
            "/api/proactive/test-push",
            headers=headers,
            json={"character_id": "char_a", "text": "API一键推送校验"},
        )
        assert r_push.status_code == 200
        push_body = r_push.json()
        assert push_body["ok"] is True
        assert push_body["delivery_channel"] == "ntfy"
        assert push_body["status"] == "dispatched"
        assert len(ntfy_requests) == 1
        assert ntfy_requests[0].headers["Authorization"] == f"Bearer {secret_token}"
        assert ntfy_requests[0].headers["Click"] == "https://rp.example.com/phone/char_a"

        # Records endpoint returns persisted test-push record & supports filtering
        r_rec = client.get("/api/proactive/records?character_id=char_a&status=dispatched&limit=10", headers=headers)
        assert r_rec.status_code == 200
        rec_data = r_rec.json()
        assert rec_data["total"] == 1
        assert len(rec_data["records"]) == 1
        assert rec_data["records"][0]["delivery_channel"] == "ntfy"
        assert secret_token not in r_rec.text

        # Invalid status query param returns 400
        assert client.get("/api/proactive/records?status=bogus", headers=headers).status_code == 400

        # Honest failure when ntfy_topic is cleared
        client.put("/api/proactive/config", headers=headers, json={"ntfy_topic": ""})
        r_push_fail = client.post("/api/proactive/test-push", headers=headers, json={"character_id": "char_a"})
        assert r_push_fail.status_code == 200
        assert r_push_fail.json()["ok"] is False
        assert r_push_fail.json()["status"] == "failed"
        assert r_push_fail.json()["error"]

        # clear_ntfy_token=True cleanly removes encrypted token
        r_clear = client.put("/api/proactive/config", headers=headers, json={"clear_ntfy_token": True})
        assert r_clear.status_code == 200
        assert r_clear.json()["has_ntfy_token"] is False
        assert r_clear.json()["ntfy_token_hint"] is None
