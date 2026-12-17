"""Pure-Python pytest suite for default-enabled Android APK native WS push in PushDispatcher.

Covers:
1. Default config (`DEFAULT_PROACTIVE_CONFIG["native_apk_push_enabled"] is True`) and full
   read/write round-trip & validation for `native_apk_push_enabled` and `ack_timeout_seconds`
   (including 3.0..60.0 and invalid values).
2. APK online + `ntfy_enabled=False` (or `ntfy_topic=""`): both `send_test_push()` and real
   `ProactiveEngine` persisted proactive messages deliver via `native_ws` with
   `ok=True, status="acked", delivery_channel="native_ws", fallback_used=False` and 0 ntfy calls.
3. Explicitly disabled `native_apk_push_enabled=False`: skips `native_ws` even when an APK client
   is online; delivers via ntfy or `web_only` (with clear Chinese note when external channels are
   both off) or `in_app_only` for persisted messages.
4. APK offline + `ntfy_enabled=False`: `send_test_push()` honestly returns
   `ok=False, status="failed"` with clear Chinese guidance (even if a WebView/web socket is
   connected), while persisted proactive messages (`message_id is not None`) remain
   `ok=True, status="dispatched", delivery_channel="in_app_only"`.
5. Backwards compatibility & M5-04 fallback precision:
   - Pure Web + ntfy deployments without any APK footprint keep `status="dispatched"` and
     `fallback_used=False` (even after round-tripping config containing `native_apk_push_enabled=True`).
   - Deployments with observed APK footprint (in-memory, active `android_apk` auth session, or
     historical `native_ws` ACK record) mark offline/timeout ntfy deliveries as
     `status="fallback_sent", fallback_used=True`.

NOTE: Only external PersonaJudge LLM completion and outbound ntfy HTTP transport use deterministic
`[STUB]` doubles; SQLite (`Database` + `run_migrations`), `SecretManager`, `WSHub`,
`PushDispatcher`, `TimelineService`, `PersonaJudge`, and `ProactiveEngine` all run real production
code.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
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
    DEFAULT_PROACTIVE_CONFIG,
    PushDispatcher,
    load_proactive_config,
    save_proactive_config,
)
from app.proactive.engine import ProactiveEngine
from app.proactive.persona_judge import PersonaJudge
from app.realtime.ws_hub import WSHub

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "NativeApkPushTestPassword!2026"


class _FakeWebSocket:
    """In-memory WebSocket endpoint recording frames sent by real WSHub."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_json(self, data: dict[str, Any]) -> None:
        self.sent.append(data)


class _StubApprovingLLM:
    """[STUB] External PersonaJudge LLM double that deterministically approves."""

    def __init__(self) -> None:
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
        self.calls.append({"purpose": purpose, "character_id": character_id})
        return LLMResult(
            content=json.dumps(
                {"decision": "send", "score": 92, "reason": "自然贴合人设"},
                ensure_ascii=False,
            ),
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_native_push_{len(self.calls)}",
            provider_id="stub_provider",
            model_id="stub_judge",
            latency_ms=5,
        )


async def _init_env(
    tmp_path: Path,
    *,
    proactive_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Initialize real SQLite DB, WSHub, PushDispatcher, ProactiveEngine, and [STUB] ntfy/LLM."""
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    # Place user in a different room from char_a ('home_living') so phone DM proactive push is eligible.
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
        VALUES ('char_a', '小雪', '[]', NULL, '温柔贴心的室友', '你是小雪。', '{}', 'fish_audio', NULL, '{}', 1, 1, ?, ?)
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
        VALUES ('char_a', 'home_living', '在客厅看书', 'planned', 80, 6.2, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 0, ?)
        """,
        (now_iso, now_iso),
    )

    if proactive_cfg is not None:
        await save_proactive_config(db, secrets, proactive_cfg)

    captured_ntfy: list[httpx.Request] = []

    def _ntfy_handler(request: httpx.Request) -> httpx.Response:
        captured_ntfy.append(request)
        return httpx.Response(200, json={"id": f"ntfy_{len(captured_ntfy)}"})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_ntfy_handler))
    ws_hub = WSHub()
    stub_llm = _StubApprovingLLM()
    timeline = TimelineService(db=db, settings=settings)
    judge = PersonaJudge(llm_client=stub_llm, settings=settings, timeout_seconds=1.0)
    dispatcher = PushDispatcher(
        db,
        settings,
        secrets,
        ws_hub=ws_hub,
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
        ws_hub=ws_hub,
    )
    return {
        "settings": settings,
        "db": db,
        "secrets": secrets,
        "ws_hub": ws_hub,
        "http_client": http_client,
        "captured_ntfy": captured_ntfy,
        "dispatcher": dispatcher,
        "engine": engine,
        "timeline": timeline,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["http_client"].aclose()
    await env["db"].close()


async def _spawn_auto_ack(
    ws_hub: WSHub,
    apk_ws: _FakeWebSocket,
    apk_client: Any,
    *,
    expected_count: int,
) -> asyncio.Task[None]:
    """Wait until `apk_ws.sent` reaches `expected_count` frames, then ACK the latest push."""

    async def _worker() -> None:
        while len(apk_ws.sent) < expected_count:
            await asyncio.sleep(0.005)
        frame = apk_ws.sent[-1]
        msg_id = frame["payload"]["msg_id"]
        await ws_hub.record_ack(msg_id, client=apk_client)

    return asyncio.create_task(_worker())


# ===========================================================================
# 1. Default Config & Full Read/Write Round-Trip
# ===========================================================================


@pytest.mark.asyncio
async def test_default_config_enables_native_apk_push_and_roundtrips_ack_timeout(tmp_path: Path) -> None:
    """DEFAULT_PROACTIVE_CONFIG enables native_apk_push_enabled=True and persists timeout 3.0..60.0."""
    assert DEFAULT_PROACTIVE_CONFIG["native_apk_push_enabled"] is True

    env = await _init_env(tmp_path)
    try:
        db: Database = env["db"]
        secrets: SecretManager = env["secrets"]

        cfg0 = await load_proactive_config(db, secrets)
        assert cfg0["native_apk_push_enabled"] is True
        assert cfg0["ack_timeout_seconds"] == 20.0

        # Full round-trip across 3.0..60.0 plus toggle false/true
        for timeout_val in (3.0, 15.5, 60.0):
            saved = await save_proactive_config(
                db,
                secrets,
                {"native_apk_push_enabled": False, "ack_timeout_seconds": timeout_val},
            )
            assert saved["native_apk_push_enabled"] is False
            assert saved["ack_timeout_seconds"] == timeout_val

            reloaded = await load_proactive_config(db, secrets)
            assert reloaded["native_apk_push_enabled"] is False
            assert reloaded["ack_timeout_seconds"] == timeout_val

        saved_on = await save_proactive_config(
            db,
            secrets,
            {"native_apk_push_enabled": True, "ack_timeout_seconds": 25.0},
        )
        assert saved_on["native_apk_push_enabled"] is True
        assert saved_on["ack_timeout_seconds"] == 25.0

        # Invalid ack_timeout_seconds values rejected with 400 AppError
        for bad_val in (0, -5.0, 0.01, 301.0, float("nan"), float("inf"), True):
            with pytest.raises(AppError) as exc_info:
                await save_proactive_config(db, secrets, {"ack_timeout_seconds": bad_val})
            assert exc_info.value.status_code == 400
    finally:
        await _close_env(env)


# ===========================================================================
# 2. APK Online + ntfy Disabled or Unconfigured Topic -> Native WS ACK
# ===========================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ntfy_cfg",
    [
        {"ntfy_enabled": False, "ntfy_topic": ""},
        {"ntfy_enabled": True, "ntfy_topic": ""},
    ],
)
async def test_apk_online_delivers_via_native_ws_by_default_without_ntfy(
    tmp_path: Path,
    ntfy_cfg: dict[str, Any],
) -> None:
    """[STUB] With default config (no explicit native_apk_push_enabled), online APK ACKs both test and real pushes."""
    env = await _init_env(
        tmp_path,
        proactive_cfg={
            **ntfy_cfg,
            "cooldown_minutes": 0,
            "daily_limit_per_char": 5,
            "unanswered_pause_after": 5,
        },
    )
    try:
        db: Database = env["db"]
        hub: WSHub = env["ws_hub"]
        dispatcher: PushDispatcher = env["dispatcher"]
        engine: ProactiveEngine = env["engine"]

        apk_ws = _FakeWebSocket()
        apk_client = hub.register(apk_ws, client_type="android_apk")

        # (a) One-click test push -> native_ws / acked, zero ntfy calls
        ack_task_1 = await _spawn_auto_ack(hub, apk_ws, apk_client, expected_count=1)
        res_test = await dispatcher.send_test_push("char_a", "原生保活测试通知", ack_timeout_seconds=1.0)
        await ack_task_1

        assert res_test.ok is True
        assert res_test.status == "acked"
        assert res_test.delivery_channel == "native_ws"
        assert res_test.fallback_used is False
        assert res_test.error is None
        assert len(env["captured_ntfy"]) == 0

        rec_test = await db.fetchone("SELECT * FROM proactive_records WHERE id = ?", (res_test.record_id,))
        assert rec_test is not None
        assert rec_test["status"] == "acked"
        assert rec_test["delivery_channel"] == "native_ws"
        assert int(rec_test["fallback_used"]) == 0

        # (b) Real persisted proactive message -> native_ws / acked, zero ntfy calls
        ack_task_2 = await _spawn_auto_ack(hub, apk_ws, apk_client, expected_count=2)
        t_1500 = datetime(2026, 12, 8, 15, 0, tzinfo=SH_TZ)
        eval_res = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="窗外光线好温柔呀，你忙完手头的事了吗？",
            dedupe_key="native_default:real:1",
            now=t_1500,
            ack_timeout_seconds=1.0,
        )
        await ack_task_2

        assert eval_res.allowed is True
        assert eval_res.action == "sent"
        assert eval_res.message_id is not None
        assert eval_res.push_result is not None
        assert eval_res.push_result.ok is True
        assert eval_res.push_result.status == "acked"
        assert eval_res.push_result.delivery_channel == "native_ws"
        assert eval_res.push_result.fallback_used is False
        assert eval_res.push_result.error is None
        assert len(env["captured_ntfy"]) == 0

        rec_real = await db.fetchone("SELECT * FROM proactive_records WHERE id = ?", (eval_res.record_id,))
        assert rec_real is not None
        assert rec_real["status"] == "acked"
        assert rec_real["delivery_channel"] == "native_ws"
        assert int(rec_real["message_id"]) == eval_res.message_id
    finally:
        await _close_env(env)


# ===========================================================================
# 3. Explicitly Disabled native_apk_push_enabled=False Skips Native WS
# ===========================================================================


@pytest.mark.asyncio
async def test_explicitly_disabled_native_apk_push_skips_native_ws_even_when_apk_online(
    tmp_path: Path,
) -> None:
    """[STUB] native_apk_push_enabled=False never sends to android_apk sockets even when online."""
    env = await _init_env(
        tmp_path,
        proactive_cfg={
            "native_apk_push_enabled": False,
            "ntfy_enabled": True,
            "ntfy_url": "http://127.0.0.1:8415",
            "ntfy_topic": "explicit_off_topic",
        },
    )
    try:
        hub: WSHub = env["ws_hub"]
        dispatcher: PushDispatcher = env["dispatcher"]

        apk_ws = _FakeWebSocket()
        hub.register(apk_ws, client_type="android_apk")

        # (a) With ntfy enabled -> goes straight to ntfy as dispatched, 0 frames to APK
        res_ntfy = await dispatcher.send_test_push("char_a", "显式关闭原生推送测试")
        assert res_ntfy.ok is True
        assert res_ntfy.delivery_channel == "ntfy"
        assert res_ntfy.status == "dispatched"
        assert res_ntfy.fallback_used is False
        assert len(apk_ws.sent) == 0
        assert len(env["captured_ntfy"]) == 1

        # (b) With both native_apk and ntfy disabled + web online -> web_only with clear status note
        await save_proactive_config(env["db"], env["secrets"], {"ntfy_enabled": False})
        web_ws = _FakeWebSocket()
        hub.register(web_ws, client_type="web")

        res_web = await dispatcher.send_test_push("char_a", "仅在线网页端提示")
        assert res_web.ok is True
        assert res_web.delivery_channel == "web_only"
        assert res_web.status == "dispatched"
        assert res_web.fallback_used is False
        assert res_web.note is not None and "在线网页端" in res_web.note
        assert len(apk_ws.sent) == 0
        assert len(web_ws.sent) == 1
    finally:
        await _close_env(env)


# ===========================================================================
# 4. APK Offline + ntfy Disabled: Test Push Fails Honestly, Real Message Stays Dispatched
# ===========================================================================


@pytest.mark.asyncio
async def test_apk_offline_and_ntfy_disabled_test_push_fails_honestly_and_real_msg_stays_in_app_only(
    tmp_path: Path,
) -> None:
    """[STUB] Offline APK + ntfy_enabled=False: test push fails clearly; persisted message stays in_app_only."""
    env = await _init_env(
        tmp_path,
        proactive_cfg={
            "native_apk_push_enabled": True,
            "ntfy_enabled": False,
            "cooldown_minutes": 0,
            "daily_limit_per_char": 5,
            "unanswered_pause_after": 5,
        },
    )
    try:
        db: Database = env["db"]
        hub: WSHub = env["ws_hub"]
        dispatcher: PushDispatcher = env["dispatcher"]
        engine: ProactiveEngine = env["engine"]

        # (a) No APK online, no Web online -> send_test_push fails with clear Chinese guidance
        res_test_no_web = await dispatcher.send_test_push("char_a", "离线测试推送")
        assert res_test_no_web.ok is False
        assert res_test_no_web.status == "failed"
        assert res_test_no_web.delivery_channel == "native_ws"
        assert res_test_no_web.error == "Android App 保活推送服务未在线，请先前往「保活诊断」启动服务后再试"
        assert len(env["captured_ntfy"]) == 0

        rec_fail = await db.fetchone("SELECT * FROM proactive_records WHERE id = ?", (res_test_no_web.record_id,))
        assert rec_fail is not None
        assert rec_fail["status"] == "failed"
        assert rec_fail["message_id"] is None

        # (b) Real persisted proactive message with no APK & no Web -> status='dispatched', channel='in_app_only'
        t_1600 = datetime(2026, 12, 8, 16, 0, tzinfo=SH_TZ)
        eval_res = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="下午阳光照进客厅挺舒服的，有空聊两句吗？",
            dedupe_key="offline_ntfy_disabled:real:1",
            now=t_1600,
        )
        assert eval_res.allowed is True
        assert eval_res.action == "sent"
        assert eval_res.message_id is not None
        assert eval_res.push_result is not None
        assert eval_res.push_result.ok is True
        assert eval_res.push_result.status == "dispatched"
        assert eval_res.push_result.delivery_channel == "in_app_only"
        assert eval_res.push_result.error is None

        rec_real = await db.fetchone("SELECT * FROM proactive_records WHERE id = ?", (eval_res.record_id,))
        assert rec_real is not None
        assert rec_real["status"] == "dispatched"
        assert rec_real["delivery_channel"] == "in_app_only"
        assert int(rec_real["message_id"]) == eval_res.message_id

        # (c) Even if the user clicks test-push from an open WebView (web_notified > 0),
        # test push MUST still honestly report failed because native phone push is offline!
        web_ws = _FakeWebSocket()
        hub.register(web_ws, client_type="web")
        res_test_with_web = await dispatcher.send_test_push("char_a", "WebView 里点测试推送")
        assert res_test_with_web.ok is False
        assert res_test_with_web.status == "failed"
        assert res_test_with_web.delivery_channel == "native_ws"
        assert res_test_with_web.web_clients_notified == 1
        assert res_test_with_web.error == "Android App 保活推送服务未在线，请先前往「保活诊断」启动服务后再试"
        assert res_test_with_web.note is not None and "网页端" in res_test_with_web.note

        # (d) APK online but ACK times out with ntfy_enabled=False -> test push fails clearly;
        # persisted message still marked dispatched (web_only/in_app_only) rather than failed.
        hub.unregister(web_ws)
        apk_ws = _FakeWebSocket()
        hub.register(apk_ws, client_type="android_apk")
        res_timeout_fail = await dispatcher.send_test_push(
            "char_a",
            "无 ntfy 兜底的 ACK 超时测试",
            ack_timeout_seconds=0.08,
        )
        assert res_timeout_fail.ok is False
        assert res_timeout_fail.status == "failed"
        assert res_timeout_fail.delivery_channel == "native_ws"
        assert res_timeout_fail.fallback_used is True
        assert res_timeout_fail.error is not None and "超时未确认" in res_timeout_fail.error

        # (e) APK offline + ntfy_enabled=True with empty topic -> test push explains both channels clearly;
        # persisted message stays dispatched / in_app_only.
        hub.unregister(apk_ws)
        await save_proactive_config(
            db,
            env["secrets"],
            {"ntfy_enabled": True, "ntfy_topic": ""},
        )
        res_unconf_test = await dispatcher.send_test_push("char_a", "未配 ntfy 主题且 APK 离线")
        assert res_unconf_test.ok is False
        assert res_unconf_test.status == "failed"
        assert res_unconf_test.error is not None
        assert "保活诊断" in res_unconf_test.error and "ntfy" in res_unconf_test.error
    finally:
        await _close_env(env)


# ===========================================================================
# 5. Backwards Compatibility & M5-04 Footprint-Aware Fallback
# ===========================================================================


@pytest.mark.asyncio
async def test_pure_web_ntfy_keeps_dispatched_and_apk_footprint_marks_fallback_sent(
    tmp_path: Path,
) -> None:
    """[STUB] Pure Web+ntfy stays dispatched/fallback_used=False; APK footprint accurately triggers fallback_sent."""
    env = await _init_env(
        tmp_path,
        proactive_cfg={
            "ntfy_enabled": True,
            "ntfy_url": "http://127.0.0.1:8415",
            "ntfy_topic": "compat_ntfy_topic",
            "ntfy_token": "tk_compat_1234",
        },
    )
    try:
        db: Database = env["db"]
        secrets: SecretManager = env["secrets"]
        hub: WSHub = env["ws_hub"]
        dispatcher: PushDispatcher = env["dispatcher"]

        # Simulate API config round-trip (which includes default native_apk_push_enabled=True)
        cfg_loaded = await load_proactive_config(db, secrets)
        assert cfg_loaded["native_apk_push_enabled"] is True
        await save_proactive_config(db, secrets, {**cfg_loaded, "cooldown_minutes": 12})

        # 5a. Pure Web/ntfy deployment with zero APK footprint -> status='dispatched', fallback_used=False
        res_pure_ntfy = await dispatcher.send_test_push("char_a", "纯 ntfy 兼容测试")
        assert res_pure_ntfy.ok is True
        assert res_pure_ntfy.delivery_channel == "ntfy"
        assert res_pure_ntfy.status == "dispatched"
        assert res_pure_ntfy.fallback_used is False
        assert len(env["captured_ntfy"]) == 1

        # 5b. Register an active android_apk auth_session (even on a fresh PushDispatcher instance, e.g. post-restart)
        now_utc = datetime.now(timezone.utc)
        expires_iso = (now_utc + timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        await db.execute_write(
            """
            INSERT INTO auth_sessions (token_hash, device_name, device_type, created_at, expires_at, last_seen_at)
            VALUES ('apk_session_hash_1', 'Pixel Android 16', 'android_apk', ?, ?, ?)
            """,
            (now_iso, expires_iso, now_iso),
        )
        fresh_dispatcher = PushDispatcher(
            db,
            env["settings"],
            secrets,
            ws_hub=hub,
            http_client=env["http_client"],
        )
        res_session_offline = await fresh_dispatcher.send_test_push("char_a", "已登录 APK 离线降级")
        assert res_session_offline.ok is True
        assert res_session_offline.delivery_channel == "ntfy"
        assert res_session_offline.status == "fallback_sent"
        assert res_session_offline.fallback_used is True
        assert len(env["captured_ntfy"]) == 2

        # 5c. APK connects, ACKs once, times out once, then disconnects -> exact M5-04 sequence
        apk_ws = _FakeWebSocket()
        apk_client = hub.register(apk_ws, client_type="android_apk")

        ack_task = await _spawn_auto_ack(hub, apk_ws, apk_client, expected_count=1)
        res_ack = await dispatcher.send_test_push("char_a", "M5-04 ACK 直达", ack_timeout_seconds=1.0)
        await ack_task
        assert res_ack.ok is True
        assert res_ack.status == "acked"
        assert res_ack.delivery_channel == "native_ws"
        assert res_ack.fallback_used is False

        res_timeout = await dispatcher.send_test_push("char_a", "M5-04 ACK 超时", ack_timeout_seconds=0.08)
        assert res_timeout.ok is True
        assert res_timeout.status == "fallback_sent"
        assert res_timeout.delivery_channel == "ntfy"
        assert res_timeout.fallback_used is True

        hub.unregister(apk_client)
        res_disc = await dispatcher.send_test_push("char_a", "M5-04 断联离线降级")
        assert res_disc.ok is True
        assert res_disc.status == "fallback_sent"
        assert res_disc.delivery_channel == "ntfy"
        assert res_disc.fallback_used is True
    finally:
        await _close_env(env)
