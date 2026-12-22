"""Targeted hardening tests for Wave 1A:
- P0-1 Proactive 4-deadlock root fixes (judged_drop cooldown + daily cap, auto_voice_autonomous,
  configurable 25s PersonaJudge timeout + fail-closed consecutive alerts, fast dynamic drafting
  with natural Chinese room names & skip-on-LLM-failure)
- P0-3 Midnight schedule timeout self-healing (transient retry -> utility_default fallback ->
  honest source='fallback', heartbeat fallback detection + daily cap/cooldown + concurrent timeout)
- P2 Backstage theater upgrade (core persona <=400 chars injection, today's 1-line recaps,
  same-room/same-hour cooldown, 2~3 multi-character selection beyond first 2)

All external LLM / TTS / push endpoints are explicitly marked [STUB].
"""

from __future__ import annotations

import asyncio
import json
import logging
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
from app.proactive.dispatcher import PushDispatcher, USER_REST_SILENCE_KEY, save_proactive_config
from app.proactive.engine import ProactiveEngine, build_dedupe_key
from app.proactive.persona_judge import (
    DEFAULT_PERSONA_JUDGE_TIMEOUT_SECONDS,
    PersonaJudge,
)
from app.world.background_life import BackgroundLifeScheduler, _naturalize_room_name
from app.world.backstage_service import BackstageService
from app.world.schedule_service import ScheduleService

TZ = ZoneInfo("Asia/Shanghai")


class _StubLLM:
    """Deterministic [STUB] LLM client recording calls and replaying scripted outcomes."""

    def __init__(self, handler: Any, *, db: Database | None = None) -> None:
        self._handler = handler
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
        content = json.dumps(outcome, ensure_ascii=False) if isinstance(outcome, dict) else str(outcome)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_stub_{len(self.calls)}",
            provider_id="stub_prov",
            model_id=f"stub_{purpose}",
        )


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


def _make_24h_slots(room_id: str = "home_living", activity_prefix: str = "日常安排") -> list[dict[str, Any]]:
    return [
        {
            "hour": h,
            "room_id": "home_char_a_bedroom" if h < 7 or h >= 23 else room_id,
            "activity": "在自己房间安静睡觉" if h < 7 or h >= 23 else f"{activity_prefix}_{h:02d}",
            "detail_note": "",
            "companion_with": [],
        }
        for h in range(24)
    ]


async def _init_base_db(tmp_path: Path) -> tuple[Settings, Database, SecretManager]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="HardeningTestPassword!9")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    # Place user in bedroom so proactive phone DMs from chars in home_living/other rooms are not blocked by same-room guard.
    await db.set_config("user_room_id", "home_my_bedroom")
    secrets = SecretManager(settings.secret_path)

    now = utc_now_iso()
    chars = [
        (
            "char_a",
            "林汐",
            "昼伏夜出的傲娇吸血鬼插画师",
            "<Role_Profile>\n林汐是嘴硬心软的傲娇吸血鬼画师，习惯深夜画插画喝冰红茶，非常怕晒太阳，说话带一点矜持的俏皮。\n</Role_Profile>\n<Output_Constraints>\n这段输出约束绝不能注入到后台 prompt 中。\n</Output_Constraints>",
            '{"bedroom_room_id":"home_char_a_bedroom","wake_hour":12,"sleep_hour":3}',
            0,
            "home_living",
        ),
        (
            "char_b",
            "白桃",
            "爱吃奶油布丁的粘人水史莱姆",
            "<Role_Profile>\n白桃是软乎乎的水属性史莱姆，爱穿宽大白色猫耳卫衣，最喜欢窝在屋里吃草莓布丁和吐槽姐姐，语气温软黏人。\n</Role_Profile>\n<Output_Constraints>\n禁止泄露这段尾部约束。\n</Output_Constraints>",
            '{"bedroom_room_id":"home_char_b_bedroom","wake_hour":9,"sleep_hour":23}',
            1,
            "home_char_b_bedroom",
        ),
        (
            "char_c",
            "苏晚晴",
            "安静温柔的独立书店常客",
            "<Role_Profile>\n苏晚晴语调沉静温和，爱喝手冲咖啡与逛书店二楼露台，偶尔会用冷幽默打趣大家，习惯随身带速写本。\n</Role_Profile>",
            '{"bedroom_room_id":"home_living","wake_hour":8,"sleep_hour":22}',
            2,
            "cafe_window",
        ),
    ]
    for cid, name, bio, persona, routine, order_idx, room_id in chars:
        await db.execute_write(
            """
            INSERT INTO characters (
              id, name, aliases_json, short_bio, persona_text,
              default_routine_json, tts_provider, tts_voice_id, tts_config_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES (?, ?, '[]', ?, ?, ?, 'fish_audio', 'voice_stub', '{}', ?, 1, ?, ?)
            """,
            (cid, name, bio, persona, routine, order_idx, now, now),
        )
        await db.execute_write(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
              mood_updated_at, sleep_state, busy_until, conditions_json,
              input_epoch, updated_at
            )
            VALUES (?, ?, '翻看画册', 'planned', 80, 6.2, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 0, ?)
            """,
            (cid, room_id, now, now),
        )
    return settings, db, secrets


# ---------------------------------------------------------------------------
# 1. P0-1: judged_drop Cooldown + Daily Cap + Transient Exclusion [STUB]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_judged_drop_cooldown_dedupe_and_daily_cap_and_transient_exclusion(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """[STUB] judged_drop stops 30-min infinite retry storms via 6h dedupe cooldown + daily drop cap."""
    settings, db, secrets = await _init_base_db(tmp_path)
    ntfy_reqs: list[httpx.Request] = []
    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: (ntfy_reqs.append(req) or httpx.Response(200, json={"id": "ok"})))
    )
    try:
        await save_proactive_config(
            db,
            secrets,
            {
                "enabled": True,
                "quiet_start": "23:30",
                "quiet_end": "08:00",
                "cooldown_minutes": 0,
                "daily_limit_per_char": 10,
                "unanswered_pause_after": 10,
                "ntfy_enabled": True,
                "ntfy_url": "http://127.0.0.1:8415",
                "ntfy_topic": "rp_test_topic",
                "ntfy_token": "tk_test_1234",
            },
        )
        judge_mode = {"decision": "drop", "score": 35}
        stub_llm = _StubLLM(
            lambda _call, _n: {
                "decision": judge_mode["decision"],
                "score": judge_mode["score"],
                "reason": "内容机械生硬" if judge_mode["decision"] == "drop" else "自然贴合人设",
            },
            db=db,
        )
        ws_hub = _RecordingWSHub()
        engine = ProactiveEngine(
            db=db,
            settings=settings,
            secrets=secrets,
            timeline_service=TimelineService(db=db, settings=settings),
            persona_judge=PersonaJudge(llm_client=stub_llm, settings=settings, timeout_seconds=1.0),
            dispatcher=PushDispatcher(db, settings, secrets, ws_hub=ws_hub, http_client=http_client),
            llm_client=stub_llm,
            ws_hub=ws_hub,
        )

        t0 = datetime(2026, 12, 5, 10, 0, tzinfo=TZ)
        dedupe = build_dedupe_key("idle_care", "char_a", local_date="2026-12-05")

        # Attempt 1: PersonaJudge drops -> 1 LLM call, 1 judged_drop DB row
        res1 = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="care",
            draft="今天风有点冷，你忙完记得喝点热的呀。",
            dedupe_key=dedupe,
            now=t0,
        )
        assert res1.allowed is False
        assert res1.gate == "persona_judge"
        assert len(stub_llm.calls) == 1
        cnt_after_1 = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM proactive_records"))["cnt"])
        assert cnt_after_1 == 1

        # Attempt 2 (30 min later, same dedupe_key): MUST be blocked by judged_drop_cooldown (0 LLM, 0 new DB rows!)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.proactive.engine"):
            res2 = await engine.evaluate_opportunity(
                character_id="char_a",
                intent="care",
                draft="今天风有点冷，你忙完记得喝点热的呀。",
                dedupe_key=dedupe,
                now=t0 + timedelta(minutes=30),
            )
        assert res2.allowed is False
        assert res2.reason == "judged_drop_cooldown"
        assert res2.gate == "judged_drop_cooldown"
        assert res2.record_id is None
        assert res2.detail is not None and res2.detail["scope"] == "dedupe_key"
        assert len(stub_llm.calls) == 1, "Cooldown must prevent burning PersonaJudge again"
        cnt_after_2 = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM proactive_records"))["cnt"])
        assert cnt_after_2 == 1, "Cooldown skip must not bloat proactive_records"
        assert any('reason="judged_drop_cooldown"' in r.message for r in caplog.records)

        # Reverse check: After 6h cooldown expires (+6h 5m), same dedupe_key IS allowed again!
        judge_mode.update({"decision": "send", "score": 90})
        res3 = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="care",
            draft="忙了一整天啦，晚上想吃点什么热乎的吗？",
            dedupe_key=dedupe,
            now=t0 + timedelta(hours=6, minutes=5),
        )
        assert res3.allowed is True
        assert res3.action == "sent"
        assert len(stub_llm.calls) == 2

        # Reverse check: Transient user_rest_silence drop does NOT trigger judged_drop_cooldown once cleared
        t_sil = datetime(2026, 12, 6, 14, 0, tzinfo=TZ)
        until_iso = (t_sil + timedelta(hours=2)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        await db.set_config(USER_REST_SILENCE_KEY, {"until": until_iso, "reason": "user_rest_nap"})
        dedupe_sil = "idle_care:char_b:2026-12-06"
        res_sil = await engine.evaluate_opportunity(
            character_id="char_b",
            intent="care",
            draft="午后阳光正好，你醒了没呀？",
            dedupe_key=dedupe_sil,
            now=t_sil,
        )
        assert res_sil.allowed is False and res_sil.gate == "user_rest_silence"
        await db.set_config(USER_REST_SILENCE_KEY, None)
        res_after_sil = await engine.evaluate_opportunity(
            character_id="char_b",
            intent="care",
            draft="午后阳光正好，你醒了没呀？",
            dedupe_key=dedupe_sil,
            now=t_sil + timedelta(minutes=20),
        )
        assert res_after_sil.allowed is True

        # Per-character same-day judged_drop cap (configure cap=3 -> 4th distinct dedupe_key skipped!)
        await db.set_config("proactive_judged_drop_daily_limit", 3)
        judge_mode.update({"decision": "drop", "score": 40})
        t_cap = datetime(2026, 12, 7, 11, 0, tzinfo=TZ)
        calls_before = len(stub_llm.calls)
        for i in range(3):
            r_drop = await engine.evaluate_opportunity(
                character_id="char_c",
                intent="schedule",
                draft=f"书店窗边挺安静的_{i}",
                dedupe_key=f"cap_test_key_{i}",
                now=t_cap + timedelta(minutes=i * 5),
            )
            assert r_drop.allowed is False and r_drop.gate == "persona_judge"
        assert len(stub_llm.calls) == calls_before + 3

        # 4th distinct dedupe_key same day -> blocked immediately by character_daily_limit with 0 LLM calls!
        r_capped = await engine.evaluate_opportunity(
            character_id="char_c",
            intent="schedule",
            draft="第四次尝试必须被当日上限熔断",
            dedupe_key="cap_test_key_4",
            now=t_cap + timedelta(minutes=25),
        )
        assert r_capped.allowed is False
        assert r_capped.reason == "judged_drop_cooldown"
        assert r_capped.detail is not None and r_capped.detail["scope"] == "character_daily_limit"
        assert len(stub_llm.calls) == calls_before + 3
    finally:
        await http_client.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 2. P0-1: auto_voice_autonomous TTS Integration & Failure Isolation [STUB]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_proactive_auto_voice_autonomous_and_error_isolation(tmp_path: Path) -> None:
    """[STUB] Approved proactive message triggers async TTS + message.audio_ready; TTS failure never breaks push."""
    settings, db, secrets = await _init_base_db(tmp_path)
    ntfy_reqs: list[httpx.Request] = []
    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: (ntfy_reqs.append(req) or httpx.Response(200, json={"id": "ok"})))
    )
    try:
        await save_proactive_config(
            db,
            secrets,
            {
                "enabled": True,
                "cooldown_minutes": 0,
                "daily_limit_per_char": 10,
                "unanswered_pause_after": 10,
                "ntfy_enabled": True,
                "ntfy_url": "http://127.0.0.1:8415",
                "ntfy_topic": "rp_tts_topic",
                "ntfy_token": "tk_tts_1234",
            },
        )
        stub_llm = _StubLLM(lambda _c, _n: {"decision": "send", "score": 92, "reason": "自然贴合"}, db=db)

        class _StubTTS:
            def __init__(self, *, allow: bool = True, fail: bool = False) -> None:
                self.allow = allow
                self.fail = fail
                self.policy_calls: list[dict[str, Any]] = []
                self.synth_calls: list[dict[str, Any]] = []

            async def should_auto_voice(self, *, channel: str, autonomous: bool = False) -> bool:
                self.policy_calls.append({"channel": channel, "autonomous": autonomous})
                return self.allow and autonomous

            async def synthesize(self, *, message_id: int, character_id: str, text: str) -> dict[str, Any]:
                self.synth_calls.append({"message_id": message_id, "character_id": character_id, "text": text})
                if self.fail:
                    raise RuntimeError("simulated TTS upstream outage")
                return {"asset_id": f"aud_pro_{message_id}", "audio_url": f"/api/audio/aud_pro_{message_id}", "cached": False}

        ws_hub = _RecordingWSHub()
        tts_ok = _StubTTS(allow=True, fail=False)
        engine = ProactiveEngine(
            db=db,
            settings=settings,
            secrets=secrets,
            timeline_service=TimelineService(db=db, settings=settings),
            persona_judge=PersonaJudge(llm_client=stub_llm, settings=settings, timeout_seconds=1.0),
            dispatcher=PushDispatcher(db, settings, secrets, ws_hub=ws_hub, http_client=http_client),
            llm_client=stub_llm,
            ws_hub=ws_hub,
            tts_service=tts_ok,
        )

        t0 = datetime(2026, 12, 5, 14, 0, tzinfo=TZ)
        res_ok = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="care",
            draft="窗外光线柔和下来了，你忙完要不要歇会儿？",
            dedupe_key="voice_auto_1",
            now=t0,
        )
        await engine.flush_voice_tasks()

        assert res_ok.allowed is True and res_ok.action == "sent"
        assert tts_ok.policy_calls == [{"channel": "phone", "autonomous": True}]
        assert len(tts_ok.synth_calls) == 1
        assert tts_ok.synth_calls[0]["message_id"] == res_ok.message_id
        audio_events = [p for et, p in ws_hub.events if et == "message.audio_ready"]
        assert len(audio_events) == 1
        assert audio_events[0]["message_id"] == res_ok.message_id
        assert audio_events[0]["audio_asset_id"] == f"aud_pro_{res_ok.message_id}"

        # Reverse check 1: auto_voice_autonomous disabled -> 0 synthesize calls
        ws_hub.events.clear()
        tts_off = _StubTTS(allow=False)
        engine.tts_service = tts_off
        res_off = await engine.evaluate_opportunity(
            character_id="char_b",
            intent="care",
            draft="要不要一起吃奶油布丁呀？",
            dedupe_key="voice_auto_off",
            now=t0,
        )
        await engine.flush_voice_tasks()
        assert res_off.allowed is True and res_off.action == "sent"
        assert len(tts_off.synth_calls) == 0
        assert not any(et == "message.audio_ready" for et, _ in ws_hub.events)

        # Reverse check 2: TTS exception is caught & NEVER affects push delivery
        ws_hub.events.clear()
        tts_boom = _StubTTS(allow=True, fail=True)
        engine.tts_service = tts_boom
        res_boom = await engine.evaluate_opportunity(
            character_id="char_c",
            intent="care",
            draft="书店二楼风挺舒服的，你今天顺心吗？",
            dedupe_key="voice_auto_boom",
            now=t0,
        )
        await engine.flush_voice_tasks()
        assert res_boom.allowed is True and res_boom.action == "sent"
        assert len(tts_boom.synth_calls) == 1
        assert not any(et == "message.audio_ready" for et, _ in ws_hub.events)
    finally:
        await http_client.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 3. P0-1: PersonaJudge Configurable 25s Timeout + Fail-Closed Alerting [STUB]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_persona_judge_configurable_timeout_and_consecutive_fail_closed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """[STUB] Default timeout raised to 25.0s, dynamically configurable from DB, fail-closed on consecutive timeouts."""
    settings, db, _secrets = await _init_base_db(tmp_path)
    try:
        recorded_timeouts: list[float] = []

        async def _slow_or_ok(call: dict[str, Any], n: int) -> Any:
            recorded_timeouts.append(float(call["params"]["timeout_s"]))
            if n <= 3:
                await asyncio.sleep(0.25)
                return {"decision": "send", "score": 95, "reason": "too late"}
            return {"decision": "send", "score": 89, "reason": "ok"}

        stub_llm = _StubLLM(_slow_or_ok, db=db)
        judge = PersonaJudge(llm_client=stub_llm, settings=settings)
        assert judge.timeout_seconds == DEFAULT_PERSONA_JUDGE_TIMEOUT_SECONDS == 25.0

        # Dynamically override timeout via system_config without restarting or reconstructing judge
        await db.set_config("persona_judge_timeout_seconds", 0.06)

        with caplog.at_level(logging.WARNING, logger="app.proactive.persona_judge"):
            for expected_streak in (1, 2, 3):
                verdict = await judge.evaluate(
                    character_id="char_a",
                    character_name="林汐",
                    draft="今晚画完草图想跟你聊聊，你还没睡吧？",
                    intent="care",
                )
                assert verdict.allow is False
                assert verdict.decision == "drop"
                assert verdict.source == "fail_closed_timeout"
                assert judge.health_stats["consecutive_timeouts"] == expected_streak

        assert recorded_timeouts[:3] == [0.06, 0.06, 0.06]
        assert any(
            r.levelno == logging.ERROR and "consecutive_timeouts=3" in r.message for r in caplog.records
        ), "3 consecutive timeouts must emit ERROR diagnostic log"

        # Once model recovers with a valid verdict, consecutive counters reset to 0
        await db.set_config("persona_judge_timeout_seconds", 2.0)
        v_ok = await judge.evaluate(
            character_id="char_a",
            character_name="林汐",
            draft="今晚画完草图想跟你聊聊，你还没睡吧？",
            intent="care",
        )
        assert v_ok.allow is True
        assert judge.health_stats["consecutive_timeouts"] == 0
        assert judge.health_stats["consecutive_failures"] == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. P0-1: Natural Room Names + Dynamic Fast Drafting + Skip on Failure [STUB]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_background_life_dynamic_drafting_natural_rooms_and_skip_on_failure(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """[STUB] Natural Chinese room names (no '角色B的卧室'), utility_default->backstage draft, skip on failure."""
    settings, db, secrets = await _init_base_db(tmp_path)
    ntfy_reqs: list[httpx.Request] = []
    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: (ntfy_reqs.append(req) or httpx.Response(200, json={"id": "ok"})))
    )
    try:
        # Pure helper check: NEVER emits raw placeholders
        owners = {"home_char_a_bedroom": ("char_a", "林汐"), "home_char_b_bedroom": ("char_b", "白桃")}
        assert (
            _naturalize_room_name(
                "home_char_b_bedroom",
                {"place_id": "home", "place_name": "主角的家", "room_name": "角色B的卧室"},
                char_id="char_b",
                char_bedroom_id="home_char_b_bedroom",
                bedroom_owner_by_room_id=owners,
            )
            == "自己房间"
        )
        assert (
            _naturalize_room_name(
                "home_char_a_bedroom",
                {"place_id": "home", "place_name": "主角的家", "room_name": "角色A的卧室"},
                char_id="char_b",
                char_bedroom_id="home_char_b_bedroom",
                bedroom_owner_by_room_id=owners,
            )
            == "林汐的房间"
        )
        assert (
            _naturalize_room_name(
                "home_living",
                {"place_id": "home", "place_name": "主角的家", "room_name": "客厅"},
                char_id="char_b",
            )
            == "客厅"
        )
        assert (
            _naturalize_room_name(
                "cafe_window",
                {"place_id": "cafe", "place_name": "街角咖啡馆", "room_name": "窗边卡座"},
                char_id="char_b",
            )
            == "街角咖啡馆的窗边卡座"
        )

        # Keep only char_b enabled and seed 24h slots moving char_b from living room -> home_char_b_bedroom at 14:00
        await db.execute_write("UPDATE characters SET enabled = 0 WHERE id IN ('char_a', 'char_c')")
        await db.execute_write("UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_b'")
        await db.set_config("town_weather_by_date", {"2026-12-05": "初冬微阴"})
        now_iso = utc_now_iso()
        for h in range(24):
            rid = "home_char_b_bedroom" if h in (14, 15) else "home_living"
            act = "窝在床上听雨看番" if h == 14 else ("裹着猫耳卫衣打盹前的发呆" if h == 15 else "在客厅吃布丁")
            await db.execute_write(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, room_id, activity, detail_note,
                  companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES ('char_b', '2026-12-05', ?, ?, ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                """,
                (h, rid, act, now_iso),
            )

        await save_proactive_config(
            db,
            secrets,
            {
                "enabled": True,
                "cooldown_minutes": 0,
                "daily_limit_per_char": 5,
                "unanswered_pause_after": 5,
                "base_interval_minutes": 5,
                "ntfy_enabled": True,
                "ntfy_url": "http://127.0.0.1:8415",
                "ntfy_topic": "rp_draft_topic",
                "ntfy_token": "tk_draft_1234",
            },
        )

        # Case 1 (14:00): utility_default fails -> falls back to backstage -> natural draft -> PersonaJudge approves!
        draft_mode = {"fail_all": False}

        def _draft_and_judge(call: dict[str, Any], _n: int) -> Any:
            if call["purpose"] == "persona_judge":
                return {"decision": "send", "score": 91, "reason": "人设自然贴切"}
            if draft_mode["fail_all"]:
                raise RuntimeError("fast model unavailable")
            if call["purpose"] == "utility_default":
                raise AppError("ERR_MODEL_ROUTE_UNCONFIGURED", "utility_default未配置", status_code=400)
            # backstage fallback succeeds
            prompt_text = call["messages"][-1]["content"]
            assert "角色B的卧室" not in prompt_text
            assert "主角的家·" not in prompt_text
            assert "自己房间" in prompt_text
            assert "白桃" in prompt_text and "初冬微阴" in prompt_text
            return "外面阴阴的，我缩回自己房间准备看番啦，你这会儿在忙什么呀？"

        stub_llm = _StubLLM(_draft_and_judge, db=db)
        ws_hub = _RecordingWSHub()
        schedule_service = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)
        proactive_engine = ProactiveEngine(
            db=db,
            settings=settings,
            secrets=secrets,
            timeline_service=TimelineService(db=db, settings=settings),
            persona_judge=PersonaJudge(llm_client=stub_llm, settings=settings, timeout_seconds=1.0),
            dispatcher=PushDispatcher(db, settings, secrets, ws_hub=ws_hub, http_client=http_client),
            llm_client=stub_llm,
            ws_hub=ws_hub,
        )
        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=schedule_service,
            ws_hub=ws_hub,
            proactive_engine=proactive_engine,
            llm_client=stub_llm,
        )

        tick_14 = await scheduler.run_tick(now=datetime(2026, 12, 5, 14, 0, tzinfo=TZ))
        assert tick_14["proactive_sent"] == 1
        assert [c["purpose"] for c in stub_llm.calls] == ["utility_default", "backstage", "persona_judge"]
        saved_msg = await db.fetchone("SELECT content FROM timeline_messages WHERE is_proactive = 1")
        assert saved_msg is not None
        assert "缩回自己房间准备看番啦" in saved_msg["content"]
        assert "角色B的卧室" not in saved_msg["content"]

        # Case 2 (15:00): Move back to home_living then to cafe_window; BOTH draft purposes fail -> MUST skip PersonaJudge!
        await db.execute_write(
            "UPDATE schedule_slots SET room_id = 'cafe_window', activity = '靠窗喝热可可' "
            "WHERE character_id = 'char_b' AND local_date = '2026-12-05' AND hour = 15"
        )
        draft_mode["fail_all"] = True
        stub_llm.calls.clear()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            tick_15 = await scheduler.run_tick(now=datetime(2026, 12, 5, 15, 0, tzinfo=TZ))

        assert tick_15["proactive_sent"] == 0
        assert len(tick_15["proactive"]) == 1
        assert tick_15["proactive"][0]["gate"] == "dynamic_draft"
        assert tick_15["proactive"][0]["reason"] == "draft_failed"
        assert [c["purpose"] for c in stub_llm.calls] == ["utility_default", "backstage"]
        assert not any(c["purpose"] == "persona_judge" for c in stub_llm.calls), "Must NEVER waste PersonaJudge on failed draft"
        assert any("dynamic draft failed" in r.message for r in caplog.records)
    finally:
        await http_client.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 5. P0-3: Schedule Transient Retry + Utility Fallback + Honest source='fallback' [STUB]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schedule_service_transient_retry_utility_fallback_and_honest_fallback_source(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """[STUB] Timeout/5xx/response.failed retries once -> falls back to utility_default -> honest source='fallback'."""
    settings, db, _secrets = await _init_base_db(tmp_path)
    try:
        ws_hub = _RecordingWSHub()
        now_dt = datetime(2026, 12, 5, 0, 5, tzinfo=TZ)

        # Case A: Primary hits ReadTimeout -> retry 1 on schedule_planner succeeds -> source='daily_gen'
        payload_ok = {
            "town_weather": "冬夜晴冷",
            "daily_outfit": "哥特黑红长裙配暗色披肩",
            "slots": _make_24h_slots("home_living", "深夜画插画"),
        }
        seq_a = [httpx.ReadTimeout("read timed out after 120s"), payload_ok]
        llm_a = _StubLLM(lambda _c, n: seq_a[n - 1], db=db)
        svc_a = ScheduleService(
            db=db, settings=settings, llm_client=llm_a, ws_hub=ws_hub, transient_retry_backoff_seconds=0.0
        )
        res_a = await svc_a.generate_daily_schedule("char_a", local_date="2026-12-05", now=now_dt)
        assert [c["purpose"] for c in llm_a.calls] == ["schedule_planner", "schedule_planner"]
        assert res_a["transient_retry_used"] is True
        assert res_a["utility_fallback_used"] is False
        assert res_a["fallback_used"] is False
        rows_a = await db.fetchall(
            "SELECT source FROM schedule_slots WHERE character_id='char_a' AND local_date='2026-12-05'"
        )
        assert len(rows_a) == 24 and all(r["source"] == "daily_gen" for r in rows_a)

        # Case B: Primary 503 + Retry 1 response.failed -> falls back to utility_default -> succeeds -> source='daily_gen'
        payload_ok_b = {
            "town_weather": "冬夜晴冷",
            "daily_outfit": "白色猫耳卫衣配浅蓝棉袜",
            "slots": [
                {
                    "hour": h,
                    "room_id": "home_char_b_bedroom" if h < 9 or h >= 23 else "cafe_window",
                    "activity": "在自己房间安静睡觉" if h < 9 or h >= 23 else f"吃布丁画涂鸦_{h:02d}",
                    "detail_note": "",
                    "companion_with": [],
                }
                for h in range(24)
            ],
        }
        seq_b = [
            AppError("ERR_UPSTREAM_HTTP", "HTTP 503", status_code=502, detail={"upstream_status": 503}),
            AppError("ERR_PSEUDO_SUCCESS_ERROR", "检测到 Responses 上游错误事件 (response.failed)", status_code=502),
            payload_ok_b,
        ]
        llm_b = _StubLLM(lambda _c, n: seq_b[n - 1], db=db)
        svc_b = ScheduleService(
            db=db, settings=settings, llm_client=llm_b, ws_hub=ws_hub, transient_retry_backoff_seconds=0.0
        )
        res_b = await svc_b.generate_daily_schedule("char_b", local_date="2026-12-05", now=now_dt)
        assert [c["purpose"] for c in llm_b.calls] == ["schedule_planner", "schedule_planner", "utility_default"]
        assert res_b["transient_retry_used"] is False
        assert res_b["utility_fallback_used"] is True
        assert res_b["fallback_used"] is False
        rows_b = await db.fetchall(
            "SELECT source FROM schedule_slots WHERE character_id='char_b' AND local_date='2026-12-05'"
        )
        assert len(rows_b) == 24 and all(r["source"] == "daily_gen" for r in rows_b)

        # Case C: Primary + Retry 1 + utility_default ALL fail -> honest source='fallback' in DB + warning log!
        seq_c = [
            httpx.ReadTimeout("timeout #1"),
            AppError("ERR_PSEUDO_SUCCESS_ERROR", "response.failed #2", status_code=502),
            AppError("ERR_UPSTREAM_NETWORK", "utility_default timeout #3", status_code=502),
        ]
        llm_c = _StubLLM(lambda _c, n: seq_c[n - 1], db=db)
        svc_c = ScheduleService(
            db=db, settings=settings, llm_client=llm_c, ws_hub=ws_hub, transient_retry_backoff_seconds=0.0
        )
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.world.schedule_service"):
            res_c = await svc_c.generate_daily_schedule("char_c", local_date="2026-12-05", now=now_dt)

        assert [c["purpose"] for c in llm_c.calls] == ["schedule_planner", "schedule_planner", "utility_default"]
        assert res_c["fallback_used"] is True
        rows_c = await db.fetchall(
            "SELECT source FROM schedule_slots WHERE character_id='char_c' AND local_date='2026-12-05'"
        )
        assert len(rows_c) == 24 and all(r["source"] == "fallback" for r in rows_c)
        assert any("source='fallback'" in r.message and "utility_default=" in r.message for r in caplog.records)

        # Reverse check: HTTP 429 strictly executes 0 retries (1 call total) and writes source='fallback'
        llm_429 = _StubLLM(
            lambda _c, _n: AppError("ERR_UPSTREAM_RATE_LIMITED", "429 rate limited", status_code=429),
            db=db,
        )
        svc_429 = ScheduleService(
            db=db, settings=settings, llm_client=llm_429, ws_hub=ws_hub, transient_retry_backoff_seconds=0.0
        )
        res_429 = await svc_429.generate_daily_schedule("char_c", local_date="2026-12-06", now=now_dt)
        assert len(llm_429.calls) == 1, "HTTP 429 must remain strictly 0-retry"
        assert res_429["fallback_used"] is True
        rows_429 = await db.fetchall(
            "SELECT source FROM schedule_slots WHERE character_id='char_c' AND local_date='2026-12-06'"
        )
        assert len(rows_429) == 24 and all(r["source"] == "fallback" for r in rows_429)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. P0-3: Heartbeat Fallback Self-Heal (Cap + Cooldown) & Concurrent Timeout [STUB]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_background_life_fallback_self_heal_cap_cooldown_and_concurrent_timeout(
    tmp_path: Path,
) -> None:
    """[STUB] Heartbeat heals fallback future slots with 2/day cap + cooldown, and isolates slow char timeouts."""
    settings, db, _secrets = await _init_base_db(tmp_path)
    try:
        await db.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_c'")
        today = "2026-12-05"
        now_iso = utc_now_iso()

        # Seed char_a with 24 fallback slots (hour 20 user-locked) and char_b with 24 fallback slots
        for cid in ("char_a", "char_b"):
            for h in range(24):
                locked = 1 if (cid == "char_a" and h == 20) else 0
                act = "用户锁定晚餐约定" if locked else f"模板活动_{h:02d}"
                await db.execute_write(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, room_id, activity, detail_note,
                      companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES (?, ?, ?, 'home_living', ?, '', '[]', 'planned', NULL, 'fallback', ?, ?)
                    """,
                    (cid, today, h, act, locked, now_iso),
                )

        # Part A: char_a fails twice -> hits 2/day cap + 60m cooldown; char_b heals immediately on attempt 1!
        char_a_attempts = 0
        char_b_attempts = 0

        def _planner_handler(call: dict[str, Any], _n: int) -> Any:
            nonlocal char_a_attempts, char_b_attempts
            if call["character_id"] is None:
                return {}
            if call["character_id"] == "char_a":
                char_a_attempts += 1
                raise AppError("ERR_UPSTREAM_RATE_LIMITED", "429", status_code=429)
            if call["character_id"] == "char_b":
                char_b_attempts += 1
                return {
                    "town_weather": "冬日微晴",
                    "daily_outfit": "白色宽大猫耳卫衣配软底拖鞋",
                    "slots": _make_24h_slots("cafe_window", "自愈生成活动"),
                }
            return {}

        stub_llm = _StubLLM(_planner_handler, db=db)
        svc = ScheduleService(
            db=db, settings=settings, llm_client=stub_llm, transient_retry_backoff_seconds=0.0
        )
        scheduler = BackgroundLifeScheduler(
            db=db, settings=settings, schedule_service=svc, llm_client=stub_llm
        )

        # Tick 1 (10:00): both char_a (attempt 1, fails) & char_b (attempt 1, succeeds!) run
        t1 = await scheduler.run_tick(now=datetime(2026, 12, 5, 10, 0, tzinfo=TZ))
        assert char_a_attempts == 1
        assert char_b_attempts == 1
        assert "char_b" in t1["fallback_healed_schedules"]
        assert "char_a" not in t1["fallback_healed_schedules"]

        # char_b past hours (<10) preserved as fallback, future unlocked hours (>=10) upgraded to daily_gen!
        b_future = await db.fetchall(
            "SELECT source FROM schedule_slots WHERE character_id='char_b' AND local_date=? AND hour >= 10",
            (today,),
        )
        assert len(b_future) == 14 and all(r["source"] == "daily_gen" for r in b_future)

        # char_a locked hour 20 strictly preserved!
        a_20 = await db.fetchone(
            "SELECT activity, locked_by_user FROM schedule_slots WHERE character_id='char_a' AND local_date=? AND hour=20",
            (today,),
        )
        assert a_20 is not None and a_20["activity"] == "用户锁定晚餐约定" and int(a_20["locked_by_user"]) == 1

        # Tick 2 (10:30, inside 60-min cooldown): char_a MUST NOT retry; char_b already healed!
        await scheduler.run_tick(now=datetime(2026, 12, 5, 10, 30, tzinfo=TZ))
        assert char_a_attempts == 1
        assert char_b_attempts == 1

        # Tick 3 (11:30, past 60-min cooldown): char_a attempt 2/2 runs (fails again)
        await scheduler.run_tick(now=datetime(2026, 12, 5, 11, 30, tzinfo=TZ))
        assert char_a_attempts == 2

        # Tick 4 (13:00, past cooldown but daily cap 2/2 reached): char_a MUST NOT retry again!
        await scheduler.run_tick(now=datetime(2026, 12, 5, 13, 0, tzinfo=TZ))
        assert char_a_attempts == 2

        # Part B: Concurrent multi-character schedule generation with per-character timeout isolation
        await db.execute_write("UPDATE characters SET enabled = 1 WHERE id = 'char_c'")
        next_day = "2026-12-06"

        async def _slow_a_fast_bc(call: dict[str, Any], _n: int) -> Any:
            if call["character_id"] == "char_a":
                await asyncio.sleep(2.0)  # exceeds 0.15s timeout!
            return {
                "town_weather": "晴冷",
                "daily_outfit": "米白厚毛衣",
                "slots": _make_24h_slots("home_living", "次日并发日程"),
            }

        llm_conc = _StubLLM(_slow_a_fast_bc, db=db)
        svc_conc = ScheduleService(
            db=db, settings=settings, llm_client=llm_conc, transient_retry_backoff_seconds=0.0
        )
        sched_conc = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=svc_conc,
            llm_client=llm_conc,
            schedule_char_timeout_seconds=0.15,
        )

        loop = asyncio.get_running_loop()
        t_start = loop.time()
        res_next = await sched_conc.run_tick(now=datetime(2026, 12, 6, 0, 5, tzinfo=TZ))
        elapsed = loop.time() - t_start

        assert elapsed < 1.0, f"Concurrent timeout should not wait for 2.0s hung char_a (took {elapsed:.2f}s)"
        assert "char_b" in res_next["generated_schedules"]
        assert "char_c" in res_next["generated_schedules"]
        assert "char_a" not in res_next["generated_schedules"]
        b_next = await db.fetchall(
            "SELECT COUNT(*) AS cnt FROM schedule_slots WHERE character_id='char_b' AND local_date=?",
            (next_day,),
        )
        assert int(b_next[0]["cnt"]) == 24
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. P2: Backstage Persona Injection, Recaps, Cooldown & 2~3 Multi-Char [STUB]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backstage_persona_injection_recaps_cooldown_and_three_characters(
    tmp_path: Path,
) -> None:
    """[STUB] Backstage injects core persona (<=400 chars) + today's recaps, enforces room/hour cooldown, supports 2~3 chars."""
    settings, db, _secrets = await _init_base_db(tmp_path)
    try:
        # Put all 3 enabled characters in park_path and awake
        await db.execute_write("UPDATE character_states SET room_id = 'park_path', sleep_state = 'awake'")

        captured_prompts: list[str] = []

        def _bs_handler(call: dict[str, Any], n: int) -> dict[str, Any]:
            captured_prompts.append(call["messages"][-1]["content"])
            if n == 1:
                return {
                    "turns": [
                        {"speaker_id": "char_a", "content": "树荫下风还挺凉的，还好没出大太阳。"},
                        {"speaker_id": "char_b", "content": "姐姐袖口拉那么长，要不要分你半块奶油布丁呀？"},
                        {"speaker_id": "char_c", "content": "你们俩一出门就拌嘴，我先画张梧桐树速写。"},
                    ]
                }
            return {
                "turns": [
                    {"speaker_id": "char_c", "content": "刚才书店新到了一批水彩纸，午后要不要顺路去看看？"},
                    {"speaker_id": "char_a", "content": "哼，要是有深红色颜料我倒可以顺便瞧一眼。"},
                    {"speaker_id": "char_b", "content": "那我跟着去买草莓味的小零食！"},
                ]
            }

        stub_llm = _StubLLM(_bs_handler, db=db)
        ws_hub = _RecordingWSHub()
        svc = BackstageService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)

        # Scene 1 at 07:04: all 3 characters included, core persona injected (without Output_Constraints!)
        t_0704 = datetime(2026, 12, 5, 7, 4, tzinfo=TZ)
        res1 = await svc.maybe_run_backstage_theater(now=t_0704)
        assert res1["triggered"] is True
        assert res1["room_id"] == "park_path"
        assert res1["character_ids"] == ["char_a", "char_b", "char_c"]
        assert res1["turn_count"] == 3
        assert len(captured_prompts) == 1

        p1 = captured_prompts[0]
        assert "核心人设摘要：" in p1
        assert "傲娇吸血鬼画师" in p1 or "嘴硬心软的傲娇吸血鬼画师" in p1
        assert "水属性史莱姆" in p1
        assert "随身带速写本" in p1
        assert "这段输出约束绝不能注入" not in p1
        assert "禁止泄露这段尾部约束" not in p1

        # Scene 2 at 07:42 (same hour 07 & same room park_path): BLOCKED by same_room_cooldown (0 LLM calls!)
        t_0742 = datetime(2026, 12, 5, 7, 42, tzinfo=TZ)
        res2 = await svc.maybe_run_backstage_theater(now=t_0742)
        assert res2["triggered"] is False
        assert res2["skipped_reason"] == "same_room_cooldown"
        assert len(stub_llm.calls) == 1

        # Scene 3 at 08:04 (exact 60 min after 07:04 start, even though turn 3 was at 07:04:02): triggers AND injects 07:04 1-line recap!
        t_0804 = datetime(2026, 12, 5, 8, 4, tzinfo=TZ)
        res3 = await svc.maybe_run_backstage_theater(now=t_0804)
        assert res3["triggered"] is True
        assert len(stub_llm.calls) == 2
        p2 = captured_prompts[1]
        assert "今日已演绎过的幕后小剧场提要" in p2
        assert "07:04" in p2
        assert "树荫下风还挺凉的" in p2

        # Non-first-2 selection check: move char_a away to home_living; char_b & char_c share cafe_window -> still triggers!
        await db.execute_write("UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'cafe_window' WHERE character_id IN ('char_b', 'char_c')"
        )
        t_0920 = datetime(2026, 12, 5, 9, 20, tzinfo=TZ)
        res4 = await svc.maybe_run_backstage_theater(now=t_0920)
        assert res4["triggered"] is True
        assert res4["room_id"] == "cafe_window"
        assert res4["character_ids"] == ["char_b", "char_c"]
    finally:
        await db.close()
