"""End-to-end integration tests for BackgroundLifeScheduler minute_sync user-promise runner.

Covers:
1. Production incident reproduction & fix verification:
   6 prior `decision_fail_closed` (HTTP 429) rows + active 10-min `recent_chat_cooldown`
   + live HTTP 429 on `decision_client` + 18:30 dinner reminder -> 18:29 (0 LLM) ->
   18:30 delivers through real ProactiveEngine + PushDispatcher -> `phone:dm:{char_id}`
   + stub `qq_bridge_service.deliver_proactive` -> 18:31 idempotent no-op.
2. Zero idle overhead when no pending promises exist (0 LLM calls).
3. Same-room auto-cancel (`cancelled_same_room`, 0 LLM calls).
4. Recalled / deleted `source_message_id` auto-cancel (`cancelled_recalled`, 0 LLM calls).
5. Character asleep deferral (no attempt increment, 0 LLM calls) -> wake-up fulfillment.
6. Precheck transient deferral (`user_rest_silence`, `character_busy`, `global_disabled`)
   with 0 draft tokens + precheck `duplicate_dedupe_key` reconciliation.
7. Overdue past 120m auto-expiry (`expired`, 0 LLM calls).
8. Draft fallback chain (`utility_default` `[SKIP]` -> `backstage` succeeds) &
   continuous draft failure 3-min retry cooldown -> 3rd attempt marks `failed`.
9. Non-reentrant `_promise_tick_lock` prevents duplicate triggers without blocking
   `run_minute_sync_tick` schedule progression.
10. Exception isolation (`_process_due_user_promises` error never breaks schedule sync),
    disabled character skip, and missing `proactive_engine` graceful deferral.

All SQLite, ScheduleService, TimelineService, PersonaJudge, ProactiveEngine, PushDispatcher,
promise_service, and BackgroundLifeScheduler logic executes for real. Only external LLM,
DecisionClient, QQ bridge, and ntfy HTTP transport use explicit [STUB] doubles.
"""

from __future__ import annotations

import asyncio
import json
import logging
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
from app.proactive.dispatcher import PushDispatcher, USER_REST_SILENCE_KEY, save_proactive_config
from app.proactive.engine import ProactiveEngine, ProactiveEvaluationResult
from app.proactive.persona_judge import PersonaJudge
from app.world.background_life import BackgroundLifeScheduler
from app.world.promise_service import (
    USER_PROMISES_CONFIG_KEY,
    normalize_promise_item,
    upsert_user_promises,
)
from app.world.rest_gate import record_manual_wake_hold
from app.world.schedule_service import ScheduleService
from app.world.transit_service import CharacterTransitService

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "PromiseRunnerTest!2026"
BASE_DATE = "2026-12-24"


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class _StubLLM:
    """[STUB] External LLM double recording every call."""

    def __init__(self, handler: Callable[[dict[str, Any], int], Any]) -> None:
        self._handler = handler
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
            "messages": list(messages),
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
            trace_id=f"tr_prm_{len(self.calls)}",
            provider_id="stub_prov",
            model_id=f"stub_{purpose}",
            latency_ms=5,
        )


class _StubDecisionClient:
    """[STUB] External DecisionClient double (can simulate HTTP 429 fail-closed storms)."""

    def __init__(self, handler: Callable[[dict[str, Any], int], Any]) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
        return True

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
        timeout_s: float | None = None,
        character_id: str | None = None,
        manifest: Any = None,
    ) -> Any:
        call = {
            "purpose": purpose,
            "state": state,
            "questions": questions,
            "timeout_s": timeout_s,
            "character_id": character_id,
            "manifest": manifest,
        }
        self.calls.append(call)
        outcome = self._handler(call, len(self.calls))
        if asyncio.iscoroutine(outcome):
            outcome = await outcome
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _StubQQBridge:
    """[STUB] External QQ bridge service capturing `deliver_proactive` payloads."""

    def __init__(self, *, suppress_ntfy: bool = True) -> None:
        self.suppress_ntfy = suppress_ntfy
        self.deliveries: list[dict[str, Any]] = []

    async def deliver_proactive(
        self,
        *,
        record_id: int,
        character_id: str,
        character_name: str,
        message_id: int,
        content: str,
        intent: str,
        room_key: str,
    ) -> dict[str, Any]:
        self.deliveries.append(
            {
                "record_id": record_id,
                "character_id": character_id,
                "character_name": character_name,
                "message_id": message_id,
                "content": content,
                "intent": intent,
                "room_key": room_key,
            }
        )
        return {"delivered": True, "suppress_ntfy": self.suppress_ntfy}


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        client_types: tuple[str, ...] | None = None,
    ) -> int:
        self.events.append((event_type, dict(payload)))
        return 1

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]


def _default_llm_handler(call: dict[str, Any], _n: int) -> Any:
    if call["purpose"] == "persona_judge":
        return {"decision": "send", "score": 92, "reason": "自然贴合人设且履行约定"}
    return "晚餐已经出锅啦，热乎乎的，快下楼吃饭吧～"


async def _load_all_promises(db: Database) -> list[dict[str, Any]]:
    raw = await db.get_config(USER_PROMISES_CONFIG_KEY, [])
    return list(raw) if isinstance(raw, list) else []


async def _find_promise(db: Database, promise_id: str) -> dict[str, Any]:
    for item in await _load_all_promises(db):
        if item.get("id") == promise_id:
            return item
    raise AssertionError(f"Promise {promise_id!r} not found in system_config")


async def _seed_schedule_slot(
    db: Database,
    *,
    character_id: str,
    local_date: str,
    hour: int,
    room_id: str,
    activity: str,
    start_minute: int = 0,
    duration_minutes: int = 60,
    detail_note: str = "",
    status: str = "planned",
) -> None:
    now_iso = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO schedule_slots (
          character_id, local_date, hour, start_minute, duration_minutes,
          room_id, activity, detail_note, status, source, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'daily_gen', ?)
        """,
        (
            character_id,
            local_date,
            hour,
            start_minute,
            duration_minutes,
            room_id,
            activity,
            detail_note,
            status,
            now_iso,
        ),
    )


async def _init_env(
    tmp_path: Path,
    *,
    subdir: str = "data",
    llm_handler: Callable[[dict[str, Any], int], Any] | None = None,
    decision_client: Any = None,
    user_room_id: str = "home_my_bedroom",
    char_room_id: str = "home_kitchen",
    char_sleep_state: str = "awake",
    char_activity: str = "在厨房准备平安夜晚餐",
    proactive_cfg: dict[str, Any] | None = None,
    attach_proactive_engine: bool = True,
    walk_seconds_per_hop: float = 0.0,
) -> dict[str, Any]:
    settings = Settings(
        data_dir=tmp_path / subdir,
        admin_password=TEST_PASSWORD,
        walk_seconds_per_hop=walk_seconds_per_hop,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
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
          'char_a', '林汐', '[]', NULL,
          '温柔细心、厨艺很好的同住室友',
          '<Role_Profile>\n林汐性格温和亲切，喜欢在厨房煲汤做饭，发消息口吻自然轻快。\n</Role_Profile>',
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
        VALUES (
          'char_a', ?, ?, 'planned',
          82, 6.8, 6.0, 6.0, 6.0,
          ?, ?, NULL, '[]', 0, ?
        )
        """,
        (char_room_id, char_activity, now_iso, char_sleep_state, now_iso),
    )
    await db.set_config("user_room_id", user_room_id)
    await db.set_config("system_timezone", "Asia/Shanghai")
    await db.set_config("town_weather_by_date", {BASE_DATE: "微寒晴朗，傍晚飘着零星小雪"})

    cfg: dict[str, Any] = {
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
        "ntfy_topic": "rp_promise_test_topic",
        "public_base_url": "https://town.example.com",
        "ntfy_token": "tk_promise_stub",
        "native_apk_push_enabled": False,
        "base_interval_minutes": 120,
    }
    if proactive_cfg:
        cfg.update(proactive_cfg)
    await save_proactive_config(db, secrets, cfg)

    ntfy_requests: list[httpx.Request] = []

    def _ntfy_stub(req: httpx.Request) -> httpx.Response:
        ntfy_requests.append(req)
        return httpx.Response(200, json={"id": f"ntfy_{len(ntfy_requests)}"})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_ntfy_stub))
    ws_hub = _RecordingWSHub()
    qq_bridge = _StubQQBridge(suppress_ntfy=True)
    stub_llm = _StubLLM(llm_handler or _default_llm_handler)

    timeline = TimelineService(db=db, settings=settings)
    transit = (
        CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=walk_seconds_per_hop)
        if walk_seconds_per_hop > 0.0
        else None
    )
    schedule_service = ScheduleService(
        db=db,
        settings=settings,
        llm_client=stub_llm,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    judge = PersonaJudge(
        llm_client=stub_llm,
        settings=settings,
        decision_client=decision_client,
        timeout_seconds=2.0,
    )
    dispatcher = PushDispatcher(
        db,
        settings,
        secrets,
        ws_hub=ws_hub,
        http_client=http_client,
        qq_bridge_service=qq_bridge,
    )
    engine = (
        ProactiveEngine(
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
        if attach_proactive_engine
        else None
    )
    scheduler = BackgroundLifeScheduler(
        db=db,
        settings=settings,
        schedule_service=schedule_service,
        ws_hub=ws_hub,
        proactive_engine=engine,
        llm_client=stub_llm,
        decision_client=decision_client,
        transit_service=transit,
        push_dispatcher=dispatcher,
    )

    return {
        "db": db,
        "settings": settings,
        "secrets": secrets,
        "http_client": http_client,
        "ntfy_requests": ntfy_requests,
        "ws_hub": ws_hub,
        "qq_bridge": qq_bridge,
        "llm": stub_llm,
        "timeline": timeline,
        "transit": transit,
        "schedule_service": schedule_service,
        "dispatcher": dispatcher,
        "engine": engine,
        "scheduler": scheduler,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["scheduler"].stop()
    if env.get("transit") is not None:
        await env["transit"].stop()
    await env["http_client"].aclose()
    await env["db"].close()


async def _create_promise(
    db: Database,
    *,
    character_id: str = "char_a",
    local_date: str = BASE_DATE,
    trigger_time: str = "18:30",
    purpose: str = "平安夜晚餐煮好了，发消息叫用户下楼吃饭",
    now_dt: datetime,
    source_message_id: int | None = None,
    target_room_id: str | None = "home_kitchen",
) -> dict[str, Any]:
    item = normalize_promise_item(
        {
            "local_date": local_date,
            "trigger_time": trigger_time,
            "purpose": purpose,
            "target_room_id": target_room_id,
            "source": "revisor",
        },
        character_id=character_id,
        tz=SH_TZ,
        now_utc=now_dt.astimezone(timezone.utc),
        source_room_key=f"phone:dm:{character_id}",
        source_message_id=source_message_id,
    )
    assert item is not None
    saved = await upsert_user_promises(
        db,
        character_id=character_id,
        new_promises=[item],
        now_utc=now_dt.astimezone(timezone.utc),
    )
    assert len(saved) == 1
    return saved[0]


@pytest.mark.asyncio
async def test_today_real_incident_end_to_end_delivery_and_idempotency(tmp_path: Path) -> None:
    """Reproduce production incident (6 HTTP 429 decision_fail_closed drops + recent chat cooldown + 18:30 dinner promise)."""
    # Simulate upstream DecisionClient still suffering HTTP 429 at 18:30!
    def _decision_429(_call: dict[str, Any], _n: int) -> Any:
        raise AppError("ERR_UPSTREAM_RATE_LIMIT", "HTTP 429 Too Many Requests", status_code=429)

    decision_stub = _StubDecisionClient(_decision_429)
    env = await _init_env(
        tmp_path,
        decision_client=decision_stub,
        user_room_id="home_my_bedroom",
        char_room_id="home_kitchen",
        char_activity="炖平安夜奶油蘑菇汤和烤鸡",
        proactive_cfg={"cooldown_minutes": 10, "daily_limit_per_char": 4},
    )
    try:
        db: Database = env["db"]
        timeline: TimelineService = env["timeline"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        qq_bridge: _StubQQBridge = env["qq_bridge"]
        llm: _StubLLM = env["llm"]

        # 1. Seed 6 prior `decision_fail_closed` (HTTP 429) judged_drop rows today
        for idx in range(6):
            ts_iso = _utc_iso(datetime(2026, 12, 24, 10 + idx, 0, tzinfo=SH_TZ))
            await db.execute_write(
                """
                INSERT INTO proactive_records (
                  character_id, intent, dedupe_key, status,
                  judge_result_json, message_id, delivery_channel,
                  fallback_used, error_text, created_at, updated_at
                )
                VALUES (?, 'schedule', ?, 'judged_drop', ?, NULL, NULL, 0, 'HTTP 429', ?, ?)
                """,
                (
                    "char_a",
                    f"daily_slot:char_a:{BASE_DATE}:{10 + idx}",
                    json.dumps(
                        {
                            "allow": False,
                            "decision": "drop",
                            "score": 0,
                            "reason": "HTTP 429 rate limited",
                            "source": "decision_fail_closed",
                        },
                        ensure_ascii=False,
                    ),
                    ts_iso,
                    ts_iso,
                ),
            )

        # 2. Simulate user chatting at 18:25 (inside 10-minute recent_chat_cooldown at 18:30!)
        chat_dt = datetime(2026, 12, 24, 18, 25, tzinfo=SH_TZ)
        chat_iso = _utc_iso(chat_dt)
        user_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id="home_my_bedroom",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="我先回房间歇会儿，晚饭做好了发消息叫我下楼吃饭呀",
            is_proactive=False,
        )
        await db.execute_write(
            "UPDATE timeline_messages SET created_at = ? WHERE id = ?",
            (chat_iso, int(user_msg["id"])),
        )
        reply_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id="home_kitchen",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="好呀，大概六点半出锅，做好了马上发消息喊你下楼！",
            is_proactive=False,
        )
        await db.execute_write(
            "UPDATE timeline_messages SET created_at = ? WHERE id = ?",
            (_utc_iso(chat_dt + timedelta(seconds=15)), int(reply_msg["id"])),
        )

        # 3. Persist the 18:30 promise linked to user_msg
        promise = await _create_promise(
            db,
            trigger_time="18:30",
            purpose="平安夜晚餐煮好了，发消息叫用户下楼吃饭",
            now_dt=chat_dt,
            source_message_id=int(user_msg["id"]),
        )
        pid = promise["id"]

        # 4. At 18:29: NOT due yet -> 0 LLM calls, 0 QQ deliveries
        tick_1829 = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 29, tzinfo=SH_TZ))
        assert tick_1829["user_promises"] == []
        assert len(llm.calls) == 0
        assert len(qq_bridge.deliveries) == 0
        assert (await _find_promise(db, pid))["status"] == "pending"

        # 5. At 18:30: Due on the dot -> drafts & delivers through real ProactiveEngine + PushDispatcher
        tick_1830 = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
        assert len(tick_1830["user_promises"]) == 1
        outcome = tick_1830["user_promises"][0]
        assert outcome["promise_id"] == pid
        assert outcome["status"] == "delivered"
        assert outcome["allowed"] is True
        assert outcome["message_id"] is not None

        # Verify draft LLM prompt injected persona, room, spatial relation, recent chat, and purpose
        draft_calls = [c for c in llm.calls if c["purpose"] == "utility_default"]
        assert len(draft_calls) == 1
        draft_user_prompt = draft_calls[0]["messages"][0]["content"]
        draft_sys_prompt = draft_calls[0]["system_prompt"]
        assert "平安夜晚餐煮好了，发消息叫用户下楼吃饭" in draft_user_prompt
        assert "温柔细心" in draft_user_prompt
        assert "厨房" in draft_user_prompt
        assert "同一栋家里" in draft_user_prompt
        assert "下楼吃饭呀" in draft_user_prompt
        assert "绝不要输出 [SKIP]" in draft_sys_prompt

        # Verify real timeline persistence on phone:dm:char_a
        dm_rows = await db.fetchall(
            """
            SELECT id, room_key, sender_type, sender_id, content, is_proactive
            FROM timeline_messages
            WHERE room_key = 'phone:dm:char_a' AND is_proactive = 1
            """
        )
        assert len(dm_rows) == 1
        delivered_msg = dm_rows[0]
        assert int(delivered_msg["id"]) == int(outcome["message_id"])
        assert delivered_msg["sender_type"] == "character"
        assert delivered_msg["sender_id"] == "char_a"
        assert "下楼吃饭" in delivered_msg["content"]

        # Verify QQ bridge received the proactive delivery directly
        assert len(qq_bridge.deliveries) == 1
        qq_item = qq_bridge.deliveries[0]
        assert qq_item["character_id"] == "char_a"
        assert qq_item["intent"] == "user_promise"
        assert qq_item["room_key"] == "phone:dm:char_a"
        assert qq_item["message_id"] == int(delivered_msg["id"])
        assert qq_item["content"] == delivered_msg["content"]

        # Verify persisted promise transitioned cleanly to delivered
        stored = await _find_promise(db, pid)
        assert stored["status"] == "delivered"
        assert stored["delivered_message_id"] == int(delivered_msg["id"])
        assert stored["attempts"] == 0

        # 6. At 18:31: strictly idempotent — no duplicate LLM call, no duplicate message or QQ push
        tick_1831 = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 31, tzinfo=SH_TZ))
        assert tick_1831["user_promises"] == []
        assert len(draft_calls) == len([c for c in llm.calls if c["purpose"] == "utility_default"])
        assert len(qq_bridge.deliveries) == 1
        all_proactive_dm = await db.fetchall(
            "SELECT id FROM timeline_messages WHERE room_key = 'phone:dm:char_a' AND is_proactive = 1"
        )
        assert len(all_proactive_dm) == 1
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_zero_idle_overhead_when_no_pending_promises(tmp_path: Path) -> None:
    """With zero pending promises, minute_sync executes 0 LLM calls and returns user_promises=[]."""
    env = await _init_env(tmp_path)
    try:
        res = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)
        )
        assert res["user_promises"] == []
        assert len(env["llm"].calls) == 0
        assert len(env["qq_bridge"].deliveries) == 0
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_same_room_auto_cancel_zero_llm(tmp_path: Path) -> None:
    """When character and user are already in the same room at trigger time, cancel with 0 LLM calls."""
    env = await _init_env(
        tmp_path,
        user_room_id="home_living",
        char_room_id="home_living",
    )
    try:
        db: Database = env["db"]
        created_at = datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ)
        promise = await _create_promise(db, trigger_time="18:30", now_dt=created_at)
        pid = promise["id"]

        res = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)
        )
        assert len(res["user_promises"]) == 1
        assert res["user_promises"][0]["status"] == "cancelled_same_room"
        assert len(env["llm"].calls) == 0
        assert len(env["qq_bridge"].deliveries) == 0

        stored = await _find_promise(db, pid)
        assert stored["status"] == "cancelled_same_room"
        assert stored["attempts"] == 0

        # Subsequent tick is a clean no-op
        res_next = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 31, tzinfo=SH_TZ)
        )
        assert res_next["user_promises"] == []
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_recalled_and_missing_source_message_auto_cancel_zero_llm(tmp_path: Path) -> None:
    """If source_message_id was recalled or deleted, cancel immediately with cancelled_recalled and 0 LLM calls."""
    env = await _init_env(tmp_path)
    try:
        db: Database = env["db"]
        timeline: TimelineService = env["timeline"]
        created_at = datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ)

        msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id="home_my_bedroom",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="六点半记得叫我吃饭",
            is_proactive=False,
        )
        # Mark source message recalled
        await db.execute_write(
            "UPDATE timeline_messages SET recalled_at = ? WHERE id = ?",
            (_utc_iso(created_at + timedelta(minutes=2)), int(msg["id"])),
        )

        prm_recalled = await _create_promise(
            db,
            trigger_time="18:30",
            purpose="六点半叫吃饭",
            now_dt=created_at,
            source_message_id=int(msg["id"]),
        )
        # Second promise pointing to a non-existent message id (distinct time to avoid 15m supersede)
        prm_missing = await _create_promise(
            db,
            trigger_time="18:50",
            purpose="六点五十提醒吃水果",
            now_dt=created_at,
            source_message_id=999999,
        )

        res = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 50, tzinfo=SH_TZ)
        )
        statuses = {item["promise_id"]: item["status"] for item in res["user_promises"]}
        assert statuses[prm_recalled["id"]] == "cancelled_recalled"
        assert statuses[prm_missing["id"]] == "cancelled_recalled"
        assert len(env["llm"].calls) == 0
        assert len(env["qq_bridge"].deliveries) == 0

        assert (await _find_promise(db, prm_recalled["id"]))["status"] == "cancelled_recalled"
        assert (await _find_promise(db, prm_missing["id"]))["status"] == "cancelled_recalled"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_sleep_deferral_and_deliver_after_wakeup(tmp_path: Path) -> None:
    """Asleep character defers without incrementing attempts, then delivers cleanly after waking up."""
    env = await _init_env(
        tmp_path,
        user_room_id="home_my_bedroom",
        char_room_id="home_char_a_bedroom",
        char_sleep_state="asleep",
        char_activity="熟睡中",
    )
    try:
        db: Database = env["db"]
        await _seed_schedule_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=7,
            room_id="home_char_a_bedroom",
            activity="睡觉",
        )
        await _seed_schedule_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=8,
            room_id="home_living",
            activity="在客厅喝早茶",
        )

        created_at = datetime(2026, 12, 24, 6, 30, tzinfo=SH_TZ)
        promise = await _create_promise(
            db,
            trigger_time="07:30",
            purpose="提醒对方早上出门带伞",
            now_dt=created_at,
        )
        pid = promise["id"]

        # 07:30: character is asleep -> deferred, 0 attempts, 0 LLM calls
        res_0730 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 7, 30, tzinfo=SH_TZ)
        )
        assert len(res_0730["user_promises"]) == 1
        assert res_0730["user_promises"][0]["action"] == "deferred"
        assert res_0730["user_promises"][0]["status"] == "pending"
        assert len(env["llm"].calls) == 0
        assert len(env["qq_bridge"].deliveries) == 0
        stored_0730 = await _find_promise(db, pid)
        assert stored_0730["status"] == "pending"
        assert stored_0730["attempts"] == 0

        # 08:00: minute_sync transitions character to awake in home_living -> delivers!
        res_0800 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 8, 0, tzinfo=SH_TZ)
        )
        assert len(res_0800["user_promises"]) == 1
        assert res_0800["user_promises"][0]["status"] == "delivered"
        assert res_0800["user_promises"][0]["allowed"] is True
        assert len(env["qq_bridge"].deliveries) == 1
        stored_0800 = await _find_promise(db, pid)
        assert stored_0800["status"] == "delivered"
        assert stored_0800["delivered_message_id"] is not None
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_precheck_transient_defers_and_dedupe_reconciliation(tmp_path: Path) -> None:
    """Transient precheck blocks (user_rest_silence/busy/global_disabled) spend 0 draft tokens & keep attempts=0."""
    env = await _init_env(tmp_path)
    try:
        db: Database = env["db"]
        created_at = datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ)
        promise = await _create_promise(db, trigger_time="18:30", now_dt=created_at)
        pid = promise["id"]

        # 1. user_rest_silence until 18:35
        await db.set_config(
            USER_REST_SILENCE_KEY,
            {
                "until": _utc_iso(datetime(2026, 12, 24, 18, 35, tzinfo=SH_TZ)),
                "reason": "user_rest_nap",
            },
        )
        res_silence = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)
        )
        assert res_silence["user_promises"][0]["action"] == "deferred"
        assert res_silence["user_promises"][0]["gate"] == "user_rest_silence"
        assert len(env["llm"].calls) == 0
        assert (await _find_promise(db, pid))["attempts"] == 0

        # Clear rest silence, set character_busy until 18:40
        await db.set_config(USER_REST_SILENCE_KEY, None)
        await db.execute_write(
            "UPDATE character_states SET busy_until = ? WHERE character_id = 'char_a'",
            (_utc_iso(datetime(2026, 12, 24, 18, 40, tzinfo=SH_TZ)),),
        )
        res_busy = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 36, tzinfo=SH_TZ)
        )
        assert res_busy["user_promises"][0]["action"] == "deferred"
        assert res_busy["user_promises"][0]["gate"] == "character_busy"
        assert len(env["llm"].calls) == 0
        assert (await _find_promise(db, pid))["attempts"] == 0

        # Clear busy, disable global switch -> deferred with 0 LLM
        await db.execute_write(
            "UPDATE character_states SET busy_until = NULL WHERE character_id = 'char_a'"
        )
        await save_proactive_config(db, env["secrets"], {"enabled": False})
        res_disabled = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 41, tzinfo=SH_TZ)
        )
        assert res_disabled["user_promises"][0]["action"] == "deferred"
        assert res_disabled["user_promises"][0]["gate"] == "global_switch"
        assert len(env["llm"].calls) == 0
        assert (await _find_promise(db, pid))["attempts"] == 0

        # Re-enable global switch -> delivers cleanly!
        await save_proactive_config(db, env["secrets"], {"enabled": True})
        res_ok = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 42, tzinfo=SH_TZ)
        )
        assert res_ok["user_promises"][0]["status"] == "delivered"
        assert len(env["qq_bridge"].deliveries) == 1

        # 2. Precheck duplicate_dedupe_key reconciles status to delivered with 0 LLM calls
        prm_dup = await _create_promise(
            db,
            trigger_time="19:10",
            purpose="提醒喝温水",
            now_dt=datetime(2026, 12, 24, 18, 45, tzinfo=SH_TZ),
        )
        dup_id = prm_dup["id"]
        ts_1909 = _utc_iso(datetime(2026, 12, 24, 19, 9, tzinfo=SH_TZ))
        await db.execute_write(
            """
            INSERT INTO proactive_records (
              character_id, intent, dedupe_key, status,
              judge_result_json, message_id, delivery_channel,
              fallback_used, error_text, created_at, updated_at
            )
            VALUES ('char_a', 'user_promise', ?, 'dispatched', NULL, NULL, 'qq_bridge', 0, NULL, ?, ?)
            """,
            (f"user_promise:{dup_id}", ts_1909, ts_1909),
        )
        calls_before = len(env["llm"].calls)
        res_dup = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 19, 10, tzinfo=SH_TZ)
        )
        assert res_dup["user_promises"][0]["status"] == "delivered"
        assert res_dup["user_promises"][0]["reason"] == "duplicate_dedupe_key"
        assert len(env["llm"].calls) == calls_before
        assert (await _find_promise(db, dup_id))["status"] == "delivered"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_overdue_past_120m_auto_expired_zero_llm(tmp_path: Path) -> None:
    """Pending promise overdue by >120 minutes is automatically marked expired with 0 LLM calls."""
    env = await _init_env(tmp_path)
    try:
        db: Database = env["db"]
        promise = await _create_promise(
            db,
            trigger_time="16:00",
            purpose="下午四点提醒喝茶",
            now_dt=datetime(2026, 12, 24, 15, 30, tzinfo=SH_TZ),
        )
        pid = promise["id"]

        res = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 1, tzinfo=SH_TZ)
        )
        assert res["user_promises"] == []
        assert len(env["llm"].calls) == 0
        assert len(env["qq_bridge"].deliveries) == 0
        assert (await _find_promise(db, pid))["status"] == "expired"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_draft_fallback_chain_and_retry_cooldown_max_3_failed(tmp_path: Path) -> None:
    """Verify [SKIP] fallback to backstage, and 3-min retry cooldown marking failed on 3rd failure."""
    mode = {"fail_all": False}

    def _handler(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            return {"decision": "send", "score": 90, "reason": "自然合适"}
        if mode["fail_all"]:
            if call["purpose"] == "utility_default":
                return "[SKIP]"
            raise RuntimeError("backstage upstream timeout")
        # Fallback test: utility_default mistakenly spits [SKIP], backstage succeeds!
        if call["purpose"] == "utility_default":
            return "[SKIP]"
        return "汤已经熬好啦，快下来趁热喝吧！"

    env = await _init_env(tmp_path, llm_handler=_handler)
    try:
        db: Database = env["db"]

        # Part A: utility_default returns [SKIP] -> falls back to backstage -> delivers!
        prm_ok = await _create_promise(
            db,
            trigger_time="18:00",
            purpose="汤熬好了叫下楼",
            now_dt=datetime(2026, 12, 24, 17, 40, tzinfo=SH_TZ),
        )
        res_ok = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ)
        )
        assert res_ok["user_promises"][0]["status"] == "delivered"
        purposes_used = [c["purpose"] for c in env["llm"].calls]
        assert purposes_used[:2] == ["utility_default", "backstage"]
        assert len(env["qq_bridge"].deliveries) == 1

        # Part B: continuous draft failure -> 3-min cooldown -> 3rd failure marks failed
        mode["fail_all"] = True
        env["llm"].calls.clear()
        prm_fail = await _create_promise(
            db,
            trigger_time="18:30",
            purpose="提醒吃药",
            now_dt=datetime(2026, 12, 24, 18, 10, tzinfo=SH_TZ),
        )
        fid = prm_fail["id"]

        # Attempt 1 at 18:30
        r1 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)
        )
        assert r1["user_promises"][0]["action"] == "draft_failed"
        assert r1["user_promises"][0]["status"] == "pending"
        assert len(env["llm"].calls) == 2  # utility_default + backstage
        s1 = await _find_promise(db, fid)
        assert s1["attempts"] == 1
        assert s1["status"] == "pending"
        assert s1["last_error"] and "draft_skipped" in s1["last_error"]

        # 18:31 & 18:32 inside 3-minute cooldown -> 0 LLM calls
        r_cd1 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 31, tzinfo=SH_TZ)
        )
        r_cd2 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 32, tzinfo=SH_TZ)
        )
        assert r_cd1["user_promises"] == []
        assert r_cd2["user_promises"] == []
        assert len(env["llm"].calls) == 2

        # Attempt 2 at 18:33 (3 minutes elapsed)
        r2 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 33, tzinfo=SH_TZ)
        )
        assert r2["user_promises"][0]["status"] == "pending"
        assert len(env["llm"].calls) == 4
        assert (await _find_promise(db, fid))["attempts"] == 2

        # 18:35 still in cooldown -> 0 LLM calls
        r_cd3 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 35, tzinfo=SH_TZ)
        )
        assert r_cd3["user_promises"] == []
        assert len(env["llm"].calls) == 4

        # Attempt 3 at 18:36 -> permanently marked `failed`
        r3 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 36, tzinfo=SH_TZ)
        )
        assert r3["user_promises"][0]["status"] == "failed"
        assert len(env["llm"].calls) == 6
        s3 = await _find_promise(db, fid)
        assert s3["attempts"] == 3
        assert s3["status"] == "failed"

        # 18:40 -> terminal failed, never retried again
        r4 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 40, tzinfo=SH_TZ)
        )
        assert r4["user_promises"] == []
        assert len(env["llm"].calls) == 6
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_promise_tick_lock_prevents_concurrent_reentrancy(tmp_path: Path) -> None:
    """While previous promise draft is in flight, next minute_sync skips promises cleanly without blocking schedule sync."""
    draft_started = asyncio.Event()
    allow_finish = asyncio.Event()

    async def _slow_llm(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            return {"decision": "send", "score": 91, "reason": "自然贴合"}
        draft_started.set()
        await allow_finish.wait()
        return "饭好啦，下来吃饭吧～"

    env = await _init_env(tmp_path, llm_handler=_slow_llm)
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        promise = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        pid = promise["id"]

        task1 = asyncio.create_task(
            scheduler.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
        )
        await asyncio.wait_for(draft_started.wait(), timeout=3.0)
        assert pid in scheduler._active_promise_ids
        assert "char_a" in scheduler._active_promise_chars

        # Overlapping minute_sync tick runs immediately without waiting for task1 and does NOT duplicate promise!
        res2 = await asyncio.wait_for(
            scheduler.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 31, tzinfo=SH_TZ)),
            timeout=3.0,
        )
        assert res2["current_minute"] == 31
        assert res2["user_promises"] == []
        draft_calls_mid = [c for c in env["llm"].calls if c["purpose"] == "utility_default"]
        assert len(draft_calls_mid) == 1

        allow_finish.set()
        res1 = await asyncio.wait_for(task1, timeout=3.0)
        assert pid not in scheduler._active_promise_ids
        assert "char_a" not in scheduler._active_promise_chars
        assert len(res1["user_promises"]) == 1
        assert res1["user_promises"][0]["status"] == "delivered"
        assert (await _find_promise(db, pid))["status"] == "delivered"
        assert len(env["qq_bridge"].deliveries) == 1
    finally:
        allow_finish.set()
        await _close_env(env)


@pytest.mark.asyncio
async def test_promise_error_isolated_and_disabled_or_no_engine_safe(tmp_path: Path) -> None:
    """Promise exceptions never break minute_sync schedule sync; disabled char & missing engine skip safely."""
    env = await _init_env(
        tmp_path,
        char_room_id="home_char_a_bedroom",
        attach_proactive_engine=False,
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        await _seed_schedule_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=18,
            room_id="home_kitchen",
            activity="去厨房做晚饭",
        )
        prm = await _create_promise(
            db,
            trigger_time="18:00",
            now_dt=datetime(2026, 12, 24, 17, 50, tzinfo=SH_TZ),
        )
        pid = prm["id"]

        # 1. Missing proactive_engine skips cleanly without incrementing attempts, while schedule still advances
        res_no_engine = await scheduler.run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ)
        )
        assert len(res_no_engine["moved_characters"]) == 1
        assert res_no_engine["moved_characters"][0]["to_room_id"] == "home_kitchen"
        assert res_no_engine["user_promises"][0]["reason"] == "proactive_engine_unavailable"
        assert (await _find_promise(db, pid))["attempts"] == 0
        assert (await _find_promise(db, pid))["status"] == "pending"

        # 2. Disabled character skips cleanly with 0 LLM calls
        await db.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_a'")
        res_disabled_char = await scheduler.run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 1, tzinfo=SH_TZ)
        )
        assert res_disabled_char["user_promises"][0]["reason"] == "character_disabled"
        assert (await _find_promise(db, pid))["attempts"] == 0
        assert len(env["llm"].calls) == 0

        # 3. Re-enable character, inject exception into _process_due_user_promises -> schedule sync still succeeds!
        await db.execute_write("UPDATE characters SET enabled = 1 WHERE id = 'char_a'")
        await _seed_schedule_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=19,
            room_id="home_living",
            activity="回客厅休息",
        )

        async def _boom(**_kwargs: Any) -> list[dict[str, Any]]:
            raise RuntimeError("unexpected promise boom")

        orig_fn = scheduler._process_due_user_promises
        scheduler._process_due_user_promises = _boom  # type: ignore[method-assign]
        try:
            res_iso = await scheduler.run_minute_sync_tick(
                now=datetime(2026, 12, 24, 19, 0, tzinfo=SH_TZ)
            )
            assert len(res_iso["moved_characters"]) == 1
            assert res_iso["moved_characters"][0]["to_room_id"] == "home_living"
            assert res_iso["user_promises"] == []
        finally:
            scheduler._process_due_user_promises = orig_fn  # type: ignore[method-assign]
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_same_room_race_during_draft_cancels_cleanly_at_evaluate(tmp_path: Path) -> None:
    """If user enters character's room mid-draft, evaluate_opportunity blocks and marks cancelled_same_room."""
    env_ref: dict[str, Any] = {}

    async def _moving_user_llm(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            return {"decision": "send", "score": 90, "reason": "自然贴合"}
        # User walks into the kitchen while draft LLM is running!
        await env_ref["db"].set_config("user_room_id", "home_kitchen")
        return "饭煮好啦，快来吃饭！"

    env = await _init_env(
        tmp_path,
        llm_handler=_moving_user_llm,
        user_room_id="home_my_bedroom",
        char_room_id="home_kitchen",
    )
    env_ref.update(env)
    try:
        db: Database = env["db"]
        prm = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        pid = prm["id"]

        res = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)
        )
        assert res["user_promises"][0]["status"] == "cancelled_same_room"
        assert res["user_promises"][0]["gate"] == "same_room_as_user"
        assert (await _find_promise(db, pid))["status"] == "cancelled_same_room"
        assert len(env["qq_bridge"].deliveries) == 0
        dm_rows = await db.fetchall(
            "SELECT id FROM timeline_messages WHERE room_key = 'phone:dm:char_a' AND is_proactive = 1"
        )
        assert len(dm_rows) == 0
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_persona_judge_legitimate_drop_retries_after_cooldown(tmp_path: Path) -> None:
    """Legitimate PersonaJudge OOC drop increments attempts and succeeds after 3-min retry cooldown."""
    state = {"round": 0}

    def _llm_handler(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            if state["round"] == 1:
                return {"decision": "drop", "score": 25, "reason": "语气生硬出戏"}
            return {"decision": "send", "score": 93, "reason": "自然亲切"}
        state["round"] += 1
        if state["round"] == 1:
            return "系统定时播报：晚餐时间已到。"
        return "晚餐都摆上桌啦，快下楼趁热吃吧～"

    env = await _init_env(tmp_path, llm_handler=_llm_handler)
    try:
        db: Database = env["db"]
        prm = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        pid = prm["id"]

        # 18:30: judge drops -> attempts=1, status=pending
        r1 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)
        )
        assert r1["user_promises"][0]["status"] == "pending"
        assert r1["user_promises"][0]["gate"] == "persona_judge"
        s1 = await _find_promise(db, pid)
        assert s1["attempts"] == 1
        assert s1["status"] == "pending"
        assert len(env["qq_bridge"].deliveries) == 0

        # 18:33: after 3-min cooldown -> fresh draft passes judge and delivers!
        r2 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 33, tzinfo=SH_TZ)
        )
        assert r2["user_promises"][0]["status"] == "delivered"
        assert r2["user_promises"][0]["allowed"] is True
        s2 = await _find_promise(db, pid)
        assert s2["status"] == "delivered"
        assert s2["delivered_message_id"] is not None
        assert len(env["qq_bridge"].deliveries) == 1
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_walk_in_transit_three_scenarios_with_default_5s_hop(tmp_path: Path) -> None:
    """With production walk_seconds_per_hop=5.0, all 3 transit races defer cleanly (0 LLM) and settle on arrival."""
    # Scenario A: Walking TOWARD user's room (home_kitchen -> home_living while user is in home_living)
    env_a = await _init_env(
        tmp_path,
        subdir="walk_toward_user",
        user_room_id="home_living",
        char_room_id="home_kitchen",
        walk_seconds_per_hop=5.0,
    )
    try:
        db_a: Database = env_a["db"]
        transit_a: CharacterTransitService = env_a["transit"]
        sched_a: BackgroundLifeScheduler = env_a["scheduler"]
        await _seed_schedule_slot(
            db_a,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=18,
            start_minute=30,
            duration_minutes=30,
            room_id="home_living",
            activity="端菜去客厅摆桌",
        )
        prm_a = await _create_promise(
            db_a,
            trigger_time="18:30",
            purpose="晚饭做好了叫用户吃饭",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )

        # 18:30 starts walk; character_states.room_id is still stale home_kitchen -> MUST defer, 0 LLM, no ghost DM!
        tick_a = await sched_a.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
        assert len(tick_a["walking_characters"]) == 1
        assert transit_a.get_transit("char_a") is not None
        assert tick_a["user_promises"][0]["action"] == "deferred"
        assert tick_a["user_promises"][0]["reason"] == "character_in_transit"
        assert len(env_a["llm"].calls) == 0
        assert len(env_a["qq_bridge"].deliveries) == 0
        assert (await _find_promise(db_a, prm_a["id"]))["attempts"] == 0

        # Upon arrival in home_living (user's room), arrival hook immediately auto-cancels same-room with 0 LLM!
        await transit_a.arrive_immediately("char_a")
        await sched_a.flush_promise_tasks(timeout=5.0)
        assert len(env_a["llm"].calls) == 0
        assert len(env_a["qq_bridge"].deliveries) == 0
        assert (await _find_promise(db_a, prm_a["id"]))["status"] == "cancelled_same_room"
    finally:
        await _close_env(env_a)

    # Scenario B: Walking AWAY from user's room (home_living -> home_kitchen while user stays in home_living)
    env_b = await _init_env(
        tmp_path,
        subdir="walk_away_from_user",
        user_room_id="home_living",
        char_room_id="home_living",
        walk_seconds_per_hop=5.0,
    )
    try:
        db_b: Database = env_b["db"]
        transit_b: CharacterTransitService = env_b["transit"]
        sched_b: BackgroundLifeScheduler = env_b["scheduler"]
        await _seed_schedule_slot(
            db_b,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=18,
            start_minute=30,
            duration_minutes=30,
            room_id="home_kitchen",
            activity="去厨房端甜点",
        )
        prm_b = await _create_promise(
            db_b,
            trigger_time="18:30",
            purpose="甜点烤好了叫用户来厨房尝尝",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )

        # 18:30 starts walk; stale room_id is still home_living == user_room_id -> MUST NOT falsely cancel!
        tick_b = await sched_b.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
        assert len(tick_b["walking_characters"]) == 1
        assert tick_b["user_promises"][0]["action"] == "deferred"
        assert tick_b["user_promises"][0]["reason"] == "character_in_transit"
        assert (await _find_promise(db_b, prm_b["id"]))["status"] == "pending"
        assert (await _find_promise(db_b, prm_b["id"]))["attempts"] == 0
        assert len(env_b["llm"].calls) == 0

        # Upon arrival in home_kitchen, arrival hook immediately drafts from 厨房 and delivers!
        await transit_b.arrive_immediately("char_a")
        await sched_b.flush_promise_tasks(timeout=5.0)
        stored_b = await _find_promise(db_b, prm_b["id"])
        assert stored_b["status"] == "delivered"
        assert len(env_b["qq_bridge"].deliveries) == 1
        draft_calls_b = [c for c in env_b["llm"].calls if c["purpose"] == "utility_default"]
        assert len(draft_calls_b) == 1
        assert "当前位置（自然口语）：厨房" in draft_calls_b[0]["messages"][0]["content"]
    finally:
        await _close_env(env_b)

    # Scenario C: Moving between two non-user rooms (home_kitchen -> home_living while user is in home_my_bedroom)
    env_c = await _init_env(
        tmp_path,
        subdir="walk_between_non_user_rooms",
        user_room_id="home_my_bedroom",
        char_room_id="home_kitchen",
        walk_seconds_per_hop=5.0,
    )
    try:
        db_c: Database = env_c["db"]
        transit_c: CharacterTransitService = env_c["transit"]
        sched_c: BackgroundLifeScheduler = env_c["scheduler"]
        await _seed_schedule_slot(
            db_c,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=18,
            start_minute=30,
            duration_minutes=30,
            room_id="home_living",
            activity="在客厅摆好晚餐",
        )
        prm_c = await _create_promise(
            db_c,
            trigger_time="18:30",
            purpose="晚餐摆好桌了叫用户下楼吃饭",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )

        # Mid-walk: deferred with 0 LLM (avoids stale 厨房 + new 客厅 activity contradiction)
        tick_c = await sched_c.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
        assert tick_c["user_promises"][0]["reason"] == "character_in_transit"
        assert len(env_c["llm"].calls) == 0

        # Upon arrival in home_living: draft prompt reflects true landed room 客厅!
        await transit_c.arrive_immediately("char_a")
        await sched_c.flush_promise_tasks(timeout=5.0)
        stored_c = await _find_promise(db_c, prm_c["id"])
        assert stored_c["status"] == "delivered"
        assert len(env_c["qq_bridge"].deliveries) == 1
        draft_calls_c = [c for c in env_c["llm"].calls if c["purpose"] == "utility_default"]
        assert len(draft_calls_c) == 1
        assert "当前位置（自然口语）：客厅" in draft_calls_c[0]["messages"][0]["content"]
    finally:
        await _close_env(env_c)


@pytest.mark.asyncio
async def test_wall_clock_minute_sync_nonblocking_bg_dispatch_and_stop_cleanup(tmp_path: Path) -> None:
    """In wall-clock mode (now=None), slow promise drafting runs in background without blocking minute_sync and stop() cleans it up."""
    draft_started = asyncio.Event()
    allow_finish = asyncio.Event()

    async def _slow_llm(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            return {"decision": "send", "score": 92, "reason": "自然合适"}
        draft_started.set()
        await allow_finish.wait()
        return "热菜已经上桌啦，快下楼吧～"

    env = await _init_env(
        tmp_path,
        subdir="wall_clock_cancel",
        llm_handler=_slow_llm,
        proactive_cfg={"quiet_start": "03:00", "quiet_end": "03:01"},
    )
    try:
        db: Database = env["db"]
        sched: BackgroundLifeScheduler = env["scheduler"]

        # Create a promise due 1 minute ago in real wall-clock local time
        now_local = datetime.now(SH_TZ)
        due_local = now_local - timedelta(minutes=1)
        prm = await _create_promise(
            db,
            local_date=due_local.strftime("%Y-%m-%d"),
            trigger_time=due_local.strftime("%H:%M"),
            purpose="测试实时时钟非阻塞派发",
            now_dt=due_local - timedelta(minutes=1),
        )

        # Call run_minute_sync_tick() with now=None -> MUST return immediately without awaiting slow LLM!
        res = await asyncio.wait_for(sched.run_minute_sync_tick(), timeout=1.0)
        assert res["user_promises"] == []
        await asyncio.wait_for(draft_started.wait(), timeout=2.0)
        assert len(sched._promise_tasks) == 1
        assert prm["id"] in sched._active_promise_ids

        # Overlapping wall-clock tick while bg task holds per-promise claim spawns zero duplicate task
        res_overlap = await asyncio.wait_for(sched.run_minute_sync_tick(), timeout=1.0)
        assert res_overlap["user_promises"] == []
        assert len(sched._promise_tasks) == 1
        assert len([c for c in env["llm"].calls if c["purpose"] == "utility_default"]) == 1

        # stop() cancels and awaits in-flight _promise_tasks cleanly
        await asyncio.wait_for(sched.stop(), timeout=2.0)
        assert len(sched._promise_tasks) == 0
        assert not sched._active_promise_ids
        assert not sched._active_promise_chars
        assert (await _find_promise(db, prm["id"]))["status"] == "pending"

        # Restarting clears _stop_event; releasing allow_finish completes delivery cleanly via bg task
        sched._stop_event.clear()
        allow_finish.set()
        await asyncio.wait_for(sched.run_minute_sync_tick(), timeout=1.0)
        await sched.flush_promise_tasks(timeout=5.0)
        assert (await _find_promise(db, prm["id"]))["status"] == "delivered"
        assert len(env["qq_bridge"].deliveries) == 1
    finally:
        allow_finish.set()
        await _close_env(env)


@pytest.mark.asyncio
async def test_cancelled_by_user_message_defers_without_incrementing_attempts(tmp_path: Path) -> None:
    """If user messages character mid-judge (cancelled_by_user_message), promise stays pending with attempts=0 and delivers next tick."""
    env_ref: dict[str, Any] = {}
    state = {"triggered_user_msg": False}

    async def _llm_with_concurrent_user_msg(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            if not state["triggered_user_msg"]:
                state["triggered_user_msg"] = True
                # User sends a message while PersonaJudge is in flight -> cancels pending proactive_records row!
                await env_ref["engine"].on_user_message_arrived(
                    "char_a",
                    "你在厨房忙啥呢？",
                    now=datetime(2026, 12, 24, 18, 30, 5, tzinfo=SH_TZ),
                )
            return {"decision": "send", "score": 92, "reason": "自然贴合"}
        return "晚饭正好出锅啦，快下楼吃吧！"

    env = await _init_env(
        tmp_path,
        llm_handler=_llm_with_concurrent_user_msg,
        proactive_cfg={"cooldown_minutes": 10},
    )
    env_ref.update(env)
    try:
        db: Database = env["db"]
        prm = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        pid = prm["id"]

        # 18:30: cancelled mid-judge by concurrent user message -> deferred, attempts stays 0!
        r1 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)
        )
        assert r1["user_promises"][0]["status"] == "pending"
        assert r1["user_promises"][0]["action"] == "deferred"
        assert r1["user_promises"][0]["gate"] == "user_message_arrived"
        assert r1["user_promises"][0]["reason"] == "cancelled_by_user_message"
        s1 = await _find_promise(db, pid)
        assert s1["status"] == "pending"
        assert s1["attempts"] == 0
        assert len(env["qq_bridge"].deliveries) == 0

        # 18:31: even inside 10-min recent_chat_cooldown, promise delivers cleanly on next minute!
        r2 = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 31, tzinfo=SH_TZ)
        )
        assert r2["user_promises"][0]["status"] == "delivered"
        assert r2["user_promises"][0]["allowed"] is True
        s2 = await _find_promise(db, pid)
        assert s2["status"] == "delivered"
        assert s2["attempts"] == 0
        assert len(env["qq_bridge"].deliveries) == 1
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_late_night_manual_wake_hold_unifies_sleep_gate(tmp_path: Path) -> None:
    """Active manual_wake_hold lets awake character fulfill late-night promise during sleep slot & quiet hours; true asleep still defers."""
    env = await _init_env(
        tmp_path,
        user_room_id="home_my_bedroom",
        char_room_id="home_char_a_bedroom",
        char_sleep_state="awake",
        char_activity="陪着聊一会儿",
        proactive_cfg={"quiet_start": "23:30", "quiet_end": "08:00"},
    )
    try:
        db: Database = env["db"]
        await _seed_schedule_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=23,
            room_id="home_char_a_bedroom",
            activity="睡觉",
        )
        # Set active manual wake hold at 23:25 using real production helper
        hold_at = datetime(2026, 12, 24, 23, 25, tzinfo=SH_TZ)
        await record_manual_wake_hold(
            db,
            "char_a",
            source="manual_wake",
            reference_utc=hold_at.astimezone(timezone.utc),
        )
        prm = await _create_promise(
            db,
            trigger_time="23:35",
            purpose="提醒对方关灯早点睡",
            now_dt=hold_at,
        )
        pid = prm["id"]

        # 23:35 is inside BOTH 23:00 sleep slot AND 23:30 quiet hours, but manual_wake_hold keeps awake char delivering!
        r_awake = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 23, 35, tzinfo=SH_TZ)
        )
        assert r_awake["user_promises"][0]["status"] == "delivered"
        assert r_awake["user_promises"][0]["allowed"] is True
        assert (await _find_promise(db, pid))["status"] == "delivered"
        assert len(env["qq_bridge"].deliveries) == 1

        # Contrast: if character_states.sleep_state is genuinely 'asleep', still strictly deferred (0 LLM)!
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = 'char_a'"
        )
        prm_asleep = await _create_promise(
            db,
            trigger_time="23:55",
            purpose="再提醒一次喝水",
            now_dt=datetime(2026, 12, 24, 23, 36, tzinfo=SH_TZ),
        )
        calls_before = len(env["llm"].calls)
        r_asleep = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 23, 55, tzinfo=SH_TZ)
        )
        assert r_asleep["user_promises"][0]["action"] == "deferred"
        assert r_asleep["user_promises"][0]["reason"] == "character_asleep"
        assert len(env["llm"].calls) == calls_before
        assert (await _find_promise(db, prm_asleep["id"]))["attempts"] == 0
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_cancelled_or_superseded_during_draft_aborts_before_evaluate(tmp_path: Path) -> None:
    """If promise is cancelled_by_user or superseded mid-draft, post-draft re-check aborts with 0 evaluate calls."""
    # Subcase A: cancelled_by_user mid-draft
    env_a_ref: dict[str, Any] = {}
    cancel_dt = datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)

    async def _cancel_during_draft(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "utility_default":
            await upsert_user_promises(
                env_a_ref["db"],
                character_id="char_a",
                new_promises=[],
                cancel_existing=True,
                now_utc=cancel_dt.astimezone(timezone.utc),
            )
            return "晚饭快好了，下来吃吧～"
        raise AssertionError("PersonaJudge must NOT be called after post-draft promise_inactive abort")

    env_a = await _init_env(tmp_path, subdir="cancel_mid_draft", llm_handler=_cancel_during_draft)
    env_a_ref.update(env_a)
    try:
        db_a: Database = env_a["db"]
        prm_a = await _create_promise(
            db_a,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        res_a = await env_a["scheduler"].run_minute_sync_tick(now=cancel_dt)
        assert res_a["user_promises"][0]["status"] == "cancelled_by_user"
        assert res_a["user_promises"][0]["gate"] == "promise_inactive"
        assert res_a["user_promises"][0]["allowed"] is False
        assert len(env_a["qq_bridge"].deliveries) == 0
        assert (await _find_promise(db_a, prm_a["id"]))["status"] == "cancelled_by_user"
        assert (await _find_promise(db_a, prm_a["id"]))["attempts"] == 0
    finally:
        await _close_env(env_a)

    # Subcase B: superseded mid-draft by rescheduled replacement promise
    env_b_ref: dict[str, Any] = {}
    pid_b_holder: dict[str, str] = {}

    async def _supersede_during_draft(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "utility_default":
            replacement = normalize_promise_item(
                {
                    "local_date": BASE_DATE,
                    "trigger_time": "20:00",
                    "purpose": "改到晚上八点再提醒吃饭",
                    "replaces_promise_id": pid_b_holder["pid"],
                },
                character_id="char_a",
                tz=SH_TZ,
                now_utc=cancel_dt.astimezone(timezone.utc),
            )
            assert replacement is not None
            await upsert_user_promises(
                env_b_ref["db"],
                character_id="char_a",
                new_promises=[replacement],
                now_utc=cancel_dt.astimezone(timezone.utc),
            )
            return "晚饭快好了，下来吃吧～"
        raise AssertionError("PersonaJudge must NOT be called after post-draft superseded abort")

    env_b = await _init_env(tmp_path, subdir="supersede_mid_draft", llm_handler=_supersede_during_draft)
    env_b_ref.update(env_b)
    try:
        db_b: Database = env_b["db"]
        prm_b = await _create_promise(
            db_b,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        pid_b_holder["pid"] = prm_b["id"]
        res_b = await env_b["scheduler"].run_minute_sync_tick(now=cancel_dt)
        assert res_b["user_promises"][0]["status"] == "superseded"
        assert res_b["user_promises"][0]["gate"] == "promise_inactive"
        assert res_b["user_promises"][0]["allowed"] is False
        assert len(env_b["qq_bridge"].deliveries) == 0
        assert (await _find_promise(db_b, prm_b["id"]))["status"] == "superseded"
    finally:
        await _close_env(env_b)


@pytest.mark.asyncio
async def test_cancelled_during_judge_with_judge_drop_preserves_cancelled_and_zero_attempts(
    tmp_path: Path,
) -> None:
    """If user cancels while PersonaJudge is running and judge drops, CAS preserves cancelled_by_user & attempts=0."""
    env_ref: dict[str, Any] = {}
    tick_dt = datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)

    async def _llm_handler(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            await upsert_user_promises(
                env_ref["db"],
                character_id="char_a",
                new_promises=[],
                cancel_existing=True,
                now_utc=tick_dt.astimezone(timezone.utc),
            )
            return {"decision": "drop", "score": 25, "reason": "语气生硬"}
        return "晚饭时间到了，下来吃饭吧。"

    env = await _init_env(tmp_path, llm_handler=_llm_handler)
    env_ref.update(env)
    try:
        db: Database = env["db"]
        prm = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        res = await env["scheduler"].run_minute_sync_tick(now=tick_dt)
        assert res["user_promises"][0]["status"] == "cancelled_by_user"
        assert res["user_promises"][0]["attempts"] == 0
        stored = await _find_promise(db, prm["id"])
        assert stored["status"] == "cancelled_by_user"
        assert stored["attempts"] == 0
        assert len(env["qq_bridge"].deliveries) == 0
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_pending_dedupe_defers_and_stop_restart_recovers_exactly_once(tmp_path: Path) -> None:
    """In-flight pending dedupe (message_id IS NULL) defers instead of marking delivered; stop+restart delivers once."""
    judge_entered = asyncio.Event()
    allow_judge_finish = asyncio.Event()

    async def _slow_judge_llm(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            judge_entered.set()
            await allow_judge_finish.wait()
            return {"decision": "send", "score": 92, "reason": "自然合适"}
        return "到点啦，快下来吃饭吧～"

    env = await _init_env(
        tmp_path,
        llm_handler=_slow_judge_llm,
        proactive_cfg={"quiet_start": "03:00", "quiet_end": "03:01"},
    )
    try:
        db: Database = env["db"]
        sched: BackgroundLifeScheduler = env["scheduler"]
        engine: ProactiveEngine = env["engine"]

        now_local = datetime.now(SH_TZ)
        due_local = now_local - timedelta(minutes=1)
        prm = await _create_promise(
            db,
            local_date=due_local.strftime("%Y-%m-%d"),
            trigger_time=due_local.strftime("%H:%M"),
            purpose="到点提醒吃晚饭",
            now_dt=due_local - timedelta(minutes=1),
        )
        pid = prm["id"]

        # 1. Fresh same-instance pending dedupe placeholder (message_id IS NULL) must DEFER, never mark delivered!
        ts_now = _utc_iso(now_local)
        await db.execute_write(
            """
            INSERT INTO proactive_records (
              character_id, intent, dedupe_key, status,
              judge_result_json, message_id, delivery_channel,
              fallback_used, error_text, created_at, updated_at
            )
            VALUES ('char_a', 'user_promise', ?, 'pending', ?, NULL, NULL, 0, NULL, ?, ?)
            """,
            (
                f"user_promise:{pid}",
                json.dumps({"owner_token": engine._instance_token}),
                ts_now,
                ts_now,
            ),
        )
        res_pending_dedupe = await sched.run_minute_sync_tick(now=now_local)
        assert res_pending_dedupe["user_promises"][0]["status"] == "pending"
        assert res_pending_dedupe["user_promises"][0]["action"] == "deferred"
        assert res_pending_dedupe["user_promises"][0]["reason"] == "dedupe_pending_in_flight"
        assert (await _find_promise(db, pid))["status"] == "pending"
        assert (await _find_promise(db, pid))["attempts"] == 0

        # Remove synthetic row and test real stop-during-judge -> restart recovery!
        await db.execute_write("DELETE FROM proactive_records WHERE dedupe_key = ?", (f"user_promise:{pid}",))

        # 2. Launch wall-clock tick, pause inside PersonaJudge, then call stop()
        await asyncio.wait_for(sched.run_minute_sync_tick(), timeout=1.0)
        await asyncio.wait_for(judge_entered.wait(), timeout=2.0)
        await asyncio.wait_for(sched.stop(), timeout=2.0)
        assert (await _find_promise(db, pid))["status"] == "pending"
        assert len(env["qq_bridge"].deliveries) == 0

        # 3. Also seed a hard-crash orphan pending row from a previous server instance
        await db.execute_write(
            """
            INSERT INTO proactive_records (
              character_id, intent, dedupe_key, status,
              judge_result_json, message_id, delivery_channel,
              fallback_used, error_text, created_at, updated_at
            )
            VALUES ('char_a', 'user_promise', ?, 'pending', ?, NULL, NULL, 0, NULL, ?, ?)
            """,
            (
                f"user_promise:{pid}",
                json.dumps({"owner_token": "crashed_prev_instance"}),
                ts_now,
                ts_now,
            ),
        )

        # 4. Restart with a brand-new ProactiveEngine + BackgroundLifeScheduler -> reclaims orphan & delivers ONCE!
        allow_judge_finish.set()
        new_judge = PersonaJudge(llm_client=env["llm"], settings=env["settings"], timeout_seconds=2.0)
        new_engine = ProactiveEngine(
            db=db,
            settings=env["settings"],
            secrets=env["secrets"],
            timeline_service=env["timeline"],
            persona_judge=new_judge,
            dispatcher=env["dispatcher"],
            llm_client=env["llm"],
            ws_hub=env["ws_hub"],
        )
        new_sched = BackgroundLifeScheduler(
            db=db,
            settings=env["settings"],
            schedule_service=env["schedule_service"],
            ws_hub=env["ws_hub"],
            proactive_engine=new_engine,
            llm_client=env["llm"],
            push_dispatcher=env["dispatcher"],
        )
        try:
            res_recover = await new_sched.run_minute_sync_tick(now=now_local)
            assert res_recover["user_promises"][0]["status"] == "delivered"
            assert res_recover["user_promises"][0]["allowed"] is True
            assert (await _find_promise(db, pid))["status"] == "delivered"
            assert len(env["qq_bridge"].deliveries) == 1

            # Subsequent tick is strictly idempotent
            res_again = await new_sched.run_minute_sync_tick(now=now_local + timedelta(minutes=1))
            assert res_again["user_promises"] == []
            assert len(env["qq_bridge"].deliveries) == 1
        finally:
            await new_sched.stop()
    finally:
        allow_judge_finish.set()
        await _close_env(env)


@pytest.mark.asyncio
async def test_walk_started_during_draft_defers_and_listener_delivers_on_arrival(
    tmp_path: Path,
) -> None:
    """If character starts walking mid-draft, post-draft transit guard defers & unified arrival listener delivers upon landing."""
    env_ref: dict[str, Any] = {}
    started_walk = {"done": False}

    async def _llm_handler(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            return {"decision": "send", "score": 92, "reason": "自然贴合"}
        if not started_walk["done"]:
            started_walk["done"] = True
            # External walk (no minute_sync on_arrived callback!) starts while draft LLM is running
            await env_ref["transit"].start_walk(
                "char_a",
                "home_kitchen",
                "home_living",
                target_activity="在客厅等吃饭",
                source="chat_move",
            )
            return "厨房这边差不多啦，快下来吧！"
        return "客厅都摆好啦，快下来吃饭吧～"

    env = await _init_env(
        tmp_path,
        llm_handler=_llm_handler,
        user_room_id="home_my_bedroom",
        char_room_id="home_kitchen",
        walk_seconds_per_hop=5.0,
    )
    env_ref.update(env)
    try:
        db: Database = env["db"]
        transit: CharacterTransitService = env["transit"]
        sched: BackgroundLifeScheduler = env["scheduler"]

        prm = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        pid = prm["id"]

        # 18:30: walk starts during draft -> post-draft transit guard defers (0 evaluate calls, 0 attempts)!
        res1 = await sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
        assert res1["user_promises"][0]["status"] == "pending"
        assert res1["user_promises"][0]["action"] == "deferred"
        assert res1["user_promises"][0]["reason"] == "character_in_transit"
        assert (await _find_promise(db, pid))["attempts"] == 0
        assert len(env["qq_bridge"].deliveries) == 0

        # External walk finishes -> unified transit arrival listener triggers re-check & delivers from 客厅!
        await transit.arrive_immediately("char_a")
        await sched.flush_promise_tasks(timeout=5.0)
        assert (await _find_promise(db, pid))["status"] == "delivered"
        assert len(env["qq_bridge"].deliveries) == 1
        draft_calls = [c for c in env["llm"].calls if c["purpose"] == "utility_default"]
        assert len(draft_calls) == 2
        assert "当前位置（自然口语）：客厅" in draft_calls[1]["messages"][0]["content"]
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_multi_char_concurrency_a_arrives_while_b_fulfilling_no_lost_event(
    tmp_path: Path,
) -> None:
    """While char_b is blocked mid-draft, char_a's walk arrival triggers concurrently and completes without waiting for char_b."""
    b_draft_started = asyncio.Event()
    allow_b_finish = asyncio.Event()
    a_delivered_evt = asyncio.Event()

    async def _llm_handler(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            return {"decision": "send", "score": 92, "reason": "自然贴合"}
        if call["character_id"] == "char_b":
            b_draft_started.set()
            await allow_b_finish.wait()
            return "到点啦，记得起来活动一下肩膀～"
        return "客厅菜都上齐啦，快下来吃饭吧！"

    env = await _init_env(
        tmp_path,
        llm_handler=_llm_handler,
        user_room_id="home_my_bedroom",
        char_room_id="home_kitchen",
        walk_seconds_per_hop=5.0,
    )
    try:
        db: Database = env["db"]
        transit: CharacterTransitService = env["transit"]
        sched: BackgroundLifeScheduler = env["scheduler"]
        qq_bridge: _StubQQBridge = env["qq_bridge"]

        # Wrap deliver_proactive to signal immediately when char_a finishes
        orig_deliver = qq_bridge.deliver_proactive

        async def _watched_deliver(**kwargs: Any) -> dict[str, Any]:
            res = await orig_deliver(**kwargs)
            if kwargs.get("character_id") == "char_a":
                a_delivered_evt.set()
            return res

        qq_bridge.deliver_proactive = _watched_deliver  # type: ignore[method-assign]

        # Seed second character char_b in home_living (awake, not walking)
        now_iso = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO characters (
              id, name, aliases_json, avatar_url, short_bio, persona_text,
              default_routine_json, tts_provider, tts_voice_id, tts_config_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES (
              'char_b', '苏禾', '[]', NULL,
              '爱看书的安静室友',
              '<Role_Profile>\n苏禾温和安静。\n</Role_Profile>',
              '{"bedroom_room_id":"home_char_b_bedroom","wake_hour":8,"sleep_hour":23}',
              'fish_audio', NULL, '{}', 1, 1, ?, ?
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
            VALUES (
              'char_b', 'home_living', '在客厅看书', 'planned',
              80, 6.5, 6.0, 6.0, 6.0,
              ?, 'awake', NULL, '[]', 0, ?
            )
            """,
            (now_iso, now_iso),
        )

        # Schedule char_a to walk home_kitchen -> home_living at 18:30
        await _seed_schedule_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=18,
            start_minute=30,
            duration_minutes=30,
            room_id="home_living",
            activity="去客厅摆饭",
        )
        created_at = datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ)
        prm_a = await _create_promise(
            db,
            character_id="char_a",
            trigger_time="18:30",
            purpose="叫用户下楼吃晚饭",
            now_dt=created_at,
        )
        prm_b = await _create_promise(
            db,
            character_id="char_b",
            trigger_time="18:30",
            purpose="提醒用户活动一下",
            now_dt=created_at,
        )

        # Launch 18:30 tick: char_a defers in transit while char_b blocks mid-draft
        tick_task = asyncio.create_task(
            sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
        )
        await asyncio.wait_for(b_draft_started.wait(), timeout=3.0)
        assert "char_b" in sched._active_promise_chars
        assert "char_a" in sched._transit_deferred_promise_chars

        # WHILE char_b is STILL blocked mid-draft, char_a finishes walking -> MUST deliver immediately!
        await transit.arrive_immediately("char_a")
        await asyncio.wait_for(a_delivered_evt.wait(), timeout=3.0)
        assert (await _find_promise(db, prm_a["id"]))["status"] == "delivered"
        assert (await _find_promise(db, prm_b["id"]))["status"] == "pending"

        # Now let char_b finish as well -> both delivered, zero lost events!
        allow_b_finish.set()
        await asyncio.wait_for(tick_task, timeout=3.0)
        await sched.flush_promise_tasks(timeout=5.0)
        assert (await _find_promise(db, prm_b["id"]))["status"] == "delivered"
        delivered_chars = {d["character_id"] for d in qq_bridge.deliveries}
        assert delivered_chars == {"char_a", "char_b"}
    finally:
        allow_b_finish.set()
        await _close_env(env)


@pytest.mark.asyncio
async def test_has_execution_receipt_false_blocks_unverified_self_claim_under_429(
    tmp_path: Path,
) -> None:
    """Runner sets has_execution_receipt=False so unverified physical self-claims are blocked even under HTTP 429."""
    def _decision_429(_call: dict[str, Any], _n: int) -> Any:
        raise AppError("ERR_UPSTREAM_RATE_LIMIT", "HTTP 429", status_code=429)

    def _claim_draft_llm(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            return {"decision": "send", "score": 95, "reason": "不应到达此处"}
        return "我刚买了奶茶回来，快下来拿吧！"

    env = await _init_env(
        tmp_path,
        llm_handler=_claim_draft_llm,
        decision_client=_StubDecisionClient(_decision_429),
    )
    try:
        db: Database = env["db"]
        prm = await _create_promise(
            db,
            trigger_time="18:30",
            purpose="提醒对方下楼喝点东西",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        res = await env["scheduler"].run_minute_sync_tick(
            now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)
        )
        assert res["user_promises"][0]["allowed"] is False
        assert res["user_promises"][0]["gate"] == "unverified_self_claim"
        assert len(env["qq_bridge"].deliveries) == 0
        stored = await _find_promise(db, prm["id"])
        assert stored["status"] == "pending"
        assert stored["attempts"] == 1
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_tv_unanswered_count_isolates_user_promise_messages(tmp_path: Path) -> None:
    """_count_unanswered_for_tv_share excludes user_promise records via NON_QUOTA_PROACTIVE_INTENTS_SQL."""
    env = await _init_env(tmp_path)
    try:
        db: Database = env["db"]
        sched: BackgroundLifeScheduler = env["scheduler"]
        timeline: TimelineService = env["timeline"]

        tick_dt = datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ)
        prm = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        res = await sched.run_minute_sync_tick(now=tick_dt)
        assert res["user_promises"][0]["status"] == "delivered"

        # Delivered user_promise must NOT count as an unanswered proactive message for TV share (DM or room)
        dm_unanswered = await sched._count_unanswered_for_tv_share(
            "char_a",
            same_room=False,
            room_key="room:home_living",
            now_utc=datetime.now(timezone.utc) + timedelta(minutes=1),
        )
        assert dm_unanswered == 0

        # Also verify same-room SQL path excludes user_promise while counting normal proactive messages
        room_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="到点啦，记得喝水",
            is_proactive=True,
        )
        ts_now = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO proactive_records (
              character_id, intent, dedupe_key, status,
              judge_result_json, message_id, delivery_channel,
              fallback_used, error_text, created_at, updated_at
            )
            VALUES ('char_a', 'user_promise', 'user_promise:room_iso', 'dispatched', NULL, ?, 'web_only', 0, NULL, ?, ?)
            """,
            (int(room_msg["id"]), ts_now, ts_now),
        )
        room_unanswered = await sched._count_unanswered_for_tv_share(
            "char_a",
            same_room=True,
            room_key="room:home_living",
            now_utc=datetime.now(timezone.utc) + timedelta(minutes=1),
        )
        assert room_unanswered == 0

        # Contrast: a regular schedule proactive message IS counted as 1
        sched_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="我刚到客厅啦",
            is_proactive=True,
        )
        await db.execute_write(
            """
            INSERT INTO proactive_records (
              character_id, intent, dedupe_key, status,
              judge_result_json, message_id, delivery_channel,
              fallback_used, error_text, created_at, updated_at
            )
            VALUES ('char_a', 'schedule', 'daily_slot:char_a:room_iso', 'dispatched', NULL, ?, 'web_only', 0, NULL, ?, ?)
            """,
            (int(sched_msg["id"]), ts_now, ts_now),
        )
        room_unanswered_after = await sched._count_unanswered_for_tv_share(
            "char_a",
            same_room=True,
            room_key="room:home_living",
            now_utc=datetime.now(timezone.utc) + timedelta(minutes=1),
        )
        assert room_unanswered_after == 1
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_privacy_logs_and_last_error_never_leak_purpose_or_raw_exception(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Logs and last_error must never leak promise purpose text, [SKIP] raw body, or raw exception messages."""
    secret_purpose_fail = "CANARY_SECRET_PURPOSE_FAIL_987654"
    secret_purpose_same_room = "CANARY_SECRET_PURPOSE_ROOM_123456"
    secret_purpose_expired = "CANARY_SECRET_PURPOSE_EXP_654321"
    secret_skip_raw = "CANARY_SKIP_RAW_445566"
    secret_exc_msg = "CANARY_RAW_EXC_TOKEN_112233"

    def _leaky_llm(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "utility_default":
            return f"[SKIP] {secret_skip_raw}"
        raise RuntimeError(f"upstream error containing {secret_exc_msg} and {secret_purpose_fail}")

    env = await _init_env(tmp_path, llm_handler=_leaky_llm)
    try:
        db: Database = env["db"]
        sched: BackgroundLifeScheduler = env["scheduler"]

        prm_fail = await _create_promise(
            db,
            trigger_time="18:30",
            purpose=secret_purpose_fail,
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        prm_exp = await _create_promise(
            db,
            trigger_time="15:00",
            purpose=secret_purpose_expired,
            now_dt=datetime(2026, 12, 24, 14, 30, tzinfo=SH_TZ),
        )
        prm_room = await _create_promise(
            db,
            trigger_time="19:10",
            purpose=secret_purpose_same_room,
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )

        with caplog.at_level(logging.DEBUG, logger="app.world"):
            # Tick 1 at 18:30: prm_exp expires, prm_fail hits [SKIP] + RuntimeError
            await sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))

            # Move user to same room as char_a, Tick 2 at 19:10: prm_room auto-cancels same-room
            await db.set_config("user_room_id", "home_kitchen")
            await sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 19, 10, tzinfo=SH_TZ))

        stored_fail = await _find_promise(db, prm_fail["id"])
        stored_exp = await _find_promise(db, prm_exp["id"])
        stored_room = await _find_promise(db, prm_room["id"])
        assert stored_exp["status"] == "expired"
        assert stored_room["status"] == "cancelled_same_room"
        assert stored_fail["attempts"] == 1
        assert stored_fail["last_error"] is not None

        combined_logs = caplog.text
        for secret in (
            secret_purpose_fail,
            secret_purpose_same_room,
            secret_purpose_expired,
            secret_skip_raw,
            secret_exc_msg,
        ):
            assert secret not in combined_logs, f"Leaked {secret!r} into logs"
            assert secret not in str(stored_fail["last_error"]), f"Leaked {secret!r} into last_error"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_pre_commit_lock_and_check_serialized_against_start_walk(tmp_path: Path) -> None:
    """Stage 9 holds transit_service.character_lock so start_walk during judge defers inside lock & arrival delivers."""
    env_ref: dict[str, Any] = {}
    started_walk = {"done": False}

    async def _llm_handler(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            if not started_walk["done"]:
                started_walk["done"] = True
                # Walk begins while PersonaJudge is in flight (AFTER post-draft check passed!).
                # Stage 9 acquires transit.character_lock -> sees active transit -> marks deferred inside lock!
                await env_ref["transit"].start_walk(
                    "char_a",
                    "home_kitchen",
                    "home_living",
                    target_activity="在客厅摆饭",
                    source="chat_move",
                )
            return {"decision": "send", "score": 93, "reason": "自然合适"}
        return "饭菜都准备好啦，快下楼吧～"

    env = await _init_env(
        tmp_path,
        llm_handler=_llm_handler,
        user_room_id="home_my_bedroom",
        char_room_id="home_kitchen",
        walk_seconds_per_hop=5.0,
    )
    env_ref.update(env)
    try:
        db: Database = env["db"]
        transit: CharacterTransitService = env["transit"]
        sched: BackgroundLifeScheduler = env["scheduler"]

        prm = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        pid = prm["id"]

        # 18:30: Stage 9 catches in-transit under character_lock, defers with 0 attempts and registers deferred char
        res = await sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
        assert res["user_promises"][0]["status"] == "pending"
        assert res["user_promises"][0]["action"] == "deferred"
        assert res["user_promises"][0]["gate"] == "character_in_transit"
        assert "char_a" in sched._transit_deferred_promise_chars
        assert (await _find_promise(db, pid))["attempts"] == 0
        assert len(env["qq_bridge"].deliveries) == 0

        # Upon arrival, unified listener triggers immediately and delivers cleanly from 客厅
        await transit.arrive_immediately("char_a")
        await sched.flush_promise_tasks(timeout=5.0)
        assert (await _find_promise(db, pid))["status"] == "delivered"
        assert len(env["qq_bridge"].deliveries) == 1
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_contradictory_dedupe_receipt_pending_never_marks_delivered(tmp_path: Path) -> None:
    """Contradictory dedupe metadata (status='pending', message_id=None, has_delivery_receipt=True) MUST defer."""
    env = await _init_env(tmp_path)
    try:
        db: Database = env["db"]
        sched: BackgroundLifeScheduler = env["scheduler"]

        class _ContradictoryDedupeEngine:
            async def precheck_opportunity(self, **_kwargs: Any) -> ProactiveEvaluationResult:
                return ProactiveEvaluationResult(
                    allowed=False,
                    action="blocked",
                    reason="duplicate_dedupe_key",
                    gate="dedupe",
                    detail={
                        "existing_record_id": 77,
                        "existing_status": "pending",
                        "existing_message_id": None,
                        "has_delivery_receipt": True,
                    },
                )

            async def evaluate_opportunity(self, *_args: Any, **_kwargs: Any) -> ProactiveEvaluationResult:
                raise AssertionError("evaluate_opportunity should not run after precheck dedupe")

        sched.proactive_engine = _ContradictoryDedupeEngine()
        prm = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        res = await sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
        assert res["user_promises"][0]["status"] == "pending"
        assert res["user_promises"][0]["action"] == "deferred"
        assert res["user_promises"][0]["reason"] == "dedupe_pending_in_flight"
        stored = await _find_promise(db, prm["id"])
        assert stored["status"] == "pending"
        assert stored["attempts"] == 0
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_eval_allowed_without_message_id_never_marks_delivered(tmp_path: Path) -> None:
    """Even if evaluate_opportunity returns allowed=True, missing message_id MUST NOT mark promise delivered."""
    env = await _init_env(tmp_path)
    try:
        db: Database = env["db"]
        sched: BackgroundLifeScheduler = env["scheduler"]

        class _MissingMsgIdEngine:
            def __init__(self, claim_stage9: bool) -> None:
                self._claim_stage9 = claim_stage9

            async def precheck_opportunity(self, **_kwargs: Any) -> None:
                return None

            async def evaluate_opportunity(self, *_args: Any, **_kwargs: Any) -> ProactiveEvaluationResult:
                return ProactiveEvaluationResult(
                    allowed=True,
                    action="sent",
                    reason="dispatched",
                    gate="passed",
                    record_id=101,
                    message_id=None,
                    detail={"promise_marked_delivered": self._claim_stage9},
                )

        prm = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )

        # Case 1: claim_stage9=False and message_id=None
        sched.proactive_engine = _MissingMsgIdEngine(claim_stage9=False)
        r1 = await sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
        assert r1["user_promises"][0]["allowed"] is False
        assert r1["user_promises"][0]["status"] == "pending"
        assert r1["user_promises"][0]["gate"] == "missing_delivery_receipt"
        assert (await _find_promise(db, prm["id"]))["status"] == "pending"

        # Case 2: claim_stage9=True (false claim) and message_id=None with no DB receipt
        sched.proactive_engine = _MissingMsgIdEngine(claim_stage9=True)
        r2 = await sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 31, tzinfo=SH_TZ))
        assert r2["user_promises"][0]["allowed"] is False
        assert r2["user_promises"][0]["status"] == "pending"
        assert r2["user_promises"][0]["gate"] == "missing_delivery_receipt"
        assert (await _find_promise(db, prm["id"]))["status"] == "pending"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_pre_draft_input_epoch_bump_aborts_before_delivery(tmp_path: Path) -> None:
    """If user input_epoch advances during draft (before cancel hook completes), expected_input_epoch aborts & defers."""
    env_ref: dict[str, Any] = {}
    bumped = {"done": False}

    async def _llm_handler(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            return {"decision": "send", "score": 92, "reason": "自然合适"}
        if not bumped["done"]:
            bumped["done"] = True
            # Simulate incoming user turn incrementing character_states.input_epoch mid-draft
            await env_ref["db"].execute_write(
                "UPDATE character_states SET input_epoch = input_epoch + 1 WHERE character_id = 'char_a'"
            )
        return "晚饭快好啦，快下来吃吧～"

    env = await _init_env(tmp_path, llm_handler=_llm_handler)
    env_ref.update(env)
    try:
        db: Database = env["db"]
        sched: BackgroundLifeScheduler = env["scheduler"]

        prm = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        pid = prm["id"]

        # 18:30: epoch bumped mid-draft -> ProactiveEngine rejects reservation with user_message_arrived -> deferred (0 attempts)!
        r1 = await sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
        assert r1["user_promises"][0]["allowed"] is False
        assert r1["user_promises"][0]["status"] == "pending"
        assert r1["user_promises"][0]["action"] == "deferred"
        assert r1["user_promises"][0]["gate"] == "user_message_arrived"
        assert (await _find_promise(db, pid))["attempts"] == 0
        assert len(env["qq_bridge"].deliveries) == 0

        # 18:31: fresh baseline_input_epoch matches live epoch -> delivers cleanly!
        r2 = await sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 31, tzinfo=SH_TZ))
        assert r2["user_promises"][0]["status"] == "delivered"
        assert r2["user_promises"][0]["allowed"] is True
        assert (await _find_promise(db, pid))["status"] == "delivered"
        assert len(env["qq_bridge"].deliveries) == 1
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_privacy_ascii_canary_never_leaks_to_logs_or_last_error(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Pure ASCII sensitive tokens in purpose/raw skip/exception/reject reason never leak into logs or last_error."""
    ascii_purpose = "CallDrLee-5551234"
    ascii_skip = "SecretSkipASCII77"
    ascii_exc = "ClinicToken9988"

    def _leaky_llm(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "utility_default":
            return f"[SKIP] {ascii_skip}"
        raise RuntimeError(f"{ascii_exc} {ascii_purpose}")

    env = await _init_env(tmp_path, llm_handler=_leaky_llm)
    try:
        db: Database = env["db"]
        sched: BackgroundLifeScheduler = env["scheduler"]

        prm_draft_fail = await _create_promise(
            db,
            trigger_time="18:30",
            purpose=ascii_purpose,
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        prm_custom_reject = await _create_promise(
            db,
            trigger_time="19:10",
            purpose=f"Remind {ascii_purpose}",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )

        with caplog.at_level(logging.DEBUG, logger="app"):
            # 1. Draft failure path with ASCII canaries
            await sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 18, 30, tzinfo=SH_TZ))
            stored_1_after_draft = await _find_promise(db, prm_draft_fail["id"])
            assert stored_1_after_draft["attempts"] == 1
            draft_err_recorded = str(stored_1_after_draft["last_error"] or "")

            # 2. Unexpected rejection reason carrying ASCII canary -> strict whitelist strips it!
            class _LeakyReasonEngine:
                async def precheck_opportunity(self, **_kwargs: Any) -> ProactiveEvaluationResult:
                    return ProactiveEvaluationResult(
                        allowed=False,
                        action="blocked",
                        reason=ascii_purpose,
                        gate="custom_unknown_gate",
                    )

                async def evaluate_opportunity(self, *_args: Any, **_kwargs: Any) -> ProactiveEvaluationResult:
                    raise AssertionError("unreachable")

            sched.proactive_engine = _LeakyReasonEngine()
            await sched.run_minute_sync_tick(now=datetime(2026, 12, 24, 19, 10, tzinfo=SH_TZ))

        stored_2 = await _find_promise(db, prm_custom_reject["id"])
        assert stored_2["attempts"] == 1
        assert stored_2["last_error"] == "precheck_rejected"

        for canary in (ascii_purpose, ascii_skip, ascii_exc):
            assert canary not in caplog.text, f"ASCII canary {canary!r} leaked into logs"
            assert canary not in draft_err_recorded, f"ASCII canary {canary!r} leaked into draft last_error"
            assert canary not in str(stored_2["last_error"] or ""), f"ASCII canary {canary!r} leaked into last_error"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_consecutive_engine_defers_never_increment_attempts_or_fail(tmp_path: Path) -> None:
    """Five consecutive action='defer' outcomes (reclaimed, cancelled, unknown transient) keep status='pending' & attempts=0."""
    env = await _init_env(tmp_path)
    try:
        db: Database = env["db"]
        sched: BackgroundLifeScheduler = env["scheduler"]

        outcomes = [
            ProactiveEvaluationResult(
                allowed=False,
                action="defer",
                reason="stale_pending_reclaimed",
                gate="stale_pending_reclaimed",
            ),
            ProactiveEvaluationResult(
                allowed=False,
                action="defer",
                reason="task_cancelled",
                gate="task_cancelled",
            ),
            ProactiveEvaluationResult(
                allowed=False,
                action="defer",
                reason="transient_unknown_backoff",
                gate="transient_unknown_gate",
            ),
            ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason="stale_pending_reclaimed",
                gate="stale_pending_reclaimed",
            ),
            ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason="task_cancelled",
                gate="task_cancelled",
            ),
        ]
        step = {"idx": 0}

        class _DeferringEngine:
            async def precheck_opportunity(self, **_kwargs: Any) -> None:
                return None

            async def evaluate_opportunity(self, *_args: Any, **_kwargs: Any) -> ProactiveEvaluationResult:
                res = outcomes[step["idx"]]
                step["idx"] += 1
                return res

        sched.proactive_engine = _DeferringEngine()
        prm = await _create_promise(
            db,
            trigger_time="18:30",
            now_dt=datetime(2026, 12, 24, 18, 0, tzinfo=SH_TZ),
        )
        pid = prm["id"]

        for minute_offset in range(5):
            tick_dt = datetime(2026, 12, 24, 18, 30 + minute_offset, tzinfo=SH_TZ)
            res = await sched.run_minute_sync_tick(now=tick_dt)
            assert len(res["user_promises"]) == 1
            assert res["user_promises"][0]["action"] == "deferred"
            assert res["user_promises"][0]["status"] == "pending"
            stored = await _find_promise(db, pid)
            assert stored["status"] == "pending"
            assert stored["attempts"] == 0
            assert stored["last_error"] is None

        assert step["idx"] == 5
    finally:
        await _close_env(env)
