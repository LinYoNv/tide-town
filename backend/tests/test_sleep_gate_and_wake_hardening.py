"""Comprehensive regression suite for Tide Town Wave v39 sleep gate unification (2A) & wakeup hardening.

Covers:
1. Shared primitives in `rest_gate.py`: `parse_bool_config`, `is_sleep_gate_enabled` (Database &
   aiosqlite.Connection), `record_manual_wake_hold`, and `has_active_wake_or_hot_chat_hold`.
2. Main Bug: `sleep_gate_enabled=False` respected in in-person rooms (wakes sleeping resident,
   no `defer_asleep`, normal LLM reply; also handles stringified `"false"`).
3. Scheme 2A: Direct vocal name calls in pure-asleep room (`苏晴~`, `苏晴？`, `苏晴！`, `苏晴，在吗`,
   `喂苏晴`, `苏晴醒醒`, `苏晴你睡了吗`, alias `晴晴~`) wake ONLY the named character while keeping
   uncalled sleeping peers asleep with notices; strict guards block pure bracket/asterisk narration,
   quiet care, do-not-wake phrases (`别吵醒苏晴`, `嘘，让苏晴继续睡`), and mixed-room mentions.
4. Bug A (`proactive/engine.py`): `_check_character_sleep_gate(..., sync_stale_state=True)` honors
   both `manual_wake_hold` and `in_person_hot_chat`, never overwriting an awake character back to `asleep`.
5. Bug B (`rest_gate.py` + `turn_orchestrator.py`): Phone emergency wakeup persists
   `MANUAL_WAKE_HOLD_CONFIG_KEY` (preventing 60s re-sleep) and broadcasts `character.woke_up`.
6. Bug D (D1-D5): Turning off `sleep_gate_enabled` clears `wakeup_pending:%` cursors via
   `PUT /api/system/config`; `get_unread_sleep_group_floor_seq` returns `None`; `PromptComposer`,
   `StateService.format_state_for_prompt`, and `TvService` stop injecting asleep isolation / blocking.
7. Bug E (`TurnOrchestrator.wake_in_person_room`): Reveals ALL deferred `visible_char_ids=[]` messages
   within 10 minutes (not just the last one), and still reveals & replies if the character naturally
   woke up moments before clicking (`to_wake == []`), while remaining idempotent on repeat clicks.

External boundaries replaced with deterministic `[STUB]`:
- `[STUB: LLM]` (`_StubLLM`) for upstream chat/utility completions;
- `[STUB: ntfy HTTP]` (`httpx.MockTransport`) for outbound ntfy webhook POSTs;
- In-memory `_RecordingWSHub` spy for capturing WebSocket broadcasts.
All SQLite, FastAPI, RestGate, TimelineService, PromptComposer, StateService, ProactiveEngine,
BackgroundLifeScheduler, TvService, and TurnOrchestrator paths run real production code.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.chat.timeline_service import TimelineService, get_unread_sleep_group_floor_seq
from app.chat.turn_orchestrator import TurnOrchestrator, _match_direct_sleep_name_calls
from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult, LLMStreamChunk
from app.proactive.dispatcher import PushDispatcher, save_proactive_config
from app.proactive.engine import ProactiveEngine
from app.prompt.composer import PromptComposer
from app.tv.models import TvConfigUpdateRequest, TvLoadRequest, TvReactRequest
from app.tv.service import TvService
from app.world.background_life import BackgroundLifeScheduler
from app.world.rest_gate import (
    MANUAL_WAKE_HOLD_CONFIG_KEY,
    PHONE_READ_SCOPE_PREFIX,
    WAKEUP_PENDING_SCOPE_PREFIX,
    RestGate,
    has_active_wake_or_hot_chat_hold,
    is_sleep_gate_enabled,
    parse_bool_config,
    record_manual_wake_hold,
)
from app.world.schedule_service import ScheduleService
from app.world.state_service import StateService

try:
    from fastapi.testclient import TestClient

    from app.main import create_app

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "Wave39SleepHardening!2026"
BASE_DATE = "2026-12-16"

CHAR_SUQING = "char_suqing"
CHAR_LINXUE = "char_linxue"
CHAR_MIYA = "char_miya"


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


async def _collect_events(stream: AsyncIterator[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    async for evt in stream:
        out.append(evt)
    return out


class _RecordingWSHub:
    """In-memory WebSocket broadcast spy."""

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

    def active_count(self, client_type: str | None = None) -> int:
        return 1

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]

    def clear(self) -> None:
        self.events.clear()


class _StubLLM:
    """[STUB: LLM] Deterministic upstream LLM stub for chat streaming & utility calls."""

    def __init__(self, default_reply: str = "唔…我在呢，刚才听见你叫我啦。") -> None:
        self.default_reply = default_reply
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        *,
        purpose: str = "chat_main",
        system_prompt: str = "",
        messages: list[dict[str, Any]] | None = None,
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[LLMStreamChunk]:
        idx = len(self.stream_calls) + 1
        self.stream_calls.append(
            {
                "idx": idx,
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": list(messages or []),
                "character_id": character_id,
            }
        )
        content = self.default_reply
        yield LLMStreamChunk(kind="content", delta=content)
        yield LLMStreamChunk(
            kind="done",
            result=LLMResult(
                content=content,
                thought_content="",
                raw_reasoning="",
                trace_id=f"tr_stub_w39_{idx}",
                provider_id="stub_provider",
                model_id="stub_chat_main",
            ),
        )

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        **_kwargs: Any,
    ) -> LLMResult:
        idx = len(self.complete_calls) + 1
        self.complete_calls.append({"idx": idx, "purpose": purpose, "messages": list(messages)})
        return LLMResult(
            content=json.dumps({"should_revise": False, "revisions": []}, ensure_ascii=False),
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_stub_complete_w39_{idx}",
            provider_id="stub_provider",
            model_id=f"stub_{purpose}",
        )


async def _seed_24h_slots(
    db: Database,
    character_id: str,
    local_date: str,
    *,
    default_room: str = "home_char_a_bedroom",
    default_activity: str = "在屋里看书",
    overrides: dict[int, tuple[str, str, str]] | None = None,
) -> None:
    now_iso = utc_now_iso()
    ov = overrides or {}
    async with db.write_transaction() as conn:
        await conn.execute(
            "DELETE FROM schedule_slots WHERE character_id = ? AND local_date = ?",
            (character_id, local_date),
        )
        for h in range(24):
            room_id, act, note = ov.get(h, (default_room, default_activity, ""))
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 0, 60, ?, ?, ?, '[]', 'planned', NULL, 'daily_gen', 0, ?)
                """,
                (character_id, local_date, h, room_id, act, note, now_iso),
            )


async def _init_env(
    tmp_path: Path,
    *,
    sleep_gate_enabled: bool = True,
    suqing_sleep: str = "asleep",
    linxue_sleep: str = "asleep",
    miya_sleep: str = "awake",
    suqing_room: str = "home_char_a_bedroom",
    linxue_room: str = "home_char_a_bedroom",
    miya_room: str = "home_living",
    user_room_id: str = "home_char_a_bedroom",
    subdir: str = "data",
) -> dict[str, Any]:
    settings = Settings(data_dir=tmp_path / subdir, admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)

    await db.set_config("sleep_gate_enabled", sleep_gate_enabled)
    await db.set_config("phone_debounce_enabled", False)
    await db.set_config("user_room_id", user_room_id)
    await db.set_config("user_persona", {"name": "主角", "description": "潮汐小镇的房东"})
    await db.set_config("system_timezone", "Asia/Shanghai")

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for cid, name, aliases, room_id, slp, sort_ord in (
            (CHAR_SUQING, "苏晴", ["晴晴"], suqing_room, suqing_sleep, 0),
            (CHAR_LINXUE, "林雪", ["小雪"], linxue_room, linxue_sleep, 1),
            (CHAR_MIYA, "米娅", ["娅娅"], miya_room, miya_sleep, 2),
        ):
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, aliases_json, short_bio, persona_text,
                  default_routine_json, sort_order, enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, '室友', ?, '{"bedroom_room_id":"home_char_a_bedroom"}', ?, 1, ?, ?)
                """,
                (
                    cid,
                    name,
                    json.dumps(aliases, ensure_ascii=False),
                    f"<Role_Profile>\n你是{name}。\n</Role_Profile>",
                    sort_ord,
                    now_iso,
                    now_iso,
                ),
            )
            await conn.execute(
                """
                INSERT INTO character_states (
                  character_id, room_id, activity_text, activity_basis,
                  energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
                  mood_updated_at, sleep_state, busy_until, conditions_json,
                  input_epoch, updated_at
                )
                VALUES (?, ?, ?, 'planned', 80, 6.0, 6.0, 6.0, 6.0, ?, ?, NULL, '[]', 1, ?)
                """,
                (
                    cid,
                    room_id,
                    "在卧室熟睡" if slp == "asleep" else "在屋里闲坐",
                    now_iso,
                    slp,
                    now_iso,
                ),
            )

    ws_hub = _RecordingWSHub()
    stub_llm = _StubLLM()
    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text="ok"))
    )
    await save_proactive_config(
        db,
        secrets,
        {
            "enabled": True,
            "quiet_start": "23:30",
            "quiet_end": "08:00",
            "cooldown_minutes": 0,
            "ntfy_enabled": False,
            "native_apk_push_enabled": False,
        },
    )

    timeline = TimelineService(db, settings)
    rest_gate = RestGate(db, settings)
    state_service = StateService(db, settings)
    composer = PromptComposer(db, settings, timeline, state_service=state_service)
    schedule_service = ScheduleService(
        db,
        settings,
        llm_client=stub_llm,
        rest_gate=rest_gate,
        ws_hub=ws_hub,
    )
    dispatcher = PushDispatcher(db, settings, secrets, ws_hub=ws_hub, http_client=http_client)
    proactive_engine = ProactiveEngine(
        db=db,
        settings=settings,
        secrets=secrets,
        timeline_service=timeline,
        dispatcher=dispatcher,
        llm_client=stub_llm,
        ws_hub=ws_hub,
    )
    orchestrator = TurnOrchestrator(
        db=db,
        settings=settings,
        llm_client=stub_llm,
        prompt_composer=composer,
        timeline_service=timeline,
        state_service=state_service,
        rest_gate=rest_gate,
        ws_hub=ws_hub,
    )
    scheduler = BackgroundLifeScheduler(
        db=db,
        settings=settings,
        schedule_service=schedule_service,
        rest_gate=rest_gate,
        ws_hub=ws_hub,
        llm_client=stub_llm,
        turn_orchestrator=orchestrator,
    )
    tv_service = TvService(
        db=db,
        settings=settings,
        secrets=secrets,
        llm_client=stub_llm,
        ws_hub=ws_hub,
        turn_orchestrator=orchestrator,
    )
    orchestrator.set_tv_service(tv_service)

    return {
        "settings": settings,
        "db": db,
        "secrets": secrets,
        "ws_hub": ws_hub,
        "llm": stub_llm,
        "http_client": http_client,
        "timeline": timeline,
        "rest_gate": rest_gate,
        "state_service": state_service,
        "composer": composer,
        "schedule_service": schedule_service,
        "proactive_engine": proactive_engine,
        "orchestrator": orchestrator,
        "scheduler": scheduler,
        "tv_service": tv_service,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["scheduler"].stop()
    await env["tv_service"].aclose()
    await env["orchestrator"].flush_post_turn_tasks(timeout=3.0)
    await env["http_client"].aclose()
    await env["db"].close()


def _run_portal(client: Any, coro_factory: Callable[[], Any]) -> Any:
    portal = getattr(client, "portal", None)
    assert portal is not None
    return portal.call(coro_factory)


def _login_testclient(client: Any) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "wave39-pytest", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return {"Authorization": f"Bearer {token}"}


# ===========================================================================
# 1. Shared Primitives: parse_bool_config, is_sleep_gate_enabled, wake holds
# ===========================================================================


@pytest.mark.parametrize(
    ("raw", "default", "expected"),
    [
        (True, False, True),
        (False, True, False),
        ("true", False, True),
        ("TRUE", False, True),
        ("1", False, True),
        ("on", False, True),
        ("yes", False, True),
        ("false", True, False),
        ("FALSE", True, False),
        ("0", True, False),
        ("off", True, False),
        ("no", True, False),
        ("", True, False),
        (1, False, True),
        (0, True, False),
        (None, False, False),
        (None, True, True),
        ("unexpected_garbage", False, False),
        ("unexpected_garbage", True, True),
        (float("nan"), False, False),
    ],
)
def test_parse_bool_config_matrix(raw: Any, default: bool, expected: bool) -> None:
    assert parse_bool_config(raw, default=default) is expected


@pytest.mark.asyncio
async def test_is_sleep_gate_enabled_supports_database_and_aiosqlite_connection(tmp_path: Path) -> None:
    env = await _init_env(tmp_path, sleep_gate_enabled=False)
    db: Database = env["db"]
    try:
        # Missing row falls back to default
        await db.execute_write("DELETE FROM system_config WHERE key = 'sleep_gate_enabled'")
        assert await is_sleep_gate_enabled(db) is False
        assert await is_sleep_gate_enabled(db, default=True) is True

        # Standard bool True / False on both Database and aiosqlite.Connection
        await db.set_config("sleep_gate_enabled", True)
        assert await is_sleep_gate_enabled(db) is True
        async with db.write_transaction() as conn:
            assert await is_sleep_gate_enabled(conn) is True

        await db.set_config("sleep_gate_enabled", False)
        assert await is_sleep_gate_enabled(db) is False
        async with db.write_transaction() as conn:
            assert await is_sleep_gate_enabled(conn) is False

        # Unexpected stringified values ("false", "0", "true", "1")
        for raw_str, expected in (('"false"', False), ('"0"', False), ('"true"', True), ('"1"', True)):
            await db.execute_write(
                "UPDATE system_config SET value_json = ? WHERE key = 'sleep_gate_enabled'",
                (raw_str,),
            )
            assert await is_sleep_gate_enabled(db) is expected
            async with db.write_transaction() as conn:
                assert await is_sleep_gate_enabled(conn) is expected
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_has_active_wake_or_hot_chat_hold_dual_conn_and_closing_invalidation(tmp_path: Path) -> None:
    env = await _init_env(
        tmp_path,
        suqing_sleep="awake",
        suqing_room="home_char_a_bedroom",
        user_room_id="home_char_a_bedroom",
    )
    db: Database = env["db"]
    try:
        t0 = datetime(2026, 12, 16, 22, 0, tzinfo=SH_TZ)

        # Baseline: no wake hold, no hot chat
        assert await has_active_wake_or_hot_chat_hold(db, CHAR_SUQING, reference_utc=t0) == (False, "")

        # 1. Manual wake hold works on both Database and raw aiosqlite.Connection
        await record_manual_wake_hold(db, [CHAR_SUQING], source="unit_test", reference_utc=t0)
        assert await has_active_wake_or_hot_chat_hold(
            db, CHAR_SUQING, reference_utc=t0 + timedelta(minutes=5)
        ) == (True, "manual_wake_hold")
        async with db.write_transaction() as conn:
            assert await has_active_wake_or_hot_chat_hold(
                conn, CHAR_SUQING, reference_utc=t0 + timedelta(minutes=5)
            ) == (True, "manual_wake_hold")

        # Expired after > 20 minutes -> (False, "")
        assert await has_active_wake_or_hot_chat_hold(
            db, CHAR_SUQING, reference_utc=t0 + timedelta(minutes=25)
        ) == (False, "")

        # Subsequent in-person sleep closing invalidates manual wake hold immediately
        async with db.write_transaction() as conn:
            seq = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_char_a_bedroom', 'home_char_a_bedroom',
                        'user', 'user', ?, '困啦，晚安，早点睡吧', '[]', ?)
                """,
                (seq, json.dumps([CHAR_SUQING]), _utc_iso(t0 + timedelta(minutes=2))),
            )
        assert await has_active_wake_or_hot_chat_hold(
            db, CHAR_SUQING, reference_utc=t0 + timedelta(minutes=3)
        ) == (False, "")

        # 2. In-person hot chat (after wake hold expired) protects for 20 minutes
        t_chat = t0 + timedelta(hours=2)
        async with db.write_transaction() as conn:
            seq2 = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_char_a_bedroom', 'home_char_a_bedroom',
                        'user', 'user', ?, '今晚风好舒服，再多聊会儿嘛', '[]', ?)
                """,
                (seq2, json.dumps([CHAR_SUQING]), _utc_iso(t_chat)),
            )
        assert await has_active_wake_or_hot_chat_hold(
            db, CHAR_SUQING, reference_utc=t_chat + timedelta(minutes=5)
        ) == (True, "in_person_hot_chat")
        async with db.write_transaction() as conn:
            assert await has_active_wake_or_hot_chat_hold(
                conn, CHAR_SUQING, reference_utc=t_chat + timedelta(minutes=5)
            ) == (True, "in_person_hot_chat")

        # Already asleep character -> no active hold
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = ?",
            (CHAR_SUQING,),
        )
        assert await has_active_wake_or_hot_chat_hold(
            db, CHAR_SUQING, reference_utc=t_chat + timedelta(minutes=5)
        ) == (False, "")
    finally:
        await _close_env(env)


# ===========================================================================
# 2. Main Bug: sleep_gate_enabled=False honored in in-person rooms
# ===========================================================================


@pytest.mark.asyncio
async def test_main_bug_in_person_honors_sleep_gate_disabled(tmp_path: Path) -> None:
    """When sleep_gate_enabled=False (or string 'false'), in-person messages wake & reply with 0 defer_asleep."""
    env = await _init_env(
        tmp_path,
        sleep_gate_enabled=False,
        suqing_sleep="asleep",
        suqing_room="home_char_a_bedroom",
        linxue_room="home_living",
        user_room_id="home_char_a_bedroom",
    )
    db: Database = env["db"]
    orchestrator: TurnOrchestrator = env["orchestrator"]
    ws_hub: _RecordingWSHub = env["ws_hub"]
    llm: _StubLLM = env["llm"]
    try:
        for idx, (cfg_val, text) in enumerate(((False, "苏晴~"), ("false", "在吗"))):
            await db.execute_write(
                "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = ?",
                (CHAR_SUQING,),
            )
            await db.set_config("sleep_gate_enabled", cfg_val)
            ws_hub.clear()
            calls_before = len(llm.stream_calls)

            events = await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_char_a_bedroom",
                    room_id="home_char_a_bedroom",
                    visible_char_ids=[CHAR_SUQING],
                    content=text,
                )
            )
            user_saved = next(e for e in events if e.get("type") == "user_saved")
            defer_evts = [e for e in events if e.get("type") == "defer_asleep"]
            done_evts = [e for e in events if e.get("type") == "character_done"]

            assert defer_evts == [], f"Unexpected defer_asleep on case {idx}: {defer_evts}"
            assert user_saved["message"]["visible_char_ids"] == [CHAR_SUQING]
            assert [e["character_id"] for e in done_evts] == [CHAR_SUQING]
            assert len(llm.stream_calls) == calls_before + 1

            st = await db.fetchone(
                "SELECT sleep_state FROM character_states WHERE character_id = ?",
                (CHAR_SUQING,),
            )
            assert st is not None and st["sleep_state"] == "awake"
            woke_ws = ws_hub.by_type("character.woke_up")
            assert len(woke_ws) == 1
            assert woke_ws[0]["character_id"] == CHAR_SUQING
            assert woke_ws[0]["source"] == "sleep_gate_disabled"
    finally:
        await _close_env(env)


# ===========================================================================
# 3. Scheme 2A: Pure-asleep direct name call positive/negative + mixed-room guard
# ===========================================================================


@pytest.mark.asyncio
async def test_scheme_2a_pure_asleep_direct_name_calls_positive_and_negative(tmp_path: Path) -> None:
    """In pure-asleep room with sleep_gate_enabled=True:
    - Direct calls (`苏晴~`, `苏晴？`, `苏晴，在吗`, `喂苏晴`, `晴晴~`, `苏晴醒醒`) wake ONLY 苏晴
      while keeping 林雪 asleep with a defer_asleep notice;
    - Bracket/asterisk narration, quiet care, do-not-wake phrases (`别吵醒苏晴`, `嘘，让苏晴继续睡`),
      and third-person statements wake NOBODY;
    - Mixed room (awake 米娅 + asleep 苏晴) NEVER wakes 苏晴 on ordinary mentions like `苏晴昨晚睡挺晚`.
    """
    env = await _init_env(
        tmp_path,
        sleep_gate_enabled=True,
        suqing_sleep="asleep",
        linxue_sleep="asleep",
        miya_sleep="awake",
        suqing_room="home_char_a_bedroom",
        linxue_room="home_char_a_bedroom",
        miya_room="home_living",
        user_room_id="home_char_a_bedroom",
    )
    db: Database = env["db"]
    orchestrator: TurnOrchestrator = env["orchestrator"]
    llm: _StubLLM = env["llm"]
    try:
        # 1. Pure-asleep room positive direct calls: ONLY 苏晴 wakes, 林雪 stays asleep with notice
        for call_text in ("苏晴~", "苏晴？", "苏晴！", "苏晴，在吗", "喂苏晴", "晴晴~", "苏晴醒醒", "苏晴你睡了吗"):
            await db.execute_write(
                "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id IN (?, ?)",
                (CHAR_SUQING, CHAR_LINXUE),
            )
            calls_before = len(llm.stream_calls)
            events = await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_char_a_bedroom",
                    room_id="home_char_a_bedroom",
                    visible_char_ids=[CHAR_SUQING, CHAR_LINXUE],
                    content=call_text,
                )
            )
            user_saved = next(e for e in events if e.get("type") == "user_saved")
            done_evts = [e for e in events if e.get("type") == "character_done"]
            defer_evts = [e for e in events if e.get("type") == "defer_asleep"]

            assert user_saved["message"]["visible_char_ids"] == [CHAR_SUQING], f"Failed on {call_text!r}"
            assert [e["character_id"] for e in done_evts] == [CHAR_SUQING], f"Failed on {call_text!r}"
            assert [e["character_id"] for e in defer_evts] == [CHAR_LINXUE], f"Expected 林雪 notice on {call_text!r}"
            assert "林雪正在熟睡" in defer_evts[0]["notice"]
            assert len(llm.stream_calls) == calls_before + 1

            st_sq = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SUQING,))
            st_lx = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_LINXUE,))
            assert st_sq["sleep_state"] == "awake"
            assert st_lx["sleep_state"] == "asleep"

        # 2. Pure-asleep room negative cases: narration, quiet care, do-not-wake guards wake NOBODY
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id IN (?, ?)",
            (CHAR_SUQING, CHAR_LINXUE),
        )
        calls_before_neg = len(llm.stream_calls)
        for neg_text in (
            "(悄悄看了一眼苏晴，替她掖好被子)",
            "*替她拉好被角*",
            "悄悄看了一眼苏晴，替她掖好被子",
            "别吵醒苏晴",
            "嘘，让苏晴继续睡",
            "苏晴昨晚睡挺晚",
        ):
            events = await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_char_a_bedroom",
                    room_id="home_char_a_bedroom",
                    visible_char_ids=[CHAR_SUQING, CHAR_LINXUE],
                    content=neg_text,
                )
            )
            user_saved = next(e for e in events if e.get("type") == "user_saved")
            defer_evts = [e for e in events if e.get("type") == "defer_asleep"]
            assert user_saved["message"]["visible_char_ids"] == [], f"Unexpected wake on {neg_text!r}"
            assert {e["character_id"] for e in defer_evts} == {CHAR_SUQING, CHAR_LINXUE}
        assert len(llm.stream_calls) == calls_before_neg
        st_sq_neg = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SUQING,))
        assert st_sq_neg["sleep_state"] == "asleep"

        # Direct unit check on helper for ASCII + unique suffix edge cases
        asleep_sample = [
            {"id": CHAR_SUQING, "name": "苏清禾", "aliases": ["Alice"]},
            {"id": CHAR_LINXUE, "name": "林雪", "aliases": []},
        ]
        assert _match_direct_sleep_name_calls("清禾~", asleep_sample, {CHAR_SUQING: "清禾"}) == [CHAR_SUQING]
        assert _match_direct_sleep_name_calls("Alice?", asleep_sample, {CHAR_SUQING: "清禾"}) == [CHAR_SUQING]
        assert _match_direct_sleep_name_calls("(看了眼苏清禾)", asleep_sample, {CHAR_SUQING: "清禾"}) == []

        # 3. Mixed room (米娅 awake + 苏晴 asleep): talking about 苏晴 NEVER wakes 苏晴
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living', sleep_state = 'asleep' WHERE character_id = ?",
            (CHAR_SUQING,),
        )
        await db.set_config("user_room_id", "home_living")
        calls_before_mixed = len(llm.stream_calls)
        for mixed_text in ("苏晴昨晚睡挺晚", "苏晴，昨晚是不是睡很晚呀"):
            ev_mix = await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_living",
                    room_id="home_living",
                    visible_char_ids=[CHAR_MIYA, CHAR_SUQING],
                    content=mixed_text,
                )
            )
            u_mix = next(e for e in ev_mix if e.get("type") == "user_saved")
            done_mix = [e for e in ev_mix if e.get("type") == "character_done"]
            assert u_mix["message"]["visible_char_ids"] == [CHAR_MIYA]
            assert [e["character_id"] for e in done_mix] == [CHAR_MIYA]
            st_mix = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SUQING,))
            assert st_mix["sleep_state"] == "asleep"
        assert len(llm.stream_calls) == calls_before_mixed + 2
    finally:
        await _close_env(env)


# ===========================================================================
# 4. Bug A: ProactiveEngine._check_character_sleep_gate honors wake/hot-chat hold
# ===========================================================================


@pytest.mark.asyncio
async def test_bug_a_proactive_sleep_gate_never_overwrites_awake_during_hold(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`sync_stale_state=True` must NOT overwrite awake -> asleep during manual_wake_hold or in_person_hot_chat."""
    env = await _init_env(
        tmp_path,
        sleep_gate_enabled=True,
        suqing_sleep="awake",
        suqing_room="home_char_a_bedroom",
        user_room_id="home_char_a_bedroom",
    )
    db: Database = env["db"]
    engine: ProactiveEngine = env["proactive_engine"]
    try:
        t_23_05 = datetime(2026, 12, 16, 23, 5, tzinfo=SH_TZ)
        await _seed_24h_slots(
            db,
            CHAR_SUQING,
            BASE_DATE,
            overrides={23: ("home_char_a_bedroom", "在卧室深度睡眠", "安稳熟睡")},
        )
        state_row = await db.fetchone(
            "SELECT * FROM character_states WHERE character_id = ?",
            (CHAR_SUQING,),
        )
        assert state_row is not None

        # (a) Active manual_wake_hold -> returns None & keeps sleep_state='awake'
        await record_manual_wake_hold(
            db,
            [CHAR_SUQING],
            source="manual_wake",
            reference_utc=t_23_05 - timedelta(minutes=2),
        )
        with caplog.at_level(logging.INFO):
            blocked, detail, _slot = await engine._check_character_sleep_gate(
                CHAR_SUQING,
                state_row=state_row,
                local_dt=t_23_05,
                sync_stale_state=True,
            )
        assert blocked is None and detail == {}
        st_a = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SUQING,))
        assert st_a["sleep_state"] == "awake"
        assert any("manual_wake_hold" in r.getMessage() for r in caplog.records)

        # (b) Clear manual wake hold; active in_person_hot_chat -> returns None & keeps sleep_state='awake'
        await db.execute_write("DELETE FROM system_config WHERE key = ?", (MANUAL_WAKE_HOLD_CONFIG_KEY,))
        async with db.write_transaction() as conn:
            seq = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_char_a_bedroom', 'home_char_a_bedroom',
                        'user', 'user', ?, '再陪我多聊会儿吧', '[]', ?)
                """,
                (seq, json.dumps([CHAR_SUQING]), _utc_iso(t_23_05 - timedelta(minutes=3))),
            )
        caplog.clear()
        with caplog.at_level(logging.INFO):
            blocked_hot, detail_hot, _slot2 = await engine._check_character_sleep_gate(
                CHAR_SUQING,
                state_row=state_row,
                local_dt=t_23_05,
                sync_stale_state=True,
            )
        assert blocked_hot is None and detail_hot == {}
        st_b = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SUQING,))
        assert st_b["sleep_state"] == "awake"
        assert any("in_person_hot_chat" in r.getMessage() for r in caplog.records)

        # (c) Reverse check: after 25m idle (no hold), stale awake DOES block & self-heal to 'asleep'
        t_23_30 = t_23_05 + timedelta(minutes=25)
        blocked_idle, _detail_idle, _slot3 = await engine._check_character_sleep_gate(
            CHAR_SUQING,
            state_row=state_row,
            local_dt=t_23_30,
            sync_stale_state=True,
        )
        assert blocked_idle == "asleep"
        st_c = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SUQING,))
        assert st_c["sleep_state"] == "asleep"
    finally:
        await _close_env(env)


# ===========================================================================
# 5. Bug B: Phone emergency wakeup writes MANUAL_WAKE_HOLD + broadcasts character.woke_up
# ===========================================================================


@pytest.mark.asyncio
async def test_bug_b_phone_emergency_wake_records_hold_broadcasts_ws_and_survives_60s_sync(
    tmp_path: Path,
) -> None:
    env = await _init_env(
        tmp_path,
        sleep_gate_enabled=True,
        suqing_sleep="asleep",
        suqing_room="home_char_a_bedroom",
        user_room_id="home_living",
    )
    db: Database = env["db"]
    orchestrator: TurnOrchestrator = env["orchestrator"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]
    ws_hub: _RecordingWSHub = env["ws_hub"]
    try:
        now_local = datetime.now(SH_TZ).replace(second=0, microsecond=0)
        for d_str in (
            now_local.strftime("%Y-%m-%d"),
            (now_local + timedelta(days=1)).strftime("%Y-%m-%d"),
        ):
            await _seed_24h_slots(
                db,
                CHAR_SUQING,
                d_str,
                default_room="home_char_a_bedroom",
                default_activity="在卧室深度睡眠",
            )
            await _seed_24h_slots(db, CHAR_LINXUE, d_str, default_room="home_char_a_bedroom", default_activity="在卧室深度睡眠")
            await _seed_24h_slots(db, CHAR_MIYA, d_str, default_room="home_living", default_activity="在客厅看书")

        ws_hub.clear()
        events = await _collect_events(
            orchestrator.send_turn(
                channel="phone",
                room_key=f"phone:dm:{CHAR_SUQING}",
                visible_char_ids=[CHAR_SUQING],
                content="出事了急事找你，我发烧了！",
            )
        )
        done_evts = [e for e in events if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_evts] == [CHAR_SUQING]

        # 1. character.woke_up broadcast emitted
        woke_ws = ws_hub.by_type("character.woke_up")
        assert len(woke_ws) == 1
        assert woke_ws[0]["character_id"] == CHAR_SUQING
        assert woke_ws[0]["character_name"] == "苏晴"
        assert woke_ws[0]["sleep_state"] == "awake"
        assert woke_ws[0]["source"] == "phone_emergency_wake"

        # 2. MANUAL_WAKE_HOLD_CONFIG_KEY persisted in system_config & recognized by hold helper
        hold_map = await db.get_config(MANUAL_WAKE_HOLD_CONFIG_KEY, {})
        assert CHAR_SUQING in hold_map
        assert await has_active_wake_or_hot_chat_hold(db, CHAR_SUQING) == (True, "manual_wake_hold")

        # 3. 60 seconds later, minute_sync against the asleep slot MUST keep 苏晴 'awake'!
        await scheduler.run_minute_sync_tick(now=now_local + timedelta(seconds=60))
        st_60s = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SUQING,))
        assert st_60s is not None and st_60s["sleep_state"] == "awake"
    finally:
        await _close_env(env)


# ===========================================================================
# 6. Bug D (D1-D5): Full stack respects sleep_gate_enabled=False cleanly
# ===========================================================================


@_SKIP_WITHOUT_FASTAPI
def test_bug_d1_put_system_config_disabling_sleep_gate_clears_wakeup_pending_cursors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PUT /api/system/config with sleep_gate_enabled=False clears wakeup_pending:* but preserves phone_read/global."""
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    settings = Settings(data_dir=tmp_path / "d1_api", admin_password=TEST_PASSWORD)
    app = create_app(settings)

    with TestClient(app) as client:
        container = app.state.container
        headers = _login_testclient(client)

        async def _seed_cursors() -> None:
            now_iso = utc_now_iso()
            await container.db.set_config("sleep_gate_enabled", True)
            async with container.db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO characters (id, name, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                    VALUES (?, '苏晴', '室友', '你是苏晴。', 0, 1, ?, ?)
                    """,
                    (CHAR_SUQING, now_iso, now_iso),
                )
                for scope, seq in (
                    (f"{WAKEUP_PENDING_SCOPE_PREFIX}phone:group", 12),
                    (f"{WAKEUP_PENDING_SCOPE_PREFIX}phone:dm:{CHAR_SUQING}", 15),
                    (f"{PHONE_READ_SCOPE_PREFIX}phone:group", 10),
                    ("global", 10),
                ):
                    await conn.execute(
                        """
                        INSERT INTO character_read_cursors (character_id, scope_key, last_seen_seq, last_spoke_at)
                        VALUES (?, ?, ?, NULL)
                        """,
                        (CHAR_SUQING, scope, seq),
                    )

        _run_portal(client, _seed_cursors)

        resp = client.put(
            "/api/system/config",
            headers=headers,
            json={"sleep_gate_enabled": False},
        )
        assert resp.status_code == 200
        assert resp.json()["sleep_gate_enabled"] is False

        async def _list_scopes() -> set[str]:
            rows = await container.db.fetchall(
                "SELECT scope_key FROM character_read_cursors WHERE character_id = ?",
                (CHAR_SUQING,),
            )
            return {str(r["scope_key"]) for r in rows}

        remaining = _run_portal(client, _list_scopes)
        assert remaining == {f"{PHONE_READ_SCOPE_PREFIX}phone:group", "global"}


@pytest.mark.asyncio
async def test_bug_d2_d3_d4_d5_sleep_gate_disabled_across_timeline_composer_state_and_tv(
    tmp_path: Path,
) -> None:
    """Verify D2 (timeline floor), D3 (composer), D4 (state_service), and D5 (tv_service) obey sleep_gate_enabled."""
    env = await _init_env(
        tmp_path,
        sleep_gate_enabled=True,
        suqing_sleep="asleep",
        linxue_sleep="awake",
        miya_sleep="awake",
        suqing_room="home_living",
        linxue_room="home_living",
        miya_room="home_my_bedroom",
        user_room_id="home_living",
    )
    db: Database = env["db"]
    rest_gate: RestGate = env["rest_gate"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]
    state_service: StateService = env["state_service"]
    tv_service: TvService = env["tv_service"]
    try:
        # ---- D2: get_unread_sleep_group_floor_seq ----
        g1 = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_SUQING, CHAR_LINXUE],
            content="群聊历史消息A",
        )
        await rest_gate.record_deferred_phone_message(CHAR_SUQING, "phone:group", int(g1["seq"]))

        assert await get_unread_sleep_group_floor_seq(db, CHAR_SUQING) == 0
        await db.set_config("sleep_gate_enabled", False)
        assert await get_unread_sleep_group_floor_seq(db, CHAR_SUQING) is None
        hist_off = await timeline.get_visible_history_for_character(
            CHAR_SUQING,
            current_room_key=f"phone:dm:{CHAR_SUQING}",
        )
        assert any("群聊历史消息A" in m["content"] for m in hist_off)

        # ---- D3: PromptComposer suppresses asleep badges & isolation lines when disabled ----
        await db.set_config("sleep_gate_enabled", True)
        c_in_on = await composer.build(
            character_id=CHAR_LINXUE,
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        assert "苏晴（正在熟睡）" in c_in_on.system_prompt
        assert "熟睡中的同伴听不见你们说话" in c_in_on.system_prompt

        c_grp_on = await composer.build(
            character_id=CHAR_LINXUE,
            channel="phone",
            room_key="phone:group",
            group_members=[CHAR_LINXUE, CHAR_SUQING],
        )
        assert "苏晴（正在熟睡）" in c_grp_on.system_prompt
        assert "熟睡中的同伴暂未看手机" in c_grp_on.system_prompt

        await db.set_config("sleep_gate_enabled", False)
        c_in_off = await composer.build(
            character_id=CHAR_LINXUE,
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        assert "正在熟睡" not in c_in_off.system_prompt
        assert "熟睡中的同伴听不见你们说话" not in c_in_off.system_prompt

        c_grp_off = await composer.build(
            character_id=CHAR_LINXUE,
            channel="phone",
            room_key="phone:group",
            group_members=[CHAR_LINXUE, CHAR_SUQING],
        )
        assert "苏晴（在线）" in c_grp_off.system_prompt
        assert "正在熟睡" not in c_grp_off.system_prompt
        assert "熟睡中的同伴暂未看手机" not in c_grp_off.system_prompt

        # ---- D4: StateService.format_state_for_prompt ----
        await db.set_config("sleep_gate_enabled", True)
        st_prompt_on = await state_service.format_state_for_prompt(CHAR_SUQING)
        assert "作息状态：正在安睡休息" in st_prompt_on

        await db.set_config("sleep_gate_enabled", False)
        st_prompt_off = await state_service.format_state_for_prompt(CHAR_SUQING)
        assert "作息状态：正在安睡休息" not in st_prompt_off

        # ---- D5: TvService._list_awake_residents & trigger_react ----
        # Move 林雪 out so ONLY asleep 苏晴 is in home_living TV room
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_b_bedroom' WHERE character_id = ?",
            (CHAR_LINXUE,),
        )
        await tv_service.update_config(
            TvConfigUpdateRequest(
                enabled=True,
                active_world_room_id="home_living",
                auto_comment_enabled=False,
            )
        )
        await tv_service.load_media(
            TvLoadRequest(room_id="home_living", source_kind="local", title="海风晚间剧场")
        )

        # With sleep_gate_enabled=True -> asleep 苏晴 is excluded & react skipped
        await db.set_config("sleep_gate_enabled", True)
        assert await tv_service._list_awake_residents("home_living") == []
        skipped_on = await tv_service.trigger_react(TvReactRequest(room_id="home_living"))
        assert skipped_on["status"] == "skipped"
        assert skipped_on["speakers"] == []

        # With sleep_gate_enabled=False -> 苏晴 is included & react triggers cleanly!
        await db.set_config("sleep_gate_enabled", False)
        residents_off = await tv_service._list_awake_residents("home_living")
        assert [r["id"] for r in residents_off] == [CHAR_SUQING]
        triggered_off = await tv_service.trigger_react(
            TvReactRequest(room_id="home_living", note="这幕好有意思")
        )
        assert triggered_off["status"] == "triggered"
        assert triggered_off["speakers"] == [CHAR_SUQING]
    finally:
        await _close_env(env)


# ===========================================================================
# 7. Bug E: wake_in_person_room reveals ALL deferred messages & survives natural-wake race
# ===========================================================================


@pytest.mark.asyncio
async def test_bug_e_wake_in_person_reveals_all_deferred_messages_and_handles_natural_wake_race(
    tmp_path: Path,
) -> None:
    env = await _init_env(
        tmp_path,
        sleep_gate_enabled=True,
        suqing_sleep="asleep",
        suqing_room="home_char_a_bedroom",
        linxue_room="home_living",
        user_room_id="home_char_a_bedroom",
    )
    db: Database = env["db"]
    orchestrator: TurnOrchestrator = env["orchestrator"]
    llm: _StubLLM = env["llm"]
    try:
        # ---- Part 1: Send 3 messages while 苏晴 sleeps -> wake_in_person_room reveals ALL 3 ----
        msg_ids: list[int] = []
        texts = ("第一条：我回来啦", "第二条：买了草莓蛋糕", "第三条：放床头柜上啦")
        for txt in texts:
            ev = await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_char_a_bedroom",
                    room_id="home_char_a_bedroom",
                    visible_char_ids=[CHAR_SUQING],
                    content=txt,
                )
            )
            u_evt = next(e for e in ev if e.get("type") == "user_saved")
            assert u_evt["message"]["visible_char_ids"] == []
            msg_ids.append(int(u_evt["message_id"]))

        assert len(llm.stream_calls) == 0

        wake_res = await orchestrator.wake_in_person_room(
            room_id="home_char_a_bedroom",
            room_key="room:home_char_a_bedroom",
            character_ids=[CHAR_SUQING],
            message_id=msg_ids[-1],
        )
        assert wake_res["ok"] is True
        assert wake_res["woken_character_ids"] == [CHAR_SUQING]
        assert wake_res["replied"] is True
        assert wake_res["message_id"] == msg_ids[-1]
        assert wake_res["revealed_message_ids"] == msg_ids

        await orchestrator.wait_active_runs("room:home_char_a_bedroom", timeout=5.0)
        assert len(llm.stream_calls) == 1

        # All 3 deferred user messages in DB MUST now be visible to 苏晴
        for mid in msg_ids:
            row = await db.fetchone(
                "SELECT visible_char_ids_json FROM timeline_messages WHERE id = ?",
                (mid,),
            )
            assert row is not None
            assert json.loads(row["visible_char_ids_json"]) == [CHAR_SUQING]

        # Prompt passed to LLM contains all 3 revealed messages!
        prompt_blob = json.dumps(llm.stream_calls[0]["messages"], ensure_ascii=False)
        for txt in texts:
            assert txt in prompt_blob

        # ---- Part 2: Natural-wake race (to_wake == []) still reveals pending [] messages & replies ----
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = ?",
            (CHAR_SUQING,),
        )
        race_ids: list[int] = []
        for txt in ("竞态消息1：刚泡了热茶", "竞态消息2：晾凉了给你喝"):
            ev = await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_char_a_bedroom",
                    room_id="home_char_a_bedroom",
                    visible_char_ids=[CHAR_SUQING],
                    content=txt,
                )
            )
            u_evt = next(e for e in ev if e.get("type") == "user_saved")
            assert u_evt["message"]["visible_char_ids"] == []
            race_ids.append(int(u_evt["message_id"]))

        # Simulate character naturally waking up right before user clicks wake button
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake' WHERE character_id = ?",
            (CHAR_SUQING,),
        )
        calls_before_race = len(llm.stream_calls)
        race_res = await orchestrator.wake_in_person_room(
            room_id="home_char_a_bedroom",
            room_key="room:home_char_a_bedroom",
            character_ids=[CHAR_SUQING],
        )
        assert race_res["ok"] is True
        assert race_res["woken_character_ids"] == []
        assert race_res["replied"] is True
        assert race_res["message_id"] == race_ids[-1]
        assert race_res["revealed_message_ids"] == race_ids

        await orchestrator.wait_active_runs("room:home_char_a_bedroom", timeout=5.0)
        assert len(llm.stream_calls) == calls_before_race + 1
        for mid in race_ids:
            row = await db.fetchone(
                "SELECT visible_char_ids_json FROM timeline_messages WHERE id = ?",
                (mid,),
            )
            assert json.loads(row["visible_char_ids_json"]) == [CHAR_SUQING]

        # Idempotent repeat click when awake and 0 deferred [] messages remain -> replied=False, 0 extra LLM calls
        repeat_res = await orchestrator.wake_in_person_room(
            room_id="home_char_a_bedroom",
            room_key="room:home_char_a_bedroom",
            character_ids=[CHAR_SUQING],
        )
        assert repeat_res["ok"] is True
        assert repeat_res["woken_character_ids"] == []
        assert repeat_res["replied"] is False
        assert repeat_res["revealed_message_ids"] == []
        assert len(llm.stream_calls) == calls_before_race + 1
    finally:
        await _close_env(env)


# ---------------------------------------------------------------------------
# 8. Bug C: ScheduleService.revise_from_interaction preserves wake & hot-chat holds
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bug_c_revise_from_interaction_respects_wake_and_hot_chat_hold(
    tmp_path: Path,
) -> None:
    """Bug C: schedule_revisor syncing an active sleep-like slot MUST NOT revert a recently woken
    or hot-chatting character back to `asleep`; without hold (or after goodnight), it transitions cleanly."""

    class _SleepReviseStubLLM(_StubLLM):
        async def complete(
            self,
            *,
            purpose: str,
            system_prompt: str,
            messages: list[dict[str, Any]],
            **_kwargs: Any,
        ) -> LLMResult:
            idx = len(self.complete_calls) + 1
            self.complete_calls.append({"idx": idx, "purpose": purpose, "messages": list(messages)})
            payload = {
                "should_revise": True,
                "revisions": [
                    {
                        "date": BASE_DATE,
                        "hour": 23,
                        "start_minute": 0,
                        "duration_minutes": 30,
                        "room_id": "home_char_a_bedroom",
                        "activity": "在卧室钻进被窝睡觉休息",
                        "detail_note": "盖好被子安稳入睡",
                        "companion_with": ["user"],
                        "reason": "聊到晚上睡觉安排",
                    }
                ],
            }
            return LLMResult(
                content=json.dumps(payload, ensure_ascii=False),
                thought_content="",
                raw_reasoning="",
                trace_id=f"tr_bug_c_{idx}",
                provider_id="stub_provider",
                model_id=f"stub_{purpose}",
            )

    env = await _init_env(tmp_path)
    db: Database = env["db"]
    try:
        stub_llm = _SleepReviseStubLLM()
        svc = ScheduleService(db=db, settings=env["settings"], llm_client=stub_llm, ws_hub=env["ws_hub"])
        now_local = datetime(2026, 12, 16, 23, 10, tzinfo=SH_TZ)
        now_utc = now_local.astimezone(timezone.utc)
        await _seed_24h_slots(
            db,
            CHAR_SUQING,
            BASE_DATE,
            default_room="home_char_a_bedroom",
            default_activity="在屋里看书",
        )

        # Case 1: Active manual_wake_hold -> MUST stay 'awake' even if revised active slot is sleep-like
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom', sleep_state = 'awake' WHERE character_id = ?",
            (CHAR_SUQING,),
        )
        await record_manual_wake_hold(
            db,
            [CHAR_SUQING],
            source="manual_wake",
            reference_utc=now_utc - timedelta(minutes=2),
        )
        res1 = await svc.revise_from_interaction(
            CHAR_SUQING,
            "今天23点咱们待在卧室里再聊会儿，别那么快睡",
            reply_content="好呀，那我先靠着被子陪你聊一会儿再睡。",
            now=now_local,
        )
        assert res1["revised"] is True
        st1 = await db.fetchone(
            "SELECT sleep_state FROM character_states WHERE character_id = ?",
            (CHAR_SUQING,),
        )
        assert st1["sleep_state"] == "awake"

        # Case 2: No manual_wake_hold, but active same-room in-person hot chat -> softened to 'drowsy'
        await db.execute_write("DELETE FROM system_config WHERE key = ?", (MANUAL_WAKE_HOLD_CONFIG_KEY,))
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom', sleep_state = 'awake' WHERE character_id = ?",
            (CHAR_SUQING,),
        )
        await db.execute_write(
            """
            INSERT INTO timeline_messages (
              seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json, created_at
            ) VALUES (1, 'in_person', 'room:home_char_a_bedroom', 'home_char_a_bedroom',
              'user', 'user', ?, '再陪我多聊五分钟嘛', '[]', ?)
            """,
            (json.dumps([CHAR_SUQING]), _utc_iso(now_utc - timedelta(minutes=3))),
        )
        res2 = await svc.revise_from_interaction(
            CHAR_SUQING,
            "今天23点就待在卧室休息吧",
            reply_content="嗯嗯，那我靠在枕头上休息一下。",
            now=now_local,
        )
        assert res2["revised"] is True
        st2 = await db.fetchone(
            "SELECT sleep_state FROM character_states WHERE character_id = ?",
            (CHAR_SUQING,),
        )
        assert st2["sleep_state"] == "drowsy"

        # Case 3: User says goodnight closing -> hold clears, revised sleep slot transitions to 'asleep'
        await db.execute_write(
            """
            INSERT INTO timeline_messages (
              seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json, created_at
            ) VALUES (2, 'in_person', 'room:home_char_a_bedroom', 'home_char_a_bedroom',
              'user', 'user', ?, '晚安，快睡吧', '[]', ?)
            """,
            (json.dumps([CHAR_SUQING]), _utc_iso(now_utc - timedelta(seconds=30))),
        )
        res3 = await svc.revise_from_interaction(
            CHAR_SUQING,
            "今天23点关灯睡觉吧，晚安",
            reply_content="晚安，盖好被子睡啦。",
            now=now_local,
        )
        assert res3["revised"] is True
        st3 = await db.fetchone(
            "SELECT sleep_state FROM character_states WHERE character_id = ?",
            (CHAR_SUQING,),
        )
        assert st3["sleep_state"] == "asleep"
    finally:
        await _close_env(env)
