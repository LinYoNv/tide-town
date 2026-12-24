"""Comprehensive unit tests for Tide Town v1.2.0 Wave 1 B3: RoomEncounterService.

All SQLite state, migrations, schedule_slots, schedule_revisions, character_states,
timeline_messages, proactive_config, and sleep inference run for real against an
isolated temporary SQLite database. Only ``TurnOrchestrator.run_room_encounter_turn``
uses an explicit ``[STUB]`` test double (wired in Wave 2 B4).
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

import app.world.encounter_service as encounter_mod
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.proactive.dispatcher import PROACTIVE_CONFIG_KEY, USER_REST_SILENCE_KEY, PushDispatcher
from app.world.encounter_service import (
    DEFAULT_APPOINTMENT_WAIT_IF_BUSY_SECONDS,
    EncounterTriggerContext,
    IGNORED_ARRIVAL_SOURCES,
    RoomArrivalEventLike,
    RoomEncounterService,
    build_encounter_cue,
    build_encounter_live_state_note,
)

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "V120EncounterTest!2026"
BASE_LOCAL = datetime(2026, 12, 20, 14, 15, 0, tzinfo=SH_TZ)


@dataclass(frozen=True)
class _ArrivalEvt:
    """Duck-typed arrival event conforming to the frozen RoomArrivalEvent contract."""

    character_id: str
    from_room_id: str | None
    to_room_id: str
    source: str
    walk_id: str | None = None
    early_arrival: bool = False
    arrived_at: float = 0.0


class _MutableClock:
    def __init__(self, initial_dt: datetime) -> None:
        self.current = initial_dt.astimezone(timezone.utc)

    def now(self) -> datetime:
        return self.current

    def ts(self) -> float:
        return self.current.timestamp()

    def iso(self, offset_seconds: float = 0.0) -> str:
        dt = self.current + timedelta(seconds=offset_seconds)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def advance(self, *, seconds: float = 0.0, minutes: float = 0.0) -> None:
        self.current = self.current + timedelta(seconds=seconds, minutes=minutes)

    def set_local(self, local_dt: datetime) -> None:
        self.current = local_dt.astimezone(timezone.utc)


class _StubTurnOrchestrator:
    """[STUB] TurnOrchestrator double recording encounter turn calls and simulating room locks."""

    def __init__(self, *, use_lock_fallback: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.cancel_calls: list[tuple[str, str]] = []
        self.busy_rooms: set[str] = set()
        self._room_locks: dict[str, asyncio.Lock] = {}
        self.next_result: Any = {"status": "triggered", "speakers": ["ok"]}
        self.on_call: Any = None
        self._use_lock_fallback = use_lock_fallback

    def cancel_room_encounters(self, room_id_or_key: str, *, reason: str = "user_left_room") -> int:
        self.cancel_calls.append((room_id_or_key, reason))
        return 1

    def is_room_busy(self, room_key: str) -> bool:
        if self._use_lock_fallback:
            lock = self._room_locks.get(room_key)
            return bool(lock is not None and lock.locked())
        return room_key in self.busy_rooms

    def _get_room_lock(self, room_key: str) -> asyncio.Lock:
        lock = self._room_locks.get(room_key)
        if lock is None:
            lock = asyncio.Lock()
            self._room_locks[room_key] = lock
        return lock

    async def run_room_encounter_turn(
        self,
        ctx: EncounterTriggerContext,
        *,
        wait_if_busy_sec: float = 0.0,
        pre_run_check: Any = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "ctx": ctx,
            "wait_if_busy_sec": wait_if_busy_sec,
            "pre_run_check": pre_run_check,
        }
        self.calls.append(entry)
        if callable(self.on_call):
            res = self.on_call(ctx, wait_if_busy_sec, pre_run_check)
            if inspect.isawaitable(res):
                return await res
            return res
        return dict(self.next_result) if isinstance(self.next_result, dict) else self.next_result


class _LockOnlyTurnOrchestrator:
    """[STUB] Minimal orchestrator exposing only ``_get_room_lock`` and 1-arg ``run_room_encounter_turn``."""

    def __init__(self) -> None:
        self.calls: list[EncounterTriggerContext] = []
        self._room_locks: dict[str, asyncio.Lock] = {}

    def _get_room_lock(self, room_key: str) -> asyncio.Lock:
        return self._room_locks.setdefault(room_key, asyncio.Lock())

    async def run_room_encounter_turn(self, ctx: EncounterTriggerContext) -> dict[str, Any]:
        self.calls.append(ctx)
        return {"status": "triggered", "speakers": [ctx.character_id]}


async def _setup_db(tmp_path: Path, *, user_room_id: str = "home_living") -> Database:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now_iso = utc_now_iso()
    chars = [
        ("char_a", "测试角色甲", "home_char_a_bedroom", 0),
        ("char_b", "测试角色乙", "home_char_b_bedroom", 1),
        ("char_c", "测试角色丙", "home_char_a_bedroom", 2),
    ]
    for cid, name, bedroom, order in chars:
        await db.execute_write(
            """
            INSERT INTO characters (
              id, name, aliases_json, avatar_url, short_bio, persona_text,
              default_routine_json, tts_provider, tts_voice_id, tts_config_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES (?, ?, '[]', NULL, '测试简介', '测试人设', ?, 'fish_audio', NULL, '{}', ?, 1, ?, ?)
            """,
            (
                cid,
                name,
                json.dumps({"bedroom_room_id": bedroom, "wake_hour": 8, "sleep_hour": 23}),
                order,
                now_iso,
                now_iso,
            ),
        )
        await db.execute_write(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
              mood_updated_at, sleep_state, busy_until, conditions_json,
              input_epoch, updated_at
            )
            VALUES (?, 'home_living', '在客厅翻杂志', 'planned', 80, 6.0, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 0, ?)
            """,
            (cid, now_iso, now_iso),
        )

    await db.set_config("user_room_id", user_room_id)
    await db.set_config("system_timezone", "Asia/Shanghai")
    await db.set_config(
        PROACTIVE_CONFIG_KEY,
        {
            "enabled": True,
            "quiet_start": "23:30",
            "quiet_end": "08:00",
            "character_enabled": {},
        },
    )
    return db


async def _insert_slot(
    db: Database,
    *,
    char_id: str,
    local_date: str = "2026-12-20",
    hour: int = 14,
    start_minute: int = 0,
    duration_minutes: int = 60,
    room_id: str = "home_living",
    activity: str = "泡杯热茶看窗外",
    detail_note: str = "",
    companion_with: list[str] | None = None,
    source: str = "daily_gen",
    locked_by_user: int = 0,
) -> int:
    return await db.execute_write(
        """
        INSERT INTO schedule_slots (
          character_id, local_date, hour, start_minute, duration_minutes,
          room_id, activity, detail_note, companion_with_json,
          status, execution_receipt, source, locked_by_user, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'in_progress', NULL, ?, ?, ?)
        ON CONFLICT(character_id, local_date, hour, start_minute) DO UPDATE SET
          duration_minutes = excluded.duration_minutes,
          room_id = excluded.room_id,
          activity = excluded.activity,
          detail_note = excluded.detail_note,
          companion_with_json = excluded.companion_with_json,
          source = excluded.source,
          locked_by_user = excluded.locked_by_user,
          updated_at = excluded.updated_at
        """,
        (
            char_id,
            local_date,
            hour,
            start_minute,
            duration_minutes,
            room_id,
            activity,
            detail_note,
            json.dumps(companion_with or [], ensure_ascii=False),
            source,
            locked_by_user,
            utc_now_iso(),
        ),
    )


async def _insert_revision(
    db: Database,
    *,
    char_id: str,
    local_date: str = "2026-12-20",
    hour: int = 14,
    start_minute: int = 0,
    duration_minutes: int = 60,
    reason: str = "约好去客厅一起喝茶",
    trigger_type: str = "user_interaction",
    after_room_id: str = "home_living",
) -> int:
    return await db.execute_write(
        """
        INSERT INTO schedule_revisions (
          character_id, local_date, hour, start_minute, duration_minutes,
          before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
        )
        VALUES (?, ?, ?, ?, ?, '{}', ?, ?, ?, NULL, NULL, ?)
        """,
        (
            char_id,
            local_date,
            hour,
            start_minute,
            duration_minutes,
            json.dumps({"room_id": after_room_id}, ensure_ascii=False),
            reason,
            trigger_type,
            utc_now_iso(),
        ),
    )


async def _insert_timeline_msg(
    db: Database,
    *,
    channel: str = "in_person",
    room_key: str = "room:home_living",
    room_id: str | None = "home_living",
    sender_type: str = "user",
    sender_id: str = "user",
    visible_char_ids: list[str] | None = None,
    content: str = "测试消息",
    is_proactive: int = 0,
    recalled_at: str | None = None,
    metadata: dict[str, Any] | None = None,
    created_at: str,
) -> int:
    metadata_json = json.dumps(metadata, ensure_ascii=False) if metadata is not None else None
    async with db.write_transaction() as conn:
        seq = await db.next_timeline_seq(conn)
        cur = await conn.execute(
            """
            INSERT INTO timeline_messages (
              seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json, metadata_json,
              is_proactive, recalled_at, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, ?, ?)
            """,
            (
                seq,
                channel,
                room_key,
                room_id,
                sender_type,
                sender_id,
                json.dumps(visible_char_ids or [], ensure_ascii=False),
                content,
                metadata_json,
                is_proactive,
                recalled_at,
                created_at,
            ),
        )
        return int(cur.lastrowid or 0)


# ---------------------------------------------------------------------------
# 1. Appointment Classification & Bypass of Casual-Only Guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    ["move_tag", "invite", "user_interaction", "follow_user"],
)
async def test_appointment_sources_classified_and_bypass_phone_chat_and_breaker(
    tmp_path: Path,
    source: str,
) -> None:
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(
        db=db,
        turn_orchestrator=orch,
        debounce_seconds=0.05,
        now_fn=clock.now,
    )
    try:
        # Recent phone chat + tripped idle circuit breaker + quiet hours + proactive disabled + drowsy
        await _insert_timeline_msg(
            db,
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="快过来客厅吧",
            is_proactive=0,
            created_at=clock.iso(offset_seconds=-10),
        )
        # Older than 90s flash-rebound window while still keeping casual cooldown & idle breaker tripped
        for offset in (-300, -180):
            await _insert_timeline_msg(
                db,
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content="主动偶遇消息",
                is_proactive=1,
                metadata={"encounter": {"kind": "casual", "source": "minute_sync"}},
                created_at=clock.iso(offset_seconds=offset),
            )
        await db.set_config(PROACTIVE_CONFIG_KEY, {"enabled": False, "quiet_start": "00:00", "quiet_end": "23:59"})
        await db.set_config(USER_REST_SILENCE_KEY, {"until": clock.iso(offset_seconds=3600)})
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'drowsy' WHERE character_id = 'char_a'"
        )
        await _insert_slot(
            db,
            char_id="char_a",
            room_id="home_living",
            activity="来客厅一起看书",
            detail_note="刚端了温水过来",
            source="daily_gen",
        )
        await _insert_revision(db, char_id="char_a", reason="答应过来客厅陪你", trigger_type="user_interaction")

        evt = _ArrivalEvt(
            character_id="char_a",
            from_room_id="home_kitchen",
            to_room_id="home_living",
            source=source,
            walk_id=f"walk_{source}",
            early_arrival=False,
            arrived_at=clock.ts(),
        )
        assert isinstance(evt, RoomArrivalEventLike)
        await svc.on_room_arrival(evt)
        await asyncio.sleep(0.12)

        assert len(orch.calls) == 1
        call = orch.calls[0]
        ctx: EncounterTriggerContext = call["ctx"]
        assert ctx.kind == "appointment"
        assert ctx.character_id == "char_a"
        assert ctx.character_name == "测试角色甲"
        assert ctx.from_room_id == "home_kitchen"
        assert ctx.from_room_name == "厨房"
        assert ctx.to_room_id == "home_living"
        assert ctx.to_room_name == "客厅"
        assert ctx.slot_activity == "来客厅一起看书"
        assert ctx.slot_detail_note == "刚端了温水过来"
        assert ctx.revision_reason == "答应过来客厅陪你"
        assert ctx.source == source
        assert ctx.walk_id == f"walk_{source}"
        assert ctx.slot_id is not None
        assert call["wait_if_busy_sec"] == DEFAULT_APPOINTMENT_WAIT_IF_BUSY_SECONDS
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_slot_based_appointment_classification_rules(tmp_path: Path) -> None:
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(db=db, turn_orchestrator=orch, debounce_seconds=0.02, now_fn=clock.now)
    try:
        # Case 1: companion_with=["user"] with minute_sync -> appointment
        await _insert_slot(db, char_id="char_a", companion_with=["user"], source="daily_gen")
        await svc.on_room_arrival(
            _ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w_comp", False, clock.ts())
        )
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 1
        assert orch.calls[0]["ctx"].kind == "appointment"

        # Case 2: slot.source == "user_interaction" -> appointment
        await _insert_slot(db, char_id="char_b", companion_with=[], source="user_interaction")
        await svc.on_room_arrival(
            _ArrivalEvt("char_b", "home_kitchen", "home_living", "minute_sync", "w_src", False, clock.ts())
        )
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 2
        assert orch.calls[1]["ctx"].kind == "appointment"

        # Case 3: locked_by_user=1 + manual revision -> appointment
        await _insert_slot(db, char_id="char_c", companion_with=[], source="manual", locked_by_user=1)
        await _insert_revision(db, char_id="char_c", reason="手动改到客厅", trigger_type="manual")
        await svc.on_room_arrival(
            _ArrivalEvt("char_c", "home_kitchen", "home_living", "minute_sync", "w_lock", False, clock.ts())
        )
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 3
        assert orch.calls[2]["ctx"].kind == "appointment"

        # Negative Case 4: locked_by_user=1 + peer_interaction revision -> remains casual
        await _insert_slot(db, char_id="char_c", companion_with=[], source="peer_interaction", locked_by_user=1)
        await _insert_revision(db, char_id="char_c", reason="同伴邀约", trigger_type="peer_interaction")
        await svc.on_room_arrival(
            _ArrivalEvt("char_c", "home_kitchen", "home_living", "minute_sync", "w_peer", False, clock.ts())
        )
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 4
        assert orch.calls[3]["ctx"].kind == "casual"
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_move_tag_arrival_ignores_stale_other_room_sleep_slot(tmp_path: Path) -> None:
    """When <move> arrives before schedule_revisor updates an old bedroom nap slot, awake char still speaks."""
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(db=db, turn_orchestrator=orch, debounce_seconds=0.02, now_fn=clock.now)
    try:
        # Stale bedroom nap slot still in DB while character_states already moved awake to home_living
        await _insert_slot(
            db,
            char_id="char_a",
            room_id="home_char_a_bedroom",
            activity="在卧室午睡",
            source="daily_gen",
        )
        await svc.on_room_arrival(
            _ArrivalEvt("char_a", "home_char_a_bedroom", "home_living", "move_tag", "w_fast", False, clock.ts())
        )
        await asyncio.sleep(0.06)

        assert len(orch.calls) == 1
        ctx = orch.calls[0]["ctx"]
        assert ctx.kind == "appointment"
        assert "午睡" not in ctx.slot_activity
    finally:
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 2. Casual Encounter Guards (Cooldown, Recent Chat, Quiet Hours, DND, Sleep, Circuit Breaker)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_casual_blocked_by_proactive_toggles_quiet_hours_and_rest_silence(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app.world.encounter_service")
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(db=db, turn_orchestrator=orch, debounce_seconds=0.02, now_fn=clock.now)
    try:
        await _insert_slot(db, char_id="char_a", room_id="home_living", activity="泡茶看书", source="daily_gen")

        # 1. Global proactive disabled
        await db.set_config(PROACTIVE_CONFIG_KEY, {"enabled": False, "quiet_start": "23:30", "quiet_end": "08:00"})
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w1", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 0
        assert "proactive_global_disabled" in caplog.text

        # 2. Per-character toggle disabled
        await db.set_config(
            PROACTIVE_CONFIG_KEY,
            {"enabled": True, "quiet_start": "23:30", "quiet_end": "08:00", "character_enabled": {"char_a": False}},
        )
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w2", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 0
        assert "proactive_character_disabled" in caplog.text

        # 3. Quiet hours (overnight 23:30 - 08:00, tested at 01:30)
        await db.set_config(
            PROACTIVE_CONFIG_KEY,
            {"enabled": True, "quiet_start": "23:30", "quiet_end": "08:00", "character_enabled": {"char_a": True}},
        )
        clock.set_local(datetime(2026, 12, 20, 1, 30, 0, tzinfo=SH_TZ))
        await _insert_slot(db, char_id="char_a", hour=1, room_id="home_living", activity="喝水看书", source="daily_gen")
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w3", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 0
        assert "quiet_hours" in caplog.text

        # 4. User rest silence active -> blocked; after expiry -> allowed
        clock.set_local(BASE_LOCAL)
        await db.set_config(USER_REST_SILENCE_KEY, {"until": clock.iso(offset_seconds=1800), "reason": "user_rest_dnd"})
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w4", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 0
        assert "user_rest_silence" in caplog.text

        clock.advance(minutes=35)
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w5", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 1
        assert orch.calls[0]["ctx"].kind == "casual"
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_sleep_state_guards_for_asleep_and_drowsy(tmp_path: Path) -> None:
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(db=db, turn_orchestrator=orch, debounce_seconds=0.02, now_fn=clock.now)
    try:
        # 1. character_states.sleep_state == 'asleep' blocks BOTH casual and appointment
        await db.execute_write("UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = 'char_a'")
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w1", False, clock.ts()))
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "move_tag", "w2", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 0

        # 2. Slot-inferred asleep (even if state says awake) blocks BOTH casual and appointment
        await db.execute_write("UPDATE character_states SET sleep_state = 'awake' WHERE character_id = 'char_a'")
        await _insert_slot(db, char_id="char_a", room_id="home_living", activity="在沙发上午睡", source="daily_gen")
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w3", False, clock.ts()))
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "move_tag", "w4", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 0

        # 3. Drowsy (from slot "犯困打哈欠"): blocks casual, allows appointment!
        await _insert_slot(db, char_id="char_a", room_id="home_living", activity="有点犯困打哈欠", source="daily_gen")
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w5", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 0

        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "invite", "w6", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 1
        assert orch.calls[0]["ctx"].kind == "appointment"
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_casual_per_char_30m_cooldown_and_15m_recent_room_chat(tmp_path: Path) -> None:
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(
        db=db,
        turn_orchestrator=orch,
        debounce_seconds=0.02,
        casual_cooldown_seconds=1800.0,
        recent_room_chat_window_seconds=900.0,
        now_fn=clock.now,
    )
    try:
        # Recent regular chat in room:home_living visible to char_a (5 min ago) -> blocks casual
        await _insert_timeline_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="刚刚在客厅聊天",
            is_proactive=0,
            created_at=clock.iso(offset_seconds=-300),
        )
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w1", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 0

        # char_b was NOT visible in that living room chat -> char_b IS allowed even 5 min later!
        # Also add a phone DM with char_b 1 min ago to verify phone chat does NOT block in-room casual.
        await _insert_timeline_msg(
            db,
            channel="phone",
            room_key="phone:dm:char_b",
            room_id=None,
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_b"],
            content="手机刚聊完",
            is_proactive=0,
            created_at=clock.iso(offset_seconds=-60),
        )
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "minute_sync", "w2", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 1
        assert orch.calls[0]["ctx"].character_id == "char_b"

        # char_b within 30m cooldown (10m later) -> blocked; after 31m -> allowed
        clock.advance(minutes=10)
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "minute_sync", "w3", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 1

        # char_a's 5m-old chat is now 15m old -> advance 1 more minute (16m) -> allowed!
        clock.advance(minutes=1)
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w4", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 2
        assert orch.calls[1]["ctx"].character_id == "char_a"

        # Fresh service instance still respects DB casual encounter cooldown for char_c
        await _insert_timeline_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_c",
            visible_char_ids=["char_c"],
            content="十分钟前主动打过招呼",
            is_proactive=1,
            metadata={"encounter": {"kind": "casual", "source": "minute_sync"}},
            created_at=clock.iso(offset_seconds=-600),
        )
        svc2 = RoomEncounterService(
            db=db,
            turn_orchestrator=orch,
            debounce_seconds=0.02,
            casual_cooldown_seconds=1800.0,
            unanswered_casual_limit=5,
            now_fn=clock.now,
        )
        try:
            await svc2.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "minute_sync", "w5", False, clock.ts()))
            await asyncio.sleep(0.06)
            assert len(orch.calls) == 2  # blocked by DB is_proactive=1 within 30m

            clock.advance(minutes=21)  # now 31m since DB proactive msg
            await svc2.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "minute_sync", "w6", False, clock.ts()))
            await asyncio.sleep(0.06)
            assert len(orch.calls) == 3
            assert orch.calls[2]["ctx"].character_id == "char_c"
        finally:
            await svc2.shutdown()
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_unanswered_casual_circuit_breaker_and_resets(tmp_path: Path) -> None:
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(
        db=db,
        turn_orchestrator=orch,
        debounce_seconds=0.02,
        casual_cooldown_seconds=0.0,
        recent_room_chat_window_seconds=0.0,
        unanswered_casual_limit=2,
        now_fn=clock.now,
    )
    try:
        # Stub persists is_proactive=1 messages to DB just like real TurnOrchestrator
        async def _persist_proactive(ctx: EncounterTriggerContext, _wait: float, _chk: Any) -> dict[str, Any]:
            await _insert_timeline_msg(
                db,
                channel="in_person",
                room_key=ctx.room_key,
                room_id=ctx.to_room_id,
                sender_type="character",
                sender_id=ctx.character_id,
                visible_char_ids=[ctx.character_id],
                content="嗨，刚好路过客厅",
                is_proactive=1,
                metadata={"encounter": {"kind": ctx.kind, "source": ctx.source}},
                created_at=clock.iso(),
            )
            return {"status": "triggered", "speakers": [ctx.character_id]}

        orch.on_call = _persist_proactive

        # 1st & 2nd unanswered casual succeed
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w1", False, clock.ts()))
        await asyncio.sleep(0.06)
        clock.advance(seconds=10)
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "minute_sync", "w2", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 2

        # 3rd unanswered casual blocked by circuit breaker (>= 2)
        clock.advance(seconds=10)
        await svc.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "minute_sync", "w3", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 2

        # Reset path A: user sends a message in the room -> breaker resets!
        clock.advance(seconds=10)
        svc.notify_user_room_message("home_living")
        clock.advance(seconds=5)  # arrival happens AFTER user spoke
        await svc.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "minute_sync", "w4", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 3

        # Trigger one more to re-trip breaker (count == 2 again)
        clock.advance(seconds=10)
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w5", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 4

        clock.advance(seconds=10)
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "minute_sync", "w6", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 4  # tripped again!

        # Reset path B: user switches room (even with 2 DB proactive rows still in home_living) -> breaker resets!
        clock.advance(seconds=10)
        svc.notify_user_moved("home_living", "home_kitchen")
        svc.notify_user_moved("home_kitchen", "home_living")
        clock.advance(seconds=5)
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "minute_sync", "w7", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 5
    finally:
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 3. Debounce Batch Aggregation & Top-of-the-Hour Anti-Spam Caps
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_batch_three_casuals_picks_single_least_recently_spoken(tmp_path: Path) -> None:
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(db=db, turn_orchestrator=orch, debounce_seconds=0.06, now_fn=clock.now)
    try:
        # char_a spoke 2h ago, char_b spoke 5h ago, char_c spoke 1h ago -> char_b waited longest!
        await _insert_timeline_msg(
            db,
            channel="in_person",
            room_key="room:home_kitchen",
            room_id="home_kitchen",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="A发言",
            is_proactive=0,
            created_at=clock.iso(offset_seconds=-7200),
        )
        await _insert_timeline_msg(
            db,
            channel="in_person",
            room_key="room:home_kitchen",
            room_id="home_kitchen",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_b"],
            content="B发言",
            is_proactive=0,
            created_at=clock.iso(offset_seconds=-18000),
        )
        await _insert_timeline_msg(
            db,
            channel="in_person",
            room_key="room:home_kitchen",
            room_id="home_kitchen",
            sender_type="character",
            sender_id="char_c",
            visible_char_ids=["char_c"],
            content="C发言",
            is_proactive=0,
            created_at=clock.iso(offset_seconds=-3600),
        )

        # All 3 arrive within 2s window
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w_a", False, clock.ts()))
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "minute_sync", "w_b", False, clock.ts()))
        await svc.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "minute_sync", "w_c", False, clock.ts()))
        await asyncio.sleep(0.14)

        assert len(orch.calls) == 1
        assert orch.calls[0]["ctx"].character_id == "char_b"
        assert orch.calls[0]["ctx"].kind == "casual"
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_batch_mixed_appointment_suppresses_casuals_and_caps_appointments_to_two(tmp_path: Path) -> None:
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(db=db, turn_orchestrator=orch, debounce_seconds=0.05, now_fn=clock.now)
    try:
        # Part A: 1 appointment + 2 casuals -> ONLY appointment triggers
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w1", False, clock.ts()))
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "move_tag", "w2", False, clock.ts()))
        await svc.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "minute_sync", "w3", False, clock.ts()))
        await asyncio.sleep(0.12)

        assert len(orch.calls) == 1
        assert orch.calls[0]["ctx"].character_id == "char_b"
        assert orch.calls[0]["ctx"].kind == "appointment"

        # Part B: 3 appointments arrive together -> max 2 triggered serially with batch_index 0 & 1
        orch.calls.clear()
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "invite", "wa1", False, clock.ts()))
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "move_tag", "wa2", False, clock.ts() + 0.1))
        await svc.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "follow_user", "wa3", False, clock.ts() + 0.2))
        await asyncio.sleep(0.12)

        assert len(orch.calls) == 2
        assert [c["ctx"].character_id for c in orch.calls] == ["char_a", "char_b"]
        assert orch.calls[0]["ctx"].batch_index == 0
        assert orch.calls[0]["ctx"].batch_total == 2
        assert orch.calls[1]["ctx"].batch_index == 1
        assert orch.calls[1]["ctx"].batch_total == 2

        # Part C: same char arrives with minute_sync then move_tag in same batch -> deduped to appointment
        orch.calls.clear()
        await svc.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "minute_sync", "wd1", False, clock.ts()))
        await svc.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "move_tag", "wd2", False, clock.ts()))
        await asyncio.sleep(0.12)
        assert len(orch.calls) == 1
        assert orch.calls[0]["ctx"].kind == "appointment"
        assert orch.calls[0]["ctx"].source == "move_tag"
    finally:
        await svc.shutdown()
        await db.close()


# ---------------------------------------------------------------------------
# 4. Pre-filters, Race Guards, Room Busy, Dedupe, Shutdown & Zero Push
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prefilters_early_arrival_wrong_room_same_room_ignored_sources_and_dedupe(
    tmp_path: Path,
) -> None:
    db = await _setup_db(tmp_path, user_room_id="home_living")
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(db=db, turn_orchestrator=orch, debounce_seconds=0.02, now_fn=clock.now)
    try:
        # early_arrival=True -> ignored
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "move_tag", "w_early", True, clock.ts()))
        # user not in target room -> ignored
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_living", "home_kitchen", "move_tag", "w_other", False, clock.ts()))
        # same room (from == to) -> ignored
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_living", "home_living", "move_tag", "w_same", False, clock.ts()))
        # empty target -> ignored
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "", "move_tag", "w_empty", False, clock.ts()))
        # ignored admin/system sources -> ignored
        for src in IGNORED_ARRIVAL_SOURCES:
            await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", src, f"w_{src}", False, clock.ts()))
        await asyncio.sleep(0.08)
        assert len(orch.calls) == 0

        # Idempotent dedupe: duplicate walk_id fires only once
        evt = _ArrivalEvt("char_a", "home_kitchen", "home_living", "move_tag", "w_dup_1", False, clock.ts())
        await svc.on_room_arrival(evt)
        await asyncio.sleep(0.06)
        await svc.on_room_arrival(evt)
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 1

        # Idempotent dedupe with walk_id=None (uses local_date:hour:start_minute)
        await _insert_slot(db, char_id="char_b", hour=14, start_minute=15, duration_minutes=45, source="user_interaction")
        evt_no_walk = _ArrivalEvt("char_b", "home_kitchen", "home_living", "minute_sync", None, False, clock.ts())
        await svc.on_room_arrival(evt_no_walk)
        await asyncio.sleep(0.06)
        await svc.on_room_arrival(evt_no_walk)
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 2

        # Inactive world / disabled room skipped cleanly
        await db.execute_write("UPDATE rooms SET enabled = 0 WHERE id = 'home_living'")
        await svc.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "invite", "w_dis_room", False, clock.ts()))
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 2
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_user_spoke_after_arrival_and_room_busy_behaviors(tmp_path: Path) -> None:
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(
        db=db,
        turn_orchestrator=orch,
        debounce_seconds=0.05,
        appointment_wait_if_busy_seconds=8.0,
        now_fn=clock.now,
    )
    try:
        # 1. User speaks during debounce window (in-memory hook) -> skipped even for appointment!
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "move_tag", "w1", False, clock.ts()))
        clock.advance(seconds=1)
        svc.notify_user_room_message("home_living")
        await asyncio.sleep(0.10)
        assert len(orch.calls) == 0

        # 2. User spoke after arrival persisted in DB -> skipped!
        clock.advance(seconds=10)
        arrival_ts = clock.ts()
        await _insert_timeline_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_b"],
            content="你来啦",
            is_proactive=0,
            created_at=clock.iso(offset_seconds=2),
        )
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "invite", "w2", False, arrival_ts))
        await asyncio.sleep(0.10)
        assert len(orch.calls) == 0

        # 3. Room busy: casual skips without calling orchestrator; appointment calls with wait_if_busy_sec=8.0
        clock.advance(seconds=20)
        orch.busy_rooms.add("room:home_living")
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w3", False, clock.ts()))
        await asyncio.sleep(0.10)
        assert len(orch.calls) == 0

        await svc.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "move_tag", "w4", False, clock.ts()))
        await asyncio.sleep(0.10)
        assert len(orch.calls) == 1
        assert orch.calls[0]["ctx"].character_id == "char_c"
        assert orch.calls[0]["wait_if_busy_sec"] == 8.0

        # Secondary verification helper detects user speaking or leaving while waiting on busy lock
        ctx_c = orch.calls[0]["ctx"]
        pre_check = orch.calls[0]["pre_run_check"]
        assert callable(pre_check)
        assert await pre_check() == (False, "")
        clock.advance(seconds=1)
        svc.notify_user_room_message("home_living")
        aborted, reason = await pre_check()
        assert aborted is True
        assert reason == "user_spoke_after_arrival"

        # Fallback _get_room_lock() busy detection when orchestrator has no is_room_busy()
        lock_orch = _LockOnlyTurnOrchestrator()
        svc.set_turn_orchestrator(lock_orch)
        clock.advance(seconds=10)
        async with lock_orch._get_room_lock("room:home_living"):
            await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w5", False, clock.ts()))
            await asyncio.sleep(0.10)
        assert len(lock_orch.calls) == 0
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_shutdown_cancels_pending_debounce_and_never_dispatches_external_push(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Hard guard: PushDispatcher must NEVER be called by RoomEncounterService
    async def _forbid_push(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("RoomEncounterService must NEVER invoke PushDispatcher / mobile push!")

    monkeypatch.setattr(PushDispatcher, "dispatch", _forbid_push)
    monkeypatch.setattr(PushDispatcher, "dispatch_town_event", _forbid_push)

    source_text = inspect.getsource(encounter_mod)
    tree = ast.parse(source_text)
    forbidden = {"PushDispatcher", "NtfyWebhookChannel", "dispatch_town_event", "schedule_town_event_nonblocking"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name not in forbidden, f"Forbidden push import: {alias.name}"
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden, f"Forbidden push symbol reference: {node.id}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden, f"Forbidden push attribute reference: {node.attr}"

    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(db=db, turn_orchestrator=orch, debounce_seconds=0.3, now_fn=clock.now)
    try:
        # Pending debounce task cancelled cleanly on shutdown before firing
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "move_tag", "w_cancel", False, clock.ts()))
        await svc.shutdown()
        await asyncio.sleep(0.05)
        assert len(orch.calls) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_silent_turn_does_not_consume_cooldown_or_breaker_and_race_leaves_skip(
    tmp_path: Path,
) -> None:
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(
        db=db,
        turn_orchestrator=orch,
        debounce_seconds=0.04,
        casual_cooldown_seconds=1800.0,
        unanswered_casual_limit=1,
        now_fn=clock.now,
    )
    try:
        # 1. If turn returns skipped/silent, neither cooldown nor unanswered breaker nor dedupe is consumed
        orch.next_result = {"status": "skipped", "reason": "all_silent", "speakers": []}
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w_sil", False, clock.ts()))
        await asyncio.sleep(0.08)
        assert len(orch.calls) == 1

        # Next arrival shortly after still runs because the silent turn didn't speak
        orch.next_result = {"status": "triggered", "speakers": ["char_a"]}
        clock.advance(seconds=10)
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w_sil2", False, clock.ts()))
        await asyncio.sleep(0.08)
        assert len(orch.calls) == 2

        # 2. User leaves room during debounce window -> batch skipped
        clock.advance(seconds=10)
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "move_tag", "w_leave", False, clock.ts()))
        await db.set_config("user_room_id", "home_kitchen")
        await asyncio.sleep(0.08)
        assert len(orch.calls) == 2

        # 3. Character moves away from room during debounce window -> skipped
        await db.set_config("user_room_id", "home_living")
        await svc.on_room_arrival(_ArrivalEvt("char_c", "home_kitchen", "home_living", "move_tag", "w_char_left", False, clock.ts()))
        await db.execute_write("UPDATE character_states SET room_id = 'home_kitchen' WHERE character_id = 'char_c'")
        await asyncio.sleep(0.08)
        assert len(orch.calls) == 2
    finally:
        await svc.shutdown()
        await db.close()


def test_prompt_helpers_distinguish_appointment_vs_casual_and_avoid_mechanical_tone() -> None:
    appt_ctx = EncounterTriggerContext(
        character_id="char_a",
        character_name="测试角色甲",
        kind="appointment",
        from_room_id="home_kitchen",
        from_room_name="厨房",
        to_room_id="home_living",
        to_room_name="客厅",
        slot_activity="来客厅一起看电影",
        slot_detail_note="顺手端了两杯温茶",
        revision_reason="刚约好来客厅看片",
        source="move_tag",
        walk_id="w_1",
        slot_id=10,
        batch_index=0,
        batch_total=2,
    )
    appt_note = build_encounter_live_state_note(appt_ctx, "小星")
    appt_cue = build_encounter_cue(appt_ctx, "小星")
    assert "按约定" in appt_note
    assert "厨房" in appt_note and "客厅" in appt_note
    assert "小星" in appt_note and "小星" in appt_cue
    assert "刚约好来客厅看片" in appt_note
    assert "系统播报" in appt_note
    assert "[赴约到场]" in appt_cue
    assert "主角的家·" not in appt_note

    second_appt_ctx = EncounterTriggerContext(
        character_id="char_b",
        character_name="测试角色乙",
        kind="appointment",
        from_room_id="home_char_b_bedroom",
        from_room_name="角色B的卧室",
        to_room_id="home_my_bedroom",
        to_room_name="我的卧室",
        slot_activity="过来聊两句",
        slot_detail_note="",
        revision_reason="",
        source="invite",
        walk_id="w_2",
        slot_id=11,
        batch_index=1,
        batch_total=2,
    )
    second_note = build_encounter_live_state_note(second_appt_ctx, "你")
    second_cue = build_encounter_cue(second_appt_ctx, "")
    assert "[SILENT]" in second_note and "[SILENT]" in second_cue
    assert "角色B的卧室" not in second_note
    assert "自己房间" in second_note
    assert "对方的房间" in second_note

    casual_ctx = EncounterTriggerContext(
        character_id="char_c",
        character_name="测试角色丙",
        kind="casual",
        from_room_id="cafe_bar",
        from_room_name="街角咖啡馆·吧台座位",
        to_room_id="cafe_window",
        to_room_name="街角咖啡馆·窗边卡座",
        slot_activity="靠窗翻杂志喝拿铁",
        slot_detail_note="",
        revision_reason="",
        source="minute_sync",
        walk_id="w_3",
        slot_id=12,
    )
    casual_note = build_encounter_live_state_note(casual_ctx, "小星")
    casual_cue = build_encounter_cue(casual_ctx, "小星")
    assert "日常安排" in casual_note
    assert "[SILENT]" in casual_note and "[SILENT]" in casual_cue
    assert "[房间偶遇]" in casual_cue
    assert "按约定" not in casual_note


# ---------------------------------------------------------------------------
# 5. Codex Cross-Review Regression Coverage (P1-06, P2-05, P2-06)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_05_batch_second_speaker_prompt_reflects_actual_prior_speech(tmp_path: Path) -> None:
    """P2-05: Second speaker must NEVER be told a companion already greeted if speaker #1 stayed [SILENT]."""
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(db=db, turn_orchestrator=orch, debounce_seconds=0.04, now_fn=clock.now)
    try:
        # Case A: Speaker #1 returns [SILENT] -> Speaker #2 gets prior_greetings_count == 0
        def _silent_first(ctx: EncounterTriggerContext, _wait: float, _chk: Any) -> dict[str, Any]:
            if ctx.character_id == "char_a":
                return {
                    "status": "all_silent",
                    "message_id": None,
                    "reason": "silent",
                    "silent": True,
                    "spoken": False,
                }
            return {"status": "replied", "message_id": 201, "reason": None, "spoken": True}

        orch.on_call = _silent_first
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "move_tag", "w_s1", False, clock.ts()))
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "move_tag", "w_s2", False, clock.ts() + 0.1))
        await asyncio.sleep(0.10)

        assert len(orch.calls) == 2
        ctx_first = orch.calls[0]["ctx"]
        ctx_second = orch.calls[1]["ctx"]
        assert ctx_first.character_id == "char_a"
        assert ctx_first.prior_greetings_count == 0
        assert ctx_second.character_id == "char_b"
        assert ctx_second.batch_index == 1
        assert ctx_second.prior_greetings_count == 0

        note_second = build_encounter_live_state_note(ctx_second, "小星")
        cue_second = build_encounter_cue(ctx_second, "小星")
        assert "同伴先开口" not in note_second
        assert "同伴先开口" not in cue_second

        # Case B: Speaker #1 genuinely replies -> Speaker #2 gets prior_greetings_count == 1
        orch.calls.clear()
        orch.on_call = lambda ctx, _w, _c: {
            "status": "replied",
            "message_id": 301 if ctx.character_id == "char_a" else 302,
            "reason": None,
            "spoken": True,
        }
        clock.advance(seconds=30)
        await svc.on_room_arrival(_ArrivalEvt("char_a", "home_kitchen", "home_living", "move_tag", "w_r1", False, clock.ts()))
        await svc.on_room_arrival(_ArrivalEvt("char_b", "home_kitchen", "home_living", "move_tag", "w_r2", False, clock.ts() + 0.1))
        await asyncio.sleep(0.10)

        assert len(orch.calls) == 2
        ctx_second_replied = orch.calls[1]["ctx"]
        assert ctx_second_replied.character_id == "char_b"
        assert ctx_second_replied.prior_greetings_count == 1
        note_second_replied = build_encounter_live_state_note(ctx_second_replied, "小星")
        cue_second_replied = build_encounter_cue(ctx_second_replied, "小星")
        assert "刚才已有同伴先开口" in note_second_replied
        assert "刚才已有同伴先开口" in cue_second_replied
    finally:
        await svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_p2_06_tv_share_and_appointment_proactive_do_not_trip_casual_cooldown_or_breaker(
    tmp_path: Path,
) -> None:
    """P2-06: Only `metadata.encounter.kind == 'casual'` rows count toward casual cooldown & idle breaker."""
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    try:
        # Seed 2 TV shares + 2 appointment greetings + 2 legacy metadata-less proactive rows in home_living
        for offset, meta in (
            (-300, {"tv_share": {"bvid": "BV1aa", "title": "测试猫咪视频"}}),
            (-240, {"tv_share": {"bvid": "BV1bb", "title": "测试咖啡视频"}}),
            (-180, {"encounter": {"kind": "appointment", "source": "move_tag"}}),
            (-120, {"encounter": {"kind": "appointment", "source": "invite"}}),
            (-90, None),
            (-60, {}),
        ):
            await _insert_timeline_msg(
                db,
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content="非casual主动消息",
                is_proactive=1,
                metadata=meta,
                created_at=clock.iso(offset_seconds=offset),
            )

        svc = RoomEncounterService(
            db=db,
            turn_orchestrator=orch,
            debounce_seconds=0.03,
            casual_cooldown_seconds=1800.0,
            recent_room_chat_window_seconds=0.0,
            unanswered_casual_limit=2,
            now_fn=clock.now,
        )
        try:
            # char_a casual arrival MUST NOT be blocked by TV shares, appointments, or metadata-less rows!
            await svc.on_room_arrival(
                _ArrivalEvt("char_a", "home_kitchen", "home_living", "minute_sync", "w_cas_ok", False, clock.ts())
            )
            await asyncio.sleep(0.08)
            assert len(orch.calls) == 1
            assert orch.calls[0]["ctx"].character_id == "char_a"
            assert orch.calls[0]["ctx"].kind == "casual"
        finally:
            await svc.shutdown()

        # Negative check: actual `encounter.kind == 'casual'` DB rows DO enforce cooldown & idle breaker
        await _insert_timeline_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_b"],
            content="真实casual打招呼1",
            is_proactive=1,
            metadata={"encounter": {"kind": "casual", "source": "minute_sync"}},
            created_at=clock.iso(offset_seconds=-30),
        )
        svc2 = RoomEncounterService(
            db=db,
            turn_orchestrator=orch,
            debounce_seconds=0.03,
            casual_cooldown_seconds=1800.0,
            recent_room_chat_window_seconds=0.0,
            unanswered_casual_limit=2,
            now_fn=clock.now,
        )
        try:
            # char_b blocked by per-char casual cooldown
            await svc2.on_room_arrival(
                _ArrivalEvt("char_b", "home_kitchen", "home_living", "minute_sync", "w_b_cd", False, clock.ts())
            )
            await asyncio.sleep(0.08)
            assert len(orch.calls) == 1

            # Add 2nd real casual unanswered msg -> trips room idle circuit breaker (>= 2) for char_c
            await _insert_timeline_msg(
                db,
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content="真实casual打招呼2",
                is_proactive=1,
                metadata={"encounter": {"kind": "casual", "source": "minute_sync"}},
                created_at=clock.iso(offset_seconds=-10),
            )
            await svc2.on_room_arrival(
                _ArrivalEvt("char_c", "home_kitchen", "home_living", "minute_sync", "w_c_brk", False, clock.ts())
            )
            await asyncio.sleep(0.08)
            assert len(orch.calls) == 1
        finally:
            await svc2.shutdown()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p1_06_notify_user_moved_cancels_active_flush_and_orchestrator_encounter(
    tmp_path: Path,
) -> None:
    """P1-06: User leaving a room immediately cancels active flush tasks AND orchestrator encounters."""
    db = await _setup_db(tmp_path)
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(db=db, turn_orchestrator=orch, debounce_seconds=0.02, now_fn=clock.now)
    entered_turn = asyncio.Event()
    turn_cancelled = asyncio.Event()
    try:
        async def _blocking_turn(_ctx: EncounterTriggerContext, _wait: float, _chk: Any) -> dict[str, Any]:
            entered_turn.set()
            try:
                await asyncio.sleep(30.0)
                return {"status": "replied", "message_id": 999, "spoken": True}
            except asyncio.CancelledError:
                turn_cancelled.set()
                raise

        orch.on_call = _blocking_turn

        await svc.on_room_arrival(
            _ArrivalEvt("char_a", "home_kitchen", "home_living", "move_tag", "w_active", False, clock.ts())
        )
        await asyncio.wait_for(entered_turn.wait(), timeout=2.0)
        assert "home_living" in svc._active_flush_tasks_by_room

        # User departs home_living -> home_kitchen while flush & encounter turn are active
        await db.set_config("user_room_id", "home_kitchen")
        svc.notify_user_moved("home_living", "home_kitchen")

        await asyncio.wait_for(turn_cancelled.wait(), timeout=1.0)
        await asyncio.sleep(0.03)
        assert ("room:home_living", "user_left_room") in orch.cancel_calls
        assert "home_living" not in svc._active_flush_tasks_by_room
        assert len(svc._active_flush_tasks) == 0
    finally:
        await svc.shutdown()
        await db.close()
