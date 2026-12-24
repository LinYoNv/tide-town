"""Focused regression tests for:
1. Room-hold guard in ``BackgroundLifeScheduler._evaluate_in_person_room_hold_guard``:
   - Holds participants during an active (``status='running'``) in-room ``directed_scenes`` turn.
   - Holds participants after a recently completed (``status='completed'``) in-room directed scene
     even before the user sends an in-person message, plus fallback via persisted directed messages
     (``directed_scene_id`` + ``directed_user_present=true``), including legacy schemas lacking
     the ``directed_scenes`` table.
   - Preserves all reverse guards: user left room, exceeded protection window, locked/manual slot,
     phone-only directed scene, and absent directed messages (``directed_user_present=false``).
2. Flash-rebound appointment suppression in ``RoomEncounterService``:
   - Suppresses redundant ``source='user_interaction'`` appointments when the character spoke
     face-to-face in the target room within ``RECENT_IN_ROOM_SPEECH_SUPPRESS_SECONDS`` (90s).
   - Never suppresses once >90s have elapsed, for recalled/absent/other-room/phone/other-character
     messages, or for ``invite`` / ``move_tag`` / ``follow_user`` arrivals.
3. Thinking-model timeout margins in ``BackgroundLifeScheduler``:
   - ``DEFAULT_SCHEDULE_CHAR_TIMEOUT_SECONDS == 150.0``
   - ``DEFAULT_PROACTIVE_DRAFT_TIMEOUT_SECONDS == 30.0`` wired into ``proactive_dynamic_draft``.

All SQLite, migration, ScheduleService, CharacterTransitService, BackgroundLifeScheduler, and
RoomEncounterService logic runs for real against isolated temporary DBs. Only external LLM and
TurnOrchestrator turn execution use explicit ``[STUB]`` doubles.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.proactive.dispatcher import PROACTIVE_CONFIG_KEY
from app.world.background_life import (
    DEFAULT_PROACTIVE_DRAFT_TIMEOUT_SECONDS,
    DEFAULT_SCHEDULE_CHAR_TIMEOUT_SECONDS,
    BackgroundLifeScheduler,
)
from app.world.encounter_service import (
    RECENT_IN_ROOM_SPEECH_SUPPRESS_SECONDS,
    EncounterTriggerContext,
    RoomEncounterService,
)
from app.world.schedule_service import ScheduleService
from app.world.transit_service import CharacterTransitService

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "RoomHoldEncounterFix!2026"
BASE_DATE = "2026-12-20"
BASE_LOCAL = datetime(2026, 12, 20, 20, 0, 0, tzinfo=SH_TZ)


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True)
class _ArrivalEvt:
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
        return _utc_iso(self.current + timedelta(seconds=offset_seconds))

    def advance(self, *, seconds: float = 0.0) -> None:
        self.current = self.current + timedelta(seconds=seconds)


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any], **_kwargs: Any) -> int:
        self.events.append((event_type, dict(payload)))
        return 1

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [p for et, p in self.events if et == event_type]


class _StubTurnOrchestrator:
    """[STUB] Minimal TurnOrchestrator double recording room encounter dispatches."""

    def __init__(self) -> None:
        self.calls: list[EncounterTriggerContext] = []

    def is_room_busy(self, _room_key: str) -> bool:
        return False

    async def run_room_encounter_turn(
        self,
        ctx: EncounterTriggerContext,
        *,
        wait_if_busy_sec: float = 0.0,
        pre_run_check: Any = None,
    ) -> dict[str, Any]:
        self.calls.append(ctx)
        return {"status": "triggered", "speakers": [ctx.character_id]}


class _StubDraftLLM:
    """[STUB: LLM] Captures proactive_dynamic_draft params and returns a valid draft."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "manifest": dict(manifest or {}),
                "character_id": character_id,
                "params": dict(params or {}),
            }
        )
        return LLMResult(
            content="窗外起了点风，你那边忙完了吗？",
            thought_content="",
            raw_reasoning="",
            trace_id="stub_draft_1",
            provider_id="stub_provider",
            model_id="stub-thinking",
        )


async def _setup_env(
    tmp_path: Path,
    *,
    subdir: str,
    user_room_id: str = "home_living",
    char_room_id: str = "home_living",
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

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for cid, name, bedroom, order in (
            ("char_a", "Alice", "home_char_a_bedroom", 0),
            ("char_b", "Bob", "home_char_b_bedroom", 1),
        ):
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, short_bio, persona_text, default_routine_json,
                  sort_order, enabled, created_at, updated_at
                )
                VALUES (?, ?, '测试角色简介', ?, ?, ?, 1, ?, ?)
                """,
                (
                    cid,
                    name,
                    f"你是{name}，性格平和友善。",
                    json.dumps({"wake_hour": 7, "sleep_hour": 23, "bedroom_room_id": bedroom}),
                    order,
                    now_iso,
                    now_iso,
                ),
            )
            await conn.execute(
                """
                INSERT INTO character_states (
                  character_id, room_id, activity_text, activity_basis,
                  sleep_state, input_epoch, mood_updated_at, updated_at
                )
                VALUES (?, ?, '在客厅休息', 'planned', 'awake', 1, ?, ?)
                """,
                (cid, char_room_id, now_iso, now_iso),
            )

    await db.set_config("user_room_id", user_room_id)
    await db.set_config("system_timezone", "Asia/Shanghai")
    await db.set_config(
        PROACTIVE_CONFIG_KEY,
        {"enabled": True, "quiet_start": "23:30", "quiet_end": "08:00", "character_enabled": {}},
    )

    ws_hub = _RecordingWSHub()
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=walk_seconds_per_hop)
    schedule_service = ScheduleService(
        db=db,
        settings=settings,
        llm_client=None,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    scheduler = BackgroundLifeScheduler(
        db=db,
        settings=settings,
        schedule_service=schedule_service,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    return {
        "settings": settings,
        "db": db,
        "ws_hub": ws_hub,
        "transit": transit,
        "schedule_service": schedule_service,
        "scheduler": scheduler,
    }


async def _seed_24h_slots(
    db: Database,
    character_id: str,
    local_date: str,
    *,
    overrides: dict[int, tuple[str, str, str, int, str]] | None = None,
) -> None:
    now_iso = utc_now_iso()
    ov = overrides or {}
    async with db.write_transaction() as conn:
        await conn.execute(
            "DELETE FROM schedule_slots WHERE character_id = ? AND local_date = ?",
            (character_id, local_date),
        )
        for h in range(24):
            if h in ov:
                rid, act, status, locked, source = ov[h]
            else:
                rid, act, status, locked, source = (
                    "home_living",
                    f"{h:02d}点日常活动",
                    "planned",
                    0,
                    "daily_gen",
                )
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 0, 60, ?, ?, '', '[]', ?, NULL, ?, ?, ?)
                """,
                (character_id, local_date, h, rid, act, status, source, locked, now_iso),
            )


async def _insert_directed_scene(
    db: Database,
    *,
    scene_id: str,
    initiator_id: str = "char_a",
    target_id: str = "char_b",
    transport: str = "in_person",
    room_id: str | None = "home_living",
    status: str = "completed",
    updated_at_dt: datetime,
) -> None:
    ts = _utc_iso(updated_at_dt)
    await db.execute_write(
        """
        INSERT INTO directed_scenes (
          scene_id, world_id, initiator_id, target_id, transport, room_id,
          directive, status, report_status, report_policy, report_reason,
          wake_target, source_message_id, source_room_key, report_message_id,
          error, payload_json, created_at, updated_at, expires_at
        )
        VALUES (?, 'default', ?, ?, ?, ?, '聊聊今晚安排', ?, 'pending', 'auto', '', 0, NULL, NULL, NULL, '', '{}', ?, ?, NULL)
        """,
        (scene_id, initiator_id, target_id, transport, room_id, status, ts, ts),
    )


async def _insert_msg(
    db: Database,
    *,
    channel: str = "in_person",
    room_key: str = "room:home_living",
    room_id: str | None = "home_living",
    sender_type: str = "character",
    sender_id: str = "char_a",
    visible_char_ids: list[str] | None = None,
    content: str = "测试发言",
    is_proactive: int = 0,
    recalled_at: str | None = None,
    metadata: dict[str, Any] | None = None,
    created_at_dt: datetime,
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
                json.dumps(visible_char_ids or ["char_a", "char_b"], ensure_ascii=False),
                content,
                metadata_json,
                is_proactive,
                recalled_at,
                _utc_iso(created_at_dt),
            ),
        )
        return int(cur.lastrowid or 0)


# ===========================================================================
# 1. Room-hold guard: active & recently completed directed scenes
# ===========================================================================


@pytest.mark.asyncio
async def test_room_hold_guard_holds_running_and_recent_completed_directed_scene(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Both running and recently completed in-room directed scenes hold participants at hour boundary."""
    env = await _setup_env(
        tmp_path,
        subdir="directed_scene_hold",
        user_room_id="home_living",
        char_room_id="home_living",
        walk_seconds_per_hop=1.0,
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        transit: CharacterTransitService = env["transit"]

        await _seed_24h_slots(
            db,
            "char_a",
            BASE_DATE,
            overrides={20: ("home_char_a_bedroom", "回卧室整理书架", "planned", 0, "daily_gen")},
        )
        await _seed_24h_slots(
            db,
            "char_b",
            BASE_DATE,
            overrides={20: ("home_kitchen", "去厨房泡热茶", "planned", 0, "daily_gen")},
        )

        # Case 1a: Active (running) directed scene in home_living with ZERO user messages
        await _insert_directed_scene(
            db,
            scene_id="scene_run_01",
            initiator_id="char_a",
            target_id="char_b",
            transport="in_person",
            room_id="home_living",
            status="running",
            updated_at_dt=BASE_LOCAL - timedelta(seconds=10),
        )

        async with db.write_transaction() as conn:
            slot_a = await (
                await conn.execute(
                    "SELECT * FROM schedule_slots WHERE character_id = 'char_a' AND local_date = ? AND hour = 20",
                    (BASE_DATE,),
                )
            ).fetchone()
            slot_b = await (
                await conn.execute(
                    "SELECT * FROM schedule_slots WHERE character_id = 'char_b' AND local_date = ? AND hour = 20",
                    (BASE_DATE,),
                )
            ).fetchone()
            held_a, reason_a = await scheduler._evaluate_in_person_room_hold_guard(
                conn,
                char_id="char_a",
                old_room_id="home_living",
                target_room_id="home_char_a_bedroom",
                active_slot=slot_a,
                reference_utc=BASE_LOCAL.astimezone(timezone.utc),
            )
            held_b, reason_b = await scheduler._evaluate_in_person_room_hold_guard(
                conn,
                char_id="char_b",
                old_room_id="home_living",
                target_room_id="home_kitchen",
                active_slot=slot_b,
                reference_utc=BASE_LOCAL.astimezone(timezone.utc),
            )

        assert held_a is True and reason_a == "active_directed_scene(scene_run_01)"
        assert held_b is True and reason_b == "active_directed_scene(scene_run_01)"

        # Case 1b: Scene transitions to 'completed' 15s before 20:00 -> minute_sync holds BOTH chars in home_living
        await db.execute_write(
            "UPDATE directed_scenes SET status = 'completed', updated_at = ? WHERE scene_id = 'scene_run_01'",
            (_utc_iso(BASE_LOCAL - timedelta(seconds=15)),),
        )

        with caplog.at_level(logging.INFO, logger="app.world.background_life"):
            caplog.clear()
            tick = await scheduler.run_minute_sync_tick(now=BASE_LOCAL)

        assert tick["moved_characters"] == []
        assert tick["walking_characters"] == []
        assert transit.get_transit("char_a") is None
        assert transit.get_transit("char_b") is None
        for cid in ("char_a", "char_b"):
            st = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (cid,))
            assert st is not None and st["room_id"] == "home_living"
        assert "recent_directed_scene(15s,scene_id=scene_run_01)" in caplog.text
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()


@pytest.mark.asyncio
async def test_room_hold_guard_fallback_to_directed_messages_and_missing_table_safety(
    tmp_path: Path,
) -> None:
    """When directed_scenes table is missing (legacy DB), guard does not crash and honors directed_user_present=true."""
    env = await _setup_env(
        tmp_path,
        subdir="directed_legacy_fallback",
        user_room_id="home_living",
        char_room_id="home_living",
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        await _seed_24h_slots(
            db,
            "char_a",
            BASE_DATE,
            overrides={20: ("home_char_a_bedroom", "回房看书", "planned", 0, "daily_gen")},
        )
        # Simulate legacy DB lacking directed_scenes table
        await db.execute_write("DROP TABLE directed_scenes")

        # 1. Absent directed message (directed_user_present=False) must NOT hold
        await _insert_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="私下聊一句",
            metadata={"directed_scene_id": "scene_absent", "directed_user_present": False},
            created_at_dt=BASE_LOCAL - timedelta(seconds=20),
        )
        async with db.write_transaction() as conn:
            slot_a = await (
                await conn.execute(
                    "SELECT * FROM schedule_slots WHERE character_id = 'char_a' AND local_date = ? AND hour = 20",
                    (BASE_DATE,),
                )
            ).fetchone()
            held_absent, reason_absent = await scheduler._evaluate_in_person_room_hold_guard(
                conn,
                char_id="char_a",
                old_room_id="home_living",
                target_room_id="home_char_a_bedroom",
                active_slot=slot_a,
                reference_utc=BASE_LOCAL.astimezone(timezone.utc),
            )
        assert (held_absent, reason_absent) == (False, "no_recent_in_person_chat")

        # 2. Visible directed message (directed_user_present=True) DOES hold even without directed_scenes table
        msg_id = await _insert_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="刚当面聊完这件事",
            metadata={"directed_scene_id": "scene_present", "directed_user_present": True},
            created_at_dt=BASE_LOCAL - timedelta(seconds=25),
        )
        async with db.write_transaction() as conn:
            held_present, reason_present = await scheduler._evaluate_in_person_room_hold_guard(
                conn,
                char_id="char_a",
                old_room_id="home_living",
                target_room_id="home_char_a_bedroom",
                active_slot=slot_a,
                reference_utc=BASE_LOCAL.astimezone(timezone.utc),
            )
        assert held_present is True
        assert reason_present == f"recent_directed_scene(25s,msg_id={msg_id},scene_id=scene_present)"
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()


@pytest.mark.asyncio
async def test_room_hold_guard_reverse_guards_user_left_expired_and_locked_manual(
    tmp_path: Path,
) -> None:
    """User leaving room, exceeding protect window, or locked/manual slots still release departure normally."""
    env = await _setup_env(
        tmp_path,
        subdir="directed_reverse_guards",
        user_room_id="home_living",
        char_room_id="home_living",
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        await _seed_24h_slots(
            db,
            "char_a",
            BASE_DATE,
            overrides={20: ("home_char_a_bedroom", "回房整理", "planned", 0, "daily_gen")},
        )
        await _seed_24h_slots(
            db,
            "char_b",
            BASE_DATE,
            overrides={20: ("home_kitchen", "手动排班做饭", "planned", 1, "manual")},
        )
        await _insert_directed_scene(
            db,
            scene_id="scene_rev_01",
            initiator_id="char_a",
            target_id="char_b",
            transport="in_person",
            room_id="home_living",
            status="running",
            updated_at_dt=BASE_LOCAL - timedelta(seconds=10),
        )

        # 1. Locked/manual slot overrides even a running directed scene
        async with db.write_transaction() as conn:
            slot_a = await (
                await conn.execute(
                    "SELECT * FROM schedule_slots WHERE character_id = 'char_a' AND local_date = ? AND hour = 20",
                    (BASE_DATE,),
                )
            ).fetchone()
            slot_b = await (
                await conn.execute(
                    "SELECT * FROM schedule_slots WHERE character_id = 'char_b' AND local_date = ? AND hour = 20",
                    (BASE_DATE,),
                )
            ).fetchone()
            assert await scheduler._evaluate_in_person_room_hold_guard(
                conn,
                char_id="char_b",
                old_room_id="home_living",
                target_room_id="home_kitchen",
                active_slot=slot_b,
                reference_utc=BASE_LOCAL.astimezone(timezone.utc),
            ) == (False, "locked_or_manual_slot")

        # 2. User leaves room -> allows departure even if scene is running
        await db.set_config("user_room_id", "home_kitchen")
        async with db.write_transaction() as conn:
            assert await scheduler._evaluate_in_person_room_hold_guard(
                conn,
                char_id="char_a",
                old_room_id="home_living",
                target_room_id="home_char_a_bedroom",
                active_slot=slot_a,
                reference_utc=BASE_LOCAL.astimezone(timezone.utc),
            ) == (False, "user_left_room")

        # 3. User back in room, but completed scene is outside 20m protection window (25m ago) -> allows departure
        await db.set_config("user_room_id", "home_living")
        await db.execute_write(
            "UPDATE directed_scenes SET status = 'completed', updated_at = ? WHERE scene_id = 'scene_rev_01'",
            (_utc_iso(BASE_LOCAL - timedelta(minutes=25)),),
        )
        # 4. Phone-only running directed scene must NOT hold in-room departure
        await _insert_directed_scene(
            db,
            scene_id="scene_phone_only",
            initiator_id="char_a",
            target_id="char_b",
            transport="phone",
            room_id="home_living",
            status="running",
            updated_at_dt=BASE_LOCAL - timedelta(seconds=5),
        )
        async with db.write_transaction() as conn:
            assert await scheduler._evaluate_in_person_room_hold_guard(
                conn,
                char_id="char_a",
                old_room_id="home_living",
                target_room_id="home_char_a_bedroom",
                active_slot=slot_a,
                reference_utc=BASE_LOCAL.astimezone(timezone.utc),
            ) == (False, "no_recent_in_person_chat")
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()


# ===========================================================================
# 2. RoomEncounterService: suppress redundant user_interaction flash rebound
# ===========================================================================


@pytest.mark.asyncio
async def test_encounter_suppresses_user_interaction_within_90s_and_allows_boundaries(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Suppress user_interaction appointment within 90s of own in-room speech; allow >90s, other sources, and non-matching msgs."""
    assert RECENT_IN_ROOM_SPEECH_SUPPRESS_SECONDS == 90.0

    env = await _setup_env(
        tmp_path,
        subdir="encounter_flash_rebound",
        user_room_id="home_living",
        char_room_id="home_living",
    )
    clock = _MutableClock(BASE_LOCAL)
    orch = _StubTurnOrchestrator()
    svc = RoomEncounterService(
        db=env["db"],
        turn_orchestrator=orch,
        debounce_seconds=0.02,
        now_fn=clock.now,
    )
    try:
        db: Database = env["db"]

        # 1. char_a spoke face-to-face in room:home_living 40s ago -> user_interaction suppressed with INFO log
        await _insert_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="刚刚还在客厅聊着呢",
            created_at_dt=clock.now() - timedelta(seconds=40),
        )
        with caplog.at_level(logging.INFO, logger="app.world.encounter_service"):
            caplog.clear()
            await svc.on_room_arrival(
                _ArrivalEvt("char_a", "home_char_a_bedroom", "home_living", "user_interaction", "w_sup_1", False, clock.ts())
            )
            await asyncio.sleep(0.06)

        assert len(orch.calls) == 0
        assert "recent_in_room_speech_user_interaction" in caplog.text

        # 2. Same 40s window does NOT block invite / move_tag / follow_user for char_a
        for idx, allowed_src in enumerate(("invite", "move_tag", "follow_user"), start=1):
            await svc.on_room_arrival(
                _ArrivalEvt(
                    "char_a",
                    "home_char_a_bedroom",
                    "home_living",
                    allowed_src,
                    f"w_allow_{allowed_src}",
                    False,
                    clock.ts(),
                )
            )
            await asyncio.sleep(0.06)
            assert len(orch.calls) == idx
            assert orch.calls[-1].kind == "appointment"
            assert orch.calls[-1].source == allowed_src

        # 3. char_b has NOT spoken in home_living (only spoke in kitchen + on phone + recalled msg + absent directed msg)
        #    -> char_b's user_interaction arrival MUST trigger normally!
        await _insert_msg(
            db,
            channel="in_person",
            room_key="room:home_kitchen",
            room_id="home_kitchen",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_b"],
            content="我在厨房说的话",
            created_at_dt=clock.now() - timedelta(seconds=15),
        )
        await _insert_msg(
            db,
            channel="phone",
            room_key="phone:dm:char_b",
            room_id=None,
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_b"],
            content="我马上过来客厅",
            created_at_dt=clock.now() - timedelta(seconds=10),
        )
        await _insert_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_b"],
            content="已撤回的消息",
            recalled_at=_utc_iso(clock.now() - timedelta(seconds=5)),
            created_at_dt=clock.now() - timedelta(seconds=20),
        )
        await _insert_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="用户不在场时的定向对话",
            metadata={"directed_scene_id": "scene_hidden", "directed_user_present": False},
            created_at_dt=clock.now() - timedelta(seconds=12),
        )
        await svc.on_room_arrival(
            _ArrivalEvt("char_b", "home_kitchen", "home_living", "user_interaction", "w_b_ok", False, clock.ts())
        )
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 4
        assert orch.calls[-1].character_id == "char_b"
        assert orch.calls[-1].kind == "appointment"

        # 4. Advance clock by 55s (char_a's in-room msg is now 95s old > 90s) -> user_interaction triggers normally!
        clock.advance(seconds=55)
        await svc.on_room_arrival(
            _ArrivalEvt("char_a", "home_char_a_bedroom", "home_living", "user_interaction", "w_after_90s", False, clock.ts())
        )
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 5
        assert orch.calls[-1].character_id == "char_a"
        assert orch.calls[-1].kind == "appointment"
        assert orch.calls[-1].source == "user_interaction"

        # 5. Visible directed scene message (directed_user_present=True) by char_b 30s ago -> suppresses rebound!
        await _insert_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="刚当面演完这段对话",
            metadata={"directed_scene_id": "scene_vis_01", "directed_user_present": True},
            created_at_dt=clock.now() - timedelta(seconds=30),
        )
        await svc.on_room_arrival(
            _ArrivalEvt("char_b", "home_kitchen", "home_living", "user_interaction", "w_b_dir_sup", False, clock.ts())
        )
        await asyncio.sleep(0.06)
        assert len(orch.calls) == 5
    finally:
        await svc.shutdown()
        await env["transit"].cancel_all()
        await env["db"].close()


# ===========================================================================
# 3. Thinking-model timeout margins in BackgroundLifeScheduler
# ===========================================================================


@pytest.mark.asyncio
async def test_thinking_model_timeout_constants_and_wiring(tmp_path: Path) -> None:
    """Verify DEFAULT_SCHEDULE_CHAR_TIMEOUT_SECONDS=150.0 and proactive_dynamic_draft timeout=30.0."""
    assert DEFAULT_SCHEDULE_CHAR_TIMEOUT_SECONDS == 150.0
    assert DEFAULT_PROACTIVE_DRAFT_TIMEOUT_SECONDS == 30.0

    env = await _setup_env(tmp_path, subdir="timeout_wiring")
    try:
        db: Database = env["db"]
        stub_llm = _StubDraftLLM()
        captured_timeouts: list[float] = []

        class _CapturingScheduleService:
            async def generate_coordinated_daily_schedules(
                self,
                tasks_spec: Any,
                *,
                local_date: str,
                now: datetime,
                char_timeout_seconds: float,
                force_meal_plan_regen: bool = False,
            ) -> list[dict[str, Any]]:
                captured_timeouts.append(float(char_timeout_seconds))
                return [
                    {
                        "character_id": cid,
                        "reason": reason,
                        "ok": True,
                        "schedule": {"fallback_used": False},
                    }
                    for cid, _force, reason in tasks_spec
                ]

        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=env["settings"],
            schedule_service=_CapturingScheduleService(),  # type: ignore[arg-type]
            ws_hub=env["ws_hub"],
            llm_client=stub_llm,
        )

        # 1. proactive_dynamic_draft passes timeout_s == 30.0
        draft = await scheduler._draft_proactive_message(
            char_info={
                "id": "char_a",
                "name": "Alice",
                "short_bio": "安静温和的室友",
                "persona_text": "你是Alice，日常语气自然。",
            },
            intent="life",
            natural_room="客厅",
            activity_text="靠窗翻书",
            weather_text="微阴",
            context_summary="傍晚闲暇",
            has_execution_receipt=False,
            local_dt=BASE_LOCAL,
        )
        assert draft == "窗外起了点风，你那边忙完了吗？"
        assert len(stub_llm.calls) == 1
        assert stub_llm.calls[0]["manifest"]["source"] == "proactive_dynamic_draft"
        assert stub_llm.calls[0]["params"]["timeout_s"] == 30.0

        # 2. _ensure_daily_schedules passes default char_timeout_seconds == 150.0
        chars = await db.fetchall("SELECT id, name FROM characters WHERE id = 'char_a'")
        gen_ids, _healed = await scheduler._ensure_daily_schedules(
            characters=chars,
            today_str=BASE_DATE,
            local_dt=BASE_LOCAL,
            current_hour=20,
            now_iso=_utc_iso(BASE_LOCAL),
        )
        assert gen_ids == ["char_a"]
        assert captured_timeouts == [150.0]
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()
