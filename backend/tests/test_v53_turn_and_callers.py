"""Wave v53 targeted regression tests for TurnOrchestrator & walk callers.

Covers Codex R1 remediation items assigned to turn/caller hardening:
- P0-01: Callers (`schedule_service`, `background_life`, `api/schedule`) recognize
  superseded `start_walk` responses and NEVER fall back to immediate DB teleport,
  NEVER append to `walking_events`, and NEVER broadcast `character.moved`.
- P1-01: Returning to origin room while in `dressing` phase cancels cleanly with
  `reason="returned_to_origin_while_dressing"` and `expected_walk_id` (no fake
  return walk from unreached `to_room_id`); rerouting to a third room while
  `dressing` uses `from_room_id` rather than `to_room_id`; legacy narrow
  `cancel_walk(cid)` stubs remain compatible.
- P1-05C (Codex T17): Follow-up relay replies are included in chronological
  order for wardrobe Gate 0 pre-check and `process_chat_outfit_turn`.
- P1-06 (Codex T15): Same-turn chat reply with outfit state cue + `<move>` tag
  applies 0ms `apply_chat_reply_outfit_signal` BEFORE `apply_immediate_chat_move`
  so real `CharacterTransitService.start_walk` evaluates against this turn's
  fresh outfit state (both newly disheveled -> dressing and newly tidied -> walking).
- P2-02: `get_active_generation()` exposes `stage` (`selecting` / `streaming` /
  `relay_deciding` / `finishing`) and `pending_target_ids` while active, and
  preserves exact legacy idle response shape when inactive.
- P2-03: Characters in `phase == "dressing"` remain physically in `from_room_id`
  across `resolve_in_person_room_char_ids`, `assert_phone_allowed`, and
  `wake_in_person_room`.

Uses real SQLite (full migrations), real `TurnOrchestrator`, real `ScheduleService`,
real `BackgroundLifeScheduler`, real `api.schedule` FastAPI router, real
`CharacterTransitService`, and real `wardrobe_neatness` / `wardrobe_store`.
Only external LLM / controlled race doubles are explicit `[STUB]` classes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import schedule as schedule_api
from app.chat.air_coordinator import AirDecision, FollowupDecision
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.prompt.composer import ComposedPrompt
from app.runtime import AppContainer
from app.world import wardrobe_neatness, wardrobe_store
from app.world.background_life import BackgroundLifeScheduler
from app.world.schedule_service import ScheduleService
from app.world.transit_service import CharacterTransitService
from app.world.wardrobe_service import WardrobeService

TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "V53TurnCallersPass!2026"


class _RecordingWSHub:
    """In-memory WS recorder capturing broadcast event types and payloads."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any], **_kw: Any) -> int:
        self.events.append((event_type, dict(payload)))
        return 1

    def clear(self) -> None:
        self.events.clear()

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [p for et, p in self.events if et == event_type]


async def _init_world(
    tmp_path: Path,
    *,
    subdir: str = "data",
    walk_seconds_per_hop: float = 0.08,
    dress_tidy_seconds: float = 0.4,
    dress_change_seconds: float = 0.5,
) -> tuple[Settings, Database, _RecordingWSHub]:
    settings = Settings(
        data_dir=tmp_path / subdir,
        admin_password=TEST_PASSWORD,
        system_timezone="Asia/Shanghai",
        walk_seconds_per_hop=walk_seconds_per_hop,
        dress_tidy_seconds=dress_tidy_seconds,
        dress_change_seconds=dress_change_seconds,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (
              id, name, short_bio, persona_text, default_routine_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES
              ('char_a', '林晚', '温和室友', '你是林晚，温和自然。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?),
              ('char_b', '苏禾', '开朗室友', '你是苏禾，细心活泼。',
               '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?),
              ('char_c', '夏栀', '沉静室友', '你是夏栀，从容随和。',
               '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_my_bedroom"}', 2, 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              sleep_state, input_epoch, mood_updated_at, updated_at
            )
            VALUES
              ('char_a', 'home_char_a_bedroom', '在卧室整理笔记', 'planned', 'awake', 1, ?, ?),
              ('char_b', 'home_char_b_bedroom', '在卧室画水彩', 'planned', 'awake', 1, ?, ?),
              ('char_c', 'home_kitchen', '在厨房泡茶', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
        )
    await db.set_config("user_room_id", "home_living")
    return settings, db, _RecordingWSHub()


async def _seed_schedule_slot(
    db: Database,
    character_id: str,
    local_date: str,
    hour: int,
    room_id: str,
    activity: str = "看书",
    *,
    status: str = "planned",
    source: str = "daily_gen",
) -> None:
    now_iso = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO schedule_slots (
          character_id, local_date, hour, start_minute, duration_minutes,
          room_id, activity, detail_note, companion_with_json,
          status, source, locked_by_user, updated_at
        )
        VALUES (?, ?, ?, 0, 60, ?, ?, '', '[]', ?, ?, 0, ?)
        """,
        (character_id, local_date, hour, room_id, activity, status, source, now_iso),
    )


async def _seed_clean_outdoor_outfit(
    db: Database,
    character_id: str,
    *,
    state_note: str = "",
) -> dict[str, Any]:
    item = await wardrobe_store.create_wardrobe_item(
        db,
        character_id,
        name="米白针织开衫配牛仔裤",
        category="outdoor",
        seasons=["spring", "summer", "autumn", "winter"],
        description="整洁得体的米白针织开衫与浅蓝直筒牛仔裤",
        visual_tags="beige knit cardigan, straight blue jeans",
    )
    wear_res = await wardrobe_store.wear_outfit(
        db,
        character_id,
        wardrobe_item_id=item["id"],
        state_note=state_note,
        source="daily_gen",
    )
    return wear_res["current_outfit"] if isinstance(wear_res, dict) and "current_outfit" in wear_res else wear_res


class _ControlledTransitDouble:
    """[STUB: Transit] Controlled double recording exact start_walk / cancel_walk calls."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        start_walk_return: Any = None,
        active_by_char: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self._enabled = enabled
        self._start_walk_return = start_walk_return
        self.active_by_char: dict[str, dict[str, Any]] = dict(active_by_char or {})
        self.start_calls: list[dict[str, Any]] = []
        self.cancel_calls: list[dict[str, Any]] = []
        self.invalidate_calls: list[dict[str, Any]] = []
        self.direct_arrivals: list[Any] = []

    def is_enabled(self) -> bool:
        return self._enabled

    def invalidate_pending_walks(self, character_id: str, *, reason: str = "stay_in_room") -> int:
        self.invalidate_calls.append({"character_id": character_id, "reason": reason})
        return len(self.invalidate_calls)

    def get_transit(self, character_id: str) -> dict[str, Any] | None:
        return self.active_by_char.get(character_id)

    async def start_walk(
        self,
        character_id: str,
        from_room_id: str,
        to_room_id: str,
        **kwargs: Any,
    ) -> Any:
        self.start_calls.append(
            {
                "character_id": character_id,
                "from_room_id": from_room_id,
                "to_room_id": to_room_id,
                **kwargs,
            }
        )
        if callable(self._start_walk_return):
            return self._start_walk_return(character_id, from_room_id, to_room_id, kwargs)
        return self._start_walk_return

    async def cancel_walk(
        self,
        character_id: str,
        *,
        reason: str = "cancelled",
        expected_walk_id: str | None = None,
        broadcast: bool = True,
    ) -> dict[str, Any] | None:
        self.cancel_calls.append(
            {
                "character_id": character_id,
                "reason": reason,
                "expected_walk_id": expected_walk_id,
                "broadcast": broadcast,
            }
        )
        return self.active_by_char.pop(character_id, None)

    async def emit_direct_arrival(self, evt: Any) -> None:
        self.direct_arrivals.append(evt)


class _LegacyNarrowTransitStub:
    """[STUB: Transit] Legacy stub whose cancel_walk only accepts (character_id)."""

    def __init__(self, active_by_char: dict[str, dict[str, Any]]) -> None:
        self.active_by_char = dict(active_by_char)
        self.cancelled_ids: list[str] = []
        self.start_calls: list[tuple[str, str, str]] = []

    def is_enabled(self) -> bool:
        return True

    def get_transit(self, character_id: str) -> dict[str, Any] | None:
        return self.active_by_char.get(character_id)

    async def start_walk(self, cid: str, from_r: str, to_r: str, **_kw: Any) -> Any:
        self.start_calls.append((cid, from_r, to_r))
        return None

    async def cancel_walk(self, character_id: str) -> None:
        self.cancelled_ids.append(character_id)
        self.active_by_char.pop(character_id, None)


# ===========================================================================
# 1. P0-01 Callers Anti-Teleport on Superseded start_walk
# ===========================================================================


@pytest.mark.asyncio
async def test_p0_01_schedule_service_superseded_skips_db_teleport_and_moved_broadcast(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        superseded_marker = {
            "superseded": True,
            "skipped": True,
            "reason": "superseded_by_newer_request",
            "character_id": "char_a",
        }
        transit = _ControlledTransitDouble(start_walk_return=superseded_marker)
        svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)

        arrived_cb_calls: list[Any] = []
        sync_diff = {
            "old_room_id": "home_char_a_bedroom",
            "new_room_id": "cafe_window",
            "room_changed": True,
            "deferred_walk": True,
            "new_activity_text": "去咖啡馆看书",
            "new_sleep_state": "awake",
            "activity_basis": "planned",
        }
        res = await svc._dispatch_sync_move_or_walk(
            "char_a",
            sync_diff,
            source="minute_sync",
            on_arrived=lambda evt: arrived_cb_calls.append(evt),
        )

        assert res is None
        assert sync_diff.get("walk_superseded") is True
        row = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert row is not None and row["room_id"] == "home_char_a_bedroom"
        assert ws_hub.by_type("character.moved") == []
        assert arrived_cb_calls == []
        assert transit.direct_arrivals == []

        # Negative control: genuine None (walk declined/disabled) DOES execute fallback DB move + broadcast.
        declined_transit = _ControlledTransitDouble(start_walk_return=None)
        sync_diff_ctrl = {
            "old_room_id": "home_char_a_bedroom",
            "new_room_id": "cafe_window",
            "room_changed": True,
            "deferred_walk": True,
            "new_activity_text": "去咖啡馆看书",
            "new_sleep_state": "awake",
            "activity_basis": "planned",
        }
        res_ctrl = await svc._dispatch_sync_move_or_walk(
            "char_a",
            sync_diff_ctrl,
            source="minute_sync",
            transit_service_override=declined_transit,
        )
        assert res_ctrl is None
        row_after = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert row_after is not None and row_after["room_id"] == "cafe_window"
        assert len(ws_hub.by_type("character.moved")) == 1
        assert len(declined_transit.direct_arrivals) == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p0_01_background_life_superseded_skips_db_teleport_walking_and_moved(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        now_dt = datetime(2026, 6, 15, 14, 10, tzinfo=TZ)
        today_str = now_dt.strftime("%Y-%m-%d")
        await _seed_schedule_slot(db, "char_a", today_str, 14, "cafe_window", "去咖啡馆看书")
        await _seed_schedule_slot(db, "char_b", today_str, 14, "home_char_b_bedroom", "继续画画")
        await _seed_schedule_slot(db, "char_c", today_str, 14, "home_kitchen", "继续泡茶")

        transit = _ControlledTransitDouble(
            start_walk_return={
                "superseded": True,
                "skipped": True,
                "reason": "world_changed",
                "character_id": "char_a",
            }
        )
        sched_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)
        bg = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=sched_svc,
            ws_hub=ws_hub,
            transit_service=transit,
        )

        result = await bg.run_minute_sync_tick(now=now_dt)
        row = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert row is not None and row["room_id"] == "home_char_a_bedroom"
        assert ws_hub.by_type("character.moved") == []
        assert result.get("walking_characters") == []
        assert len(transit.start_calls) == 1
    finally:
        await db.close()


def test_p0_01_api_schedule_invite_superseded_skips_db_teleport_and_hides_marker(
    tmp_path: Path,
) -> None:
    settings = Settings(
        data_dir=tmp_path / "api_p0_01",
        admin_password=TEST_PASSWORD,
        system_timezone="Asia/Shanghai",
        walk_seconds_per_hop=0.1,
    )
    ws_hub = _RecordingWSHub()
    winner_transit = {
        "walk_id": "walk_winner_99",
        "character_id": "char_a",
        "from_room_id": "home_char_a_bedroom",
        "to_room_id": "home_living",
        "phase": "walking",
    }
    transit = _ControlledTransitDouble(
        start_walk_return={
            "superseded": True,
            "skipped": True,
            "reason": "superseded_by_newer_request",
            "character_id": "char_a",
        },
        active_by_char={"char_a": winner_transit},
    )

    db_holder: dict[str, Database] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.ensure_data_dirs()
        db = Database(settings.db_path)
        await db.connect()
        await run_migrations(db)
        now_iso = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO characters (
              id, name, short_bio, persona_text, default_routine_json,
              sort_order, enabled, created_at, updated_at
            ) VALUES ('char_a', '林晚', '', '', '{}', 0, 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await db.execute_write(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              sleep_state, input_epoch, mood_updated_at, updated_at
            ) VALUES ('char_a', 'home_char_a_bedroom', '在卧室看书', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await db.set_config("user_room_id", "home_living")
        secrets = SecretManager(settings.secret_path)
        sched_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)
        app.state.container = AppContainer(
            settings=settings,
            db=db,
            secrets=secrets,
            ws_hub=ws_hub,
            schedule_service=sched_svc,
            transit_service=transit,
        )
        db_holder["db"] = db
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def _handle_err(_req: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(schedule_api.router)
    app.dependency_overrides[schedule_api.require_auth] = lambda: None

    now_local = datetime.now(TZ)
    with TestClient(app) as client:
        resp = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_a",
                "date": now_local.strftime("%Y-%m-%d"),
                "hour": now_local.hour,
                "room_id": "cafe_window",
                "activity": "一起喝咖啡",
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        # Response transit must reflect authoritative active transit, NEVER the superseded marker.
        assert body["transit"] == winner_transit
        assert not body["transit"].get("superseded")
        assert ws_hub.by_type("character.moved") == []

    # Verify DB room was NOT teleported to cafe_window (persisted on disk).
    import sqlite3

    with sqlite3.connect(settings.db_path) as raw_conn:
        room_val = raw_conn.execute(
            "SELECT room_id FROM character_states WHERE character_id = 'char_a'"
        ).fetchone()[0]
    assert room_val == "home_char_a_bedroom"


# ===========================================================================
# 2. P1-01 Dressing Phase Return-to-Origin & Third-Room Reroute
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_01_schedule_service_dressing_return_to_origin_and_third_room_reroute(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        # Case A: Returning to origin room while dressing -> cancel cleanly, ZERO start_walk calls.
        dressing_transit = {
            "walk_id": "walk_dress_origin",
            "character_id": "char_a",
            "from_room_id": "home_char_a_bedroom",
            "to_room_id": "cafe_window",
            "phase": "dressing",
        }
        transit = _ControlledTransitDouble(active_by_char={"char_a": dict(dressing_transit)})
        svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)

        sync_diff_origin = {
            "old_room_id": "home_char_a_bedroom",
            "new_room_id": "home_char_a_bedroom",
            "room_changed": False,
            "deferred_walk": False,
            "new_activity_text": "留在卧室看书",
            "new_sleep_state": "awake",
            "activity_basis": "planned",
        }
        res_origin = await svc._dispatch_sync_move_or_walk("char_a", sync_diff_origin, source="manual")
        assert res_origin is None
        assert transit.start_calls == []
        assert len(transit.cancel_calls) == 1
        assert transit.cancel_calls[0]["reason"] == "returned_to_origin_while_dressing"
        assert transit.cancel_calls[0]["expected_walk_id"] == "walk_dress_origin"

        # Case A2: Backward compatibility with narrow cancel_walk(cid) stub.
        legacy_stub = _LegacyNarrowTransitStub({"char_a": dict(dressing_transit)})
        res_legacy = await svc._dispatch_sync_move_or_walk(
            "char_a",
            sync_diff_origin,
            source="manual",
            transit_service_override=legacy_stub,
        )
        assert res_legacy is None
        assert legacy_stub.start_calls == []
        assert legacy_stub.cancelled_ids == ["char_a"]

        # Case B: Rerouting to a third room while dressing -> start_walk uses from_room_id (NOT to_room_id!).
        reroute_result = {
            "walk_id": "walk_rerouted_3rd",
            "character_id": "char_a",
            "from_room_id": "home_char_a_bedroom",
            "to_room_id": "home_living",
            "phase": "dressing",
        }
        transit_3rd = _ControlledTransitDouble(
            active_by_char={"char_a": dict(dressing_transit)},
            start_walk_return=reroute_result,
        )
        sync_diff_3rd = {
            "old_room_id": "home_char_a_bedroom",
            "new_room_id": "home_living",
            "room_changed": False,
            "deferred_walk": False,
            "new_activity_text": "去客厅喝茶",
            "new_sleep_state": "awake",
            "activity_basis": "planned",
        }
        res_3rd = await svc._dispatch_sync_move_or_walk(
            "char_a",
            sync_diff_3rd,
            source="manual",
            transit_service_override=transit_3rd,
        )
        assert res_3rd == reroute_result
        assert len(transit_3rd.start_calls) == 1
        assert transit_3rd.start_calls[0]["from_room_id"] == "home_char_a_bedroom"
        assert transit_3rd.start_calls[0]["to_room_id"] == "home_living"
        assert transit_3rd.cancel_calls == []

        # Case C: Reroute returns superseded -> must NOT fall through and cancel the superseding walk.
        transit_sup = _ControlledTransitDouble(
            active_by_char={"char_a": dict(dressing_transit)},
            start_walk_return={
                "superseded": True,
                "skipped": True,
                "reason": "superseded_by_newer_request",
                "character_id": "char_a",
            },
        )
        res_sup = await svc._dispatch_sync_move_or_walk(
            "char_a",
            sync_diff_3rd,
            source="manual",
            transit_service_override=transit_sup,
        )
        assert res_sup is None
        assert transit_sup.cancel_calls == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p1_01_background_life_dressing_return_to_origin_and_third_room_reroute(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        now_dt = datetime(2026, 6, 15, 15, 5, tzinfo=TZ)
        today_str = now_dt.strftime("%Y-%m-%d")
        # char_a is in home_char_a_bedroom with a dressing transit to cafe_window; active slot returns to origin.
        await _seed_schedule_slot(db, "char_a", today_str, 15, "home_char_a_bedroom", "留在卧室")
        # char_b is in home_char_b_bedroom with a dressing transit to cafe_window; active slot changes to home_living.
        await _seed_schedule_slot(db, "char_b", today_str, 15, "home_living", "去客厅看书")
        await _seed_schedule_slot(db, "char_c", today_str, 15, "home_kitchen", "继续泡茶")

        transit = _ControlledTransitDouble(
            active_by_char={
                "char_a": {
                    "walk_id": "walk_bg_a",
                    "character_id": "char_a",
                    "from_room_id": "home_char_a_bedroom",
                    "to_room_id": "cafe_window",
                    "phase": "dressing",
                },
                "char_b": {
                    "walk_id": "walk_bg_b",
                    "character_id": "char_b",
                    "from_room_id": "home_char_b_bedroom",
                    "to_room_id": "cafe_window",
                    "phase": "dressing",
                },
            },
            start_walk_return=lambda cid, f, t, _kw: {
                "walk_id": f"walk_new_{cid}",
                "character_id": cid,
                "from_room_id": f,
                "to_room_id": t,
                "phase": "dressing",
            },
        )
        sched_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)
        bg = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=sched_svc,
            ws_hub=ws_hub,
            transit_service=transit,
        )

        await bg.run_minute_sync_tick(now=now_dt)

        # char_a cancelled cleanly without any start_walk from cafe_window!
        a_starts = [c for c in transit.start_calls if c["character_id"] == "char_a"]
        assert a_starts == []
        a_cancels = [c for c in transit.cancel_calls if c["character_id"] == "char_a"]
        assert len(a_cancels) == 1
        assert a_cancels[0]["reason"] == "returned_to_origin_while_dressing"
        assert a_cancels[0]["expected_walk_id"] == "walk_bg_a"

        # char_b rerouted from home_char_b_bedroom (NOT cafe_window) to home_living!
        b_starts = [c for c in transit.start_calls if c["character_id"] == "char_b"]
        assert len(b_starts) == 1
        assert b_starts[0]["from_room_id"] == "home_char_b_bedroom"
        assert b_starts[0]["to_room_id"] == "home_living"
    finally:
        await db.close()


def test_p1_01_api_schedule_invite_dressing_return_to_origin_cancels_cleanly(
    tmp_path: Path,
) -> None:
    settings = Settings(
        data_dir=tmp_path / "api_p1_01",
        admin_password=TEST_PASSWORD,
        system_timezone="Asia/Shanghai",
        walk_seconds_per_hop=0.1,
    )
    ws_hub = _RecordingWSHub()
    transit = _ControlledTransitDouble(
        active_by_char={
            "char_a": {
                "walk_id": "walk_api_dress_1",
                "character_id": "char_a",
                "from_room_id": "home_char_a_bedroom",
                "to_room_id": "cafe_window",
                "phase": "dressing",
            }
        }
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.ensure_data_dirs()
        db = Database(settings.db_path)
        await db.connect()
        await run_migrations(db)
        now_iso = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO characters (
              id, name, short_bio, persona_text, default_routine_json,
              sort_order, enabled, created_at, updated_at
            ) VALUES ('char_a', '林晚', '', '', '{}', 0, 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await db.execute_write(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              sleep_state, input_epoch, mood_updated_at, updated_at
            ) VALUES ('char_a', 'home_char_a_bedroom', '在卧室看书', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await db.set_config("user_room_id", "home_char_a_bedroom")
        secrets = SecretManager(settings.secret_path)
        sched_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)
        app.state.container = AppContainer(
            settings=settings,
            db=db,
            secrets=secrets,
            ws_hub=ws_hub,
            schedule_service=sched_svc,
            transit_service=transit,
        )
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def _handle_err(_req: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(schedule_api.router)
    app.dependency_overrides[schedule_api.require_auth] = lambda: None

    now_local = datetime.now(TZ)
    with TestClient(app) as client:
        resp = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_a",
                "date": now_local.strftime("%Y-%m-%d"),
                "hour": now_local.hour,
                "room_id": "home_char_a_bedroom",
                "activity": "一起在卧室聊会儿天",
            },
        )
        assert resp.status_code == 200, resp.text
        assert transit.start_calls == []
        assert len(transit.cancel_calls) == 1
        assert transit.cancel_calls[0]["reason"] == "returned_to_origin_while_dressing"
        assert transit.cancel_calls[0]["expected_walk_id"] == "walk_api_dress_1"


# ===========================================================================
# 3. P1-05C / Codex T17: Follow-up Relay Replies Included in Wardrobe Extraction
# ===========================================================================


@pytest.mark.asyncio
async def test_t17_followup_relay_outfit_change_reaches_wardrobe_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        user_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_b"],
            content="大家晚上好呀，聊聊天吧",
        )
        msg_a1 = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="晚上好！今天过得挺轻松的。",
        )
        msg_b_fu = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            room_id=None,
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="等等，我刚才画画不小心弄松了扣子，衣服有点衣衫不整。",
        )
        msg_a_fu = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="我顺手把针织外套穿好了。",
        )

        wardrobe_calls: list[dict[str, Any]] = []

        class _SpyWardrobeService:
            async def process_chat_outfit_turn(self, **kwargs: Any) -> None:
                wardrobe_calls.append(kwargs)

        decision_calls: list[dict[str, Any]] = []

        class _StubDecisionClient:
            async def has_active_decision_route(self, _route: str = "decision_default") -> bool:
                return True

            async def decide(self, **_kwargs: Any) -> Any:
                return None

        from app.chat import turn_orchestrator as to_mod

        async def _spy_eval_decisions(_client: Any, **kwargs: Any) -> Any:
            decision_calls.append(kwargs)
            return None

        monkeypatch.setattr(to_mod, "evaluate_post_turn_decisions", _spy_eval_decisions)

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=None,
            prompt_composer=None,  # type: ignore[arg-type]
            timeline_service=timeline,
            ws_hub=ws_hub,
            wardrobe_service=_SpyWardrobeService(),
            decision_client=_StubDecisionClient(),
        )

        initial_outcomes = [
            {
                "character_id": "char_a",
                "character_name": "林晚",
                "is_followup": False,
                "aborted": False,
                "silent": False,
                "content": msg_a1["content"],
                "saved_msg": msg_a1,
                "expected_epoch": 1,
                "trigger_message_id": int(user_msg["id"]),
                "user_text": user_msg["content"],
                "user_attachments": [],
            }
        ]
        followup_outcomes = [
            {
                "character_id": "char_b",
                "character_name": "苏禾",
                "is_followup": True,
                "aborted": False,
                "silent": False,
                "content": msg_b_fu["content"],
                "saved_msg": msg_b_fu,
                "expected_epoch": 1,
                "trigger_message_id": int(user_msg["id"]),
                "user_text": user_msg["content"],
                "user_attachments": [],
            },
            {
                "character_id": "char_a",
                "character_name": "林晚",
                "is_followup": True,
                "aborted": False,
                "silent": False,
                "content": msg_a_fu["content"],
                "saved_msg": msg_a_fu,
                "expected_epoch": 1,
                "trigger_message_id": int(user_msg["id"]),
                "user_text": user_msg["content"],
                "user_attachments": [],
            },
        ]

        orch._schedule_room_post_turn_bundle(
            room_key="phone:group",
            room_char_ids=["char_a", "char_b"],
            outcomes=initial_outcomes,
            followup_outcomes=followup_outcomes,
            user_text_override=user_msg["content"],
            channel="phone",
            allow_auto_image=False,
        )
        await orch.flush_post_turn_tasks(timeout=5.0)

        # Gate 0 inside post-turn bundle must detect the follow-up outfit cue even when initial reply had none!
        assert len(decision_calls) == 1
        assert decision_calls[0]["check_wardrobe_text"] is True

        # Wardrobe extractor must receive all 3 replies (initial + both follow-ups) in exact speaking order!
        assert len(wardrobe_calls) == 1
        items = wardrobe_calls[0]["reply_items"]
        assert [(it["character_id"], it["content"]) for it in items] == [
            ("char_a", msg_a1["content"]),
            ("char_b", msg_b_fu["content"]),
            ("char_a", msg_a_fu["content"]),
        ]
    finally:
        await db.close()


# ===========================================================================
# 4. P1-06 / Codex T15: Same-Turn Chat <move> + Outfit Signal Ordering
# ===========================================================================


class _StubPromptComposer:
    """[STUB: PromptComposer] Minimal prompt stub for real TurnOrchestrator turn execution."""

    async def build(self, **_kwargs: Any) -> ComposedPrompt:
        return ComposedPrompt(
            system_prompt="stub system",
            messages=[{"role": "user", "content": "来客厅吧"}],
            manifest={"should_curate": False, "recalled_memory_ids": []},
        )


class _ScriptedStreamLLM:
    """[STUB: LLM] Yields scripted delta chunks per character."""

    def __init__(self, script_by_char: dict[str, list[str]]) -> None:
        self._script_by_char = script_by_char

    async def stream_chat(self, *, character_id: str, **_kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        chunks = list(self._script_by_char.get(character_id) or ["好的。"])

        async def _gen() -> AsyncIterator[dict[str, Any]]:
            for idx, text in enumerate(chunks):
                yield {
                    "type": "content_delta",
                    "delta": text,
                    "trace_id": f"trace_{character_id}_{idx}",
                }
            yield {"type": "done", "trace_id": f"trace_{character_id}_done"}

        return _gen()


@pytest.mark.asyncio
async def test_t15_same_turn_disheveled_and_move_triggers_dressing_phase(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _init_world(
        tmp_path,
        walk_seconds_per_hop=0.25,
        dress_tidy_seconds=0.45,
        dress_change_seconds=0.55,
    )
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.25,
        dress_tidy_seconds=0.45,
        dress_change_seconds=0.55,
    )
    try:
        # Initial DB outfit is completely clean outdoor wear.
        await _seed_clean_outdoor_outfit(db, "char_a", state_note="")
        now_local = datetime.now(TZ)
        await _seed_schedule_slot(
            db,
            "char_a",
            now_local.strftime("%Y-%m-%d"),
            now_local.hour,
            "home_char_a_bedroom",
            "在卧室看书",
        )

        sched_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)
        timeline = TimelineService(db, settings)
        llm = _ScriptedStreamLLM(
            {
                "char_a": [
                    "呀，刚才起太急扣子松开了衣衫不整，我收拾一下马上来客厅！",
                    '<move room="home_living" />',
                ]
            }
        )
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=llm,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            schedule_service=sched_svc,
            ws_hub=ws_hub,
            transit_service=transit,
        )

        events: list[dict[str, Any]] = []
        async for evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="来客厅陪我坐会儿吧",
        ):
            events.append(evt)
        await orch.wait_active_runs("phone:dm:char_a", timeout=5.0)
        await orch.flush_post_turn_tasks(timeout=5.0)

        # 1. Outfit signal was persisted BEFORE start_walk evaluated departure neatness.
        outfit_events = ws_hub.by_type("outfit.updated")
        assert any(
            e.get("character_id") == "char_a" and e.get("signal") == "disheveled"
            for e in outfit_events
        )

        # 2. Real CharacterTransitService.start_walk saw the fresh disheveled state and entered `dressing`!
        walking_evts = ws_hub.by_type("character.walking")
        assert len(walking_evts) >= 1
        first_walk = walking_evts[0]
        assert first_walk["character_id"] == "char_a"
        assert first_walk["from_room_id"] == "home_char_a_bedroom"
        assert first_walk["to_room_id"] == "home_living"
        assert first_walk["phase"] == "dressing"
        assert first_walk["dress_duration_ms"] > 0
        assert first_walk["dress_reason"] == "disheveled"
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_t15_reverse_same_turn_tidied_and_move_skips_redundant_dressing(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _init_world(
        tmp_path,
        walk_seconds_per_hop=0.25,
        dress_tidy_seconds=0.45,
        dress_change_seconds=0.55,
    )
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.25,
        dress_tidy_seconds=0.45,
        dress_change_seconds=0.55,
    )
    try:
        # Initial DB outfit is disheveled from a previous turn.
        await _seed_clean_outdoor_outfit(db, "char_a", state_note="扣子松开，衣衫不整")
        now_local = datetime.now(TZ)
        await _seed_schedule_slot(
            db,
            "char_a",
            now_local.strftime("%Y-%m-%d"),
            now_local.hour,
            "home_char_a_bedroom",
            "在卧室看书",
        )

        sched_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)
        timeline = TimelineService(db, settings)
        llm = _ScriptedStreamLLM(
            {
                "char_a": [
                    "我已经把衣服整理好扣子也扣好了，这就去客厅！",
                    '<move room="home_living" />',
                ]
            }
        )
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=llm,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            schedule_service=sched_svc,
            ws_hub=ws_hub,
            transit_service=transit,
        )

        async for _evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="收拾好了就来客厅吧",
        ):
            pass
        await orch.wait_active_runs("phone:dm:char_a", timeout=5.0)
        await orch.flush_post_turn_tasks(timeout=5.0)

        # 1. Resolved signal cleared state_note BEFORE start_walk.
        cur_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert cur_outfit is not None
        assert cur_outfit["state_note"] == ""

        # 2. Real start_walk immediately started in walking phase with NO redundant dressing phase!
        walking_evts = ws_hub.by_type("character.walking")
        assert len(walking_evts) >= 1
        assert walking_evts[0]["phase"] == "walking"
        assert walking_evts[0]["dress_duration_ms"] == 0
        assert walking_evts[0].get("dress_reason") in (None, "")
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_t15_signal_exception_is_non_blocking_for_immediate_move(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        now_local = datetime.now(TZ)
        await _seed_schedule_slot(
            db,
            "char_a",
            now_local.strftime("%Y-%m-%d"),
            now_local.hour,
            "home_char_a_bedroom",
            "在卧室看书",
        )

        async def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("synthetic signal boom")

        monkeypatch.setattr(wardrobe_neatness, "apply_chat_reply_outfit_signal", _boom)

        transit = _ControlledTransitDouble(
            start_walk_return={
                "walk_id": "walk_after_boom",
                "character_id": "char_a",
                "from_room_id": "home_char_a_bedroom",
                "to_room_id": "home_living",
                "phase": "walking",
            }
        )
        sched_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)
        timeline = TimelineService(db, settings)
        llm = _ScriptedStreamLLM(
            {"char_a": ['衣服弄皱了不过我这就过来！<move room="home_living" />']}
        )
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=llm,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            schedule_service=sched_svc,
            ws_hub=ws_hub,
            transit_service=transit,
        )

        async for _evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="快来客厅",
        ):
            pass
        await orch.wait_active_runs("phone:dm:char_a", timeout=5.0)
        await orch.flush_post_turn_tasks(timeout=5.0)

        assert len(transit.start_calls) == 1
        assert transit.start_calls[0]["to_room_id"] == "home_living"
    finally:
        await db.close()


# ===========================================================================
# 5. P2-02 Backend: Active Generation Snapshot (`stage` + `pending_target_ids`)
# ===========================================================================


@dataclass
class _StubCharProfile:
    id: str
    name: str
    aliases: list[str] = field(default_factory=list)


@pytest.mark.asyncio
async def test_p2_02_active_generation_snapshot_tracks_selecting_queued_streaming_relay_and_idle(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        await db.set_config("multi_char_reply_mode", "serial")
        await db.set_config("phone_debounce_enabled", False)

        # Deterministic barriers to observe every exact snapshot stage without timing guesses.
        selecting_entered = asyncio.Event()
        release_selecting = asyncio.Event()

        char_a_streaming = asyncio.Event()
        release_char_a = asyncio.Event()

        char_b_streaming = asyncio.Event()
        release_char_b = asyncio.Event()

        relay_entered = asyncio.Event()
        release_relay = asyncio.Event()

        char_c_streaming = asyncio.Event()
        release_char_c = asyncio.Event()

        class _BarrierAirCoordinator:
            def __init__(self) -> None:
                self._relay_hop = 0

            def reset_bot_chain(self, _room_key: str) -> None:
                self._relay_hop = 0

            async def decide_speakers(self, **_kwargs: Any) -> AirDecision:
                selecting_entered.set()
                await release_selecting.wait()
                return AirDecision(
                    targets=["char_a", "char_b"],
                    level="explicit",
                    reason="test_multi",
                    followup=True,
                )

            async def build_shared_blackboard(self, _room_key: str, _targets: list[str]) -> Any:
                return None

            async def load_relay_config(self) -> dict[str, Any]:
                return {
                    "max_bot_chain": 2,
                    "allow_banter": False,
                    "per_char_cap": 1,
                    "followup_mode": "judge",
                }

            async def resolve_profiles(self, char_ids: list[str], **_kw: Any) -> list[_StubCharProfile]:
                return [_StubCharProfile(id=cid, name=cid) for cid in char_ids]

            async def has_followup_judge_route(self) -> bool:
                return True

            async def collect_initial_followup_queue(self, **_kw: Any) -> list[str]:
                return []

            def get_cached_blackboard(self, _room_key: str) -> Any:
                return None

            async def decide_followup_speaker(self, **_kwargs: Any) -> FollowupDecision:
                self._relay_hop += 1
                if self._relay_hop == 1:
                    relay_entered.set()
                    await release_relay.wait()
                    return FollowupDecision(
                        next_char_id="char_c",
                        style="chime_in",
                        path="judge",
                        reason="test_relay_pick",
                        latency_ms=1,
                    )
                return FollowupDecision(
                    next_char_id=None,
                    style="chime_in",
                    path="judge",
                    reason="done",
                    latency_ms=1,
                )

        class _BarrierStreamLLM:
            async def stream_chat(self, *, character_id: str, **_kwargs: Any) -> AsyncIterator[dict[str, Any]]:
                async def _gen() -> AsyncIterator[dict[str, Any]]:
                    yield {"type": "content_delta", "delta": f"{character_id}_前半段"}
                    if character_id == "char_a":
                        char_a_streaming.set()
                        await release_char_a.wait()
                    elif character_id == "char_b":
                        char_b_streaming.set()
                        await release_char_b.wait()
                    elif character_id == "char_c":
                        char_c_streaming.set()
                        await release_char_c.wait()
                    yield {"type": "content_delta", "delta": "_后半段"}
                    yield {"type": "done", "trace_id": f"tr_{character_id}"}

                return _gen()

        timeline = TimelineService(db, settings)
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_BarrierStreamLLM(),
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            air_coordinator=_BarrierAirCoordinator(),
            ws_hub=ws_hub,
        )

        room_key = "phone:group"
        # 0. Idle snapshot keeps exact backward-compatible schema.
        assert orch.get_active_generation(room_key) == {
            "active": False,
            "room_key": room_key,
            "run_id": None,
            "drafts": [],
        }

        run, queue = await orch.start_send_turn(
            channel="phone",
            room_key=room_key,
            room_id=None,
            visible_char_ids=["char_a", "char_b", "char_c"],
            content="大家晚上一起聊聊呀",
        )

        # 1. Selecting stage (before air_decision returns)
        await asyncio.wait_for(selecting_entered.wait(), timeout=3.0)
        snap_selecting = orch.get_active_generation(room_key)
        assert snap_selecting["active"] is True
        assert snap_selecting["run_id"] == run.run_id
        assert snap_selecting["stage"] == "selecting"
        assert snap_selecting["pending_target_ids"] == []
        assert snap_selecting["drafts"] == []

        # 2. char_a streaming, char_b still queued in pending_target_ids (zero duplication!)
        release_selecting.set()
        await asyncio.wait_for(char_a_streaming.wait(), timeout=3.0)
        snap_a = orch.get_active_generation(room_key)
        assert snap_a["active"] is True
        assert snap_a["stage"] == "streaming"
        assert [d["character_id"] for d in snap_a["drafts"]] == ["char_a"]
        assert snap_a["pending_target_ids"] == ["char_b"]

        # 3. char_b streaming, pending_target_ids now empty
        release_char_a.set()
        await asyncio.wait_for(char_b_streaming.wait(), timeout=3.0)
        snap_b = orch.get_active_generation(room_key)
        assert snap_b["active"] is True
        assert snap_b["stage"] == "streaming"
        assert [d["character_id"] for d in snap_b["drafts"]] == ["char_b"]
        assert snap_b["pending_target_ids"] == []

        # 4. Follow-up relay decision stage (no streaming drafts, stage == relay_deciding)
        release_char_b.set()
        await asyncio.wait_for(relay_entered.wait(), timeout=3.0)
        snap_relay = orch.get_active_generation(room_key)
        assert snap_relay["active"] is True
        assert snap_relay["stage"] == "relay_deciding"
        assert snap_relay["drafts"] == []
        assert snap_relay["pending_target_ids"] == []

        # 5. Follow-up char_c streaming
        release_relay.set()
        await asyncio.wait_for(char_c_streaming.wait(), timeout=3.0)
        snap_c = orch.get_active_generation(room_key)
        assert snap_c["active"] is True
        assert snap_c["stage"] == "streaming"
        assert [d["character_id"] for d in snap_c["drafts"]] == ["char_c"]
        assert snap_c["drafts"][0]["is_followup"] is True
        assert snap_c["pending_target_ids"] == []

        # 6. Complete run -> back to exact idle snapshot
        release_char_c.set()
        await orch.wait_active_runs(room_key, timeout=5.0)
        # Drain queue cleanly
        while not queue.empty():
            queue.get_nowait()
        assert orch.get_active_generation(room_key) == {
            "active": False,
            "room_key": room_key,
            "run_id": None,
            "drafts": [],
        }
    finally:
        await db.close()


# ===========================================================================
# 6. P2-03: `dressing` Phase Character Remains Physically in Origin Room
# ===========================================================================


@pytest.mark.asyncio
async def test_p2_03_dressing_phase_character_stays_in_origin_room(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        # Place both char_a and char_b in home_living (user's current room).
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living' WHERE character_id IN ('char_a', 'char_b')"
        )
        await db.set_config("user_room_id", "home_living")

        transit = _ControlledTransitDouble(
            active_by_char={
                "char_a": {
                    "walk_id": "w_dress",
                    "character_id": "char_a",
                    "from_room_id": "home_living",
                    "to_room_id": "cafe_window",
                    "phase": "dressing",
                },
                "char_b": {
                    "walk_id": "w_walk",
                    "character_id": "char_b",
                    "from_room_id": "home_living",
                    "to_room_id": "cafe_window",
                    "phase": "walking",
                },
            }
        )
        timeline = TimelineService(db, settings)
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=None,
            prompt_composer=None,  # type: ignore[arg-type]
            timeline_service=timeline,
            ws_hub=ws_hub,
            transit_service=transit,
        )

        # 1. resolve_in_person_room_char_ids includes dressing char_a and excludes walking char_b.
        discovered = await orch.resolve_in_person_room_char_ids(
            room_id="home_living",
            room_key="room:home_living",
            requested_char_ids=[],
        )
        assert "char_a" in discovered
        assert "char_b" not in discovered

        # 2. assert_phone_allowed blocks phone DM to dressing char_a (still physically in user's room),
        #    while allowing phone DM to walking char_b (already departed).
        with pytest.raises(AppError) as exc_info:
            await orch.assert_phone_allowed("phone", ["char_a"])
        assert exc_info.value.code == "ERR_CHARACTER_IN_SAME_ROOM"

        # Walking char_b is already en route -> phone DM allowed.
        await orch.assert_phone_allowed("phone", ["char_b"])

        # 3. wake_in_person_room discovers dressing char_a as present in home_living (and skips walking char_b).
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id IN ('char_a', 'char_b')"
        )
        wake_res = await orch.wake_in_person_room(room_id="home_living")
        assert wake_res["woken_character_ids"] == ["char_a"]
        assert "char_b" not in wake_res["woken_character_ids"]
    finally:
        await db.close()


# ===========================================================================
# 7. Codex R2: P1-09C Log Sanitization, P2-02 Multi-Hop `relay_deciding`, T27
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_09_turn_orchestrator_wardrobe_error_logs_omit_raw_exception_text(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[P1-09 C] Post-turn wardrobe failure logs emit err_type only — NEVER raw exception text."""
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        user_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="换件外套吧",
        )
        reply_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="好的，我换件外套。",
        )

        secret_marker = "SYNTHETIC_SECRET_MARKER_WARDROBE_9911"

        class _ExplodingWardrobeService:
            async def process_chat_outfit_turn(self, **_kwargs: Any) -> None:
                raise RuntimeError(f"upstream failed with raw content: {secret_marker}")

        from app.chat import turn_orchestrator as to_mod

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=None,
            prompt_composer=None,  # type: ignore[arg-type]
            timeline_service=timeline,
            ws_hub=ws_hub,
            wardrobe_service=_ExplodingWardrobeService(),
        )

        with caplog.at_level(logging.DEBUG, logger=to_mod.logger.name):
            orch._schedule_room_wardrobe_turn(
                room_key="phone:dm:char_a",
                room_char_ids=["char_a"],
                outcomes=[
                    {
                        "character_id": "char_a",
                        "character_name": "林晚",
                        "is_followup": False,
                        "aborted": False,
                        "silent": False,
                        "content": reply_msg["content"],
                        "saved_msg": reply_msg,
                        "expected_epoch": 1,
                        "trigger_message_id": int(user_msg["id"]),
                        "user_text": user_msg["content"],
                        "user_attachments": [],
                    }
                ],
            )
            await orch.flush_post_turn_tasks(timeout=5.0)

        messages = [rec.getMessage() for rec in caplog.records]
        assert any("Post-turn room wardrobe task failed" in m and "err_type=RuntimeError" in m for m in messages)
        assert all(secret_marker not in m for m in messages)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p2_02_multi_hop_relay_a_b_c_emits_relay_deciding_sse_events(
    tmp_path: Path,
) -> None:
    """[P2-02 / T34 Backend] Multi-hop A -> B -> C relay emits real-time `relay_deciding` SSE events before every hop."""
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        await db.set_config("multi_char_reply_mode", "serial")
        await db.set_config("phone_debounce_enabled", False)

        class _MultiHopAirCoordinator:
            def __init__(self) -> None:
                self._hop = 0

            def reset_bot_chain(self, _room_key: str) -> None:
                self._hop = 0

            async def decide_speakers(self, **_kwargs: Any) -> AirDecision:
                return AirDecision(
                    targets=["char_a"],
                    level="explicit",
                    reason="test_a_first",
                    followup=False,  # Deliberately False to prove relay_deciding still emits for multi-hop!
                )

            async def build_shared_blackboard(self, _room_key: str, _targets: list[str]) -> Any:
                return None

            async def load_relay_config(self) -> dict[str, Any]:
                return {
                    "max_bot_chain": 2,
                    "allow_banter": False,
                    "per_char_cap": 1,
                    "followup_mode": "judge",
                }

            async def resolve_profiles(self, char_ids: list[str], **_kw: Any) -> list[_StubCharProfile]:
                return [_StubCharProfile(id=cid, name=cid) for cid in char_ids]

            async def has_followup_judge_route(self) -> bool:
                return True

            async def collect_initial_followup_queue(self, **_kw: Any) -> list[str]:
                return []

            def get_cached_blackboard(self, _room_key: str) -> Any:
                return None

            async def decide_followup_speaker(self, **_kwargs: Any) -> FollowupDecision:
                self._hop += 1
                if self._hop == 1:
                    return FollowupDecision(
                        next_char_id="char_b",
                        style="chime_in",
                        path="judge",
                        reason="hop1_b",
                        latency_ms=1,
                    )
                if self._hop == 2:
                    return FollowupDecision(
                        next_char_id="char_c",
                        style="chime_in",
                        path="judge",
                        reason="hop2_c",
                        latency_ms=1,
                    )
                return FollowupDecision(
                    next_char_id=None,
                    style="chime_in",
                    path="judge",
                    reason="stop",
                    latency_ms=1,
                )

        timeline = TimelineService(db, settings)
        llm = _ScriptedStreamLLM(
            {
                "char_a": ["先由我来说两句。"],
                "char_b": ["我接着补充一下！"],
                "char_c": ["那我也附议。"],
            }
        )
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=llm,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            air_coordinator=_MultiHopAirCoordinator(),
            ws_hub=ws_hub,
        )

        room_key = "phone:group"
        run, queue = await orch.start_send_turn(
            channel="phone",
            room_key=room_key,
            room_id=None,
            visible_char_ids=["char_a", "char_b", "char_c"],
            content="大家依次发表下看法吧",
        )
        events: list[dict[str, Any]] = []
        async for evt in orch.iter_run_events(run, queue):
            events.append(evt)
        await orch.wait_active_runs(room_key, timeout=5.0)
        await orch.flush_post_turn_tasks(timeout=5.0)

        lifecycle = [
            (
                e["type"],
                e.get("character_id")
                or (tuple(e.get("targets") or ()) if e["type"] == "air_decision" else e.get("room_key")),
            )
            for e in events
            if e.get("type") in ("air_decision", "character_start", "character_done", "relay_deciding", "done")
        ]
        assert lifecycle == [
            ("air_decision", ("char_a",)),
            ("character_start", "char_a"),
            ("character_done", "char_a"),
            ("relay_deciding", room_key),
            ("character_start", "char_b"),
            ("character_done", "char_b"),
            ("relay_deciding", room_key),
            ("character_start", "char_c"),
            ("character_done", "char_c"),
            ("done", room_key),
        ]

        relay_evts = [e for e in events if e.get("type") == "relay_deciding"]
        assert len(relay_evts) == 2
        for revt in relay_evts:
            assert revt == {
                "type": "relay_deciding",
                "room_key": room_key,
                "run_id": run.run_id,
            }
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t27_same_turn_move_signal_plus_formal_outfit_extraction_finishes_clean_on_arrival(
    tmp_path: Path,
) -> None:
    """[Codex T27] End-to-end: reply disheveled + <move> -> 0ms signal -> start_walk(dressing) ->
    formal process_chat_outfit_turn enriches state_note='衣衫不整，扣子松了' DURING dressing ->
    dressing completion CAS reconciles -> final arrival DB state_note == '' (genuinely tidied!)."""
    settings, db, ws_hub = await _init_world(
        tmp_path,
        walk_seconds_per_hop=0.06,
        dress_tidy_seconds=0.55,
        dress_change_seconds=0.65,
    )
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.06,
        dress_tidy_seconds=0.55,
        dress_change_seconds=0.65,
    )
    try:
        # 1. Start with clean outdoor outfit in bedroom.
        await _seed_clean_outdoor_outfit(db, "char_a", state_note="")
        now_local = datetime.now(TZ)
        await _seed_schedule_slot(
            db,
            "char_a",
            now_local.strftime("%Y-%m-%d"),
            now_local.hour,
            "home_char_a_bedroom",
            "在卧室看书",
        )

        # [STUB: LLM] Formal wardrobe extraction enriches state_note while dressing is in flight.
        class _EnrichWardrobeLLM:
            async def complete(self, **_kwargs: Any) -> LLMResult:
                payload = {
                    "changes": [
                        {
                            "character_id": "char_a",
                            "action": "custom_change",
                            "state_note": "衣衫不整，扣子松了",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
                return LLMResult(
                    content=json.dumps(payload, ensure_ascii=False),
                    thought_content="",
                    raw_reasoning="",
                    trace_id="trace_t27_wardrobe",
                    provider_id="stub_prov",
                    model_id="stub_model",
                )

        real_wardrobe = WardrobeService(
            db=db,
            settings=settings,
            llm_client=_EnrichWardrobeLLM(),
            ws_hub=ws_hub,
        )
        sched_svc = ScheduleService(
            db=db,
            settings=settings,
            llm_client=None,
            ws_hub=ws_hub,
            transit_service=transit,
        )
        timeline = TimelineService(db, settings)
        chat_llm = _ScriptedStreamLLM(
            {
                "char_a": [
                    "呀，刚才起太急扣子松了衣衫不整，我理好就马上来客厅！",
                    '<move room="home_living" />',
                ]
            }
        )
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=chat_llm,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            schedule_service=sched_svc,
            ws_hub=ws_hub,
            wardrobe_service=real_wardrobe,
            transit_service=transit,
        )

        async for _evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="来客厅坐会儿吧",
        ):
            pass
        await orch.wait_active_runs("phone:dm:char_a", timeout=5.0)
        # Flush post-turn wardrobe extraction WHILE dressing (0.55s) is still actively running!
        await orch.flush_post_turn_tasks(timeout=5.0)

        mid_transit = transit.get_transit("char_a")
        assert mid_transit is not None and mid_transit["phase"] == "dressing"
        mid_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert mid_outfit is not None
        assert mid_outfit["state_note"] == "衣衫不整，扣子松了"
        assert mid_outfit["source"] == "chat_change"

        # Wait for real dressing completion + walk arrival to home_living.
        deadline = time.monotonic() + 3.0
        while transit.get_transit("char_a") is not None:
            if time.monotonic() >= deadline:
                raise AssertionError("char_a did not finish dressing + walking within 3.0s")
            await asyncio.sleep(0.02)

        # Final persisted room AND outfit MUST both be clean/arrived!
        state_row = await db.fetchone(
            "SELECT room_id FROM character_states WHERE character_id = 'char_a'"
        )
        assert state_row is not None and state_row["room_id"] == "home_living"

        final_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert final_outfit is not None
        assert final_outfit["state_note"] == ""

        from_geo = await transit._load_room_geo("home_living")
        to_geo = await transit._load_room_geo("cafe_window")
        recheck = await wardrobe_neatness.evaluate_departure_neatness(
            db,
            "char_a",
            from_geo,
            to_geo,
            tidy_seconds=10.0,
            change_seconds=18.0,
        )
        assert recheck.needs_dressing is False
    finally:
        await transit.stop()
        await db.close()


# ===========================================================================
# 8. Codex R3: T37, T41, T42, T46
# ===========================================================================


@pytest.mark.asyncio
async def test_t37_schedule_service_stay_in_room_invalidates_unregistered_pending_walk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[Codex T37] Stay-in-room dispatch via ScheduleService invalidates lock-free walk evaluation
    even when `_active` holds no registered transit yet."""
    settings, db, ws_hub = await _init_world(
        tmp_path,
        walk_seconds_per_hop=0.1,
        dress_tidy_seconds=0.2,
        dress_change_seconds=0.3,
    )
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.1,
        dress_tidy_seconds=0.2,
        dress_change_seconds=0.3,
    )
    try:
        await _seed_clean_outdoor_outfit(db, "char_a", state_note="")
        eval_entered = asyncio.Event()
        release_eval = asyncio.Event()
        orig_eval = transit._evaluate_neatness_safe

        async def _gated_eval(*args: Any, **kwargs: Any) -> Any:
            eval_entered.set()
            await release_eval.wait()
            return await orig_eval(*args, **kwargs)

        monkeypatch.setattr(transit, "_evaluate_neatness_safe", _gated_eval)

        svc = ScheduleService(
            db=db,
            settings=settings,
            llm_client=None,
            ws_hub=ws_hub,
            transit_service=transit,
        )

        # Launch walk A from bedroom -> living; pause before it enters _active.
        walk_a_task = asyncio.create_task(
            transit.start_walk(
                "char_a",
                "home_char_a_bedroom",
                "home_living",
                source="minute_sync",
            )
        )
        await asyncio.wait_for(eval_entered.wait(), timeout=3.0)
        assert transit.get_transit("char_a") is None

        # Real ScheduleService stay-in-room dispatch executes while A is still unregistered!
        stay_sync_diff = {
            "old_room_id": "home_char_a_bedroom",
            "new_room_id": "home_char_a_bedroom",
            "room_changed": False,
            "deferred_walk": False,
            "new_activity_text": "留在卧室看书",
            "new_sleep_state": "awake",
            "activity_basis": "planned",
        }
        stay_res = await svc._dispatch_sync_move_or_walk("char_a", stay_sync_diff, source="manual")
        assert stay_res is None

        # Release A -> MUST be superseded and NEVER register or move DB room!
        release_eval.set()
        walk_a_res = await asyncio.wait_for(walk_a_task, timeout=3.0)
        assert isinstance(walk_a_res, dict) and walk_a_res.get("superseded") is True
        assert transit.get_transit("char_a") is None
        assert ws_hub.by_type("character.walking") == []
        assert ws_hub.by_type("character.moved") == []

        row = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert row is not None and row["room_id"] == "home_char_a_bedroom"
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_t37_background_life_and_api_schedule_stay_in_room_invalidate_pending_walks(
    tmp_path: Path,
) -> None:
    """[Codex T37] Both BackgroundLifeScheduler and api/schedule.py invoke invalidate_pending_walks
    when staying in room with no registered `_active` transit."""
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        now_dt = datetime(2026, 6, 15, 16, 10, tzinfo=TZ)
        today_str = now_dt.strftime("%Y-%m-%d")
        await _seed_schedule_slot(db, "char_a", today_str, 16, "home_char_a_bedroom", "继续留在卧室")
        await _seed_schedule_slot(db, "char_b", today_str, 16, "home_char_b_bedroom", "继续画画")
        await _seed_schedule_slot(db, "char_c", today_str, 16, "home_kitchen", "继续泡茶")

        transit = _ControlledTransitDouble(active_by_char={})
        sched_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)
        bg = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=sched_svc,
            ws_hub=ws_hub,
            transit_service=transit,
        )
        await bg.run_minute_sync_tick(now=now_dt)
        invalidated_chars = {c["character_id"] for c in transit.invalidate_calls}
        assert "char_a" in invalidated_chars
    finally:
        await db.close()

    # Verify api/schedule.py invite stay-in-room path also invalidates unregistered pending walks.
    api_settings = Settings(
        data_dir=tmp_path / "api_t37",
        admin_password=TEST_PASSWORD,
        system_timezone="Asia/Shanghai",
        walk_seconds_per_hop=0.1,
    )
    api_ws = _RecordingWSHub()
    api_transit = _ControlledTransitDouble(active_by_char={})

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        api_settings.ensure_data_dirs()
        adb = Database(api_settings.db_path)
        await adb.connect()
        await run_migrations(adb)
        now_iso = utc_now_iso()
        await adb.execute_write(
            """
            INSERT INTO characters (
              id, name, short_bio, persona_text, default_routine_json,
              sort_order, enabled, created_at, updated_at
            ) VALUES ('char_a', '林晚', '', '', '{}', 0, 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await adb.execute_write(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              sleep_state, input_epoch, mood_updated_at, updated_at
            ) VALUES ('char_a', 'home_char_a_bedroom', '在卧室看书', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await adb.set_config("user_room_id", "home_char_a_bedroom")
        secrets = SecretManager(api_settings.secret_path)
        asvc = ScheduleService(db=adb, settings=api_settings, llm_client=None, ws_hub=api_ws, transit_service=api_transit)
        app.state.container = AppContainer(
            settings=api_settings,
            db=adb,
            secrets=secrets,
            ws_hub=api_ws,
            schedule_service=asvc,
            transit_service=api_transit,
        )
        try:
            yield
        finally:
            await adb.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def _handle_err(_req: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(schedule_api.router)
    app.dependency_overrides[schedule_api.require_auth] = lambda: None

    now_local = datetime.now(TZ)
    with TestClient(app) as client:
        resp = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_a",
                "date": now_local.strftime("%Y-%m-%d"),
                "hour": now_local.hour,
                "room_id": "home_char_a_bedroom",
                "activity": "继续留在卧室看书",
            },
        )
        assert resp.status_code == 200, resp.text
        assert any(
            c["character_id"] == "char_a" and c["reason"] == "stay_in_room"
            for c in api_transit.invalidate_calls
        )


@pytest.mark.asyncio
async def test_t41_unified_post_turn_decision_preserves_unlocked_manual_outfit_change(
    tmp_path: Path,
) -> None:
    """[Codex T41] Pre-decision outfit snapshots flow from TurnOrchestrator through
    evaluate_post_turn_decisions -> wardrobe_ai so concurrent unlocked manual outfit changes survive."""
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        # Seed initial outfit + second candidate wardrobe item for Gate 1.5 direct switch.
        await _seed_clean_outdoor_outfit(db, "char_a", state_note="")
        dress_item = await wardrobe_store.create_wardrobe_item(
            db,
            "char_a",
            name="奶白针织连衣裙",
            category="outdoor",
            seasons=["spring", "summer", "autumn", "winter"],
            description="柔软优雅的奶白针织连衣裙",
            visual_tags="cream knit dress",
        )

        decide_entered = asyncio.Event()
        release_decide = asyncio.Event()

        class _BarrierUnifiedDecisionClient:
            async def has_active_decision_route(self, _purpose: str = "decision_default") -> bool:
                return True

            async def decide(self, *, questions: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
                # Find the exact choice key mapped to dress_item
                matched_key = "none"
                item_q = questions.get("matched_item")
                if item_q is not None and hasattr(item_q, "criteria"):
                    for k, desc in item_q.criteria.items():
                        if "奶白针织连衣裙" in str(desc):
                            matched_key = k
                            break
                decide_entered.set()
                await release_decide.wait()
                return {
                    "trace_id": "trace_t41_bundle",
                    "answers": {
                        "outfit_change": {"type": "noul", "noul": 0.96},
                        "text_gift": {"type": "noul", "noul": 0.02},
                        "matched_item": {
                            "type": "choice",
                            "choice": matched_key,
                            "probabilities": {matched_key: 0.95, "none": 0.05},
                        },
                        "is_plain_switch": {"type": "noul", "noul": 0.95},
                    },
                }

        timeline = TimelineService(db, settings)
        user_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="换上奶白针织连衣裙吧",
        )
        reply_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="好呀，我换上奶白针织连衣裙！",
        )

        real_wardrobe = WardrobeService(
            db=db,
            settings=settings,
            llm_client=None,
            ws_hub=ws_hub,
        )
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=None,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            ws_hub=ws_hub,
            wardrobe_service=real_wardrobe,
            decision_client=_BarrierUnifiedDecisionClient(),
        )

        outcome = {
            "character_id": "char_a",
            "character_name": "林晚",
            "is_followup": False,
            "aborted": False,
            "silent": False,
            "content": reply_msg["content"],
            "saved_msg": reply_msg,
            "expected_epoch": 1,
            "trigger_message_id": int(user_msg["id"]),
            "user_text": user_msg["content"],
            "user_attachments": [],
        }

        orch._schedule_room_post_turn_bundle(
            room_key="room:home_living",
            room_char_ids=["char_a"],
            outcomes=[outcome],
            user_text_override=user_msg["content"],
            channel="in_person",
            allow_auto_image=False,
        )

        # Wait until unified decision model is in flight, then perform UNLOCKED manual outfit change!
        await asyncio.wait_for(decide_entered.wait(), timeout=3.0)
        await wardrobe_store.wear_outfit(
            db,
            "char_a",
            wardrobe_item_id=None,
            name="手动大衣",
            description="用户手动换上的驼色羊毛大衣",
            category="outdoor",
            source="manual",
            locked_by_user=False,
        )

        release_decide.set()
        await orch.flush_post_turn_tasks(timeout=5.0)

        final_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert final_outfit is not None
        assert final_outfit["name"] == "手动大衣"
        assert final_outfit["source"] == "manual"
        assert final_outfit["locked_by_user"] is False
        assert final_outfit.get("wardrobe_item_id") != dress_item["id"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t42_late_formal_extraction_after_arrival_never_redirties_cleaned_outfit(
    tmp_path: Path,
) -> None:
    """[Codex T42] When formal process_chat_outfit_turn starts AFTER character has already completed
    dressing and arrived, the late extraction for that same turn MUST NOT re-dirty state_note."""
    settings, db, ws_hub = await _init_world(
        tmp_path,
        walk_seconds_per_hop=0.05,
        dress_tidy_seconds=0.12,
        dress_change_seconds=0.2,
    )
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.05,
        dress_tidy_seconds=0.12,
        dress_change_seconds=0.2,
    )
    try:
        await _seed_clean_outdoor_outfit(db, "char_a", state_note="")
        now_local = datetime.now(TZ)
        await _seed_schedule_slot(
            db,
            "char_a",
            now_local.strftime("%Y-%m-%d"),
            now_local.hour,
            "home_char_a_bedroom",
            "在卧室看书",
        )

        sched_svc = ScheduleService(
            db=db,
            settings=settings,
            llm_client=None,
            ws_hub=ws_hub,
            transit_service=transit,
        )
        timeline = TimelineService(db, settings)
        chat_llm = _ScriptedStreamLLM(
            {
                "char_a": [
                    "呀，刚才起太急扣子松了衣衫不整，我理好就马上来客厅！",
                    '<move room="home_living" />',
                ]
            }
        )
        # Run turn WITHOUT wardrobe_service first so we can deterministically fire formal extraction
        # AFTER real dressing completion and arrival!
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=chat_llm,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            schedule_service=sched_svc,
            ws_hub=ws_hub,
            wardrobe_service=None,
            transit_service=transit,
        )

        user_saved_id: int | None = None
        reply_saved_msg: dict[str, Any] | None = None
        async for evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="来客厅坐会儿吧",
        ):
            if evt.get("type") == "user_saved":
                user_saved_id = int(evt["message_id"])
            elif evt.get("type") == "character_done":
                reply_saved_msg = evt.get("message")
        await orch.wait_active_runs("phone:dm:char_a", timeout=5.0)
        await orch.flush_post_turn_tasks(timeout=5.0)

        assert user_saved_id is not None and reply_saved_msg is not None

        # Wait for real dressing + walking arrival to complete cleanly.
        deadline = time.monotonic() + 3.0
        while transit.get_transit("char_a") is not None:
            if time.monotonic() >= deadline:
                raise AssertionError("char_a did not finish dressing + walking within 3.0s")
            await asyncio.sleep(0.02)

        row_arrived = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert row_arrived is not None and row_arrived["room_id"] == "home_living"
        outfit_after_arrival = await wardrobe_store.get_current_outfit(db, "char_a")
        assert outfit_after_arrival is not None
        assert outfit_after_arrival["state_note"] == ""
        assert outfit_after_arrival.get("dressed_for_message_id") == user_saved_id

        # Now fire LATE formal wardrobe extraction for the SAME turn trigger_message_id!
        class _LateEnrichLLM:
            async def complete(self, **_kwargs: Any) -> LLMResult:
                return LLMResult(
                    content=json.dumps(
                        {
                            "changes": [
                                {
                                    "character_id": "char_a",
                                    "action": "custom_change",
                                    "state_note": "衣衫不整，扣子松了",
                                }
                            ],
                            "gift": {"is_clothing_gift": False},
                        },
                        ensure_ascii=False,
                    ),
                    thought_content="",
                    raw_reasoning="",
                    trace_id="trace_t42_late",
                    provider_id="stub_prov",
                    model_id="stub_model",
                )

        real_wardrobe = WardrobeService(
            db=db,
            settings=settings,
            llm_client=_LateEnrichLLM(),
            ws_hub=ws_hub,
        )
        orch.wardrobe_service = real_wardrobe
        ep_row = await db.fetchone("SELECT input_epoch FROM character_states WHERE character_id = 'char_a'")
        cur_ep = int(ep_row["input_epoch"]) if ep_row is not None else 1

        orch._schedule_room_wardrobe_turn(
            room_key="phone:dm:char_a",
            room_char_ids=["char_a"],
            outcomes=[
                {
                    "character_id": "char_a",
                    "character_name": "林晚",
                    "is_followup": False,
                    "aborted": False,
                    "silent": False,
                    "content": str(reply_saved_msg["content"]),
                    "saved_msg": reply_saved_msg,
                    "expected_epoch": cur_ep,
                    "trigger_message_id": user_saved_id,
                    "user_text": "来客厅坐会儿吧",
                    "user_attachments": [],
                }
            ],
        )
        await orch.flush_post_turn_tasks(timeout=5.0)

        # Late extraction MUST NOT re-dirty the already-tidied outfit!
        outfit_after_late = await wardrobe_store.get_current_outfit(db, "char_a")
        assert outfit_after_late is not None
        assert outfit_after_late["state_note"] == ""

        from_geo = await transit._load_room_geo("home_living")
        to_geo = await transit._load_room_geo("cafe_window")
        recheck = await wardrobe_neatness.evaluate_departure_neatness(
            db,
            "char_a",
            from_geo,
            to_geo,
            tidy_seconds=10.0,
            change_seconds=18.0,
        )
        assert recheck.needs_dressing is False
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_t46_turn_orchestrator_broadcast_and_decision_error_logs_omit_raw_markers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[Codex T46] Ordinary logs in turn_orchestrator and post_turn_decision NEVER leak raw exception text or traceback."""
    settings, db, _ws = await _init_world(tmp_path)
    try:
        marker = "R3_SYNTHETIC_TURN_LOG_MARKER_7788"

        class _ExplodingWSHub:
            async def broadcast(self, *_args: Any, **_kwargs: Any) -> None:
                raise RuntimeError(f"ws transport broke: {marker}")

        class _ExplodingDecisionClient:
            async def has_active_decision_route(self, _purpose: str = "decision_default") -> bool:
                return True

            async def decide(self, **_kwargs: Any) -> Any:
                raise RuntimeError(f"decision payload leaked: {marker}")

        from app.chat import post_turn_decision as ptd_mod
        from app.chat import turn_orchestrator as to_mod

        timeline = TimelineService(db, settings)
        user_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="换件新外套吧",
        )
        reply_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="好呀，我换上外套！",
        )

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=None,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            ws_hub=_ExplodingWSHub(),
            wardrobe_service=WardrobeService(db=db, settings=settings, llm_client=None),
            decision_client=_ExplodingDecisionClient(),
        )

        with caplog.at_level(logging.DEBUG):
            # 1. WS broadcast failure in turn_orchestrator._broadcast_ws
            await orch._broadcast_ws("chat.relay_deciding", {"room_key": "phone:dm:char_a"})

            # 2. Direct evaluate_post_turn_decisions failure in post_turn_decision
            res_direct = await ptd_mod.evaluate_post_turn_decisions(
                _ExplodingDecisionClient(),
                db=db,
                room_key="phone:dm:char_a",
                channel="phone",
                user_text="换件新外套吧",
                reply_items=[{"character_id": "char_a", "character_name": "林晚", "content": "好呀，我换上外套！"}],
                target_char_ids=["char_a"],
                check_wardrobe_text=True,
                trigger_message_id=int(user_msg["id"]),
            )
            assert res_direct is None

            # 3. Unified pre-evaluation exception inside turn_orchestrator._schedule_room_post_turn_bundle
            async def _boom_eval(*_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError(f"bundle pre-eval boom: {marker}")

            monkeypatch.setattr(to_mod, "evaluate_post_turn_decisions", _boom_eval)
            orch._schedule_room_post_turn_bundle(
                room_key="phone:dm:char_a",
                room_char_ids=["char_a"],
                outcomes=[
                    {
                        "character_id": "char_a",
                        "character_name": "林晚",
                        "is_followup": False,
                        "aborted": False,
                        "silent": False,
                        "content": reply_msg["content"],
                        "saved_msg": reply_msg,
                        "expected_epoch": 1,
                        "trigger_message_id": int(user_msg["id"]),
                        "user_text": user_msg["content"],
                        "user_attachments": [],
                    }
                ],
                channel="phone",
                allow_auto_image=False,
            )
            await orch.flush_post_turn_tasks(timeout=5.0)

        formatted_records: list[str] = []
        for rec in caplog.records:
            formatted_records.append(rec.getMessage())
            if rec.exc_text:
                formatted_records.append(rec.exc_text)
            assert rec.exc_info is None, f"Unexpected exc_info attached to log record: {rec.getMessage()}"

        assert any(
            "WS broadcast failed for event=chat.relay_deciding" in m and "err_type=RuntimeError" in m
            for m in formatted_records
        )
        assert any(
            "Post-turn room decision pre-evaluation failed" in m and "err_type=RuntimeError" in m
            for m in formatted_records
        )
        assert any(
            "Post-turn decision failed unexpectedly" in m and "err_type=RuntimeError" in m
            for m in formatted_records
        )
        assert all(marker not in m for m in formatted_records)
    finally:
        await db.close()


# ===========================================================================
# 9. Codex R4: T50, T51, T52, T58
# ===========================================================================


@pytest.mark.asyncio
async def test_t50_empty_initial_outfit_unified_decision_preserves_unlocked_manual_outfit(
    tmp_path: Path,
) -> None:
    """[Codex T50] When character has NO initial outfit (None), unified decision pre-turn snapshot
    records EMPTY_OUTFIT_FINGERPRINT so concurrent unlocked manual outfit is preserved."""
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        # Verify initial current_outfit is strictly None!
        assert await wardrobe_store.get_current_outfit(db, "char_a") is None
        dress_item = await wardrobe_store.create_wardrobe_item(
            db,
            "char_a",
            name="奶白针织连衣裙",
            category="outdoor",
            seasons=["spring", "summer", "autumn", "winter"],
            description="柔软优雅的奶白针织连衣裙",
            visual_tags="cream knit dress",
        )

        decide_entered = asyncio.Event()
        release_decide = asyncio.Event()

        class _BarrierUnifiedDecisionClient:
            async def has_active_decision_route(self, _purpose: str = "decision_default") -> bool:
                return True

            async def decide(self, *, questions: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
                matched_key = "none"
                item_q = questions.get("matched_item")
                if item_q is not None and hasattr(item_q, "criteria"):
                    for k, desc in item_q.criteria.items():
                        if "奶白针织连衣裙" in str(desc):
                            matched_key = k
                            break
                decide_entered.set()
                await release_decide.wait()
                return {
                    "trace_id": "trace_t50_bundle",
                    "answers": {
                        "outfit_change": {"type": "noul", "noul": 0.96},
                        "text_gift": {"type": "noul", "noul": 0.02},
                        "matched_item": {
                            "type": "choice",
                            "choice": matched_key,
                            "probabilities": {matched_key: 0.95, "none": 0.05},
                        },
                        "is_plain_switch": {"type": "noul", "noul": 0.95},
                    },
                }

        timeline = TimelineService(db, settings)
        user_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="换上奶白针织连衣裙吧",
        )
        reply_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="好呀，我换上奶白针织连衣裙！",
        )

        real_wardrobe = WardrobeService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub)
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=None,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            ws_hub=ws_hub,
            wardrobe_service=real_wardrobe,
            decision_client=_BarrierUnifiedDecisionClient(),
        )
        orch._schedule_room_post_turn_bundle(
            room_key="room:home_living",
            room_char_ids=["char_a"],
            outcomes=[
                {
                    "character_id": "char_a",
                    "character_name": "林晚",
                    "is_followup": False,
                    "aborted": False,
                    "silent": False,
                    "content": reply_msg["content"],
                    "saved_msg": reply_msg,
                    "expected_epoch": 1,
                    "trigger_message_id": int(user_msg["id"]),
                    "user_text": user_msg["content"],
                    "user_attachments": [],
                }
            ],
            user_text_override=user_msg["content"],
            channel="in_person",
            allow_auto_image=False,
        )

        await asyncio.wait_for(decide_entered.wait(), timeout=3.0)
        await wardrobe_store.wear_outfit(
            db,
            "char_a",
            wardrobe_item_id=None,
            name="手动大衣",
            description="用户手动换上的驼色大衣",
            category="outdoor",
            source="manual",
            locked_by_user=False,
        )

        release_decide.set()
        await orch.flush_post_turn_tasks(timeout=5.0)

        final_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert final_outfit is not None
        assert final_outfit["name"] == "手动大衣"
        assert final_outfit["source"] == "manual"
        assert final_outfit["locked_by_user"] is False
        assert final_outfit.get("wardrobe_item_id") != dress_item["id"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t51_unified_decision_timeout_fallback_preserves_unlocked_manual_outfit(
    tmp_path: Path,
) -> None:
    """[Codex T51] When unified decision times out (bundle=None) and falls back to formal wardrobe
    extraction, independent pre_turn_outfit_snapshots still protect concurrent unlocked manual outfit."""
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        await _seed_clean_outdoor_outfit(db, "char_a", state_note="")

        decide_entered = asyncio.Event()
        release_decide = asyncio.Event()

        class _TimeoutDecisionClient:
            async def has_active_decision_route(self, _purpose: str = "decision_default") -> bool:
                return True

            async def decide(self, **_kwargs: Any) -> Any:
                decide_entered.set()
                await release_decide.wait()
                raise asyncio.TimeoutError()

        class _FallbackWardrobeLLM:
            def __init__(self) -> None:
                self.called = 0

            async def complete(self, **_kwargs: Any) -> LLMResult:
                self.called += 1
                return LLMResult(
                    content=json.dumps(
                        {
                            "changes": [
                                {
                                    "character_id": "char_a",
                                    "action": "custom_change",
                                    "name": "奶白针织连衣裙",
                                    "category": "outdoor",
                                    "description": "柔软优雅的奶白针织连衣裙",
                                }
                            ],
                            "gift": {"is_clothing_gift": False},
                        },
                        ensure_ascii=False,
                    ),
                    thought_content="",
                    raw_reasoning="",
                    trace_id="trace_t51_fallback",
                    provider_id="stub_prov",
                    model_id="stub_model",
                )

        timeline = TimelineService(db, settings)
        user_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="换上奶白针织连衣裙吧",
        )
        reply_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="好呀，我换上奶白针织连衣裙！",
        )

        fallback_llm = _FallbackWardrobeLLM()
        real_wardrobe = WardrobeService(db=db, settings=settings, llm_client=fallback_llm, ws_hub=ws_hub)
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=None,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            ws_hub=ws_hub,
            wardrobe_service=real_wardrobe,
            decision_client=_TimeoutDecisionClient(),
        )
        orch._schedule_room_post_turn_bundle(
            room_key="room:home_living",
            room_char_ids=["char_a"],
            outcomes=[
                {
                    "character_id": "char_a",
                    "character_name": "林晚",
                    "is_followup": False,
                    "aborted": False,
                    "silent": False,
                    "content": reply_msg["content"],
                    "saved_msg": reply_msg,
                    "expected_epoch": 1,
                    "trigger_message_id": int(user_msg["id"]),
                    "user_text": user_msg["content"],
                    "user_attachments": [],
                }
            ],
            user_text_override=user_msg["content"],
            channel="in_person",
            allow_auto_image=False,
        )

        await asyncio.wait_for(decide_entered.wait(), timeout=3.0)
        await wardrobe_store.wear_outfit(
            db,
            "char_a",
            wardrobe_item_id=None,
            name="手动大衣",
            description="用户手动换上的驼色大衣",
            category="outdoor",
            source="manual",
            locked_by_user=False,
        )

        release_decide.set()
        await orch.flush_post_turn_tasks(timeout=5.0)

        assert fallback_llm.called == 1
        final_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert final_outfit is not None
        assert final_outfit["name"] == "手动大衣"
        assert final_outfit["source"] == "manual"
        assert final_outfit["locked_by_user"] is False
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t52_consecutive_same_category_disheveled_and_move_blocks_late_extraction(
    tmp_path: Path,
) -> None:
    """[Codex T52] Character is ALREADY disheveled before this turn; this turn's reply again reports
    dishevelment + <move>; 0ms signal refreshes trigger_message_id so post-arrival late extraction
    for this turn MUST NOT re-dirty the cleaned outfit."""
    settings, db, ws_hub = await _init_world(
        tmp_path,
        walk_seconds_per_hop=0.05,
        dress_tidy_seconds=0.12,
        dress_change_seconds=0.2,
    )
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.05,
        dress_tidy_seconds=0.12,
        dress_change_seconds=0.2,
    )
    try:
        # Initial outfit is ALREADY disheveled with no trigger_message_id!
        await _seed_clean_outdoor_outfit(db, "char_a", state_note="衣衫不整")
        now_local = datetime.now(TZ)
        await _seed_schedule_slot(
            db,
            "char_a",
            now_local.strftime("%Y-%m-%d"),
            now_local.hour,
            "home_char_a_bedroom",
            "在卧室看书",
        )

        sched_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)
        timeline = TimelineService(db, settings)
        chat_llm = _ScriptedStreamLLM(
            {
                "char_a": [
                    "呀，扣子又松了还是衣衫不整，我马上理好来客厅！",
                    '<move room="home_living" />',
                ]
            }
        )
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=chat_llm,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            schedule_service=sched_svc,
            ws_hub=ws_hub,
            wardrobe_service=None,
            transit_service=transit,
        )

        user_saved_id: int | None = None
        reply_saved_msg: dict[str, Any] | None = None
        async for evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="收拾好过来客厅吧",
        ):
            if evt.get("type") == "user_saved":
                user_saved_id = int(evt["message_id"])
            elif evt.get("type") == "character_done":
                reply_saved_msg = evt.get("message")
        await orch.wait_active_runs("phone:dm:char_a", timeout=5.0)
        await orch.flush_post_turn_tasks(timeout=5.0)
        assert user_saved_id is not None and reply_saved_msg is not None

        # Wait for real dressing + arrival.
        deadline = time.monotonic() + 3.0
        while transit.get_transit("char_a") is not None:
            if time.monotonic() >= deadline:
                raise AssertionError("char_a did not finish dressing + walking within 3.0s")
            await asyncio.sleep(0.02)

        outfit_after_arrival = await wardrobe_store.get_current_outfit(db, "char_a")
        assert outfit_after_arrival is not None
        assert outfit_after_arrival["state_note"] == ""
        assert outfit_after_arrival.get("dressed_for_message_id") == user_saved_id

        # Fire late formal extraction for this same turn after arrival.
        class _LateSameTurnLLM:
            async def complete(self, **_kwargs: Any) -> LLMResult:
                return LLMResult(
                    content=json.dumps(
                        {
                            "changes": [
                                {
                                    "character_id": "char_a",
                                    "action": "custom_change",
                                    "state_note": "衣衫不整，扣子松了",
                                }
                            ],
                            "gift": {"is_clothing_gift": False},
                        },
                        ensure_ascii=False,
                    ),
                    thought_content="",
                    raw_reasoning="",
                    trace_id="trace_t52_late",
                    provider_id="stub_prov",
                    model_id="stub_model",
                )

        orch.wardrobe_service = WardrobeService(
            db=db,
            settings=settings,
            llm_client=_LateSameTurnLLM(),
            ws_hub=ws_hub,
        )
        ep_row = await db.fetchone("SELECT input_epoch FROM character_states WHERE character_id = 'char_a'")
        cur_ep = int(ep_row["input_epoch"]) if ep_row is not None else 1
        orch._schedule_room_wardrobe_turn(
            room_key="phone:dm:char_a",
            room_char_ids=["char_a"],
            outcomes=[
                {
                    "character_id": "char_a",
                    "character_name": "林晚",
                    "is_followup": False,
                    "aborted": False,
                    "silent": False,
                    "content": str(reply_saved_msg["content"]),
                    "saved_msg": reply_saved_msg,
                    "expected_epoch": cur_ep,
                    "trigger_message_id": user_saved_id,
                    "user_text": "收拾好过来客厅吧",
                    "user_attachments": [],
                }
            ],
        )
        await orch.flush_post_turn_tasks(timeout=5.0)

        outfit_after_late = await wardrobe_store.get_current_outfit(db, "char_a")
        assert outfit_after_late is not None
        assert outfit_after_late["state_note"] == ""

        from_geo = await transit._load_room_geo("home_living")
        to_geo = await transit._load_room_geo("cafe_window")
        recheck = await wardrobe_neatness.evaluate_departure_neatness(
            db,
            "char_a",
            from_geo,
            to_geo,
            tidy_seconds=10.0,
            change_seconds=18.0,
        )
        assert recheck.needs_dressing is False
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_t58_on_post_turn_task_done_and_exception_logs_omit_raw_markers_and_tracebacks(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[Codex T58] Unhandled background task errors in TurnOrchestrator._on_post_turn_task_done
    NEVER emit raw exception text, repr, or traceback containing synthetic markers."""
    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        marker = "R4_SYNTHETIC_BG_TASK_MARKER_6655"
        from app.chat import turn_orchestrator as to_mod

        timeline = TimelineService(db, settings)
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=None,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            ws_hub=ws_hub,
        )

        async def _crashing_bg() -> None:
            raise RuntimeError(f"bg_task_failure: {marker}")

        with caplog.at_level(logging.DEBUG, logger=to_mod.logger.name):
            task = asyncio.create_task(_crashing_bg())
            orch._post_turn_tasks.add(task)
            task.add_done_callback(orch._on_post_turn_task_done)
            await asyncio.gather(task, return_exceptions=True)
            # Yield one loop tick so done_callback runs deterministically
            await asyncio.sleep(0)

        formatted: list[str] = []
        for rec in caplog.records:
            formatted.append(rec.getMessage())
            if rec.exc_text:
                formatted.append(rec.exc_text)
            assert rec.exc_info is None, f"Unexpected exc_info on record: {rec.getMessage()}"

        assert any(
            "Unhandled exception in post-turn background task" in m and "err_type=RuntimeError" in m
            for m in formatted
        )
        assert all(marker not in m for m in formatted)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t62_pre_turn_snapshot_read_error_plus_decision_timeout_preserves_manual_outfit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[Codex T62] If the initial pre-turn outfit snapshot read raises OperationalError,
    TurnOrchestrator must fail closed with UNAVAILABLE_OUTFIT_FINGERPRINT (never silently skip),
    so even when unified decision subsequently times out and falls back to formal extraction,
    a concurrent unlocked manual outfit change is NEVER overwritten."""
    import sqlite3
    from app.chat import turn_orchestrator as to_mod

    settings, db, ws_hub = await _init_world(tmp_path)
    try:
        await _seed_clean_outdoor_outfit(db, "char_a", state_note="")

        real_get_current_outfit = wardrobe_store.get_current_outfit
        fault_marker = "R5_T62_SNAPSHOT_FAULT_MARKER_7788"
        fault_count = 0

        async def _flaky_first_get_current_outfit(*args: Any, **kwargs: Any) -> Any:
            nonlocal fault_count
            if fault_count == 0:
                fault_count += 1
                raise sqlite3.OperationalError(f"database is locked: {fault_marker}")
            return await real_get_current_outfit(*args, **kwargs)

        monkeypatch.setattr(wardrobe_store, "get_current_outfit", _flaky_first_get_current_outfit)

        decide_entered = asyncio.Event()
        release_decide = asyncio.Event()

        class _TimeoutDecisionClient:
            async def has_active_decision_route(self, _purpose: str = "decision_default") -> bool:
                return True

            async def decide(self, **_kwargs: Any) -> Any:
                decide_entered.set()
                await release_decide.wait()
                raise asyncio.TimeoutError()

        class _FallbackWardrobeLLM:
            def __init__(self) -> None:
                self.called = 0

            async def complete(self, **_kwargs: Any) -> LLMResult:
                self.called += 1
                return LLMResult(
                    content=json.dumps(
                        {
                            "changes": [
                                {
                                    "character_id": "char_a",
                                    "action": "custom_change",
                                    "name": "奶白针织连衣裙",
                                    "category": "outdoor",
                                    "description": "柔软优雅的奶白针织连衣裙",
                                }
                            ],
                            "gift": {"is_clothing_gift": False},
                        },
                        ensure_ascii=False,
                    ),
                    thought_content="",
                    raw_reasoning="",
                    trace_id="trace_t62_fallback",
                    provider_id="stub_prov",
                    model_id="stub_model",
                )

        timeline = TimelineService(db, settings)
        user_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="换上奶白针织连衣裙吧",
        )
        reply_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="好呀，我换上奶白针织连衣裙！",
        )

        fallback_llm = _FallbackWardrobeLLM()
        real_wardrobe = WardrobeService(db=db, settings=settings, llm_client=fallback_llm, ws_hub=ws_hub)
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=None,
            prompt_composer=_StubPromptComposer(),  # type: ignore[arg-type]
            timeline_service=timeline,
            ws_hub=ws_hub,
            wardrobe_service=real_wardrobe,
            decision_client=_TimeoutDecisionClient(),
        )

        with caplog.at_level(logging.DEBUG, logger=to_mod.logger.name):
            orch._schedule_room_post_turn_bundle(
                room_key="room:home_living",
                room_char_ids=["char_a"],
                outcomes=[
                    {
                        "character_id": "char_a",
                        "character_name": "林晚",
                        "is_followup": False,
                        "aborted": False,
                        "silent": False,
                        "content": reply_msg["content"],
                        "saved_msg": reply_msg,
                        "expected_epoch": 1,
                        "trigger_message_id": int(user_msg["id"]),
                        "user_text": user_msg["content"],
                        "user_attachments": [],
                    }
                ],
                user_text_override=user_msg["content"],
                channel="in_person",
                allow_auto_image=False,
            )

            await asyncio.wait_for(decide_entered.wait(), timeout=3.0)
            await wardrobe_store.wear_outfit(
                db,
                "char_a",
                wardrobe_item_id=None,
                name="手动大衣",
                description="用户手动换上的驼色大衣",
                category="outdoor",
                source="manual",
                locked_by_user=False,
            )

            release_decide.set()
            await orch.flush_post_turn_tasks(timeout=5.0)

        assert fault_count == 1
        assert fallback_llm.called == 1
        final_outfit = await real_get_current_outfit(db, "char_a")
        assert final_outfit is not None
        assert final_outfit["name"] == "手动大衣"
        assert final_outfit["source"] == "manual"
        assert final_outfit["locked_by_user"] is False

        # T58 invariant: no raw sqlite error text or marker leaked into logs
        assert all(fault_marker not in rec.getMessage() for rec in caplog.records)
        assert any(
            "Pre-turn outfit snapshot capture failed" in rec.getMessage()
            and "err_type=OperationalError" in rec.getMessage()
            for rec in caplog.records
        )
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t62_post_turn_decision_snapshot_read_error_sets_unavailable_sentinel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[Codex T62] Direct evaluate_post_turn_decisions also fails closed with
    UNAVAILABLE_OUTFIT_FINGERPRINT when get_current_outfit raises during pre-decision snapshot."""
    import sqlite3
    from app.chat.post_turn_decision import evaluate_post_turn_decisions

    settings, db, _ws_hub = await _init_world(tmp_path)
    try:
        await _seed_clean_outdoor_outfit(db, "char_a", state_note="")

        async def _always_fail_get_current_outfit(*_args: Any, **_kwargs: Any) -> Any:
            raise sqlite3.OperationalError("snapshot db locked")

        monkeypatch.setattr(wardrobe_store, "get_current_outfit", _always_fail_get_current_outfit)

        class _StubDecisionClient:
            async def has_active_decision_route(self, _purpose: str = "decision_default") -> bool:
                return True

            async def decide(self, **_kwargs: Any) -> dict[str, Any]:
                return {
                    "trace_id": "trace_t62_direct",
                    "answers": {
                        "outfit_change": {"type": "noul", "noul": 0.95},
                        "text_gift": {"type": "noul", "noul": 0.02},
                    },
                }

        bundle = await evaluate_post_turn_decisions(
            _StubDecisionClient(),
            db=db,
            room_key="room:home_living",
            channel="in_person",
            user_text="换上奶白针织连衣裙吧",
            reply_items=[{"character_id": "char_a", "character_name": "林晚", "content": "好呀，我换上！"}],
            target_char_ids=["char_a"],
            char_names={"char_a": "林晚"},
            check_wardrobe_text=True,
        )
        assert bundle is not None
        assert bundle.wardrobe is not None
        expected_sentinel = getattr(
            wardrobe_store,
            "UNAVAILABLE_OUTFIT_FINGERPRINT",
            "__snapshot_unavailable__",
        )
        assert bundle.wardrobe.outfit_snapshots == {
            "char_a": {"updated_at": "", "fingerprint": expected_sentinel}
        }
    finally:
        await db.close()
