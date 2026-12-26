"""Tests for B1 secret basement auto-schedule isolation, positive user actions, and cross-floor walking.

Coverage:
1. Single-source predicate ``is_auto_schedule_excluded_room`` (positive & negative cases across
   room_id, floor_id, room_name, dict/positional/keyword call styles, and ScheduleService export).
2. ``ScheduleService.generate_daily_schedule`` (real SQLite + ``[STUB: LLM]``):
   - Excludes ``home_secret_basement`` / ``b1`` / 地下室 / 密室 from the LLM planner room catalog,
     peer public anchors, and ``favorite_rooms`` prompt hints (with explicit INFO logs).
   - Automatically normalizes hallucinated LLM outputs pointing to ``home_secret_basement`` or any
     other excluded room back to ``home_living`` before DB persistence (with explicit INFO logs).
   - Keeps fallback/default routines and ``favorite_rooms`` strictly free of excluded rooms.
   - Preserves existing user-locked slots in ``home_secret_basement`` across ``force_unlocked=True``
     regeneration.
3. Positive user-initiated actions — 100% allowed:
   - Manual ``ScheduleService.patch_slot`` into ``home_secret_basement``.
   - Real FastAPI ``POST /api/schedule/invite`` (``invite_character_schedule``) into
     ``home_secret_basement`` (both existing-slot update & newly created sub-slot).
   - Interactive ``ScheduleService.revise_from_interaction`` (``[STUB: LLM]``) when user explicitly
     mentions / invites the character to ``秘密地下室`` or ``地下室``.
   - ``BackstageService.maybe_run_backstage_theater`` (``[STUB: LLM]``) remains allowed when two
     awake characters are explicitly brought into ``home_secret_basement``.
4. Cross-floor smooth walking in ``CharacterTransitService`` (real SQLite):
   - ``home`` ``1f -> b1``, ``b1 -> 1f``, ``2f -> b1`` (via ``1f`` corridor), ``b1 -> 2f``
     (via ``1f`` corridor), and cross-building ``cafe <-> home b1`` routes.
   - Ground-floor resolution stays on ``1f`` regardless of ``floors_json`` sort ordering
     (``[1f, 2f, b1]`` vs ``[b1, 1f, 2f]`` vs legacy ``[1f, 2f]``).
   - Valid normalized waypoints, coordinates in ``[0, 100]``, reasonable hop counts, and timed
     arrival commit into ``home_secret_basement``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pytest

from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.world import schedule_service as schedule_service_mod
from app.world.backstage_service import BackstageService
from app.world.schedule_service import (
    ScheduleService,
    is_auto_schedule_excluded_room,
    needs_schedule_revision,
    sync_character_state_from_slot,
)
from app.world.transit_service import CharacterTransitService, _resolve_floor_meta

try:
    from fastapi.testclient import TestClient

    from app.api import schedule as schedule_api
    from app.main import create_app

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "BasementTestPass!2026"


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]


class _StubLLM:
    """[STUB: LLM] Deterministic external LLM double capturing prompts & manifests."""

    def __init__(self, responses: list[dict[str, Any] | str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        **_kwargs: Any,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "manifest": manifest,
                "character_id": character_id,
            }
        )
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        raw = self._responses[idx]
        content = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_basement_{len(self.calls)}",
            provider_id="stub_provider",
            model_id="stub_model",
        )


async def _init_world_with_basement(
    tmp_path: Path,
    *,
    home_floors: list[dict[str, Any]] | None = None,
    include_extra_excluded_rooms: bool = False,
    char_a_routine: dict[str, Any] | None = None,
) -> tuple[Settings, Database, _RecordingWSHub]:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    floors = (
        home_floors
        if home_floors is not None
        else [
            {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1, "bg_cleared": False},
            {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2, "bg_cleared": False},
            {"id": "b1", "name": "负一楼 · 秘密地下室", "sort_order": 3, "bg_cleared": False},
        ]
    )
    routine_a = char_a_routine or {
        "wake_hour": 7,
        "sleep_hour": 23,
        "bedroom_room_id": "home_char_a_bedroom",
        "favorite_rooms": ["cafe_window", "home_secret_basement"],
    }
    now_iso = utc_now_iso()

    async with db.write_transaction() as conn:
        await conn.execute(
            "UPDATE town_places SET floors_json = ? WHERE id = 'home'",
            (json.dumps(floors, ensure_ascii=False),),
        )
        await conn.execute(
            """
            INSERT INTO rooms (
              id, place_id, floor_id, name, description,
              room_x, room_y, icon, sort_order, enabled, created_at
            )
            VALUES (
              'home_secret_basement', 'home', 'b1', '秘密地下室',
              '藏在一楼暗门楼梯下方的温暖私密地下室，仅邀约进入。',
              50.0, 52.0, 'key-round', 20, 1, ?
            )
            """,
            (now_iso,),
        )
        if include_extra_excluded_rooms:
            await conn.execute(
                """
                INSERT INTO rooms (
                  id, place_id, floor_id, name, description,
                  room_x, room_y, icon, sort_order, enabled, created_at
                )
                VALUES
                  ('home_b1_cellar', 'home', 'b1', '红酒窖', '负一楼的安静酒窖。', 32.0, 64.0, 'lock', 21, 1, ?),
                  ('home_hidden_vault', 'home', '1f', '暗格密室', '隐藏在书架后的密室。', 40.0, 40.0, 'lock', 22, 1, ?)
                """,
                (now_iso, now_iso),
            )
        await conn.execute(
            """
            INSERT INTO characters (
              id, name, short_bio, persona_text, default_routine_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES
              ('char_a', '林晚', '温和细致的室友', '你是林晚，喜欢手冲与散步。', ?, 0, 1, ?, ?),
              ('char_b', '苏禾', '开朗的插画室友', '你是苏禾，喜欢水彩写生。',
               '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?)
            """,
            (json.dumps(routine_a, ensure_ascii=False), now_iso, now_iso, now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              sleep_state, input_epoch, mood_updated_at, updated_at
            )
            VALUES
              ('char_a', 'home_living', '在客厅看杂志', 'planned', 'awake', 1, ?, ?),
              ('char_b', 'home_char_b_bedroom', '在卧室画草图', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso),
        )

    return settings, db, _RecordingWSHub()


def _assert_valid_waypoints(waypoints: list[dict[str, Any]]) -> None:
    assert isinstance(waypoints, list) and len(waypoints) >= 1
    assert waypoints[0]["t_start"] == 0.0
    assert waypoints[-1]["t_end"] == 1.0
    prev_end = 0.0
    for idx, seg in enumerate(waypoints):
        scope = seg["scope"]
        assert scope in ("floor", "town")
        if scope == "floor":
            assert isinstance(seg["place_id"], str) and seg["place_id"]
            assert isinstance(seg.get("floor_id"), str) and seg["floor_id"]
        else:
            assert seg["place_id"] == ""
            assert "floor_id" not in seg
        for coord_key in ("from_x", "from_y", "to_x", "to_y"):
            val = float(seg[coord_key])
            assert math.isfinite(val) and 0.0 <= val <= 100.0, f"Out-of-bounds {coord_key}={val} in {seg}"
        t0, t1 = float(seg["t_start"]), float(seg["t_end"])
        assert 0.0 <= t0 < t1 <= 1.0, f"Invalid t range at seg {idx}: {seg}"
        if idx > 0:
            assert t0 == prev_end, f"Non-contiguous waypoint at seg {idx}: {t0} != {prev_end}"
        prev_end = t1


def _leg_sequence(waypoints: list[dict[str, Any]]) -> list[tuple[str, str, str | None]]:
    seq: list[tuple[str, str, str | None]] = []
    for seg in waypoints:
        key = (str(seg["scope"]), str(seg["place_id"]), seg.get("floor_id"))
        if not seq or seq[-1] != key:
            seq.append(key)
    return seq


async def _wait_until(predicate: Callable[[], Any], *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        res = predicate()
        if asyncio.iscoroutine(res):
            res = await res
        if res:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"Condition not met within {timeout:.2f}s")
        await asyncio.sleep(0.02)


# ---------------------------------------------------------------------------
# 1. Predicate: is_auto_schedule_excluded_room
# ---------------------------------------------------------------------------


def test_is_auto_schedule_excluded_room_positive_and_negative_cases() -> None:
    """Single-source predicate covers room_id, floor_id, and room_name without false positives."""
    # Positive cases
    assert is_auto_schedule_excluded_room("home_secret_basement") is True
    assert is_auto_schedule_excluded_room(room_id="home_secret_basement") is True
    assert is_auto_schedule_excluded_room(room_id="villa_secret_basement_2") is True
    assert is_auto_schedule_excluded_room(room_id="old_BASEMENT_room") is True
    assert is_auto_schedule_excluded_room(floor_id="b1") is True
    assert is_auto_schedule_excluded_room(floor_id=" B1 ") is True
    assert is_auto_schedule_excluded_room(floor_id="b2") is True
    assert is_auto_schedule_excluded_room(floor_id="b1f") is True
    assert is_auto_schedule_excluded_room(room_name="秘密地下室") is True
    assert is_auto_schedule_excluded_room(room_name="负一楼地下室") is True
    assert is_auto_schedule_excluded_room(room_name="隐秘密室") is True
    assert is_auto_schedule_excluded_room({"id": "home_vault", "floor_id": "b1", "room_name": "收藏室"}) is True
    assert is_auto_schedule_excluded_room({"id": "home_x", "floor_id": "1f", "name": "地下室储藏间"}) is True
    assert is_auto_schedule_excluded_room("home_vault", "b1", "酒窖") is True
    assert ScheduleService.is_auto_schedule_excluded_room("home_secret_basement") is True

    # Negative cases (normal public/bedroom rooms must NOT be excluded)
    assert is_auto_schedule_excluded_room("home_living", "1f", "客厅") is False
    assert is_auto_schedule_excluded_room("home_char_c_bedroom", "2f", "星野的卧室") is False
    assert is_auto_schedule_excluded_room("cafe_bar", "1f", "吧台座位") is False
    assert is_auto_schedule_excluded_room({"id": "home_living", "floor_id": "1f", "room_name": "客厅"}) is False
    assert is_auto_schedule_excluded_room({"id": "home_char_c_bedroom", "floor_id": "2f", "room_name": "星野的卧室"}) is False
    assert is_auto_schedule_excluded_room({"id": "cafe_bar", "floor_id": "1f", "room_name": "吧台座位"}) is False
    assert is_auto_schedule_excluded_room(room_id="home_balcony", floor_id="b", room_name="阳光阳台") is False
    assert is_auto_schedule_excluded_room(room_id="cafe_bar", floor_id="bar", room_name="吧台") is False
    assert is_auto_schedule_excluded_room() is False
    assert is_auto_schedule_excluded_room(None) is False


# ---------------------------------------------------------------------------
# 2. Daily Schedule Generation: Catalog Exclusion + Hallucination Correction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_daily_schedule_excludes_basement_from_catalog_and_corrects_hallucination(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """generate_daily_schedule omits basement from LLM catalog, strips peer/favorite leaks, and corrects hallucinations."""
    settings, db, ws_hub = await _init_world_with_basement(
        tmp_path,
        include_extra_excluded_rooms=True,
    )
    target_date = "2026-12-10"
    fixed_now = datetime(2026, 12, 10, 9, 0, tzinfo=TZ)

    # Seed peer char_b with an invited slot in home_secret_basement at 15:00 to verify zero peer-anchor leak
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO schedule_slots (
              character_id, local_date, hour, start_minute, duration_minutes,
              room_id, activity, detail_note, companion_with_json,
              status, execution_receipt, source, locked_by_user, updated_at
            )
            VALUES ('char_b', ?, 15, 0, 60, 'home_secret_basement', '和用户一起整理密室收藏', '', '["user"]',
                    'planned', NULL, 'manual', 1, ?)
            """,
            (target_date, now_iso),
        )

    # [STUB: LLM] intentionally hallucinates excluded rooms at hours 14, 15, 16, 17
    stub_slots = []
    for h in range(24):
        if h < 7 or h >= 23:
            rid, act = "home_char_a_bedroom", "在卧室熟睡"
        elif h == 14:
            rid, act = "home_secret_basement", "在地下室喝茶发呆"
        elif h == 15:
            rid, act = "home_secret_basement", "去地下室看看"
        elif h == 16:
            rid, act = "home_b1_cellar", "在酒窖小坐"
        elif h == 17:
            rid, act = "home_hidden_vault", "在暗格密室发呆"
        else:
            rid, act = "cafe_window", f"{h:02d}点在咖啡馆看书"
        stub_slots.append(
            {
                "hour": h,
                "room_id": rid,
                "activity": act,
                "detail_note": "",
                "companion_with": ["user"] if h == 15 else [],
            }
        )

    stub_llm = _StubLLM(
        [
            {
                "town_weather": "冬日暖阳",
                "daily_outfit": "米白羊绒毛衣配格纹半身裙",
                "outfit_item_id": None,
                "slots": stub_slots,
            }
        ]
    )
    svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)

    try:
        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            result = await svc.generate_daily_schedule("char_a", local_date=target_date, now=fixed_now)

        assert result["generated"] is True
        assert result["fallback_used"] is False
        assert len(stub_llm.calls) == 1

        # 1. Verify LLM catalog prompt & manifest exclude all private/basement rooms + peer/favorite leaks
        call = stub_llm.calls[0]
        user_prompt = call["messages"][0]["content"]
        manifest = call["manifest"] or {}
        assert "home_secret_basement" not in user_prompt
        assert "秘密地下室" not in user_prompt
        assert "home_b1_cellar" not in user_prompt
        assert "home_hidden_vault" not in user_prompt
        assert "home_living" in user_prompt
        assert "cafe_window" in user_prompt

        assert set(manifest["excluded_auto_room_ids"]) == {
            "home_secret_basement",
            "home_b1_cellar",
            "home_hidden_vault",
        }
        for excluded_id in ("home_secret_basement", "home_b1_cellar", "home_hidden_vault"):
            assert excluded_id not in manifest["valid_room_ids"]

        # 2. Verify hallucinated excluded rooms were auto-corrected to home_living in DB & response
        slots_by_hour = {int(s["hour"]): s for s in result["slots"]}
        assert len(slots_by_hour) == 24
        for h in (14, 15, 16, 17):
            assert slots_by_hour[h]["room_id"] == "home_living", f"Hour {h} was not normalized to home_living"
        assert all(
            s["room_id"] not in {"home_secret_basement", "home_b1_cellar", "home_hidden_vault"}
            for s in result["slots"]
        )

        # 3. Verify structured INFO logs (never silently dropped)
        info_messages = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO]
        assert any("excluded private/basement rooms from daily auto-schedule catalog" in m for m in info_messages)
        assert any("intercepted excluded private/basement room_id='home_secret_basement'" in m and "home_living" in m for m in info_messages)
        assert any("intercepted excluded private/basement room_id='home_b1_cellar'" in m and "home_living" in m for m in info_messages)
        assert any("intercepted excluded private/basement room_id='home_hidden_vault'" in m and "home_living" in m for m in info_messages)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_fallback_routine_and_locked_basement_preservation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fallback generation blocks favorite_rooms/custom basement slots; locked user basement slots survive regen."""
    settings, db, ws_hub = await _init_world_with_basement(
        tmp_path,
        include_extra_excluded_rooms=True,
        char_a_routine={
            "wake_hour": 7,
            "sleep_hour": 23,
            "bedroom_room_id": "home_char_a_bedroom",
            "favorite_rooms": ["home_secret_basement", "home_b1_cellar"],
            "slots": {
                "14": {"room_id": "home_secret_basement", "activity": "默认地下室发呆"},
            },
        },
    )
    target_date = "2026-12-10"
    fixed_now = datetime(2026, 12, 10, 9, 0, tzinfo=TZ)

    # llm_client=None forces deterministic fallback path (_build_default_24h_slots + _choose_character_rooms)
    svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub)

    try:
        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            res_fb = await svc.generate_daily_schedule("char_a", local_date=target_date, now=fixed_now)

        assert res_fb["fallback_used"] is True
        slots_by_hour = {int(s["hour"]): s for s in res_fb["slots"]}
        assert len(slots_by_hour) == 24
        assert slots_by_hour[14]["room_id"] == "home_living"
        assert all(
            s["room_id"] not in {"home_secret_basement", "home_b1_cellar", "home_hidden_vault"}
            for s in res_fb["slots"]
        )
        assert any(
            "Excluded private/basement room from favorite_rooms" in rec.getMessage()
            for rec in caplog.records
            if rec.levelno == logging.INFO
        )

        # User manually locks hour 20 to home_secret_basement, then forces unlocked regeneration
        slot_20_id = int(slots_by_hour[20]["id"])
        patched = await svc.patch_slot(
            slot_20_id,
            {
                "room_id": "home_secret_basement",
                "activity": "和用户一起在秘密地下室看老唱片",
                "companion_with": ["user"],
                "locked_by_user": True,
            },
            now=fixed_now,
        )
        assert patched["room_id"] == "home_secret_basement"
        assert patched["locked_by_user"] is True

        res_regen = await svc.generate_daily_schedule(
            "char_a",
            local_date=target_date,
            force_unlocked=True,
            now=fixed_now,
        )
        regen_by_hour = {int(s["hour"]): s for s in res_regen["slots"]}
        assert 20 in res_regen["skipped_locked_hours"]
        assert regen_by_hour[20]["room_id"] == "home_secret_basement"
        assert regen_by_hour[20]["locked_by_user"] is True
        for h, s in regen_by_hour.items():
            if h != 20:
                assert s["room_id"] not in {"home_secret_basement", "home_b1_cellar", "home_hidden_vault"}
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Positive User Actions: patch_slot, invite_character_schedule,
#    revise_from_interaction, and Backstage Theater
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_positive_patch_slot_and_revise_from_interaction_allow_secret_basement(
    tmp_path: Path,
) -> None:
    """User manual patch_slot and explicit interactive revise_from_interaction cleanly allow home_secret_basement."""
    settings, db, ws_hub = await _init_world_with_basement(tmp_path)
    target_date = "2026-12-10"
    fixed_now = datetime(2026, 12, 10, 14, 10, tzinfo=TZ)

    # Seed initial 24h schedule via fallback
    base_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub)
    sched = await base_svc.generate_daily_schedule("char_a", local_date=target_date, now=fixed_now)
    slots_by_hour = {int(s["hour"]): s for s in sched["slots"]}

    # 1. Manual patch_slot on active hour 14 -> home_secret_basement (syncs live character_states too!)
    patched_14 = await base_svc.patch_slot(
        int(slots_by_hour[14]["id"]),
        {
            "room_id": "home_secret_basement",
            "activity": "和用户一起探索秘密地下室",
            "companion_with": ["user"],
            "locked_by_user": True,
        },
        now=fixed_now,
    )
    assert patched_14["room_id"] == "home_secret_basement"
    assert patched_14["locked_by_user"] is True
    assert patched_14["companion_with"] == ["user"]

    st_row = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
    assert st_row is not None and st_row["room_id"] == "home_secret_basement"

    # 2. Gate 1 0ms pre-filter triggers on both full room name and short "去地下室"
    assert needs_schedule_revision("去地下室") is True
    assert needs_schedule_revision("下地下室看看") is True
    assert needs_schedule_revision("待会儿去秘密地下室", ["秘密地下室"]) is True

    # 3. revise_from_interaction ([STUB: LLM]) with explicit user invitation to secret basement
    stub_revisor = _StubLLM(
        [
            {
                "should_revise": True,
                "revisions": [
                    {
                        "local_date": target_date,
                        "hour": 16,
                        "timing": "scheduled",
                        "start_minute": 0,
                        "duration_minutes": 60,
                        "room_id": "home_secret_basement",
                        "activity": "应约和用户一起去秘密地下室聊悄悄话",
                        "companion_with": ["user"],
                        "reason": "用户明确邀约下午去秘密地下室",
                    }
                ],
            }
        ]
    )
    rev_svc = ScheduleService(db=db, settings=settings, llm_client=stub_revisor, ws_hub=ws_hub)

    try:
        rev_res = await rev_svc.revise_from_interaction(
            "char_a",
            "下午4点跟我一起去秘密地下室好不好？",
            reply_content="好呀，四点我跟你一起下去秘密地下室。",
            now=fixed_now,
        )
        assert rev_res["revised"] is True
        assert len(rev_res["applied"]) == 1
        assert rev_res["applied"][0]["room_id"] == "home_secret_basement"
        assert rev_res["applied"][0]["hour"] == 16
        assert rev_res["applied"][0]["companion_with"] == ["user"]

        # Verify revisor LLM received home_secret_basement in its legal room list
        assert len(stub_revisor.calls) == 1
        revisor_prompt = stub_revisor.calls[0]["messages"][0]["content"]
        assert "home_secret_basement" in revisor_prompt
        assert "秘密地下室" in revisor_prompt

        # Verify persisted in SQLite
        db_slot_16 = await db.fetchone(
            "SELECT room_id, source, companion_with_json FROM schedule_slots WHERE character_id='char_a' AND local_date=? AND hour=16",
            (target_date,),
        )
        assert db_slot_16 is not None
        assert db_slot_16["room_id"] == "home_secret_basement"
        assert db_slot_16["source"] == "user_interaction"
        assert json.loads(db_slot_16["companion_with_json"]) == ["user"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_invite_service_write_path_and_split_hour_allow_secret_basement(
    tmp_path: Path,
) -> None:
    """Invite write primitives (upsert_hour_segment + sync + walk) and split_hour cleanly allow home_secret_basement."""
    settings, db, ws_hub = await _init_world_with_basement(tmp_path)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.05)
    svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)
    target_date = "2026-12-10"
    fixed_now = datetime(2026, 12, 10, 14, 10, tzinfo=TZ)

    try:
        # 1. Simulate invite_character_schedule Path 2 (upsert_hour_segment on ungenerated hour -> home_secret_basement)
        async with db.write_transaction() as conn:
            upsert_res = await svc.upsert_hour_segment(
                conn,
                "char_a",
                target_date,
                14,
                0,
                60,
                {
                    "room_id": "home_secret_basement",
                    "activity": "约在秘密地下室一起喝热可可",
                    "detail_note": "",
                    "companion_with": ["user"],
                    "status": "planned",
                    "execution_receipt": None,
                    "source": "manual",
                    "locked_by_user": True,
                },
                respect_locked=False,
            )
            assert upsert_res["written"] is True
            seg = upsert_res["written_segments"][0]
            assert seg["room_id"] == "home_secret_basement"
            assert int(seg["locked_by_user"]) == 1

            diff = await sync_character_state_from_slot(
                conn,
                "char_a",
                seg,
                defer_room_move=True,
            )
            assert diff["deferred_walk"] is True
            assert diff["new_room_id"] == "home_secret_basement"

        walk = await transit.start_walk(
            "char_a",
            str(diff["old_room_id"]),
            str(diff["new_room_id"]),
            target_activity=str(diff["new_activity_text"]),
            source="invite",
        )
        assert walk is not None
        assert walk["hops"] == 2
        assert walk["to_room_id"] == "home_secret_basement"
        assert walk["to_floor_id"] == "b1"
        _assert_valid_waypoints(walk["waypoints"])

        await _wait_until(
            lambda: transit.get_transit("char_a") is None and len(ws_hub.by_type("character.moved")) == 1,
            timeout=2.0,
        )
        st = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st is not None and st["room_id"] == "home_secret_basement"

        # 2. split_hour with second_room_id='home_secret_basement' is also 100% allowed
        await svc.generate_daily_schedule("char_b", local_date=target_date, now=fixed_now)
        split_slots = await svc.split_hour(
            "char_b",
            target_date,
            15,
            mode="split_at",
            split_at_minute=30,
            second_room_id="home_secret_basement",
            second_activity="下半小时去秘密地下室",
            now=fixed_now,
        )
        assert len(split_slots) == 2
        assert split_slots[1]["room_id"] == "home_secret_basement"
        assert split_slots[1]["start_minute"] == 30
    finally:
        await transit.stop()
        await db.close()


@_SKIP_WITHOUT_FASTAPI
def test_invite_character_schedule_api_allows_secret_basement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/schedule/invite cleanly schedules and locks a character into home_secret_basement."""
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    monkeypatch.setenv("RP_TOWN_WALK_SECONDS_PER_HOP", "0")
    fixed_now = datetime(2026, 12, 10, 14, 10, tzinfo=TZ)
    monkeypatch.setattr(schedule_api, "get_local_now", lambda _tz=None: fixed_now)
    monkeypatch.setattr(
        schedule_service_mod,
        "_resolve_local_dt",
        lambda tz, now=None: fixed_now if now is None else (now.astimezone(tz) if now.tzinfo else now.replace(tzinfo=tz)),
    )

    settings = Settings(data_dir=tmp_path / "invite_data", admin_password=TEST_PASSWORD)
    app = create_app(settings)

    with TestClient(app) as client:
        login_resp = client.post(
            "/api/auth/login",
            json={"password": TEST_PASSWORD, "device_name": "basement-pytest", "issue_token": True},
        )
        assert login_resp.status_code == 200
        headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}

        # Seed home b1 floor + home_secret_basement + char_a via real DB
        async def _seed() -> None:
            db = app.state.container.db
            now_iso = utc_now_iso()
            floors = [
                {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1, "bg_cleared": False},
                {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2, "bg_cleared": False},
                {"id": "b1", "name": "负一楼 · 秘密地下室", "sort_order": 3, "bg_cleared": False},
            ]
            async with db.write_transaction() as conn:
                await conn.execute(
                    "UPDATE town_places SET floors_json = ? WHERE id = 'home'",
                    (json.dumps(floors, ensure_ascii=False),),
                )
                await conn.execute(
                    """
                    INSERT INTO rooms (
                      id, place_id, floor_id, name, description,
                      room_x, room_y, icon, sort_order, enabled, created_at
                    )
                    VALUES ('home_secret_basement', 'home', 'b1', '秘密地下室', '秘密空间', 50.0, 52.0, 'key-round', 20, 1, ?)
                    """,
                    (now_iso,),
                )
                await conn.execute(
                    """
                    INSERT INTO characters (
                      id, name, short_bio, persona_text, default_routine_json,
                      sort_order, enabled, created_at, updated_at
                    )
                    VALUES ('char_a', '林晚', '室友', '人设', '{"wake_hour":7,"sleep_hour":23}', 0, 1, ?, ?)
                    """,
                    (now_iso, now_iso),
                )
                await conn.execute(
                    """
                    INSERT INTO character_states (
                      character_id, room_id, activity_text, activity_basis,
                      sleep_state, input_epoch, mood_updated_at, updated_at
                    )
                    VALUES ('char_a', 'home_living', '在客厅看书', 'planned', 'awake', 1, ?, ?)
                    """,
                    (now_iso, now_iso),
                )

        assert client.portal is not None
        client.portal.call(_seed)

        # Invite to future hour 16 in home_secret_basement (creates new locked slot)
        resp_future = client.post(
            "/api/schedule/invite",
            headers=headers,
            json={
                "character_id": "char_a",
                "date": "2026-12-10",
                "hour": 16,
                "room_id": "home_secret_basement",
                "activity": "约在秘密地下室一起喝热可可",
            },
        )
        assert resp_future.status_code == 200, resp_future.text
        slot_16 = resp_future.json()["slot"]
        assert slot_16["room_id"] == "home_secret_basement"
        assert slot_16["locked_by_user"] is True
        assert "user" in slot_16["companion_with"]

        # Invite to current hour 14 in home_secret_basement -> syncs live state cleanly
        resp_now = client.post(
            "/api/schedule/invite",
            headers=headers,
            json={
                "character_id": "char_a",
                "date": "2026-12-10",
                "hour": 14,
                "room_id": "home_secret_basement",
                "activity": "现在一起去秘密地下室",
            },
        )
        assert resp_now.status_code == 200, resp_now.text
        slot_14 = resp_now.json()["slot"]
        assert slot_14["room_id"] == "home_secret_basement"
        assert slot_14["locked_by_user"] is True
        assert "user" in slot_14["companion_with"]

        async def _check_state() -> str | None:
            row = await app.state.container.db.fetchone(
                "SELECT room_id FROM character_states WHERE character_id = 'char_a'"
            )
            return str(row["room_id"]) if row else None

        assert client.portal.call(_check_state) == "home_secret_basement"


@pytest.mark.asyncio
async def test_backstage_theater_still_allowed_when_user_brings_two_chars_to_basement(
    tmp_path: Path,
) -> None:
    """Two awake characters placed together in home_secret_basement can still trigger backstage theater."""
    settings, db, ws_hub = await _init_world_with_basement(tmp_path)
    now_dt = datetime(2026, 12, 10, 15, 0, tzinfo=TZ)

    async with db.write_transaction() as conn:
        await conn.execute(
            "UPDATE character_states SET room_id = 'home_secret_basement', sleep_state = 'awake' WHERE character_id IN ('char_a', 'char_b')"
        )

    stub_llm = _StubLLM(
        [
            {
                "turns": [
                    {"speaker_id": "char_a", "content": "地下室这盏暖灯打开以后还挺舒服的。"},
                    {"speaker_id": "char_b", "content": "对呀，而且这儿好安静，刚好适合翻翻旧相册。"},
                ]
            }
        ]
    )
    bs = BackstageService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)

    try:
        res = await bs.maybe_run_backstage_theater(now=now_dt)
        assert res["triggered"] is True
        assert res["room_id"] == "home_secret_basement"
        assert set(res["character_ids"]) == {"char_a", "char_b"}
        assert res["turn_count"] == 2
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Cross-Floor Smooth Walking (transit_service.py)
# ---------------------------------------------------------------------------


def test_resolve_floor_meta_handles_b1_regardless_of_floors_json_order() -> None:
    """Ground floor remains '1f' and 'b1' resolves to level -1 across all floor list orderings."""
    floors_tail = [
        {"id": "1f", "name": "一楼", "sort_order": 1},
        {"id": "2f", "name": "二楼", "sort_order": 2},
        {"id": "b1", "name": "负一楼", "sort_order": 3},
    ]
    floors_head = [
        {"id": "b1", "name": "负一楼", "sort_order": 0},
        {"id": "1f", "name": "一楼", "sort_order": 1},
        {"id": "2f", "name": "二楼", "sort_order": 2},
    ]
    floors_legacy = [
        {"id": "1f", "name": "一楼", "sort_order": 1},
        {"id": "2f", "name": "二楼", "sort_order": 2},
    ]

    for floors in (floors_tail, floors_head, floors_legacy):
        assert _resolve_floor_meta("home", floors, "1f") == ("1f", 0, "1f")
        assert _resolve_floor_meta("home", floors, "2f") == ("2f", 1, "1f")
        assert _resolve_floor_meta("home", floors, "b1") == ("b1", -1, "1f")
        assert _resolve_floor_meta("home", floors, "B1") == ("b1", -1, "1f")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "home_floors",
    [
        [
            {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1, "bg_cleared": False},
            {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2, "bg_cleared": False},
            {"id": "b1", "name": "负一楼 · 秘密地下室", "sort_order": 3, "bg_cleared": False},
        ],
        [
            {"id": "b1", "name": "负一楼 · 秘密地下室", "sort_order": 0, "bg_cleared": False},
            {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1, "bg_cleared": False},
            {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2, "bg_cleared": False},
        ],
    ],
)
async def test_transit_smooth_cross_floor_paths_with_b1(
    tmp_path: Path,
    home_floors: list[dict[str, Any]],
) -> None:
    """Verify home 1f->b1, b1->1f, 2f->b1, b1->2f, and cross-building cafe<->b1 smooth routes."""
    _settings, db, ws_hub = await _init_world_with_basement(tmp_path, home_floors=home_floors)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0, max_hops=5)

    try:
        # 1. home 1f -> b1 (2 hops, fast summon invite pace: 2 * 2s = 4000ms)
        w_1f_b1 = await transit.start_walk("char_a", "home_living", "home_secret_basement", source="invite")
        assert w_1f_b1 is not None
        assert w_1f_b1["hops"] == 2
        assert w_1f_b1["duration_ms"] == 4000
        assert w_1f_b1["from_floor_id"] == "1f" and w_1f_b1["to_floor_id"] == "b1"
        wp = w_1f_b1["waypoints"]
        _assert_valid_waypoints(wp)
        assert _leg_sequence(wp) == [("floor", "home", "1f"), ("floor", "home", "b1")]
        segs_1f = [s for s in wp if s.get("floor_id") == "1f"]
        segs_b1 = [s for s in wp if s.get("floor_id") == "b1"]
        assert (segs_1f[0]["from_x"], segs_1f[0]["from_y"]) == (27.0, 52.0)
        assert (segs_1f[-1]["to_x"], segs_1f[-1]["to_y"]) == (50.0, 62.0)
        assert (segs_b1[0]["from_x"], segs_b1[0]["from_y"]) == (50.0, 24.0)
        assert (segs_b1[-1]["to_x"], segs_b1[-1]["to_y"]) == (50.0, 52.0)
        await transit.cancel_walk("char_a")

        async def _place_char_a(rid: str) -> None:
            async with db.write_transaction() as conn:
                await conn.execute(
                    "UPDATE character_states SET room_id = ? WHERE character_id = 'char_a'",
                    (rid,),
                )

        # 2. home b1 -> 1f (2 hops, b1 room -> b1 stairs -> 1f basement stairs -> kitchen)
        await _place_char_a("home_secret_basement")
        w_b1_1f = await transit.start_walk("char_a", "home_secret_basement", "home_kitchen", source="schedule")
        assert w_b1_1f is not None
        assert w_b1_1f["hops"] == 2
        assert w_b1_1f["duration_ms"] == 10000
        assert w_b1_1f["from_floor_id"] == "b1" and w_b1_1f["to_floor_id"] == "1f"
        wp = w_b1_1f["waypoints"]
        _assert_valid_waypoints(wp)
        assert _leg_sequence(wp) == [("floor", "home", "b1"), ("floor", "home", "1f")]
        segs_b1 = [s for s in wp if s.get("floor_id") == "b1"]
        segs_1f = [s for s in wp if s.get("floor_id") == "1f"]
        assert (segs_b1[0]["from_x"], segs_b1[0]["from_y"]) == (50.0, 52.0)
        assert (segs_b1[-1]["to_x"], segs_b1[-1]["to_y"]) == (50.0, 24.0)
        assert (segs_1f[0]["from_x"], segs_1f[0]["from_y"]) == (50.0, 62.0)
        assert (segs_1f[-1]["to_x"], segs_1f[-1]["to_y"]) == (73.0, 30.0)
        await transit.cancel_walk("char_a")

        # 3. home 2f -> b1 (3 hops, fast summon invite pace: min(3 * 2s, 6s) = 6000ms)
        await _place_char_a("home_char_a_bedroom")
        w_2f_b1 = await transit.start_walk("char_a", "home_char_a_bedroom", "home_secret_basement", source="invite")
        assert w_2f_b1 is not None
        assert w_2f_b1["hops"] == 3
        assert w_2f_b1["duration_ms"] == 6000
        assert w_2f_b1["from_floor_id"] == "2f" and w_2f_b1["to_floor_id"] == "b1"
        wp = w_2f_b1["waypoints"]
        _assert_valid_waypoints(wp)
        assert _leg_sequence(wp) == [
            ("floor", "home", "2f"),
            ("floor", "home", "1f"),
            ("floor", "home", "b1"),
        ]
        segs_2f = [s for s in wp if s.get("floor_id") == "2f"]
        segs_1f = [s for s in wp if s.get("floor_id") == "1f"]
        segs_b1 = [s for s in wp if s.get("floor_id") == "b1"]
        assert (segs_2f[-1]["to_x"], segs_2f[-1]["to_y"]) == (50.0, 72.0)
        assert (segs_1f[0]["from_x"], segs_1f[0]["from_y"]) == (50.0, 28.0)
        assert (segs_1f[-1]["to_x"], segs_1f[-1]["to_y"]) == (50.0, 62.0)
        assert (segs_b1[0]["from_x"], segs_b1[0]["from_y"]) == (50.0, 24.0)
        assert (segs_b1[-1]["to_x"], segs_b1[-1]["to_y"]) == (50.0, 52.0)
        await transit.cancel_walk("char_a")

        # 4. home b1 -> 2f (3 hops, passes smoothly through b1 -> 1f corridor -> 2f)
        await _place_char_a("home_secret_basement")
        w_b1_2f = await transit.start_walk("char_a", "home_secret_basement", "home_my_bedroom", source="schedule")
        assert w_b1_2f is not None
        assert w_b1_2f["hops"] == 3
        assert w_b1_2f["duration_ms"] == 15000
        wp = w_b1_2f["waypoints"]
        _assert_valid_waypoints(wp)
        assert _leg_sequence(wp) == [
            ("floor", "home", "b1"),
            ("floor", "home", "1f"),
            ("floor", "home", "2f"),
        ]
        segs_b1 = [s for s in wp if s.get("floor_id") == "b1"]
        segs_1f = [s for s in wp if s.get("floor_id") == "1f"]
        segs_2f = [s for s in wp if s.get("floor_id") == "2f"]
        assert (segs_b1[-1]["to_x"], segs_b1[-1]["to_y"]) == (50.0, 24.0)
        assert (segs_1f[0]["from_x"], segs_1f[0]["from_y"]) == (50.0, 62.0)
        assert (segs_1f[-1]["to_x"], segs_1f[-1]["to_y"]) == (50.0, 28.0)
        assert (segs_2f[0]["from_x"], segs_2f[0]["from_y"]) == (50.0, 72.0)
        assert (segs_2f[-1]["to_x"], segs_2f[-1]["to_y"]) == (34.0, 28.0)
        await transit.cancel_walk("char_a")

        # 5. Cross-building cafe 1f <-> home b1 (4 hops, fast summon invite pace capped at 6000ms)
        await _place_char_a("cafe_bar")
        w_cafe_b1 = await transit.start_walk("char_a", "cafe_bar", "home_secret_basement", source="invite")
        assert w_cafe_b1 is not None
        assert w_cafe_b1["hops"] == 4
        assert w_cafe_b1["duration_ms"] == 6000
        wp = w_cafe_b1["waypoints"]
        _assert_valid_waypoints(wp)
        assert _leg_sequence(wp) == [
            ("floor", "cafe", "1f"),
            ("town", "", None),
            ("floor", "home", "1f"),
            ("floor", "home", "b1"),
        ]
        home_1f_segs = [s for s in wp if s.get("place_id") == "home" and s.get("floor_id") == "1f"]
        assert (home_1f_segs[0]["from_x"], home_1f_segs[0]["from_y"]) == (50.0, 90.0)
        assert (home_1f_segs[-1]["to_x"], home_1f_segs[-1]["to_y"]) == (50.0, 62.0)
        await transit.cancel_walk("char_a")

        await _place_char_a("home_secret_basement")
        w_b1_cafe = await transit.start_walk("char_a", "home_secret_basement", "cafe_bar", source="schedule")
        assert w_b1_cafe is not None
        assert w_b1_cafe["hops"] == 4
        wp = w_b1_cafe["waypoints"]
        _assert_valid_waypoints(wp)
        assert _leg_sequence(wp) == [
            ("floor", "home", "b1"),
            ("floor", "home", "1f"),
            ("town", "", None),
            ("floor", "cafe", "1f"),
        ]
        home_1f_exit = [s for s in wp if s.get("place_id") == "home" and s.get("floor_id") == "1f"]
        assert (home_1f_exit[0]["from_x"], home_1f_exit[0]["from_y"]) == (50.0, 62.0)
        assert (home_1f_exit[-1]["to_x"], home_1f_exit[-1]["to_y"]) == (50.0, 90.0)
        await transit.cancel_walk("char_a")
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_transit_timed_arrival_commit_into_b1_secret_basement(tmp_path: Path) -> None:
    """Timed walk from 2f to b1 commits character_states.room_id and emits character.moved(to_floor_id='b1')."""
    _settings, db, ws_hub = await _init_world_with_basement(tmp_path)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.05)

    try:
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        walk = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "home_secret_basement",
            target_activity="来到秘密地下室",
            source="invite",
        )
        assert walk is not None
        assert walk["hops"] == 3
        assert walk["to_floor_id"] == "b1"

        await _wait_until(
            lambda: transit.get_transit("char_a") is None and len(ws_hub.by_type("character.moved")) == 1,
            timeout=2.0,
        )

        st_row = await db.fetchone("SELECT room_id, activity_text FROM character_states WHERE character_id = 'char_a'")
        assert st_row is not None
        assert st_row["room_id"] == "home_secret_basement"
        assert st_row["activity_text"] == "来到秘密地下室"

        moved = ws_hub.by_type("character.moved")
        assert len(moved) == 1
        assert moved[0]["to_room_id"] == "home_secret_basement"
        assert moved[0]["to_floor_id"] == "b1"
        assert moved[0]["via_walk"] is True
        assert moved[0]["hops"] == 3
    finally:
        await transit.stop()
        await db.close()
