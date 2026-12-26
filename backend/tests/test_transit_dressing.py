"""Targeted integration tests for two-phase departure dressing + walking transit.

Uses real SQLite (v16 migrations), real ``app.world.wardrobe_neatness``, real
``app.world.wardrobe_store``, real ``CharacterTransitService``, real ``PromptComposer``,
and real ``DirectedSceneService``. All timings use sub-second durations for fast,
deterministic execution.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable

import pytest

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.prompt.composer import PromptComposer
from app.world import wardrobe_store
from app.world.directed_scene_service import DirectedSceneService
from app.world.transit_service import CharacterTransitService, _utc_now

try:
    from fastapi.testclient import TestClient

    from app.main import create_app

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    _HAS_FASTAPI = False


TEST_PASSWORD = "DressTransitPass!2026"


class _RecordingWSHub:
    """In-memory WS recorder capturing exact event order and payloads."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any], **_kw: Any) -> int:
        self.events.append((event_type, dict(payload)))
        return 1

    def clear(self) -> None:
        self.events.clear()

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [p for et, p in self.events if et == event_type]

    def types(self) -> list[str]:
        return [et for et, _ in self.events]


def _assert_valid_waypoints(waypoints: list[dict[str, Any]]) -> None:
    assert isinstance(waypoints, list) and len(waypoints) >= 1
    assert waypoints[0]["t_start"] == 0.0
    assert waypoints[-1]["t_end"] == 1.0
    prev_end = 0.0
    for idx, seg in enumerate(waypoints):
        t0, t1 = float(seg["t_start"]), float(seg["t_end"])
        assert 0.0 <= t0 < t1 <= 1.0, f"Invalid t range at seg {idx}: {seg}"
        if idx > 0:
            assert t0 == prev_end, f"Non-contiguous waypoint at seg {idx}: {t0} != {prev_end}"
        prev_end = t1


async def _wait_until(
    predicate: Callable[[], Any],
    *,
    timeout: float = 3.0,
    interval: float = 0.015,
) -> None:
    deadline = time.monotonic() + timeout
    while True:
        res = predicate()
        if asyncio.iscoroutine(res):
            res = await res
        if res:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"Condition not satisfied within {timeout:.2f}s")
        await asyncio.sleep(interval)


async def _init_world(tmp_path: Path) -> tuple[Settings, Database, _RecordingWSHub]:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
        walk_seconds_per_hop=0.05,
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
              ('char_a', '林晚', '温和细致的室友', '你是林晚，语气温和自然。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?),
              ('char_b', '苏禾', '爱画水彩的室友', '你是苏禾，开朗细致。',
               '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?),
              ('char_c', '江月', '喜欢泡茶的室友', '你是江月，沉静温和。',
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
              ('char_a', 'home_char_a_bedroom', '在卧室休息', 'planned', 'awake', 1, ?, ?),
              ('char_b', 'home_char_b_bedroom', '在卧室画画', 'planned', 'awake', 1, ?, ?),
              ('char_c', 'home_kitchen', '在厨房泡茶', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
        )
    return settings, db, _RecordingWSHub()


async def _seed_wardrobe_and_wear(
    db: Database,
    character_id: str,
    *,
    outdoor_name: str = "米白针织开衫配牛仔裤",
    sleepwear_name: str = "浅蓝棉质睡衣套装",
    homewear_name: str = "宽松米色家居卫衣",
    wear_kind: str = "outdoor",
    state_note: str = "",
    locked_by_user: bool = False,
) -> dict[str, dict[str, Any]]:
    outdoor = await wardrobe_store.create_wardrobe_item(
        db,
        character_id,
        name=outdoor_name,
        category="outdoor",
        seasons=["spring", "summer", "autumn", "winter"],
        description="清爽得体的米白针织开衫与直筒浅蓝牛仔裤，搭配帆布鞋",
        visual_tags="knit cardigan, jeans, sneakers",
    )
    sleepwear = await wardrobe_store.create_wardrobe_item(
        db,
        character_id,
        name=sleepwear_name,
        category="sleepwear",
        seasons=["spring", "summer", "autumn", "winter"],
        description="柔软透气的浅蓝纯棉长袖睡衣套装",
        visual_tags="light blue cotton pajamas",
    )
    homewear = await wardrobe_store.create_wardrobe_item(
        db,
        character_id,
        name=homewear_name,
        category="homewear",
        seasons=["spring", "summer", "autumn", "winter"],
        description="干净整齐的米色棉质居家卫衣与休闲长裤",
        visual_tags="beige loungewear hoodie",
    )
    items = {"outdoor": outdoor, "sleepwear": sleepwear, "homewear": homewear}
    chosen = items[wear_kind]
    await wardrobe_store.wear_outfit(
        db,
        character_id,
        wardrobe_item_id=chosen["id"],
        name=chosen["name"],
        category=chosen["category"],
        description=chosen["description"],
        visual_tags=chosen["visual_tags"],
        state_note=state_note,
        locked_by_user=locked_by_user,
        source="manual",
    )
    return items


@pytest.mark.asyncio
async def test_disheveled_outfit_two_phase_dressing_then_walking_then_arrival(tmp_path: Path) -> None:
    """Disheveled outfit enters phase='dressing', stays at origin, clears state_note via outfit.updated, then walks & arrives."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    items = await _seed_wardrobe_and_wear(
        db,
        "char_a",
        wear_kind="outdoor",
        state_note="衣衫不整，衬衫扣子解开了两颗、领口散开",
        locked_by_user=True,
    )
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.05,
        dress_tidy_seconds=0.09,
        dress_change_seconds=0.14,
    )
    try:
        payload = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "home_living",  # 2 hops -> 100ms walk + 90ms tidy = 190ms total
            target_activity="下楼去客厅喝茶",
            source="schedule",
        )
        assert payload is not None
        assert payload["phase"] == "dressing"
        assert payload["dress_duration_ms"] == 90
        assert payload["walk_duration_ms"] == 100
        assert payload["duration_ms"] == 190
        assert isinstance(payload["dress_ends_at"], str) and payload["dress_ends_at"].endswith("Z")
        assert payload["dress_remaining_ms"] > 0
        assert payload["dress_reason"] == "disheveled"
        assert payload["dress_label"]

        # Stationary origin segment [0.0, t_dress] followed by contiguous walking segments [t_dress, 1.0]
        wps = payload["waypoints"]
        _assert_valid_waypoints(wps)
        assert len(wps) >= 2
        assert wps[0]["scope"] == "floor"
        assert wps[0]["place_id"] == "home"
        assert wps[0]["floor_id"] == "2f"
        assert wps[0]["from_x"] == wps[0]["to_x"]
        assert wps[0]["from_y"] == wps[0]["to_y"]

        # While dressing, DB room_id stays at origin bedroom
        state_mid = await db.fetchone(
            "SELECT room_id FROM character_states WHERE character_id = 'char_a'"
        )
        assert state_mid is not None and state_mid["room_id"] == "home_char_a_bedroom"

        # Wait until full two-phase transit finishes
        await _wait_until(lambda: transit.get_transit("char_a") is None, timeout=3.0)

        # Verify event order: walking(dressing) -> outfit.updated -> walking(walking) -> character.moved
        ev_types = ws_hub.types()
        assert ev_types[0] == "character.walking"
        assert "outfit.updated" in ev_types
        assert "character.moved" in ev_types
        outfit_idx = ev_types.index("outfit.updated")
        moved_idx = ev_types.index("character.moved")
        walking_indices = [i for i, et in enumerate(ev_types) if et == "character.walking"]
        assert len(walking_indices) == 2
        assert walking_indices[0] < outfit_idx < walking_indices[1] < moved_idx

        walk_dressing_evt = ws_hub.events[walking_indices[0]][1]
        walk_moving_evt = ws_hub.events[walking_indices[1]][1]
        outfit_evt = ws_hub.events[outfit_idx][1]
        moved_evt = ws_hub.events[moved_idx][1]

        assert walk_dressing_evt["phase"] == "dressing"
        assert walk_moving_evt["phase"] == "walking"
        assert walk_moving_evt["dress_remaining_ms"] == 0
        assert outfit_evt["character_id"] == "char_a"
        assert outfit_evt["source"] == "auto_dress"
        assert outfit_evt["current_outfit"]["state_note"] == ""
        assert outfit_evt["current_outfit"]["wardrobe_item_id"] == items["outdoor"]["id"]
        assert outfit_evt["current_outfit"]["locked_by_user"] is True
        assert moved_evt["to_room_id"] == "home_living"
        assert moved_evt["early_arrival"] is False

        # Verify persisted DB state
        final_state = await db.fetchone(
            "SELECT room_id, activity_text FROM character_states WHERE character_id = 'char_a'"
        )
        assert final_state is not None
        assert final_state["room_id"] == "home_living"
        persisted_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert persisted_outfit is not None
        assert persisted_outfit["state_note"] == ""
        assert persisted_outfit["wardrobe_item_id"] == items["outdoor"]["id"]
        assert persisted_outfit["locked_by_user"] is True
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_sleepwear_leaving_home_changes_into_outdoor_wardrobe_item(tmp_path: Path) -> None:
    """Wearing unlocked sleepwear to an external public place triggers change_outdoor and equips outdoor wardrobe item."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    items = await _seed_wardrobe_and_wear(
        db,
        "char_a",
        wear_kind="sleepwear",
        state_note="",
        locked_by_user=False,
    )
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.04,
        dress_tidy_seconds=0.05,
        dress_change_seconds=0.08,
    )
    try:
        payload = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "cafe_bar",
            target_activity="去咖啡馆喝拿铁",
            source="schedule",
        )
        assert payload is not None
        assert payload["phase"] == "dressing"
        assert payload["dress_duration_ms"] == 80
        assert payload["dress_reason"] == "sleepwear_outdoor"
        _assert_valid_waypoints(payload["waypoints"])

        await _wait_until(lambda: transit.get_transit("char_a") is None, timeout=3.0)

        outfit_evts = ws_hub.by_type("outfit.updated")
        assert len(outfit_evts) == 1
        updated_outfit = outfit_evts[0]["current_outfit"]
        assert updated_outfit["wardrobe_item_id"] == items["outdoor"]["id"]
        assert updated_outfit["category"] == "outdoor"
        assert updated_outfit["state_note"] == ""

        persisted_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert persisted_outfit is not None
        assert persisted_outfit["wardrobe_item_id"] == items["outdoor"]["id"]
        assert persisted_outfit["category"] == "outdoor"

        final_state = await db.fetchone(
            "SELECT room_id FROM character_states WHERE character_id = 'char_a'"
        )
        assert final_state is not None and final_state["room_id"] == "cafe_bar"
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_clean_outdoor_home_internal_and_bath_exempt_skip_dressing(tmp_path: Path) -> None:
    """Clean outdoor wear, clean homewear/sleepwear indoors, and going to bath skip dressing with 0ms delay."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.04,
        dress_tidy_seconds=0.08,
        dress_change_seconds=0.12,
    )
    try:
        # 1. Clean outdoor wear going to cafe -> 0ms dressing
        await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="")
        w1 = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        assert w1 is not None
        assert w1["phase"] == "walking"
        assert w1["dress_duration_ms"] == 0
        assert w1["dress_ends_at"] is None
        assert w1["dress_remaining_ms"] == 0
        assert w1["walk_duration_ms"] == w1["duration_ms"]
        await transit.cancel_walk("char_a")

        # 2. Clean homewear moving inside home -> 0ms dressing
        ws_hub.clear()
        await _seed_wardrobe_and_wear(db, "char_b", wear_kind="homewear", state_note="")
        w2 = await transit.start_walk("char_b", "home_char_b_bedroom", "home_living", source="schedule")
        assert w2 is not None
        assert w2["phase"] == "walking"
        assert w2["dress_duration_ms"] == 0
        await _wait_until(lambda: transit.get_transit("char_b") is None, timeout=2.0)
        assert ws_hub.by_type("outfit.updated") == []

        # 3. Disheveled moving inside home into bath (room_role='bath') -> bath_exempt, 0ms dressing
        ws_hub.clear()
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_c'"
        )
        await _seed_wardrobe_and_wear(
            db,
            "char_c",
            wear_kind="sleepwear",
            state_note="刚醒衣衫凌乱，扣子没系好",
        )
        w3 = await transit.start_walk("char_c", "home_char_a_bedroom", "home_bath", source="schedule")
        assert w3 is not None
        assert w3["phase"] == "walking"
        assert w3["dress_duration_ms"] == 0
        await transit.cancel_walk("char_c")
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_cancel_walk_during_dressing_keeps_outfit_and_origin_room(tmp_path: Path) -> None:
    """Cancelling during phase='dressing' leaves character in origin room and does NOT mutate outfit."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    orig_note = "衣衫不整，肩带滑落尚未整理"
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note=orig_note)
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.10,
        dress_tidy_seconds=0.45,
        dress_change_seconds=0.50,
    )
    try:
        w = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert w is not None and w["phase"] == "dressing"

        cancelled = await transit.cancel_walk("char_a", reason="user_stayed_in_room")
        assert cancelled is not None
        assert cancelled["reason"] == "user_stayed_in_room"
        assert transit.get_transit("char_a") is None

        # Wait briefly to verify no stray timer fires
        await asyncio.sleep(0.12)
        assert ws_hub.by_type("outfit.updated") == []
        assert ws_hub.by_type("character.moved") == []
        assert len(ws_hub.by_type("character.walk_cancelled")) == 1

        state = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert state is not None and state["room_id"] == "home_char_a_bedroom"
        cur_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert cur_outfit is not None and cur_outfit["state_note"] == orig_note
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_arrive_immediately_during_dressing_applies_outfit_before_moved(tmp_path: Path) -> None:
    """Early arrival during phase='dressing' MUST apply neatness plan & emit outfit.updated BEFORE character.moved."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    items = await _seed_wardrobe_and_wear(
        db,
        "char_a",
        wear_kind="sleepwear",
        state_note="没穿衣服，刚换下一半",
        locked_by_user=False,
    )
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.20,
        dress_tidy_seconds=0.50,
        dress_change_seconds=0.60,
    )
    try:
        w = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        assert w is not None and w["phase"] == "dressing"

        moved = await transit.arrive_immediately("char_a")
        assert moved is not None
        assert moved["early_arrival"] is True
        assert moved["to_room_id"] == "cafe_bar"
        assert transit.get_transit("char_a") is None

        # outfit.updated strictly precedes character.moved
        ev_types = ws_hub.types()
        assert "outfit.updated" in ev_types and "character.moved" in ev_types
        assert ev_types.index("outfit.updated") < ev_types.index("character.moved")
        assert len(ws_hub.by_type("outfit.updated")) == 1

        # Persisted outfit is clean outdoor wear, NEVER undressed/disheveled
        cur_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert cur_outfit is not None
        assert cur_outfit["state_note"] == ""
        assert cur_outfit["wardrobe_item_id"] == items["outdoor"]["id"]

        state = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert state is not None and state["room_id"] == "cafe_bar"
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_fast_summon_accelerates_dressing_and_midwalk_reroute_skips_redress(tmp_path: Path) -> None:
    """Fast-summon during dressing trims duration while keeping dress_plan; mid-walk reroute does not re-dress."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    items = await _seed_wardrobe_and_wear(
        db,
        "char_a",
        wear_kind="sleepwear",
        state_note="",
        locked_by_user=False,
    )
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=5.0,
        dress_tidy_seconds=10.0,
        dress_change_seconds=18.0,
    )
    try:
        slow = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        assert slow is not None
        assert slow["phase"] == "dressing"
        assert slow["dress_duration_ms"] == 18000
        assert slow["walk_duration_ms"] == 20000
        assert slow["duration_ms"] == 38000

        # Fast-summon to same destination trims remaining dress + walk while preserving phase='dressing'
        fast = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="move_tag")
        assert fast is not None
        assert fast["walk_id"] == slow["walk_id"]
        assert fast["phase"] == "dressing"
        assert fast["dress_duration_ms"] <= 10000
        assert fast["walk_duration_ms"] <= 6000
        assert fast["duration_ms"] < slow["duration_ms"]
        _assert_valid_waypoints(fast["waypoints"])

        # Arrive immediately to verify dress_plan was still preserved & executed
        moved = await transit.arrive_immediately("char_a")
        assert moved is not None
        cur_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert cur_outfit is not None and cur_outfit["wardrobe_item_id"] == items["outdoor"]["id"]

        # Mid-walk reroute when already in phase='walking' must NOT trigger dressing
        ws_hub.clear()
        await _seed_wardrobe_and_wear(db, "char_b", wear_kind="outdoor", state_note="")
        w_walk = await transit.start_walk("char_b", "home_char_b_bedroom", "home_living", source="schedule")
        assert w_walk is not None and w_walk["phase"] == "walking"
        # Even if state_note somehow changed mid-walk, rerouting while already walking skips dressing
        await wardrobe_store.wear_outfit(
            db,
            "char_b",
            name="米白针织开衫",
            category="outdoor",
            description="米白针织开衫",
            state_note="领口微乱",
            source="manual",
        )
        rerouted = await transit.start_walk("char_b", "home_char_b_bedroom", "home_kitchen", source="schedule")
        assert rerouted is not None
        assert rerouted["phase"] == "walking"
        assert rerouted["dress_duration_ms"] == 0
        await transit.cancel_walk("char_b")
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_composer_live_state_for_dressing_phase_phone_and_in_person(tmp_path: Path) -> None:
    """PromptComposer renders accurate dressing copy in dynamic <live_state> without altering static_prefix."""
    settings, db, ws_hub = await _init_world(tmp_path)
    await db.set_config("user_room_id", "home_living")
    await db.execute_write(
        "UPDATE rooms SET description = '摆着原木书桌与飘窗的温馨卧室' WHERE id = 'home_char_a_bedroom'"
    )
    await _seed_wardrobe_and_wear(
        db,
        "char_a",
        wear_kind="outdoor",
        state_note="衣衫凌乱，扣子没系好",
    )
    await _seed_wardrobe_and_wear(
        db,
        "char_b",
        wear_kind="outdoor",
        state_note="领口散开，需要整理",
    )
    await _seed_wardrobe_and_wear(db, "char_c", wear_kind="outdoor", state_note="")

    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=5.0,
        dress_tidy_seconds=10.0,
        dress_change_seconds=18.0,
    )
    composer = PromptComposer(db=db, settings=settings, transit_service=transit)
    try:
        # Baseline static_prefix snapshot before any transit
        base_prompt = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        base_static = base_prompt.system_prompt.split("<live_state>", 1)[0]

        # 1. Phone mode while char_a is dressing in bedroom heading to cafe_bar
        w_a = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        assert w_a is not None and w_a["phase"] == "dressing"

        phone_prompt = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        phone_static, phone_live = phone_prompt.system_prompt.split("<live_state>", 1)
        assert phone_static == base_static  # KV-Cache static_prefix untouched!
        assert "你此刻仍在" in phone_live
        assert "收拾好后就会前往" in phone_live
        assert "你们不在同一个房间" in phone_live
        assert "步行前往" not in phone_live
        assert "正在正在" not in phone_live
        # Must NOT hide origin room environment during dressing
        assert "摆着原木书桌与飘窗的温馨卧室" in phone_live

        # 1b. P2-03: Phone mode when user is in the SAME room as the dressing character -> no contradiction!
        await db.set_config("user_room_id", "home_char_a_bedroom")
        same_room_phone = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        _, same_room_phone_live = same_room_phone.system_prompt.split("<live_state>", 1)
        assert "收拾好后就会前往" in same_room_phone_live
        assert "你们不在同一个房间" not in same_room_phone_live
        assert "同一房间" in same_room_phone_live

        # 2. In-person mode: char_a is in her bedroom with user while dressing to leave
        await db.set_config("user_room_id", "home_char_a_bedroom")
        in_person_self = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_char_a_bedroom",
        )
        assert "你此刻正在整理衣衫，准备前往" in in_person_self.system_prompt
        assert "正在正在" not in in_person_self.system_prompt

        # 3. In-person mode: char_b dressing -> heading to home_living, char_c walking -> heading to home_living
        await db.set_config("user_room_id", "home_living")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        await transit.cancel_walk("char_a")
        w_b = await transit.start_walk("char_b", "home_char_b_bedroom", "home_living", source="schedule")
        w_c = await transit.start_walk("char_c", "home_kitchen", "home_living", source="schedule")
        assert w_b is not None and w_b["phase"] == "dressing"
        assert w_c is not None and w_c["phase"] == "walking"

        in_person_peers = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
        )
        assert "苏禾正在整理穿衣，马上朝这边走来。" in in_person_peers.system_prompt
        assert "江月正朝这边走来，很快进门。" in in_person_peers.system_prompt
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_directed_scene_prepare_move_adapts_timeout_to_dressing_duration(tmp_path: Path) -> None:
    """DirectedSceneService._prepare_move expands move wait timeout using transit duration_ms + 15s."""
    settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(
        db,
        "char_a",
        wear_kind="outdoor",
        state_note="衣衫不整，需要整理好衣服再出门",
    )
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.06,
        dress_tidy_seconds=0.22,  # 220ms dress + 120ms walk = 340ms > 200ms base move_timeout_s
        dress_change_seconds=0.25,
    )
    svc = DirectedSceneService(
        db=db,
        settings=settings,
        ws_hub=ws_hub,
        transit_service=transit,
        move_timeout_s=0.2,
    )
    try:
        now_iso = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO directed_scenes (
              scene_id, world_id, initiator_id, target_id, directive,
              transport, room_id, status, report_policy, created_at, updated_at
            )
            VALUES (
              'sc_dress_001', 'tide_town', 'char_a', 'char_b', '下楼找苏禾聊聊',
              'move', 'home_living', 'running', 'never', ?, ?
            )
            """,
            (now_iso, now_iso),
        )
        scene = dict(
            await db.fetchone("SELECT * FROM directed_scenes WHERE scene_id = 'sc_dress_001'")
        )
        a = await svc._actor("char_a", "tide_town")
        b = await svc._actor("char_b", "tide_town")

        # Must NOT raise timeout at 0.2s because duration_ms (~340ms) expands wait budget!
        await svc._prepare_move(scene, a, b)

        final_state = await db.fetchone(
            "SELECT room_id FROM character_states WHERE character_id = 'char_a'"
        )
        assert final_state is not None and final_state["room_id"] == "home_living"
        cur_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert cur_outfit is not None and cur_outfit["state_note"] == ""
    finally:
        await svc.shutdown()
        await transit.stop()
        await db.close()


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed")
def test_main_wires_decision_client_and_dress_durations_to_transit_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_app() wires decision_client, dress_tidy_seconds, and dress_change_seconds into CharacterTransitService."""
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    monkeypatch.setenv("RP_TOWN_WALK_SECONDS_PER_HOP", "0.2")
    monkeypatch.setenv("RP_TOWN_DRESS_TIDY_SECONDS", "7.5")
    monkeypatch.setenv("RP_TOWN_DRESS_CHANGE_SECONDS", "14.5")
    settings = Settings(data_dir=tmp_path / "main_wire_data", admin_password=TEST_PASSWORD)
    app = create_app(settings)
    with TestClient(app) as client:
        container = client.app.state.container
        ts = container.transit_service
        assert ts.decision_client is container.decision_client
        assert ts.dress_tidy_seconds == pytest.approx(7.5)
        assert ts.dress_change_seconds == pytest.approx(14.5)


# ---------------------------------------------------------------------------
# Codex R1 Concurrency, Timeline, Identity & World-Epoch Regression Tests
# (T01, T02, T03, T06, T07, T08, T09, T10, T19)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r1_t01_slow_eval_does_not_overwrite_newer_invite(tmp_path: Path) -> None:
    """T01: Slow lock-free neatness eval A must NOT overwrite a newer invite B."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫不整，扣子未系")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.5,
        dress_tidy_seconds=0.5,
        dress_change_seconds=0.8,
    )
    orig_eval = transit._evaluate_neatness_safe
    slow_started = asyncio.Event()
    release_slow = asyncio.Event()

    async def _gated_eval(char_id: str, from_geo: dict[str, Any], to_geo: dict[str, Any], *, source: str) -> Any:
        res = await orig_eval(char_id, from_geo, to_geo, source=source)
        if to_geo["room_id"] == "cafe_bar":
            slow_started.set()
            await release_slow.wait()
        return res

    transit._evaluate_neatness_safe = _gated_eval  # type: ignore[method-assign]
    try:
        task_a = asyncio.create_task(
            transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        )
        await asyncio.wait_for(slow_started.wait(), timeout=2.0)

        # Newer invite arrives while A is awaiting neatness evaluation
        res_b = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="invite")
        assert res_b is not None and not res_b.get("superseded")
        assert res_b["to_room_id"] == "home_living"

        release_slow.set()
        res_a = await task_a
        assert isinstance(res_a, dict)
        assert res_a.get("superseded") is True
        assert res_a.get("skipped") is True
        assert res_a.get("reason") == "stale_request"

        # Active transit MUST still be B (invite to home_living), never overwritten by A!
        cur = transit.get_transit("char_a")
        assert cur is not None
        assert cur["walk_id"] == res_b["walk_id"]
        assert cur["to_room_id"] == "home_living"
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r1_t02_cancel_walk_during_lockfree_eval_prevents_restart(tmp_path: Path) -> None:
    """T02: cancel_walk() during lock-free neatness evaluation aborts pending start_walk cleanly."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫不整，扣子未系")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.5,
        dress_tidy_seconds=0.5,
        dress_change_seconds=0.8,
    )
    orig_eval = transit._evaluate_neatness_safe
    eval_entered = asyncio.Event()
    release_eval = asyncio.Event()

    async def _gated_eval(char_id: str, from_geo: dict[str, Any], to_geo: dict[str, Any], *, source: str) -> Any:
        res = await orig_eval(char_id, from_geo, to_geo, source=source)
        eval_entered.set()
        await release_eval.wait()
        return res

    transit._evaluate_neatness_safe = _gated_eval  # type: ignore[method-assign]
    try:
        task_w = asyncio.create_task(
            transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        )
        await asyncio.wait_for(eval_entered.wait(), timeout=2.0)

        # Cancel while nothing is registered in _active yet
        await transit.cancel_walk("char_a", reason="manual_room_override")
        release_eval.set()

        res = await task_w
        assert isinstance(res, dict)
        assert res.get("superseded") is True
        assert res.get("skipped") is True
        assert res.get("reason") == "cancelled"
        assert transit.get_transit("char_a") is None
        assert ws_hub.by_type("character.walking") == []
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r1_t03_world_switch_during_eval_and_commit_blocks_old_world(tmp_path: Path) -> None:
    """T03: World switch (cancel_all_transits + active_world_id change) blocks both eval registration and DB arrival."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫凌乱")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.5,
        dress_tidy_seconds=0.5,
        dress_change_seconds=0.8,
    )
    orig_eval = transit._evaluate_neatness_safe
    eval_entered = asyncio.Event()
    release_eval = asyncio.Event()

    async def _gated_eval(char_id: str, from_geo: dict[str, Any], to_geo: dict[str, Any], *, source: str) -> Any:
        res = await orig_eval(char_id, from_geo, to_geo, source=source)
        eval_entered.set()
        await release_eval.wait()
        return res

    transit._evaluate_neatness_safe = _gated_eval  # type: ignore[method-assign]
    try:
        # Part A: cancel_all_transits during lock-free eval invalidates old-world walk
        task_w = asyncio.create_task(
            transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        )
        await asyncio.wait_for(eval_entered.wait(), timeout=2.0)

        bulk_cancelled = await transit.cancel_all_transits()
        assert bulk_cancelled == 0
        release_eval.set()

        res = await task_w
        assert isinstance(res, dict)
        assert res.get("superseded") is True
        assert res.get("reason") == "world_changed"
        assert transit.get_transit("char_a") is None

        # Part B: In-transaction world ownership check rejects committing old-world destination
        transit._evaluate_neatness_safe = orig_eval  # type: ignore[method-assign]
        w_ok = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert w_ok is not None and not w_ok.get("superseded")

        # Switch active_world_id in DB without cancelling active walk -> _commit_arrival must refuse write!
        await db.set_config("active_world_id", "world_other")
        ws_hub.clear()
        moved = await transit.arrive_immediately("char_a")
        assert moved is None
        assert ws_hub.by_type("character.moved") == []
        st = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st is not None and st["room_id"] == "home_char_a_bedroom"
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r1_t06_dressing_completion_and_early_arrival_race_applies_once_and_no_early_phase_flip(
    tmp_path: Path,
) -> None:
    """T06 + P1-03: Concurrent dressing completion & arrive_immediately apply at most once; phase stays dressing until commit."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="领口敞开，衣衫不整")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.25,
        dress_tidy_seconds=0.05,
        dress_change_seconds=0.10,
    )
    orig_apply = transit._apply_neatness_safe
    apply_entered = asyncio.Event()
    release_apply = asyncio.Event()
    apply_calls = 0

    async def _gated_apply(char_id: str, plan: Any, **kw: Any) -> tuple[str, dict[str, Any] | None]:
        nonlocal apply_calls
        apply_calls += 1
        apply_entered.set()
        await release_apply.wait()
        return await orig_apply(char_id, plan, **kw)

    transit._apply_neatness_safe = _gated_apply  # type: ignore[method-assign]
    try:
        w = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert w is not None and w["phase"] == "dressing"

        # Wait until _complete_dressing_phase enters _apply_neatness_safe (past wall-clock dress_ends_at)
        await asyncio.wait_for(apply_entered.wait(), timeout=2.0)

        # P1-03: Even after dress_ends_at wall clock passed, to_dict() MUST stay "dressing" until DB commit!
        snap_mid = transit.get_transit("char_a")
        assert snap_mid is not None
        assert snap_mid["phase"] == "dressing"
        assert snap_mid["dress_remaining_ms"] == 0

        # Launch concurrent arrive_immediately while _complete_dressing_phase holds per-character lock
        early_task = asyncio.create_task(transit.arrive_immediately("char_a"))
        await asyncio.sleep(0.02)
        release_apply.set()

        moved = await early_task
        assert moved is not None
        assert moved["to_room_id"] == "home_living"
        assert moved["early_arrival"] is True

        # Wait briefly to confirm no second apply or duplicate moved event occurs
        await asyncio.sleep(0.08)
        assert apply_calls == 1
        assert len(ws_hub.by_type("outfit.updated")) == 1
        assert len(ws_hub.by_type("character.moved")) == 1
        cur_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert cur_outfit is not None and cur_outfit["state_note"] == ""
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r1_t07_return_to_origin_and_third_room_reroute_while_dressing(tmp_path: Path) -> None:
    """T07 (P1-01): Returning to origin during dressing cancels cleanly; rerouting to 3rd room starts at true origin."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    orig_note = "衣衫凌乱，还没整理好"
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note=orig_note)
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.5,
        dress_tidy_seconds=0.8,
        dress_change_seconds=1.0,
    )
    try:
        # Part A: Start dressing in bedroom -> cafe_bar; then caller asks to return to bedroom passing cafe_bar as from
        w1 = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        assert w1 is not None and w1["phase"] == "dressing"

        ws_hub.clear()
        ret = await transit.start_walk("char_a", "cafe_bar", "home_char_a_bedroom", source="schedule")
        assert isinstance(ret, dict)
        assert ret.get("superseded") is True
        assert ret.get("skipped") is True
        assert ret.get("reason") == "returned_to_origin_while_dressing"
        assert transit.get_transit("char_a") is None
        assert ws_hub.by_type("character.walking") == []
        assert ws_hub.by_type("outfit.updated") == []
        cancelled_evts = ws_hub.by_type("character.walk_cancelled")
        assert len(cancelled_evts) == 1
        assert cancelled_evts[0]["reason"] == "returned_to_origin_while_dressing"
        cur_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert cur_outfit is not None and cur_outfit["state_note"] == orig_note

        # Part B: Start dressing in bedroom -> cafe_bar; then caller reroutes to home_living passing stale cafe_bar as from
        ws_hub.clear()
        w2 = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        assert w2 is not None and w2["phase"] == "dressing" and w2["hops"] == 4

        w3 = await transit.start_walk("char_a", "cafe_bar", "home_living", source="schedule")
        assert w3 is not None and not w3.get("superseded")
        assert w3["phase"] == "dressing"
        assert w3["from_room_id"] == "home_char_a_bedroom"
        assert w3["from_place_id"] == "home"
        assert w3["to_room_id"] == "home_living"
        assert w3["hops"] == 2  # bedroom 2f -> living 1f (NOT 4 hops from unreached cafe_bar!)
        _assert_valid_waypoints(w3["waypoints"])
        assert w3["waypoints"][0]["place_id"] == "home"
        assert w3["waypoints"][0]["floor_id"] == "2f"
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r1_t08_post_dressing_walking_40pct_acceleration_continuity_and_invariants(
    tmp_path: Path,
) -> None:
    """T08 (P1-02): Fast-summon at 40% walking after dressing preserves spatial continuity and all timeline invariants."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await db.execute_write(
        "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
    )
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="领口散开，需要整理")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=5.0,
        dress_tidy_seconds=10.0,
        dress_change_seconds=18.0,
    )
    try:
        # 1 hop (home_living -> home_kitchen): 10s dress + 5s walk = 15s total
        slow = await transit.start_walk("char_a", "home_living", "home_kitchen", source="schedule")
        assert slow is not None
        assert slow["phase"] == "dressing"
        assert slow["timeline_revision"] == 1
        assert slow["dress_duration_ms"] == 10000
        assert slow["walk_duration_ms"] == 5000
        assert slow["duration_ms"] == 15000

        # Simulate dressing completed and character is now at 12.0s (40% into the 5s walk)
        tr = transit._active["char_a"]
        now = _utc_now()
        tr.dress_applied = True
        tr.phase = "walking"
        tr.started_at = now - timedelta(seconds=12.0)
        tr.dress_ends_at = now - timedelta(seconds=2.0)
        tr.arrive_at = now + timedelta(seconds=3.0)
        pos_before = tr.sample_position(now)

        # Trigger fast summon (2s full walk -> 60% remaining = ~1200ms)
        fast = await transit.start_walk("char_a", "home_living", "home_kitchen", source="move_tag")
        assert fast is not None and not fast.get("superseded")
        assert fast["walk_id"] == slow["walk_id"]
        assert fast["timeline_revision"] == 2
        assert fast["phase"] == "walking"
        assert fast["dress_duration_ms"] == 0
        assert fast["dress_ends_at"] is None
        assert fast["dress_remaining_ms"] == 0
        assert fast["dress_reason"] == ""
        assert fast["dress_label"] == ""
        assert fast["transit_seq"] > slow["transit_seq"]
        assert fast["duration_ms"] == fast["dress_duration_ms"] + fast["walk_duration_ms"]
        assert fast["elapsed_ms"] == 0
        assert 1050 <= fast["remaining_ms"] <= 1350
        assert fast["remaining_ms"] == fast["duration_ms"]
        _assert_valid_waypoints(fast["waypoints"])

        # Spatial continuity: instantaneous position immediately after acceleration matches before!
        pos_after = transit._active["char_a"].sample_position(_utc_now())
        assert pos_after[0] == pos_before[0]
        assert pos_after[1] == pos_before[1]
        assert pos_after[2] == pos_before[2]
        assert abs(pos_after[3] - pos_before[3]) <= 0.6
        assert abs(pos_after[4] - pos_before[4]) <= 0.6
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r1_t09_fast_summon_near_dressing_deadline_still_applies_without_rollback(
    tmp_path: Path,
) -> None:
    """T09: Fast-summon triggered right at/past dress_ends_at still applies outfit plan without position rollback."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    items = await _seed_wardrobe_and_wear(db, "char_a", wear_kind="sleepwear", state_note="", locked_by_user=False)
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=1.0,
        dress_tidy_seconds=0.5,
        dress_change_seconds=0.8,
    )
    try:
        slow = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        assert slow is not None and slow["phase"] == "dressing"
        tr = transit._active["char_a"]
        origin_pos = tr.sample_position(_utc_now())

        # Push dress_ends_at to just elapsed (still not applied) to test deadline boundary race
        tr.dress_ends_at = _utc_now() - timedelta(milliseconds=2)
        # Before dress_applied, sample_position MUST stay pinned at origin even past dress_ends_at
        pinned_pos = tr.sample_position(_utc_now())
        assert (pinned_pos[3], pinned_pos[4]) == (origin_pos[3], origin_pos[4])

        fast = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "cafe_bar",
            source="move_tag",
            seconds_per_hop_override=0.02,
            max_duration_sec=0.06,
        )
        assert fast is not None and not fast.get("superseded")
        assert fast["walk_id"] == slow["walk_id"]
        assert fast["timeline_revision"] == 2
        assert fast["phase"] == "dressing"
        assert fast["duration_ms"] == fast["dress_duration_ms"] + fast["walk_duration_ms"]
        _assert_valid_waypoints(fast["waypoints"])
        # Waypoint stay segment stays at origin; after acceleration position must not roll back behind origin
        assert (fast["waypoints"][0]["from_x"], fast["waypoints"][0]["from_y"]) == (origin_pos[3], origin_pos[4])
        assert (fast["waypoints"][0]["to_x"], fast["waypoints"][0]["to_y"]) == (origin_pos[3], origin_pos[4])

        await _wait_until(lambda: transit.get_transit("char_a") is None, timeout=2.0)
        assert len(ws_hub.by_type("outfit.updated")) == 1
        cur_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert cur_outfit is not None and cur_outfit["wardrobe_item_id"] == items["outdoor"]["id"]
        st = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st is not None and st["room_id"] == "cafe_bar"
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r1_t10_slow_broadcast_does_not_stack_extra_walk_duration(tmp_path: Path) -> None:
    """T10 (P1-03): Broadcast latency during dressing->walking transition is deducted from remaining walk sleep."""
    _settings, db, _ = await _init_world(tmp_path)
    await db.execute_write(
        "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
    )
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫凌乱，需要整理")

    class _SlowBroadcastWSHub(_RecordingWSHub):
        async def broadcast(self, event_type: str, payload: dict[str, Any], **_kw: Any) -> int:
            if event_type == "outfit.updated" or (
                event_type == "character.walking" and payload.get("phase") == "walking"
            ):
                await asyncio.sleep(0.035)
            return await super().broadcast(event_type, payload, **_kw)

    slow_hub = _SlowBroadcastWSHub()
    transit = CharacterTransitService(
        db=db,
        ws_hub=slow_hub,
        seconds_per_hop=0.14,  # 1 hop = 140ms walk
        dress_tidy_seconds=0.05,  # 50ms dress -> total expected = 190ms; broadcasts take 70ms inside walk window
        dress_change_seconds=0.10,
    )
    try:
        t0 = time.monotonic()
        w = await transit.start_walk("char_a", "home_living", "home_kitchen", source="schedule")
        assert w is not None and w["duration_ms"] == 190

        await _wait_until(lambda: transit.get_transit("char_a") is None, timeout=2.0)
        actual_ms = (time.monotonic() - t0) * 1000.0
        # If 70ms broadcast had been stacked onto 140ms walk, total would be >= 260ms.
        # Deducting broadcast elapsed time keeps total near 190ms (allowing Windows timer granularity).
        assert actual_ms < 245.0, f"Broadcast delay appears stacked onto walk sleep: actual_ms={actual_ms:.1f}ms"
        assert len(slow_hub.by_type("outfit.updated")) == 1
        assert len(slow_hub.by_type("character.moved")) == 1
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r1_t19_directed_scene_and_batch_ops_respect_walk_id_identity(tmp_path: Path) -> None:
    """T19 (P1-10): DirectedScene cancel/reroute and batch arrival/cancel strictly enforce walk_id identity."""
    settings, db, ws_hub = await _init_world(tmp_path)
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.6,
        dress_tidy_seconds=0.0,
        dress_change_seconds=0.0,
    )
    svc = DirectedSceneService(
        db=db,
        settings=settings,
        ws_hub=ws_hub,
        transit_service=transit,
        move_timeout_s=5.0,
    )
    try:
        now_iso = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO directed_scenes (
              scene_id, world_id, initiator_id, target_id, directive,
              transport, room_id, status, report_policy, created_at, updated_at
            )
            VALUES (
              'sc_t19_001', 'tide_town', 'char_a', 'char_b', '下楼找苏禾',
              'move', 'home_living', 'running', 'never', ?, ?
            )
            """,
            (now_iso, now_iso),
        )
        scene = dict(
            await db.fetchone("SELECT * FROM directed_scenes WHERE scene_id = 'sc_t19_001'")
        )
        a = await svc._actor("char_a", "tide_town")
        b = await svc._actor("char_b", "tide_town")

        cancel_evt = asyncio.Event()
        move_task = asyncio.create_task(svc._prepare_move(scene, a, b, cancel_event=cancel_evt))
        await _wait_until(lambda: transit.get_transit("char_a") is not None, timeout=2.0)
        scene_walk = transit.get_transit("char_a")
        assert scene_walk is not None and scene_walk["to_room_id"] == "home_living"

        # User reroutes char_a to cafe_bar, then cancels the directed scene
        user_walk = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="invite")
        assert user_walk is not None and user_walk["walk_id"] != scene_walk["walk_id"]
        cancel_evt.set()

        with pytest.raises((AppError, asyncio.CancelledError)):
            await move_task

        # User's new walk to cafe_bar MUST still be active and untouched!
        still_user = transit.get_transit("char_a")
        assert still_user is not None
        assert still_user["walk_id"] == user_walk["walk_id"]
        assert still_user["to_room_id"] == "cafe_bar"

        # Mismatched expected_walk_id / expected_from_room_id / expected_sources must not touch active walk
        assert await transit.cancel_walk("char_a", expected_walk_id=scene_walk["walk_id"]) is None
        assert await transit.cancel_walk("char_a", expected_from_room_id="home_kitchen") is None
        assert await transit.cancel_walk("char_a", expected_sources=("schedule",)) is None
        assert await transit.arrive_immediately("char_a", expected_walk_id=scene_walk["walk_id"]) is None
        assert await transit.arrive_immediately("char_a", expected_to_room_id="home_living") is None
        assert transit.get_transit("char_a") is not None
        assert transit.get_transit("char_a")["walk_id"] == user_walk["walk_id"]  # type: ignore[index]

        # Batch arrive_immediately_for_room skips char_b if char_b rerouted while char_a was committing
        await transit.cancel_walk("char_a", broadcast=False)
        wa = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        wb = await transit.start_walk("char_b", "home_char_b_bedroom", "home_living", source="schedule")
        assert wa is not None and wb is not None

        orig_arrive = transit.arrive_immediately
        rerouted_b = False

        async def _reroute_b_after_a(cid: str, **kwargs: Any) -> dict[str, Any] | None:
            nonlocal rerouted_b
            res = await orig_arrive(cid, **kwargs)
            if cid == "char_a" and not rerouted_b:
                rerouted_b = True
                await transit.start_walk("char_b", "home_char_b_bedroom", "cafe_bar", source="invite")
            return res

        transit.arrive_immediately = _reroute_b_after_a  # type: ignore[method-assign]
        arrived_list = await transit.arrive_immediately_for_room("home_living")
        assert [e["character_id"] for e in arrived_list] == ["char_a"]
        cur_b = transit.get_transit("char_b")
        assert cur_b is not None and cur_b["to_room_id"] == "cafe_bar"
    finally:
        await svc.shutdown()
        await transit.stop()
        await db.close()


# ---------------------------------------------------------------------------
# Codex R2 Regression Tests (T21, T22, T23, T31, T32 + P1-08 transit_seq + P1-09C log hygiene)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r2_t21_geo_query_interleave_cannot_overwrite_newer_invite(tmp_path: Path) -> None:
    """T21 (P0-01A): Newer invite during _load_room_geo invalidates slow prior request before registration."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.5,
        dress_tidy_seconds=0.5,
        dress_change_seconds=0.8,
    )
    orig_load_geo = transit._load_room_geo
    geo_entered = asyncio.Event()
    release_geo = asyncio.Event()

    async def _gated_geo(room_id: str) -> dict[str, Any] | None:
        res = await orig_load_geo(room_id)
        if room_id == "cafe_bar":
            geo_entered.set()
            await release_geo.wait()
        return res

    transit._load_room_geo = _gated_geo  # type: ignore[method-assign]
    try:
        task_a = asyncio.create_task(
            transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        )
        await asyncio.wait_for(geo_entered.wait(), timeout=2.0)

        res_b = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="invite")
        assert res_b is not None and not res_b.get("superseded")
        assert res_b["to_room_id"] == "home_living"
        assert res_b["transit_seq"] >= 1

        release_geo.set()
        res_a = await task_a
        assert isinstance(res_a, dict)
        assert res_a.get("superseded") is True
        assert res_a.get("skipped") is True
        assert res_a.get("reason") == "stale_request"

        cur = transit.get_transit("char_a")
        assert cur is not None
        assert cur["walk_id"] == res_b["walk_id"]
        assert cur["to_room_id"] == "home_living"
        assert len(ws_hub.by_type("character.walking")) == 1
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r2_t22_cancel_stay_and_world_switch_before_registration_and_dressing_commit(
    tmp_path: Path,
) -> None:
    """T22 (P0-01A/C): Cancel, stay-in-origin, or world switch during geo query/dressing blocks registration & outfit writes."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    orig_note = "衣衫不整，扣子未系"
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note=orig_note)
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.4,
        dress_tidy_seconds=0.06,
        dress_change_seconds=0.10,
    )
    orig_load_geo = transit._load_room_geo

    async def _run_pre_reg_interleave(action: str, expected_reason: str) -> None:
        ws_hub.clear()
        geo_entered = asyncio.Event()
        release_geo = asyncio.Event()

        async def _gated_geo(room_id: str) -> dict[str, Any] | None:
            res = await orig_load_geo(room_id)
            if room_id == "home_living":
                geo_entered.set()
                await release_geo.wait()
            return res

        transit._load_room_geo = _gated_geo  # type: ignore[method-assign]
        task_w = asyncio.create_task(
            transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        )
        await asyncio.wait_for(geo_entered.wait(), timeout=2.0)

        if action == "cancel":
            await transit.cancel_walk("char_a", reason="user_cancel_pre_reg")
        elif action == "world_switch":
            await transit.cancel_all_transits()
        elif action == "stay_origin":
            stay_res = await transit.start_walk("char_a", "home_char_a_bedroom", "home_char_a_bedroom")
            assert stay_res is None

        release_geo.set()
        res = await task_w
        assert isinstance(res, dict)
        assert res.get("superseded") is True
        assert res.get("reason") == expected_reason
        assert transit.get_transit("char_a") is None
        assert ws_hub.by_type("character.walking") == []

    try:
        await _run_pre_reg_interleave("cancel", "cancelled")
        await _run_pre_reg_interleave("world_switch", "world_changed")
        await _run_pre_reg_interleave("stay_origin", "stay_in_origin")

        # Part B (P0-01C): Switching active_world_id during dressing phase aborts dressing DB write & broadcast!
        transit._load_room_geo = orig_load_geo  # type: ignore[method-assign]
        ws_hub.clear()
        w = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert w is not None and w["phase"] == "dressing"

        # Switch active_world_id in DB before dressing completes
        await db.set_config("active_world_id", "world_alt_r2")
        await _wait_until(lambda: transit.get_transit("char_a") is None, timeout=2.0)

        assert ws_hub.by_type("outfit.updated") == []
        assert ws_hub.by_type("character.moved") == []
        # Outfit MUST remain untouched (old-world dressing did not write DB!)
        cur_outfit = await wardrobe_store.get_current_outfit(db, "char_a")
        assert cur_outfit is not None and cur_outfit["state_note"] == orig_note
        st = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st is not None and st["room_id"] == "home_char_a_bedroom"
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r2_t23_position_change_or_natural_arrival_during_eval_discards_stale_walk(
    tmp_path: Path,
) -> None:
    """T23 (P0-01B): Manual room change or natural arrival during eval prevents creating a walk from stale origin."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫凌乱")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.3,
        dress_tidy_seconds=0.3,
        dress_change_seconds=0.5,
    )
    orig_eval = transit._evaluate_neatness_safe
    try:
        # Part A: External DB room mutation during neatness eval -> origin_room_changed
        eval_entered = asyncio.Event()
        release_eval = asyncio.Event()

        async def _gated_eval(char_id: str, from_geo: dict[str, Any], to_geo: dict[str, Any], *, source: str) -> Any:
            res = await orig_eval(char_id, from_geo, to_geo, source=source)
            eval_entered.set()
            await release_eval.wait()
            return res

        transit._evaluate_neatness_safe = _gated_eval  # type: ignore[method-assign]
        task_w = asyncio.create_task(
            transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        )
        await asyncio.wait_for(eval_entered.wait(), timeout=2.0)

        # Character physically moved to home_living while old request was evaluating from bedroom
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        release_eval.set()

        res = await task_w
        assert isinstance(res, dict)
        assert res.get("superseded") is True
        assert res.get("reason") == "origin_room_changed"
        assert transit.get_transit("char_a") is None
        st = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st is not None and st["room_id"] == "home_living"

        # Part B: Natural arrival of an active walk during eval -> already_in_target_room / origin_room_changed
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        transit._evaluate_neatness_safe = orig_eval  # type: ignore[method-assign]
        transit_fast = CharacterTransitService(
            db=db,
            ws_hub=ws_hub,
            seconds_per_hop=0.04,
            dress_tidy_seconds=0.05,
            dress_change_seconds=0.08,
        )
        try:
            w1 = await transit_fast.start_walk(
                "char_a", "home_char_a_bedroom", "home_living", source="schedule"
            )
            assert w1 is not None

            eval2_entered = asyncio.Event()
            release_eval2 = asyncio.Event()
            orig_eval2 = transit_fast._evaluate_neatness_safe

            async def _gated_eval2(
                char_id: str, from_geo: dict[str, Any], to_geo: dict[str, Any], *, source: str
            ) -> Any:
                r = await orig_eval2(char_id, from_geo, to_geo, source=source)
                eval2_entered.set()
                await release_eval2.wait()
                return r

            transit_fast._evaluate_neatness_safe = _gated_eval2  # type: ignore[method-assign]
            task_w2 = asyncio.create_task(
                transit_fast.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
            )
            await asyncio.wait_for(eval2_entered.wait(), timeout=2.0)

            # Wait for w1 to naturally arrive in home_living while task_w2 is paused in eval!
            await _wait_until(
                lambda: transit_fast.get_transit("char_a") is None,
                timeout=2.0,
            )
            release_eval2.set()

            res2 = await task_w2
            assert isinstance(res2, dict)
            assert res2.get("superseded") is True
            assert res2.get("reason") == "origin_room_changed"
            assert transit_fast.get_transit("char_a") is None
            st2 = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
            assert st2 is not None and st2["room_id"] == "home_living"
        finally:
            await transit_fast.stop()
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r2_t31_same_dest_invite_takeover_protects_walk_from_directed_scene_cancel(
    tmp_path: Path,
) -> None:
    """T31 (P1-10A): Same-destination invite rotates owner_token so cancelling DirectedScene cannot kill it."""
    settings, db, ws_hub = await _init_world(tmp_path)
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.6,
        dress_tidy_seconds=0.0,
        dress_change_seconds=0.0,
    )
    svc = DirectedSceneService(
        db=db,
        settings=settings,
        ws_hub=ws_hub,
        transit_service=transit,
        move_timeout_s=5.0,
    )
    try:
        now_iso = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO directed_scenes (
              scene_id, world_id, initiator_id, target_id, directive,
              transport, room_id, status, report_policy, created_at, updated_at
            )
            VALUES (
              'sc_t31_001', 'tide_town', 'char_a', 'char_b', '下楼找苏禾',
              'move', 'home_living', 'running', 'never', ?, ?
            )
            """,
            (now_iso, now_iso),
        )
        scene = dict(
            await db.fetchone("SELECT * FROM directed_scenes WHERE scene_id = 'sc_t31_001'")
        )
        a = await svc._actor("char_a", "tide_town")
        b = await svc._actor("char_b", "tide_town")

        cancel_evt = asyncio.Event()
        move_task = asyncio.create_task(svc._prepare_move(scene, a, b, cancel_event=cancel_evt))
        await _wait_until(lambda: transit.get_transit("char_a") is not None, timeout=2.0)
        scene_walk = transit.get_transit("char_a")
        assert scene_walk is not None
        scene_wid = scene_walk["walk_id"]
        scene_owner = scene_walk["owner_token"]
        assert scene_owner

        # User invites char_a to the EXACT SAME destination home_living -> same walk_id, NEW owner_token!
        invite_walk = await transit.start_walk(
            "char_a", "home_char_a_bedroom", "home_living", source="invite"
        )
        assert invite_walk is not None and not invite_walk.get("superseded")
        assert invite_walk["walk_id"] == scene_wid
        assert invite_walk["source"] == "invite"
        assert invite_walk["owner_token"] != scene_owner
        assert invite_walk["transit_seq"] > scene_walk["transit_seq"]

        # Cancel directed scene immediately -> MUST abort scene WITHOUT cancelling user's invite walk!
        cancel_evt.set()
        with pytest.raises((AppError, asyncio.CancelledError)):
            await move_task

        # Explicitly verify stale owner_token cannot cancel or force-arrive the taken-over walk
        assert (
            await transit.cancel_walk(
                "char_a", expected_walk_id=scene_wid, expected_owner_token=scene_owner
            )
            is None
        )
        assert (
            await transit.arrive_immediately(
                "char_a", expected_walk_id=scene_wid, expected_owner_token=scene_owner
            )
            is None
        )

        still_invite = transit.get_transit("char_a")
        assert still_invite is not None
        assert still_invite["walk_id"] == scene_wid
        assert still_invite["source"] == "invite"
        assert still_invite["owner_token"] == invite_walk["owner_token"]
    finally:
        await svc.shutdown()
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r2_t32_targeted_old_walk_cancel_or_arrive_does_not_invalidate_evaluating_invite(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """T32 (P1-10B + P1-08 + P1-09C): Targeted cancel/arrive of old walk_id preserves newer pending B; logs sanitize exc."""
    import logging

    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫不整")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.5,
        dress_tidy_seconds=0.8,
        dress_change_seconds=1.0,
    )
    orig_eval = transit._evaluate_neatness_safe
    try:
        # Part A: Targeted cancel_walk(expected_walk_id=old_id) while new invite B is evaluating -> B succeeds!
        walk_a = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert walk_a is not None and walk_a["phase"] == "dressing"

        eval_b_entered = asyncio.Event()
        release_eval_b = asyncio.Event()

        async def _gated_eval_b(
            char_id: str, from_geo: dict[str, Any], to_geo: dict[str, Any], *, source: str
        ) -> Any:
            r = await orig_eval(char_id, from_geo, to_geo, source=source)
            if to_geo["room_id"] == "cafe_bar":
                eval_b_entered.set()
                await release_eval_b.wait()
            return r

        transit._evaluate_neatness_safe = _gated_eval_b  # type: ignore[method-assign]
        task_b = asyncio.create_task(
            transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="invite")
        )
        await asyncio.wait_for(eval_b_entered.wait(), timeout=2.0)

        cancelled_a = await transit.cancel_walk(
            "char_a", reason="old_task_cleanup", expected_walk_id=walk_a["walk_id"]
        )
        assert cancelled_a is not None and cancelled_a["walk_id"] == walk_a["walk_id"]
        assert cancelled_a["transit_seq"] > walk_a["transit_seq"]

        release_eval_b.set()
        res_b = await task_b
        assert res_b is not None and not res_b.get("superseded")
        assert res_b["to_room_id"] == "cafe_bar"
        assert res_b["transit_seq"] > cancelled_a["transit_seq"]
        cur = transit.get_transit("char_a")
        assert cur is not None and cur["walk_id"] == res_b["walk_id"]
        await transit.cancel_walk("char_a", broadcast=False)

        # Part B1: Targeted arrive_immediately(expected_walk_id=old_id) during B2's geo lookup does NOT
        # invalidate B2's req_gen; when B2's origin matches the destination old_id arrived at, B2 succeeds!
        transit._evaluate_neatness_safe = orig_eval  # type: ignore[method-assign]
        await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫不整")
        walk_a2 = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert walk_a2 is not None and walk_a2["phase"] == "dressing"

        orig_geo = transit._load_room_geo
        geo_b2_entered = asyncio.Event()
        release_geo_b2 = asyncio.Event()

        async def _gated_geo_b2(room_id: str) -> dict[str, Any] | None:
            r = await orig_geo(room_id)
            if room_id == "cafe_bar":
                geo_b2_entered.set()
                await release_geo_b2.wait()
            return r

        transit._load_room_geo = _gated_geo_b2  # type: ignore[method-assign]
        task_b2 = asyncio.create_task(
            transit.start_walk("char_a", "home_living", "cafe_bar", source="invite")
        )
        await asyncio.wait_for(geo_b2_entered.wait(), timeout=2.0)

        arrived_a2 = await transit.arrive_immediately("char_a", expected_walk_id=walk_a2["walk_id"])
        assert arrived_a2 is not None and arrived_a2["walk_id"] == walk_a2["walk_id"]
        assert arrived_a2["transit_seq"] > walk_a2["transit_seq"]

        release_geo_b2.set()
        res_b2 = await task_b2
        transit._load_room_geo = orig_geo  # type: ignore[method-assign]
        assert res_b2 is not None and not res_b2.get("superseded")
        assert res_b2["from_room_id"] == "home_living"
        assert res_b2["to_room_id"] == "cafe_bar"
        assert res_b2["transit_seq"] > arrived_a2["transit_seq"]
        await transit.cancel_walk("char_a", broadcast=False)

        # Part B2: When old walk arrives at home_living while B3 was already evaluating from bedroom,
        # B3's req_gen is NOT killed as 'arrived' (P1-10B) AND P0-01B protects against stale bedroom origin.
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫不整")
        walk_a3 = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert walk_a3 is not None and walk_a3["phase"] == "dressing"

        eval_b3_entered = asyncio.Event()
        release_eval_b3 = asyncio.Event()

        async def _gated_eval_b3(
            char_id: str, from_geo: dict[str, Any], to_geo: dict[str, Any], *, source: str
        ) -> Any:
            r = await orig_eval(char_id, from_geo, to_geo, source=source)
            eval_b3_entered.set()
            await release_eval_b3.wait()
            return r

        transit._evaluate_neatness_safe = _gated_eval_b3  # type: ignore[method-assign]
        task_b3 = asyncio.create_task(
            transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="invite")
        )
        await asyncio.wait_for(eval_b3_entered.wait(), timeout=2.0)
        req_gen_before_arrive = transit._char_request_gen["char_a"]

        arrived_a3 = await transit.arrive_immediately("char_a", expected_walk_id=walk_a3["walk_id"])
        assert arrived_a3 is not None and arrived_a3["walk_id"] == walk_a3["walk_id"]
        assert transit._char_request_gen["char_a"] == req_gen_before_arrive  # NOT bumped by old walk arrival!

        release_eval_b3.set()
        res_b3 = await task_b3
        assert isinstance(res_b3, dict) and res_b3.get("superseded") is True
        assert res_b3.get("reason") == "origin_room_changed"

        # Part C (P1-09C): Exception in neatness evaluation logs only exc class name, NEVER raw marker text
        transit._evaluate_neatness_safe = orig_eval  # type: ignore[method-assign]
        secret_marker = "SYNTHETIC_PRIVATE_MARKER_99481"
        import app.world.wardrobe_neatness as wn_mod

        orig_wn_eval = wn_mod.evaluate_departure_neatness

        async def _boom_eval(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError(f"boom with {secret_marker}")

        wn_mod.evaluate_departure_neatness = _boom_eval  # type: ignore[assignment]
        try:
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="app.world.transit_service"):
                plan_fail = await transit._evaluate_neatness_safe(
                    "char_a",
                    {"room_id": "home_living"},
                    {"room_id": "cafe_bar"},
                    source="schedule",
                )
            assert plan_fail is None
            assert any("RuntimeError" in rec.message for rec in caplog.records)
            assert all(secret_marker not in rec.message for rec in caplog.records)
        finally:
            wn_mod.evaluate_departure_neatness = orig_wn_eval  # type: ignore[assignment]
    finally:
        await transit.stop()
        await db.close()


# ==============================================================================
# Wave v53 Codex R3 Regression Tests (T35, T36, T38, T39, T40, T45, T46)
# ==============================================================================


@pytest.mark.asyncio
async def test_r3_t35_t36_phase3_lock_final_sync_gate_after_db_reads(tmp_path: Path) -> None:
    """T35 & T36: Invalidation arriving while Phase 3 lock awaits active_world_id or character_states MUST abort before commit."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    orig_note = "衣衫不整，待整理"
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note=orig_note)
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.05,
        dress_tidy_seconds=0.05,
        dress_change_seconds=0.08,
    )
    orig_fetchone = db.fetchone
    try:
        # Part A (T35): Pause inside Phase 3 lock at system_config active_world_id read
        gate_a_entered = asyncio.Event()
        gate_a_release = asyncio.Event()
        gate_a_armed = True

        async def _gated_fetchone_a(sql: str, params: Any = ()) -> Any:
            nonlocal gate_a_armed
            res = await orig_fetchone(sql, params)
            if gate_a_armed and "system_config" in sql and "active_world_id" in sql:
                gate_a_armed = False
                gate_a_entered.set()
                await gate_a_release.wait()
            return res

        db.fetchone = _gated_fetchone_a  # type: ignore[method-assign]
        task_a = asyncio.create_task(
            transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        )
        await asyncio.wait_for(gate_a_entered.wait(), timeout=2.0)

        # Synchronous same-room stay bumps _char_request_gen while task_a is awaiting inside Phase 3 lock
        stay_res = await transit.start_walk("char_a", "home_char_a_bedroom", "home_char_a_bedroom", source="chat")
        assert stay_res is None
        gate_a_release.set()

        res_a = await task_a
        db.fetchone = orig_fetchone  # type: ignore[method-assign]
        assert isinstance(res_a, dict) and res_a.get("superseded") is True
        assert res_a.get("reason") == "stay_in_origin"
        assert transit.get_transit("char_a") is None
        assert ws_hub.events == []
        st_a = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_a is not None and st_a["room_id"] == "home_char_a_bedroom"
        outfit_a = await wardrobe_store.get_current_outfit(db, "char_a")
        assert outfit_a is not None and outfit_a["state_note"] == orig_note

        # Part B (T36): Pause inside Phase 3 lock at final character_states room_id read
        gate_b_entered = asyncio.Event()
        gate_b_release = asyncio.Event()
        gate_b_armed = True

        async def _gated_fetchone_b(sql: str, params: Any = ()) -> Any:
            nonlocal gate_b_armed
            res = await orig_fetchone(sql, params)
            if gate_b_armed and "SELECT room_id FROM character_states" in sql:
                gate_b_armed = False
                gate_b_entered.set()
                await gate_b_release.wait()
            return res

        db.fetchone = _gated_fetchone_b  # type: ignore[method-assign]
        task_b = asyncio.create_task(
            transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        )
        await asyncio.wait_for(gate_b_entered.wait(), timeout=2.0)

        # Public T37 helper synchronously invalidates pending walk even when _active is empty
        bumped_gen = transit.invalidate_pending_walks("char_a", reason="stay_in_room")
        assert bumped_gen > 0
        gate_b_release.set()

        res_b = await task_b
        db.fetchone = orig_fetchone  # type: ignore[method-assign]
        assert isinstance(res_b, dict) and res_b.get("superseded") is True
        assert res_b.get("reason") == "stay_in_room"
        assert transit.get_transit("char_a") is None
        assert ws_hub.events == []
        st_b = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_b is not None and st_b["room_id"] == "home_char_a_bedroom"
        outfit_b = await wardrobe_store.get_current_outfit(db, "char_a")
        assert outfit_b is not None and outfit_b["state_note"] == orig_note
    finally:
        db.fetchone = orig_fetchone  # type: ignore[method-assign]
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r3_t38_universal_db_position_guard_rejects_stale_origin_and_same_target(
    tmp_path: Path,
) -> None:
    """T38: start_walk rejects stale from_room_id even when DB room never changed mid-call, and rejects already_in_target_room."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.05,
        dress_tidy_seconds=0.05,
        dress_change_seconds=0.08,
    )
    try:
        # Part A: DB room is already home_living from the start; caller passes stale origin home_char_a_bedroom
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        res_stale = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        assert isinstance(res_stale, dict) and res_stale.get("superseded") is True
        assert res_stale.get("reason") == "origin_room_changed"
        assert transit.get_transit("char_a") is None
        assert ws_hub.events == []

        # Part B: DB room is already target cafe_bar; caller passes stale origin home_char_a_bedroom -> cafe_bar
        await db.execute_write(
            "UPDATE character_states SET room_id = 'cafe_bar' WHERE character_id = 'char_a'"
        )
        res_same = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        assert isinstance(res_same, dict) and res_same.get("superseded") is True
        assert res_same.get("reason") == "already_in_target_room"
        assert transit.get_transit("char_a") is None
        assert ws_hub.events == []

        # Part C: Missing character_states row (minimal fixture) remains allowed
        await db.execute_write("DELETE FROM character_states WHERE character_id = 'char_a'")
        res_min = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert res_min is not None and not res_min.get("superseded")
        assert res_min["to_room_id"] == "home_living"
        await transit.cancel_walk("char_a", broadcast=False)
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r3_t39_failed_reroute_does_not_cancel_active_dressing_walk(tmp_path: Path) -> None:
    """T39: A reroute rejected by final sync gate or T38 MUST NOT cancel the existing active dressing walk."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫不整，扣子未扣")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.05,
        dress_tidy_seconds=0.14,
        dress_change_seconds=0.18,
    )
    orig_fetchone = db.fetchone
    try:
        walk_a = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert walk_a is not None and walk_a["phase"] == "dressing"
        active_a = transit._active.get("char_a")
        assert active_a is not None and active_a.task is not None
        task_a = active_a.task

        # Subcase 1: Reroute B fails T35/T36 final sync gate inside Phase 3 lock -> walk A stays intact!
        gate_entered = asyncio.Event()
        gate_release = asyncio.Event()
        gate_armed = True

        async def _gated_fetchone(sql: str, params: Any = ()) -> Any:
            nonlocal gate_armed
            res = await orig_fetchone(sql, params)
            if gate_armed and "SELECT room_id FROM character_states" in sql:
                gate_armed = False
                gate_entered.set()
                await gate_release.wait()
            return res

        db.fetchone = _gated_fetchone  # type: ignore[method-assign]
        task_b = asyncio.create_task(
            transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="invite")
        )
        await asyncio.wait_for(gate_entered.wait(), timeout=2.0)

        transit.invalidate_pending_walks("char_a", reason="stay_in_room")
        gate_release.set()

        res_b = await task_b
        db.fetchone = orig_fetchone  # type: ignore[method-assign]
        assert isinstance(res_b, dict) and res_b.get("superseded") is True
        assert res_b.get("reason") == "stay_in_room"
        # Critical T39 assertion: walk A's timer task was NOT cancelled and remains active!
        assert not task_a.done()
        cur_snap = transit.get_transit("char_a")
        assert cur_snap is not None and cur_snap["walk_id"] == walk_a["walk_id"]

        # Subcase 2: Reroute C fails T38 (DB returns unexpected room during C's check) -> walk A STILL intact!
        override_once = True

        async def _stale_room_once(sql: str, params: Any = ()) -> Any:
            nonlocal override_once
            if override_once and "SELECT room_id FROM character_states" in sql:
                override_once = False
                return {"room_id": "home_kitchen"}
            return await orig_fetchone(sql, params)

        db.fetchone = _stale_room_once  # type: ignore[method-assign]
        res_c = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="invite")
        db.fetchone = orig_fetchone  # type: ignore[method-assign]
        assert isinstance(res_c, dict) and res_c.get("superseded") is True
        assert res_c.get("reason") == "origin_room_changed"
        assert not task_a.done()
        assert transit.get_transit("char_a") is not None
        assert transit.get_transit("char_a")["walk_id"] == walk_a["walk_id"]  # type: ignore[index]

        # Wait for walk A to finish dressing and arrive naturally at home_living
        await _wait_until(lambda: transit.get_transit("char_a") is None, timeout=3.0)
        moved_evts = ws_hub.by_type("character.moved")
        assert len(moved_evts) == 1
        assert moved_evts[0]["walk_id"] == walk_a["walk_id"]
        assert moved_evts[0]["to_room_id"] == "home_living"
        assert len(ws_hub.by_type("outfit.updated")) == 1
        st = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st is not None and st["room_id"] == "home_living"
    finally:
        db.fetchone = orig_fetchone  # type: ignore[method-assign]
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r3_t40_real_world_switch_barrier_and_atomic_expected_world_id(
    tmp_path: Path,
) -> None:
    """T40: Real WorldService.activate_world barrier rejects concurrent start_walk, and expected_world_id blocks stale dressing write in SQLite tx."""
    from app.world.world_service import WorldService

    settings, db, ws_hub = await _init_world(tmp_path)
    orig_note = "衣衫不整，待整理"
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note=orig_note)

    # Seed a second valid world in real SQLite so WorldService.activate_world() runs end-to-end
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO worlds (
              id, name, badge_char, subtitle, genre_style, theme_key,
              world_prompt, visual_style_prompt, map_negative_prompt, map_config_json,
              default_spawn_room_id, user_bedroom_room_id, home_place_id,
              rules_json, is_builtin, sort_order, created_at, updated_at
            )
            VALUES (
              'world_alt', '平行港湾', '港', '测试副世界', 'modern', 'coastal_day',
              '', '', '', '{}',
              'alt_hall_lobby', 'alt_hall_lobby', 'alt_hall',
              '{}', 0, 1, ?, ?
            )
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO town_places (
              id, world_id, name, category, map_x, map_y, description,
              floors_json, enabled, sort_order, created_at
            )
            VALUES (
              'alt_hall', 'world_alt', '海港驿站', 'residential', 50.0, 50.0, '副世界大厅',
              '[{"id":"alt_f1","name":"1F","sort_order":0,"width":800,"height":500,"corridor":{"y":250}}]',
              1, 0, ?
            )
            """,
            (now_iso,),
        )
        await conn.execute(
            """
            INSERT INTO rooms (
              id, place_id, floor_id, name, description, room_role,
              room_x, room_y, auto_schedule_excluded, enabled, sort_order, created_at
            )
            VALUES
              ('alt_hall_lobby', 'alt_hall', 'alt_f1', '驿站大堂', '大堂', 'living',
               25.0, 35.0, 0, 1, 0, ?),
              ('alt_hall_study', 'alt_hall', 'alt_f1', '驿站书房', '书房', 'general',
               75.0, 35.0, 0, 1, 1, ?)
            """,
            (now_iso, now_iso),
        )

    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.05,
        dress_tidy_seconds=0.10,
        dress_change_seconds=0.14,
    )
    world_svc = WorldService(
        db=db,
        settings=settings,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    try:
        # Part A: Real WorldService.activate_world() enters barrier -> concurrent start_walk rejected as world_switching
        w_old = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert w_old is not None and w_old["phase"] == "dressing"

        orig_cancel_all = transit.cancel_all_transits
        switch_in_barrier = asyncio.Event()
        release_switch = asyncio.Event()

        async def _gated_cancel_all() -> int:
            n = await orig_cancel_all()
            switch_in_barrier.set()
            await release_switch.wait()
            return n

        transit.cancel_all_transits = _gated_cancel_all  # type: ignore[method-assign]
        switch_task = asyncio.create_task(world_svc.activate_world("world_alt"))
        await asyncio.wait_for(switch_in_barrier.wait(), timeout=2.0)

        # While WorldService.activate_world is inside barrier, any start_walk MUST be rejected synchronously
        assert transit._world_switching == 1
        res_during = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="invite")
        assert isinstance(res_during, dict) and res_during.get("superseded") is True
        assert res_during.get("reason") == "world_switching"

        release_switch.set()
        activated = await switch_task
        transit.cancel_all_transits = orig_cancel_all  # type: ignore[method-assign]
        assert activated["world"]["id"] == "world_alt"
        assert transit._world_switching == 0
        assert transit.get_transit("char_a") is None

        # After barrier exits, a new-world walk succeeds cleanly
        w_new = await transit.start_walk("char_a", "alt_hall_lobby", "alt_hall_study", source="schedule")
        assert w_new is not None and not w_new.get("superseded")
        assert w_new["to_room_id"] == "alt_hall_study"
        await transit.cancel_walk("char_a", broadcast=False)

        # Part B: Atomic SQLite expected_world_id blocks late old-world dressing write even after pre-check passed
        await world_svc.activate_world("tide_town")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note=orig_note)
        ws_hub.clear()

        orig_apply = transit._apply_neatness_safe
        apply_entered = asyncio.Event()
        release_apply = asyncio.Event()

        async def _gated_apply(char_id: str, plan: Any, **kw: Any) -> tuple[str, dict[str, Any] | None]:
            apply_entered.set()
            await release_apply.wait()
            return await orig_apply(char_id, plan, **kw)

        transit._apply_neatness_safe = _gated_apply  # type: ignore[method-assign]
        w_race = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert w_race is not None and w_race["phase"] == "dressing"
        ws_hub.clear()

        # Wait until _complete_dressing_phase passed its pre-check and entered _apply_neatness_safe
        await asyncio.wait_for(apply_entered.wait(), timeout=2.0)

        # Commit active_world_id switch in DB right before SQLite write_transaction runs
        await db.set_config("active_world_id", "world_alt")
        release_apply.set()

        await _wait_until(lambda: transit.get_transit("char_a") is None, timeout=2.0)
        transit._apply_neatness_safe = orig_apply  # type: ignore[method-assign]

        # Atomic expected_world_id guard MUST have aborted outfit write AND suppressed broadcasts
        persisted = await wardrobe_store.get_current_outfit(db, "char_a")
        assert persisted is not None and persisted["state_note"] == orig_note
        assert ws_hub.by_type("outfit.updated") == []
        assert ws_hub.by_type("character.walking") == []
        assert ws_hub.by_type("character.moved") == []
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r3_t45_transit_instance_id_propagated_across_all_events(tmp_path: Path) -> None:
    """T45: Each CharacterTransitService emits a unique transit_instance_id consistently across all walk lifecycle events."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫不整")
    transit_1 = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.03,
        dress_tidy_seconds=0.04,
        dress_change_seconds=0.06,
    )
    transit_2 = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.03,
        dress_tidy_seconds=0.04,
        dress_change_seconds=0.06,
    )
    try:
        assert transit_1._instance_id.startswith("inst_")
        assert transit_2._instance_id.startswith("inst_")
        assert transit_1._instance_id != transit_2._instance_id

        # 1. Full dressing -> walking -> moved lifecycle
        w1 = await transit_1.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert w1 is not None
        inst_1 = w1.get("transit_instance_id")
        assert inst_1 == transit_1._instance_id
        snap = transit_1.get_transit("char_a")
        assert snap is not None and snap["transit_instance_id"] == inst_1

        await _wait_until(lambda: transit_1.get_transit("char_a") is None, timeout=2.5)
        walk_evts = ws_hub.by_type("character.walking")
        moved_evts = ws_hub.by_type("character.moved")
        assert len(walk_evts) == 2
        assert all(ev.get("transit_instance_id") == inst_1 for ev in walk_evts)
        assert len(moved_evts) == 1
        assert moved_evts[0].get("transit_instance_id") == inst_1

        # 2. Normal cancel_walk carries transit_instance_id
        ws_hub.clear()
        w2 = await transit_1.start_walk("char_a", "home_living", "cafe_bar", source="schedule")
        assert w2 is not None
        cancelled = await transit_1.cancel_walk("char_a", reason="test_cancel")
        assert cancelled is not None and cancelled.get("transit_instance_id") == inst_1
        cancel_evts = ws_hub.by_type("character.walk_cancelled")
        assert len(cancel_evts) == 1 and cancel_evts[0].get("transit_instance_id") == inst_1

        # 3. returned_to_origin_while_dressing carries transit_instance_id (from instance 2)
        ws_hub.clear()
        await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫不整")
        w3 = await transit_2.start_walk("char_a", "home_living", "cafe_bar", source="schedule")
        assert w3 is not None and w3["phase"] == "dressing"
        assert w3.get("transit_instance_id") == transit_2._instance_id
        ret = await transit_2.start_walk("char_a", "home_living", "home_living", source="chat")
        assert isinstance(ret, dict) and ret.get("reason") == "returned_to_origin_while_dressing"
        cancel_evts_2 = ws_hub.by_type("character.walk_cancelled")
        assert len(cancel_evts_2) == 1
        assert cancel_evts_2[0].get("transit_instance_id") == transit_2._instance_id
    finally:
        await transit_1.stop()
        await transit_2.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r3_t46_exception_log_sanitization_transit_and_directed_scene(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """T46: transit_service and directed_scene_service MUST NEVER leak raw exception text or tracebacks into logs."""
    import logging
    import app.world.wardrobe_neatness as wn_mod

    settings, db, _ws_hub = await _init_world(tmp_path)
    marker = "R3_SYNTHETIC_SECRET_MARKER_88421"

    class _BoomWSHub:
        async def broadcast(self, *_a: Any, **_kw: Any) -> int:
            raise RuntimeError(f"ws fail {marker}")

    class _BoomDecisionClient:
        async def decide(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError(f"decide fail {marker}")

        async def has_active_decision_route(self, *_a: Any, **_kw: Any) -> bool:
            raise RuntimeError(f"route check fail {marker}")

    transit = CharacterTransitService(
        db=db,
        ws_hub=_BoomWSHub(),
        seconds_per_hop=0.03,
        dress_tidy_seconds=0.04,
        dress_change_seconds=0.06,
    )
    scene_svc = DirectedSceneService(
        db=db,
        settings=settings,
        ws_hub=_BoomWSHub(),
        transit_service=transit,
        decision_client=_BoomDecisionClient(),
    )

    async def _boom_listener(_evt: Any) -> None:
        raise RuntimeError(f"listener fail {marker}")

    async def _boom_on_arrived(_evt: Any) -> None:
        raise RuntimeError(f"on_arrived fail {marker}")

    orig_apply_detailed = wn_mod.apply_outfit_neatness_plan_detailed

    async def _boom_apply(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError(f"apply fail {marker}")

    try:
        caplog.clear()
        with caplog.at_level(logging.INFO):
            # 1. transit_service: _broadcast, _apply_neatness_safe, on_arrived, arrival listener
            transit.add_arrival_listener(_boom_listener)
            wn_mod.apply_outfit_neatness_plan_detailed = _boom_apply  # type: ignore[assignment]
            try:
                fake_plan = wn_mod.OutfitNeatnessPlan(
                    needs_dressing=True,
                    mode="tidy",
                    reason="disheveled",
                    label="整理衣衫",
                    duration_sec=0.05,
                    target_action="tidy_only",
                )
                status, evt = await transit._apply_neatness_safe(
                    "char_a", fake_plan, expected_world_id="tide_town"
                )
                assert status == "failed" and evt is None
            finally:
                wn_mod.apply_outfit_neatness_plan_detailed = orig_apply_detailed  # type: ignore[assignment]

            w = await transit.start_walk(
                "char_a",
                "home_char_a_bedroom",
                "home_living",
                source="schedule",
                on_arrived=_boom_on_arrived,
            )
            assert w is not None
            moved = await transit.arrive_immediately("char_a")
            assert moved is not None

            # 2. directed_scene_service: _broadcast, _has_active_decision_route, _cancel_walk_safe, poll_once failure
            await scene_svc._broadcast("backstage.directed.updated", {"scene_id": "s1"})
            assert await scene_svc._has_active_decision_route() is False

            orig_cancel = transit.cancel_walk

            async def _boom_cancel(*_a: Any, **_kw: Any) -> Any:
                raise RuntimeError(f"cancel fail {marker}")

            transit.cancel_walk = _boom_cancel  # type: ignore[method-assign]
            try:
                await scene_svc._cancel_walk_safe("char_a", reason="test")
            finally:
                transit.cancel_walk = orig_cancel  # type: ignore[method-assign]

            orig_poll_once = scene_svc.poll_once

            async def _boom_poll_once() -> int:
                raise RuntimeError(f"poll fail {marker}")

            scene_svc.poll_once = _boom_poll_once  # type: ignore[method-assign]
            scene_svc._poll_interval_s = 0.01
            poll_task = asyncio.create_task(scene_svc._poll())
            await asyncio.sleep(0.04)
            scene_svc._closed = True
            poll_task.cancel()
            try:
                await poll_task
            except asyncio.CancelledError:
                pass
            scene_svc.poll_once = orig_poll_once  # type: ignore[method-assign]

        # Assert RuntimeError WAS logged (proof logs fired), while marker NEVER leaked anywhere
        relevant = [
            rec
            for rec in caplog.records
            if rec.name in ("app.world.transit_service", "app.world.directed_scene_service")
        ]
        assert any("RuntimeError" in rec.getMessage() for rec in relevant)
        for rec in caplog.records:
            assert marker not in rec.getMessage(), f"Leaked secret marker in log message: {rec.name}"
            assert marker not in str(rec.exc_text or ""), f"Leaked secret marker in exc_text: {rec.name}"
            assert rec.exc_info is None, f"Unexpected traceback exc_info attached on {rec.name}"
    finally:
        await scene_svc.shutdown()
        await transit.stop()
        await db.close()


# ==============================================================================
# Wave v53 Codex R4 Regression Tests (T47, T48, T49, T57)
# ==============================================================================


async def _seed_extra_world(db: Database, world_id: str, place_id: str, room_ids: tuple[str, str]) -> None:
    now_iso = utc_now_iso()
    r1, r2 = room_ids
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO worlds (
              id, name, badge_char, subtitle, genre_style, theme_key,
              world_prompt, visual_style_prompt, map_negative_prompt, map_config_json,
              default_spawn_room_id, user_bedroom_room_id, home_place_id,
              rules_json, is_builtin, sort_order, created_at, updated_at
            )
            VALUES (
              ?, ?, '港', '测试副世界', 'modern', 'coastal_day',
              '', '', '', '{}',
              ?, ?, ?,
              '{}', 0, 1, ?, ?
            )
            """,
            (world_id, f"测试世界-{world_id}", r1, r1, place_id, now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO town_places (
              id, world_id, name, category, map_x, map_y, description,
              floors_json, enabled, sort_order, created_at
            )
            VALUES (
              ?, ?, '驿站', 'residential', 50.0, 50.0, '副世界大厅',
              '[{"id":"alt_f1","name":"1F","sort_order":0,"width":800,"height":500,"corridor":{"y":250}}]',
              1, 0, ?
            )
            """,
            (place_id, world_id, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO rooms (
              id, place_id, floor_id, name, description, room_role,
              room_x, room_y, auto_schedule_excluded, enabled, sort_order, created_at
            )
            VALUES
              (?, ?, 'alt_f1', '大堂', '大堂', 'living', 25.0, 35.0, 0, 1, 0, ?),
              (?, ?, 'alt_f1', '书房', '书房', 'general', 75.0, 35.0, 0, 1, 1, ?)
            """,
            (r1, place_id, now_iso, r2, place_id, now_iso),
        )


@pytest.mark.asyncio
async def test_r4_t47_same_dest_dressing_takeover_checks_db_room_without_mutating_existing(
    tmp_path: Path,
) -> None:
    """T47: Same-destination takeover during phase='dressing' MUST verify DB room_id before mutating existing."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫不整，扣子未扣")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.25,
        dress_tidy_seconds=0.45,
        dress_change_seconds=0.50,
    )
    try:
        walk_a = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "home_living",
            target_activity="喝水",
            source="schedule",
        )
        assert walk_a is not None and walk_a["phase"] == "dressing"
        existing = transit._active.get("char_a")
        assert existing is not None and existing.task is not None
        orig_owner = existing.owner_token
        orig_task = existing.task
        orig_rev = existing.timeline_revision
        orig_seq = existing.transit_seq

        async def _stale_cb(_evt: Any) -> None:
            return None

        # Subcase 1: Caller passes stale from_room_id='cafe_bar' while DB & existing origin are 'home_char_a_bedroom'
        r1 = await transit.start_walk(
            "char_a",
            "cafe_bar",
            "home_living",
            target_activity="非法篡改1",
            source="invite",
            on_arrived=_stale_cb,
        )
        assert isinstance(r1, dict) and r1.get("superseded") is True
        assert r1.get("reason") == "origin_room_changed"
        assert existing.target_activity == "喝水"
        assert existing.source == "schedule"
        assert existing.owner_token == orig_owner
        assert existing.timeline_revision == orig_rev
        assert existing.transit_seq == orig_seq
        assert _stale_cb not in existing.callbacks
        assert existing.task is orig_task and not orig_task.done()

        # Subcase 2: DB room was externally changed to 'home_kitchen' -> rejected, existing untouched
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_kitchen' WHERE character_id = 'char_a'"
        )
        r2 = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "home_living",
            target_activity="非法篡改2",
            source="invite",
            on_arrived=_stale_cb,
        )
        assert isinstance(r2, dict) and r2.get("superseded") is True
        assert r2.get("reason") == "origin_room_changed"
        assert existing.target_activity == "喝水"
        assert existing.source == "schedule"
        assert existing.owner_token == orig_owner
        assert _stale_cb not in existing.callbacks
        assert existing.task is orig_task and not orig_task.done()

        # Subcase 3: DB room was externally changed to target 'home_living' -> already_in_target_room, existing untouched
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        r3 = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "home_living",
            target_activity="非法篡改3",
            source="invite",
            on_arrived=_stale_cb,
        )
        assert isinstance(r3, dict) and r3.get("superseded") is True
        assert r3.get("reason") == "already_in_target_room"
        assert existing.target_activity == "喝水"
        assert existing.source == "schedule"
        assert existing.owner_token == orig_owner
        assert _stale_cb not in existing.callbacks
        assert existing.task is orig_task and not orig_task.done()

        # Subcase 4: Restoring real DB origin allows valid fast-summon same-dest takeover & acceleration
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        r4 = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "home_living",
            target_activity="快步过来",
            source="invite",
        )
        assert r4 is not None and not r4.get("superseded")
        assert r4["walk_id"] == walk_a["walk_id"]
        assert existing.source == "invite"
        assert existing.target_activity == "快步过来"
        assert existing.owner_token != orig_owner
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r4_t48_world_switch_barrier_cancellation_rolls_back_without_deadlock(
    tmp_path: Path,
) -> None:
    """T48: Cancelling begin_world_switch or WorldService.activate_world while waiting on a character lock MUST roll back _world_switching."""
    from app.world.world_service import WorldService

    settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="")
    await _seed_extra_world(db, "world_t48", "t48_place", ("t48_lobby", "t48_study"))

    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.05,
        dress_tidy_seconds=0.05,
        dress_change_seconds=0.08,
    )
    world_svc = WorldService(
        db=db,
        settings=settings,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    try:
        # Ensure char_a is tracked in _char_request_gen so cancel_all_transits awaits its lock
        transit.invalidate_pending_walks("char_a", reason="seed_track")

        # Hold char_a's transit lock so WorldService.activate_world -> begin_world_switch blocks inside cancel_all_transits
        lock_acquired = asyncio.Event()
        release_lock = asyncio.Event()

        async def _hold_char_lock() -> None:
            async with transit.character_lock("char_a"):
                lock_acquired.set()
                await release_lock.wait()

        holder = asyncio.create_task(_hold_char_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)

        switch_task = asyncio.create_task(world_svc.activate_world("world_t48"))
        # Wait deterministically until begin_world_switch has entered the barrier
        await _wait_until(lambda: transit._world_switching == 1, timeout=2.0)

        # Cancel activate_world while blocked inside begin_world_switch()
        switch_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await switch_task

        # Critical T48 assertions: barrier count rolled back to 0 and activate lock released!
        assert transit._world_switching == 0
        assert not world_svc._activate_lock.locked()

        release_lock.set()
        await holder

        # Service MUST remain completely usable (not permanently stuck in world_switching!)
        w_after = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert w_after is not None and not w_after.get("superseded")
        assert w_after["to_room_id"] == "home_living"
        await transit.cancel_walk("char_a", broadcast=False)

        # Subsequent real activate_world also succeeds cleanly
        activated = await world_svc.activate_world("world_t48")
        assert activated["world_id"] == "world_t48"
        assert transit._world_switching == 0
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r4_t49_concurrent_activate_world_serialized_no_reversed_broadcast(
    tmp_path: Path,
) -> None:
    """T49: Concurrent activate_world calls MUST serialize end-to-end so final WS world.switched strictly matches final DB active_world_id."""
    from app.world.map_service import get_active_world_id
    from app.world.world_service import WorldService

    settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_extra_world(db, "world_t49_a", "t49a_place", ("t49a_lobby", "t49a_study"))
    await _seed_extra_world(db, "world_t49_b", "t49b_place", ("t49b_lobby", "t49b_study"))

    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.05,
        dress_tidy_seconds=0.05,
        dress_change_seconds=0.08,
    )
    world_svc = WorldService(
        db=db,
        settings=settings,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    orig_get_world = world_svc.get_world
    a_paused_before_broadcast = asyncio.Event()
    release_a_broadcast = asyncio.Event()
    armed = True

    async def _gated_get_world(world_id: str, *, include_places: bool = True) -> dict[str, Any]:
        nonlocal armed
        res = await orig_get_world(world_id, include_places=include_places)
        if armed and world_id == "world_t49_a":
            armed = False
            a_paused_before_broadcast.set()
            await release_a_broadcast.wait()
        return res

    world_svc.get_world = _gated_get_world  # type: ignore[method-assign]
    try:
        ws_hub.clear()
        task_a = asyncio.create_task(world_svc.activate_world("world_t49_a"))
        await asyncio.wait_for(a_paused_before_broadcast.wait(), timeout=2.0)

        # Start concurrent activation of world_t49_b while task_a has committed DB but not broadcast yet
        task_b = asyncio.create_task(world_svc.activate_world("world_t49_b"))
        await asyncio.sleep(0.05)

        # Under _activate_lock, task_b MUST wait until task_a finishes broadcasting world_t49_a
        assert not task_b.done()
        assert await get_active_world_id(db) == "world_t49_a"
        assert ws_hub.by_type("world.switched") == []

        release_a_broadcast.set()
        res_a, res_b = await asyncio.gather(task_a, task_b)
        assert res_a["world_id"] == "world_t49_a"
        assert res_b["world_id"] == "world_t49_b"

        switched_evts = ws_hub.by_type("world.switched")
        assert [ev["world_id"] for ev in switched_evts] == ["world_t49_a", "world_t49_b"]
        assert await get_active_world_id(db) == "world_t49_b"
        assert switched_evts[-1]["world_id"] == await get_active_world_id(db)
    finally:
        world_svc.get_world = orig_get_world  # type: ignore[method-assign]
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r4_t57_world_service_exception_log_sanitization(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """T57: WorldService exception logs MUST NEVER leak raw exception text, repr, or tracebacks."""
    import logging
    from app.world.world_service import WorldService

    settings, db, _ws_hub = await _init_world(tmp_path)
    marker = "R4_WORLD_SECRET_MARKER_55319"

    class _BoomWSHub:
        async def broadcast(self, *_a: Any, **_kw: Any) -> int:
            raise RuntimeError(f"ws fail {marker}")

    class _BoomDirected:
        async def cancel_scenes_for_world(self, *_a: Any, **_kw: Any) -> int:
            raise RuntimeError(f"directed fail {marker}")

    class _BoomTV:
        async def on_world_switched(self, *_a: Any, **_kw: Any) -> None:
            raise RuntimeError(f"tv fail {marker}")

    class _BoomTransit:
        async def begin_world_switch(self) -> int:
            raise RuntimeError(f"begin fail {marker}")

        def end_world_switch(self) -> None:
            raise RuntimeError(f"end fail {marker}")

        async def cancel_all(self) -> int:
            raise RuntimeError(f"cancel fail {marker}")

    world_svc = WorldService(
        db=db,
        settings=settings,
        ws_hub=_BoomWSHub(),
        transit_service=_BoomTransit(),
        tv_service=_BoomTV(),
        directed_scene_service=_BoomDirected(),
    )
    try:
        caplog.clear()
        with caplog.at_level(logging.INFO):
            await world_svc._broadcast("world.switched", {"world_id": "tide_town"})
            await world_svc._cancel_directed_scenes_for_world("tide_town", reason="switch")
            await world_svc._notify_tv_world_switched("tide_town")
            assert await world_svc._begin_world_switch() is False
            world_svc._end_world_switch()
            await world_svc._cancel_all_in_flight_walks()

        ws_records = [rec for rec in caplog.records if rec.name == "app.world.world_service"]
        assert len(ws_records) >= 6
        assert all("RuntimeError" in rec.getMessage() for rec in ws_records)
        for rec in caplog.records:
            assert marker not in rec.getMessage(), f"Leaked secret marker in log message: {rec.name}"
            assert marker not in str(rec.exc_text or ""), f"Leaked secret marker in exc_text: {rec.name}"
            assert rec.exc_info is None, f"Unexpected traceback exc_info attached on {rec.name}"
    finally:
        await db.close()


# ==============================================================================
# Wave v53 Codex R5 Regression Tests (T59, T60, T61)
# ==============================================================================


@pytest.mark.asyncio
async def test_r5_t59_null_room_id_on_existing_state_row_rejected_without_mutating_dressing(
    tmp_path: Path,
) -> None:
    """T59: Existing character_states row with room_id IS NULL MUST reject both same-dest dressing takeover and new walk."""
    _settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="衣衫不整，扣子未扣")
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.25,
        dress_tidy_seconds=0.45,
        dress_change_seconds=0.50,
    )
    try:
        walk_a = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "home_living",
            target_activity="喝水",
            source="schedule",
        )
        assert walk_a is not None and walk_a["phase"] == "dressing"
        existing = transit._active.get("char_a")
        assert existing is not None and existing.task is not None
        orig_owner = existing.owner_token
        orig_task = existing.task
        orig_rev = existing.timeline_revision

        async def _stale_cb(_evt: Any) -> None:
            return None

        # Set room_id = NULL on the existing character_states row
        await db.execute_write(
            "UPDATE character_states SET room_id = NULL WHERE character_id = 'char_a'"
        )

        # Subcase 1: Same-destination dressing takeover MUST reject & leave existing untouched
        r_same = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "home_living",
            target_activity="非法篡改NULL",
            source="invite",
            on_arrived=_stale_cb,
        )
        assert isinstance(r_same, dict) and r_same.get("superseded") is True
        assert r_same.get("reason") == "origin_room_changed"
        assert existing.target_activity == "喝水"
        assert existing.source == "schedule"
        assert existing.owner_token == orig_owner
        assert existing.timeline_revision == orig_rev
        assert _stale_cb not in existing.callbacks
        assert existing.task is orig_task and not orig_task.done()

        # Subcase 2: Normal new walk with room_id = NULL MUST also reject
        await transit.cancel_walk("char_a", broadcast=False)
        ws_hub.clear()
        r_new = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_bar", source="schedule")
        assert isinstance(r_new, dict) and r_new.get("superseded") is True
        assert r_new.get("reason") == "origin_room_changed"
        assert transit.get_transit("char_a") is None
        assert ws_hub.events == []

        # Subcase 3: Truly absent character_states row remains compatible for minimal fixtures
        await db.execute_write("DELETE FROM character_states WHERE character_id = 'char_a'")
        r_absent = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert r_absent is not None and not r_absent.get("superseded")
        await transit.cancel_walk("char_a", broadcast=False)
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r5_t60_stale_world_epoch_transit_not_reused_after_cancelled_world_switch(
    tmp_path: Path,
) -> None:
    """T60: An active transit left behind with a stale world_epoch after a cancelled world switch MUST NOT be reused."""
    from app.world.world_service import WorldService

    settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_wardrobe_and_wear(db, "char_a", wear_kind="outdoor", state_note="")
    await _seed_extra_world(db, "world_t60", "t60_place", ("t60_lobby", "t60_study"))

    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.12,
        dress_tidy_seconds=0.05,
        dress_change_seconds=0.08,
    )
    world_svc = WorldService(
        db=db,
        settings=settings,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    try:
        walk_1 = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="schedule")
        assert walk_1 is not None and walk_1["phase"] == "walking"
        old_entry = transit._active.get("char_a")
        assert old_entry is not None
        old_epoch = old_entry.world_epoch

        # Hold char_a lock so activate_world -> begin_world_switch bumps world_epoch while walk_1 stays in _active
        lock_acquired = asyncio.Event()
        release_lock = asyncio.Event()

        async def _hold_char_lock() -> None:
            async with transit.character_lock("char_a"):
                lock_acquired.set()
                await release_lock.wait()

        holder = asyncio.create_task(_hold_char_lock())
        await asyncio.wait_for(lock_acquired.wait(), timeout=2.0)

        switch_task = asyncio.create_task(world_svc.activate_world("world_t60"))
        await _wait_until(lambda: transit._world_switching == 1, timeout=2.0)

        # Cancel the world switch mid-barrier -> _world_switching rolls back to 0, _world_epoch > old_epoch
        switch_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await switch_task
        assert transit._world_switching == 0
        assert transit._world_epoch > old_epoch

        release_lock.set()
        await holder

        # Stale-epoch entry MUST NOT appear active via get_transit()
        assert transit.get_transit("char_a") is None

        # Retrying the same destination MUST replace the dead-epoch transit and arrive cleanly
        ws_hub.clear()
        walk_2 = await transit.start_walk("char_a", "home_char_a_bedroom", "home_living", source="invite")
        assert walk_2 is not None and not walk_2.get("superseded")
        assert walk_2["walk_id"] != walk_1["walk_id"]
        new_entry = transit._active.get("char_a")
        assert new_entry is not None and new_entry.world_epoch == transit._world_epoch

        await _wait_until(lambda: transit.get_transit("char_a") is None, timeout=3.0)
        moved_evts = ws_hub.by_type("character.moved")
        assert len(moved_evts) == 1
        assert moved_evts[0]["walk_id"] == walk_2["walk_id"]
        assert moved_evts[0]["to_room_id"] == "home_living"
        st = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st is not None and st["room_id"] == "home_living"
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_r5_t61_import_world_pack_overwrite_active_world_serialized_with_activate_world(
    tmp_path: Path,
) -> None:
    """T61: import_world_pack overwriting active world MUST serialize with activate_world under _activate_lock."""
    from app.world.map_service import get_active_world_id
    from app.world.world_service import WorldService

    settings, db, ws_hub = await _init_world(tmp_path)
    await _seed_extra_world(db, "world_t61_a", "t61a_place", ("t61a_lobby", "t61a_study"))
    await _seed_extra_world(db, "world_t61_b", "t61b_place", ("t61b_lobby", "t61b_study"))

    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=0.05,
        dress_tidy_seconds=0.05,
        dress_change_seconds=0.08,
    )
    world_svc = WorldService(
        db=db,
        settings=settings,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    # Activate custom non-builtin world_t61_a so import_world_pack overwrites the active world
    from app.world.world_service import WORLD_PACK_FORMAT, WORLD_PACK_SCHEMA_VERSION

    await world_svc.activate_world("world_t61_a")
    pack: dict[str, Any] = {
        "format": WORLD_PACK_FORMAT,
        "schema_version": WORLD_PACK_SCHEMA_VERSION,
        "world": {
            "id": "world_t61_a",
            "name": "覆写港湾",
            "badge_char": "港",
            "home_place_id": "t61a_place",
            "default_spawn_room_id": "t61a_lobby",
        },
        "places": [
            {
                "id": "t61a_place",
                "name": "覆写驿站",
                "category": "residential",
                "floors": [{"id": "alt_f1", "name": "1F", "sort_order": 1}],
                "rooms": [
                    {"id": "t61a_lobby", "floor_id": "alt_f1", "name": "大堂", "room_role": "living"},
                    {"id": "t61a_study", "floor_id": "alt_f1", "name": "书房", "room_role": "general"},
                ],
            }
        ],
    }

    orig_get_world = world_svc.get_world
    overwrite_paused = asyncio.Event()
    release_overwrite = asyncio.Event()
    armed = True

    async def _gated_get_world(world_id: str, *, include_places: bool = True) -> dict[str, Any]:
        nonlocal armed
        res = await orig_get_world(world_id, include_places=include_places)
        if armed and world_id == "world_t61_a":
            armed = False
            overwrite_paused.set()
            await release_overwrite.wait()
        return res

    world_svc.get_world = _gated_get_world  # type: ignore[method-assign]
    try:
        ws_hub.clear()
        task_import = asyncio.create_task(
            world_svc.import_world_pack(pack, overwrite_world_id="world_t61_a")
        )
        await asyncio.wait_for(overwrite_paused.wait(), timeout=2.0)

        # Launch concurrent activate_world("world_t61_b") while overwrite holds _activate_lock before broadcast
        task_activate = asyncio.create_task(world_svc.activate_world("world_t61_b"))
        await asyncio.sleep(0.05)

        assert not task_activate.done()
        assert await get_active_world_id(db) == "world_t61_a"
        assert ws_hub.by_type("world.switched") == []

        release_overwrite.set()
        imp_res, act_res = await asyncio.gather(task_import, task_activate)
        assert imp_res["imported"] is True and imp_res["world_id"] == "world_t61_a"
        assert act_res["world_id"] == "world_t61_b"

        switched_evts = ws_hub.by_type("world.switched")
        assert [ev["world_id"] for ev in switched_evts] == ["world_t61_a", "world_t61_b"]
        # First broadcast must carry world_t61_a's user_room_id, NEVER world_t61_b's room!
        assert switched_evts[0]["user_room_id"] == "t61a_lobby"
        assert switched_evts[1]["user_room_id"] == "t61b_lobby"
        assert await get_active_world_id(db) == "world_t61_b"
        assert await db.get_config("user_room_id") == "t61b_lobby"
        assert not world_svc._activate_lock.locked()
    finally:
        world_svc.get_world = orig_get_world  # type: ignore[method-assign]
        await transit.stop()
        await db.close()
