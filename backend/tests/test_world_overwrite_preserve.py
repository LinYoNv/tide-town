from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import pytest

from app.config import Settings
from app.db.database import utc_now_iso
from app.main import create_app
from app.world.world_service import WORLD_PACK_FORMAT, WORLD_PACK_SCHEMA_VERSION


@asynccontextmanager
async def _world_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Any]:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    monkeypatch.setenv("RP_TOWN_WALK_SECONDS_PER_HOP", "0")
    app = create_app(settings=Settings(data_dir=tmp_path / "data"))
    async with app.router.lifespan_context(app):
        yield app.state.container


def _pack(*, keep_removed_room: bool) -> dict[str, Any]:
    rooms = [
        {"id": "room_spawn", "floor_id": "1f", "name": "中庭", "room_role": "living"},
        {"id": "room_kept", "floor_id": "1f", "name": "阅览室"},
        {"id": "room_bed_a", "floor_id": "1f", "name": "卧室甲", "room_role": "char_bedroom"},
        {"id": "room_bed_b", "floor_id": "1f", "name": "卧室乙", "room_role": "char_bedroom"},
    ]
    if keep_removed_room:
        rooms.append({"id": "room_removed", "floor_id": "1f", "name": "旧展室"})
    return {
        "format": WORLD_PACK_FORMAT,
        "schema_version": WORLD_PACK_SCHEMA_VERSION,
        "world": {
            "id": "preserve_world",
            "name": "测试世界",
            "badge_char": "测",
            "home_place_id": "preserve_place",
            "default_spawn_room_id": "room_spawn",
        },
        "places": [{
            "id": "preserve_place",
            "name": "测试地点",
            "category": "residential",
            "floors": [{"id": "1f", "name": "一层", "sort_order": 1}],
            "rooms": rooms,
        }],
    }


async def _seed_character(db: Any, character_id: str, room_id: str, bedroom_id: str) -> None:
    now = utc_now_iso()
    routine = {"bedroom_room_id": bedroom_id, "favorite_rooms": [room_id, bedroom_id]}
    async with db.write_transaction() as conn:
        await conn.execute(
            """INSERT INTO characters
               (id, name, persona_text, default_routine_json, created_at, updated_at)
               VALUES (?, ?, '', ?, ?, ?)""",
            (character_id, character_id, json.dumps(routine), now, now),
        )
        await conn.execute(
            """INSERT INTO character_states
               (character_id, room_id, sleep_state, mood_updated_at, updated_at)
               VALUES (?, ?, 'awake', ?, ?)""",
            (character_id, room_id, now, now),
        )
        await conn.execute(
            """INSERT INTO character_world_profiles
               (character_id, world_id, room_id, bedroom_room_id, favorite_rooms_json, updated_at)
               VALUES (?, 'preserve_world', ?, ?, ?, ?)""",
            (character_id, room_id, bedroom_id, json.dumps([room_id, bedroom_id]), now),
        )


async def _add_slot(db: Any, character_id: str, room_id: str, hour: int, locked: int, local_date: str) -> int:
    now = utc_now_iso()
    return await db.execute_write(
        """INSERT INTO schedule_slots
           (character_id, local_date, hour, start_minute, duration_minutes, room_id,
            activity, detail_note, companion_with_json, status, source, locked_by_user, updated_at)
           VALUES (?, ?, ?, 0, 60, ?, '活动', '', '[]', 'planned', 'daily_gen', ?, ?)""",
        (character_id, local_date, hour, room_id, locked, now),
    )


async def _setup_world(container: Any) -> tuple[Any, str]:
    service = container.world_service
    await service.import_world_pack(_pack(keep_removed_room=True), activate=True)
    await container.db.set_config("user_room_id", "room_kept")
    await _seed_character(container.db, "char_kept", "room_kept", "room_bed_a")
    await _seed_character(container.db, "char_removed", "room_kept", "room_bed_b")
    today = datetime.now(timezone.utc).astimezone(ZoneInfo(container.settings.system_timezone)).strftime("%Y-%m-%d")
    return service, today


@pytest.mark.asyncio
async def test_active_overwrite_preserves_existing_rooms_positions_bedrooms_and_schedules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _world_app(tmp_path, monkeypatch) as container:
        service, today = await _setup_world(container)
        future = (datetime.strptime(today, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        slot_ids = {
            await _add_slot(container.db, "char_kept", "room_kept", 8, 0, today),
            await _add_slot(container.db, "char_kept", "room_kept", 9, 0, future),
            await _add_slot(container.db, "char_removed", "room_removed", 10, 1, future),
        }

        preview = await service.import_world_pack(_pack(keep_removed_room=True), overwrite_world_id="preserve_world", dry_run=True)
        assert {key: preview[key] for key in (
            "overwrites_active_world", "removed_room_ids", "affected_schedule_slot_count",
            "affected_character_count", "user_will_relocate",
        )} == {
            "overwrites_active_world": True, "removed_room_ids": [],
            "affected_schedule_slot_count": 0, "affected_character_count": 0,
            "user_will_relocate": False,
        }

        result = await service.import_world_pack(_pack(keep_removed_room=True), overwrite_world_id="preserve_world")
        assert result["imported"] is True
        assert await container.db.get_config("user_room_id") == "room_kept"
        positions = await container.db.fetchall("SELECT character_id, room_id FROM character_states ORDER BY character_id")
        assert [(r["character_id"], r["room_id"]) for r in positions] == [
            ("char_kept", "room_kept"), ("char_removed", "room_kept")]
        profiles = await container.db.fetchall(
            "SELECT character_id, room_id, bedroom_room_id FROM character_world_profiles WHERE world_id='preserve_world' ORDER BY character_id")
        assert [(r["room_id"], r["bedroom_room_id"]) for r in profiles] == [
            ("room_kept", "room_bed_a"), ("room_kept", "room_bed_b")]
        remaining = await container.db.fetchall("SELECT id FROM schedule_slots")
        assert {int(row["id"]) for row in remaining} == slot_ids


@pytest.mark.asyncio
async def test_active_overwrite_removes_only_affected_unlocked_slots_and_relocates_only_stranded_entities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _world_app(tmp_path, monkeypatch) as container:
        service, today = await _setup_world(container)
        now = utc_now_iso()
        await container.db.execute_write("UPDATE system_config SET value_json=? WHERE key='user_room_id'", (json.dumps("room_removed"),))
        await container.db.execute_write("UPDATE character_states SET room_id='room_removed' WHERE character_id='char_removed'")
        await container.db.execute_write(
            "UPDATE character_world_profiles SET room_id='room_removed' WHERE character_id='char_removed' AND world_id='preserve_world'")
        await container.db.execute_write(
            "UPDATE characters SET default_routine_json=? WHERE id='char_removed'",
            (json.dumps({"bedroom_room_id": "room_removed", "favorite_rooms": ["room_removed", "room_kept"]}),))
        slot_removed_unlocked = await _add_slot(container.db, "char_removed", "room_removed", 8, 0, today)
        slot_kept_unlocked = await _add_slot(container.db, "char_kept", "room_kept", 9, 0, today)
        slot_removed_locked = await _add_slot(container.db, "char_kept", "room_removed", 10, 1, today)
        slot_kept_locked = await _add_slot(container.db, "char_kept", "room_kept", 11, 1, today)

        preview = await service.import_world_pack(_pack(keep_removed_room=False), overwrite_world_id="preserve_world", dry_run=True)
        assert {key: preview[key] for key in (
            "overwrites_active_world", "removed_room_ids", "affected_schedule_slot_count",
            "affected_character_count", "user_will_relocate",
        )} == {
            "overwrites_active_world": True, "removed_room_ids": ["room_removed"],
            "affected_schedule_slot_count": 1, "affected_character_count": 1,
            "user_will_relocate": True,
        }

        result = await service.import_world_pack(_pack(keep_removed_room=False), overwrite_world_id="preserve_world")
        assert result["removed_room_ids"] == ["room_removed"]
        assert await container.db.get_config("user_room_id") == "room_spawn"
        states = {r["character_id"]: r["room_id"] for r in await container.db.fetchall(
            "SELECT character_id, room_id FROM character_states")}
        assert states == {"char_kept": "room_kept", "char_removed": "room_spawn"}
        profiles = {r["character_id"]: r for r in await container.db.fetchall(
            "SELECT character_id, room_id, bedroom_room_id, favorite_rooms_json FROM character_world_profiles WHERE world_id='preserve_world'")}
        assert profiles["char_kept"]["room_id"] == "room_kept"
        assert profiles["char_kept"]["bedroom_room_id"] == "room_bed_a"
        assert profiles["char_removed"]["room_id"] == "room_spawn"
        assert profiles["char_removed"]["bedroom_room_id"] != "room_removed"
        assert "room_removed" not in json.loads(profiles["char_removed"]["favorite_rooms_json"])
        rows = await container.db.fetchall("SELECT id, room_id, locked_by_user FROM schedule_slots ORDER BY id")
        by_id = {int(row["id"]): row for row in rows}
        assert slot_removed_unlocked not in by_id
        assert by_id[slot_kept_unlocked]["room_id"] == "room_kept"
        assert by_id[slot_removed_locked]["locked_by_user"] == 1
        assert by_id[slot_kept_locked]["locked_by_user"] == 1
        assert by_id[slot_kept_locked]["room_id"] == "room_kept"
