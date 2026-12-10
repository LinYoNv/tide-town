"""Wave 3 comprehensive tests for v6 15-minute sub-hour schedules & 4 root-cause fixes:
- T1: DB v5 -> v6 idempotent migration, schema parity, backfill, and CHECK/UNIQUE reverse guards
- T2: ScheduleService.upsert_hour_segment [0, 60) partition invariants & locked_by_user guards
- T3: Chat real-time reschedule 0s immediate sync (14:03 & 14:20) & scheduled future sub-slot (14:10 -> 14:30) [STUB: LLM]
- T4: Gate 1 reply joint scan, Fence 1 rapid-fire anti-false-kill + recall guard, Fence 2 minute anti-backdate/clipping [STUB: LLM]
- T5: FastAPI TestClient E2E for GET /api/schedules*, split-hour, merge-hour, and schedule/invite
- T6: BackgroundLifeScheduler 60s minute sync, distinct-hour missing-slot detection, prompt context, repeat motifs, and diary sampling

All DB, ScheduleService, BackgroundLifeScheduler, BackstageService, and FastAPI router logic runs for real.
Only external LLM network completions use explicit ``[STUB: LLM]`` doubles.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pytest

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import SCHEMA_VERSION, run_migrations
from app.llm.client import LLMResult
from app.world.background_life import BackgroundLifeScheduler
from app.world.backstage_service import (
    DIARY_PLANNED_LINES_LIMIT,
    BackstageService,
)
from app.world.schedule_service import (
    ScheduleService,
    _assert_valid_hour_partition,
    _match_reply_schedule_revision_trigger,
    _match_schedule_revision_trigger,
    extract_recent_repeat_motifs,
    format_slot_time_label,
    needs_schedule_revision,
)

TZ = ZoneInfo("Asia/Shanghai")


# ---------------------------------------------------------------------------
# Shared Helpers & Explicit [STUB: LLM] Doubles
# ---------------------------------------------------------------------------


class _RecordingWSHub:
    """In-memory WebSocket broadcast spy verifying exact event types and payloads."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))

    def clear(self) -> None:
        self.events.clear()

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]


class _StubLLM:
    """[STUB: LLM] Deterministic external LLM double with optional async flight gates."""

    def __init__(
        self,
        responses: list[dict[str, Any] | str] | Callable[[dict[str, Any], int], Any],
        *,
        on_start: asyncio.Event | None = None,
        allow_return: asyncio.Event | None = None,
    ) -> None:
        self._responses = responses
        self._on_start = on_start
        self._allow_return = allow_return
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
        call_record = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": messages,
            "manifest": manifest,
            "character_id": character_id,
        }
        self.calls.append(call_record)
        call_num = len(self.calls)

        if self._on_start is not None:
            self._on_start.set()
        if self._allow_return is not None:
            await self._allow_return.wait()

        if callable(self._responses):
            raw = self._responses(call_record, call_num)
        else:
            idx = min(call_num - 1, len(self._responses) - 1)
            raw = self._responses[idx]

        content = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_trace_{purpose}_{call_num}",
            provider_id="stub_util",
            model_id="stub-fast",
        )


async def _setup_base_db(tmp_path: Path, name: str = "v6_data") -> tuple[Settings, Database, _RecordingWSHub]:
    settings = Settings(data_dir=tmp_path / name, admin_password="SubSlotV6Password!1")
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
              ('char_a', '林晚', '温和细腻的室友', '林晚人设原文',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?),
              ('char_b', '苏禾', '元气画手室友', '苏禾人设原文',
               '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso),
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


async def _seed_24h_schedule(
    db: Database,
    character_id: str,
    local_date: str,
    *,
    overrides: dict[int, tuple[str, str, str, int, str]] | None = None,
    skip_hours: set[int] | None = None,
) -> None:
    """Seed deterministic full-hour [0, 60) slots for a character.

    overrides maps hour -> (room_id, activity, status, locked_by_user, source).
    """
    now_iso = utc_now_iso()
    ov = overrides or {}
    skipped = skip_hours or set()
    bedroom = "home_char_a_bedroom" if character_id == "char_a" else "home_char_b_bedroom"
    async with db.write_transaction() as conn:
        for h in range(24):
            if h in skipped:
                continue
            if h in ov:
                rid, act, status, locked, source = ov[h]
            elif h < 7 or h >= 23:
                rid, act, status, locked, source = bedroom, "在卧室安静睡觉", "planned", 0, "daily_gen"
            else:
                rid, act, status, locked, source = "home_living", f"{h:02d}点客厅日常", "planned", 0, "daily_gen"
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


async def _insert_timeline_message(
    db: Database,
    *,
    sender_type: str,
    sender_id: str,
    content: str,
    visible_char_ids: list[str],
    channel: str = "in_person",
    room_key: str = "room:home_living",
    room_id: str | None = "home_living",
    recalled_at: str | None = None,
    created_at: str | None = None,
) -> int:
    ts = created_at or utc_now_iso()
    async with db.write_transaction() as conn:
        seq = await db.next_timeline_seq(conn)
        cur = await conn.execute(
            """
            INSERT INTO timeline_messages (
              seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json,
              is_proactive, recalled_at, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, '[]', 0, ?, ?)
            """,
            (
                seq,
                channel,
                room_key,
                room_id,
                sender_type,
                sender_id,
                json.dumps(visible_char_ids, ensure_ascii=False),
                content,
                recalled_at,
                ts,
            ),
        )
        return int(cur.lastrowid or 0)


async def _fetch_hour_segments(
    db: Database,
    character_id: str,
    local_date: str,
    hour: int,
) -> list[dict[str, Any]]:
    rows = await db.fetchall(
        """
        SELECT * FROM schedule_slots
        WHERE character_id = ? AND local_date = ? AND hour = ?
        ORDER BY start_minute ASC, id ASC
        """,
        (character_id, local_date, hour),
    )
    return [dict(r) for r in rows]


def _make_24h_planner_slots(room_id: str = "home_living", activity_prefix: str = "日程规划") -> list[dict[str, Any]]:
    return [
        {
            "hour": h,
            "room_id": "home_char_b_bedroom" if (h < 8 or h >= 23) else room_id,
            "activity": "在卧室睡觉" if (h < 8 or h >= 23) else f"{activity_prefix}_{h:02d}",
            "detail_note": "",
            "companion_with": [],
        }
        for h in range(24)
    ]


# ---------------------------------------------------------------------------
# T1: DB v5 -> v6 Idempotent Migration & CHECK / UNIQUE Reverse Guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t1_db_v5_to_v6_migration_and_check_guards(tmp_path: Path) -> None:
    assert SCHEMA_VERSION >= 6

    # 1. Fresh DB initialization + idempotency
    fresh_db = Database(tmp_path / "fresh_v6.db")
    await fresh_db.connect()
    try:
        await run_migrations(fresh_db)
        await run_migrations(fresh_db)

        fresh_versions = {
            int(r["version"])
            for r in await fresh_db.fetchall("SELECT version FROM schema_migrations")
        }
        assert {1, 2, 3, 4, 5, 6}.issubset(fresh_versions)
        assert fresh_versions == set(range(1, SCHEMA_VERSION + 1))

        fresh_ss_cols = [
            (str(r["name"]), str(r["dflt_value"]))
            for r in await fresh_db.fetchall("PRAGMA table_info(schedule_slots)")
        ]
        fresh_sr_cols = [
            (str(r["name"]), str(r["dflt_value"]))
            for r in await fresh_db.fetchall("PRAGMA table_info(schedule_revisions)")
        ]
        fresh_idx = await fresh_db.fetchone(
            "SELECT sql FROM sqlite_master WHERE type='index' AND name='idx_schedule_char_date'"
        )
        assert fresh_idx is not None and "start_minute" in str(fresh_idx["sql"]).lower()
    finally:
        await fresh_db.close()

    # 2. Legacy v5 DB (no start_minute / duration_minutes, 3-col UNIQUE & index) -> v6 upgrade
    legacy_path = tmp_path / "legacy_v5.db"
    now = utc_now_iso()
    raw = sqlite3.connect(legacy_path)
    try:
        raw.executescript(
            f"""
            PRAGMA foreign_keys=ON;
            CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
            INSERT INTO schema_migrations VALUES (1, '{now}'), (2, '{now}'), (3, '{now}'), (4, '{now}'), (5, '{now}');

            CREATE TABLE town_places (
              id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
              category TEXT NOT NULL DEFAULT 'residential', map_x REAL NOT NULL DEFAULT 50.0,
              map_y REAL NOT NULL DEFAULT 50.0, cover_image_url TEXT, icon TEXT,
              sort_order INTEGER NOT NULL DEFAULT 0, enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL
            );
            CREATE TABLE rooms (
              id TEXT PRIMARY KEY, place_id TEXT NOT NULL REFERENCES town_places(id) ON DELETE CASCADE,
              name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '', room_x REAL NOT NULL DEFAULT 50.0,
              room_y REAL NOT NULL DEFAULT 50.0, bg_image_url TEXT, icon TEXT,
              sort_order INTEGER NOT NULL DEFAULT 0, enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL
            );
            CREATE TABLE characters (
              id TEXT PRIMARY KEY, name TEXT NOT NULL, aliases_json TEXT NOT NULL DEFAULT '[]',
              avatar_url TEXT, ref_image_asset_id TEXT, ref_image_etag TEXT,
              appearance_tags TEXT NOT NULL DEFAULT '', short_bio TEXT NOT NULL DEFAULT '',
              persona_text TEXT NOT NULL, default_routine_json TEXT NOT NULL DEFAULT '{{}}',
              tts_provider TEXT NOT NULL DEFAULT 'fish_audio', tts_voice_id TEXT,
              tts_config_json TEXT NOT NULL DEFAULT '{{}}', sort_order INTEGER NOT NULL DEFAULT 0,
              enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE schedule_slots (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
              local_date TEXT NOT NULL,
              hour INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
              room_id TEXT REFERENCES rooms(id) ON DELETE SET NULL,
              activity TEXT NOT NULL,
              detail_note TEXT NOT NULL DEFAULT '',
              companion_with_json TEXT NOT NULL DEFAULT '[]',
              status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'in_progress', 'completed', 'modified', 'skipped')),
              execution_receipt TEXT,
              source TEXT NOT NULL DEFAULT 'daily_gen' CHECK (source IN ('daily_gen', 'user_interaction', 'peer_interaction', 'manual', 'fallback')),
              locked_by_user INTEGER NOT NULL DEFAULT 0,
              updated_at TEXT NOT NULL,
              UNIQUE(character_id, local_date, hour)
            );
            CREATE INDEX idx_schedule_char_date ON schedule_slots(character_id, local_date, hour);

            CREATE TABLE schedule_revisions (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
              local_date TEXT NOT NULL,
              hour INTEGER NOT NULL,
              before_json TEXT NOT NULL,
              after_json TEXT NOT NULL,
              reason TEXT NOT NULL,
              trigger_type TEXT NOT NULL CHECK (trigger_type IN ('user_interaction', 'peer_interaction', 'manual', 'daily_regen')),
              trigger_message_id INTEGER,
              trace_id TEXT,
              created_at TEXT NOT NULL
            );
            CREATE INDEX idx_sched_rev_char_date ON schedule_revisions(character_id, local_date, created_at);

            INSERT INTO town_places (id, name, created_at) VALUES ('home', '主角的家', '{now}');
            INSERT INTO rooms (id, place_id, name, created_at) VALUES ('home_living', 'home', '客厅', '{now}');
            INSERT INTO characters (id, name, persona_text, created_at, updated_at)
            VALUES ('char_v5', '旧版林晚', '温柔人设', '{now}', '{now}');

            INSERT INTO schedule_slots (character_id, local_date, hour, room_id, activity, source, locked_by_user, updated_at)
            VALUES
              ('char_v5', '2026-12-05', 14, 'home_living', '存量整点活动', 'daily_gen', 1, '{now}'),
              ('char_v5', '2026-12-05', 15, 'home_living', '存量兜底活动', 'fallback', 0, '{now}');

            INSERT INTO schedule_revisions (
              character_id, local_date, hour, before_json, after_json, reason, trigger_type, created_at
            )
            VALUES ('char_v5', '2026-12-05', 14, '{{}}', '{{"activity":"存量整点活动"}}', '旧修订', 'manual', '{now}');
            """
        )
        raw.commit()
    finally:
        raw.close()

    legacy_db = Database(legacy_path)
    await legacy_db.connect()
    try:
        await run_migrations(legacy_db)
        await run_migrations(legacy_db)  # strictly idempotent

        legacy_versions = {
            int(r["version"])
            for r in await legacy_db.fetchall("SELECT version FROM schema_migrations")
        }
        assert {1, 2, 3, 4, 5, 6}.issubset(legacy_versions)
        assert legacy_versions == set(range(1, SCHEMA_VERSION + 1))

        # Exact schema parity between fresh v6 DB and upgraded v5->v6 DB
        upgraded_ss_cols = [
            (str(r["name"]), str(r["dflt_value"]))
            for r in await legacy_db.fetchall("PRAGMA table_info(schedule_slots)")
        ]
        upgraded_sr_cols = [
            (str(r["name"]), str(r["dflt_value"]))
            for r in await legacy_db.fetchall("PRAGMA table_info(schedule_revisions)")
        ]
        assert upgraded_ss_cols == fresh_ss_cols
        assert upgraded_sr_cols == fresh_sr_cols

        upgraded_idx = await legacy_db.fetchone(
            "SELECT sql FROM sqlite_master WHERE type='index' AND name='idx_schedule_char_date'"
        )
        assert upgraded_idx is not None and "start_minute" in str(upgraded_idx["sql"]).lower()

        # Pre-existing rows preserved and backfilled with start_minute=0, duration_minutes=60
        rows = await legacy_db.fetchall(
            "SELECT hour, start_minute, duration_minutes, activity, source, locked_by_user "
            "FROM schedule_slots WHERE character_id='char_v5' ORDER BY hour ASC"
        )
        assert len(rows) == 2
        assert (int(rows[0]["hour"]), int(rows[0]["start_minute"]), int(rows[0]["duration_minutes"])) == (14, 0, 60)
        assert rows[0]["activity"] == "存量整点活动" and int(rows[0]["locked_by_user"]) == 1
        assert (int(rows[1]["hour"]), int(rows[1]["start_minute"]), int(rows[1]["duration_minutes"])) == (15, 0, 60)
        assert rows[1]["source"] == "fallback"

        rev = await legacy_db.fetchone("SELECT start_minute, duration_minutes, reason FROM schedule_revisions")
        assert rev is not None
        assert (int(rev["start_minute"]), int(rev["duration_minutes"]), rev["reason"]) == (0, 60, "旧修订")

        # Valid sub-slot and manual_override source succeed on upgraded DB
        await legacy_db.execute_write(
            """
            INSERT INTO schedule_slots (
              character_id, local_date, hour, start_minute, duration_minutes,
              room_id, activity, source, updated_at
            )
            VALUES ('char_v5', '2026-12-06', 14, 15, 45, 'home_living', '合法子时段', 'manual_override', ?)
            """,
            (now,),
        )

        # 3. Reverse CHECK & UNIQUE guards must raise sqlite3.IntegrityError
        with pytest.raises(sqlite3.IntegrityError):
            await legacy_db.execute_write(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, updated_at
                )
                VALUES ('char_v5', '2026-12-06', 16, 7, 15, 'home_living', '非法起始分钟', ?)
                """,
                (now,),
            )

        with pytest.raises(sqlite3.IntegrityError):
            await legacy_db.execute_write(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, updated_at
                )
                VALUES ('char_v5', '2026-12-06', 16, 45, 30, 'home_living', '跨整点超界', ?)
                """,
                (now,),
            )

        with pytest.raises(sqlite3.IntegrityError):
            await legacy_db.execute_write(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, updated_at
                )
                VALUES ('char_v5', '2026-12-06', 14, 15, 15, 'home_living', '重复起始分钟冲突', ?)
                """,
                (now,),
            )

        # schedule_revisions CHECK guards
        with pytest.raises(sqlite3.IntegrityError):
            await legacy_db.execute_write(
                """
                INSERT INTO schedule_revisions (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  before_json, after_json, reason, trigger_type, created_at
                )
                VALUES ('char_v5', '2026-12-06', 14, 45, 30, '{}', '{}', '非法超界', 'manual', ?)
                """,
                (now,),
            )
    finally:
        await legacy_db.close()


# ---------------------------------------------------------------------------
# T2: upsert_hour_segment Partition Invariant & Lock Protection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t2_upsert_hour_segment_partition_invariants_and_lock_guard(tmp_path: Path) -> None:
    settings, db, ws_hub = await _setup_base_db(tmp_path)
    try:
        svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub)
        target_date = "2026-12-06"
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={
                14: ("home_living", "整点原计划看杂志", "planned", 0, "daily_gen"),
                15: ("home_living", "客厅午后休息", "planned", 0, "daily_gen"),
            },
            skip_hours={16},
        )

        # 1. Middle slice [15, 45) inside [0, 60) -> seamlessly creates 3 segments [0,15), [15,45), [45,60)
        async with db.write_transaction() as conn:
            mid_res = await svc.upsert_hour_segment(
                conn,
                "char_a",
                target_date,
                14,
                15,
                30,
                {
                    "room_id": "cafe_window",
                    "activity": "中段临时喝手冲",
                    "status": "modified",
                    "source": "user_interaction",
                    "locked_by_user": False,
                },
                respect_locked=True,
            )
        assert mid_res["written"] is True
        assert mid_res["clipped_by_lock"] is False
        assert len(mid_res["written_segments"]) == 1

        segs_14 = await _fetch_hour_segments(db, "char_a", target_date, 14)
        _assert_valid_hour_partition(segs_14)
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"], s["activity"]) for s in segs_14] == [
            (0, 15, "home_living", "整点原计划看杂志"),
            (15, 30, "cafe_window", "中段临时喝手冲"),
            (45, 15, "home_living", "整点原计划看杂志"),
        ]

        # 2. Overlapping tail slice [30, 60) preserves [0,15) and trims middle [15,30) cleanly
        async with db.write_transaction() as conn:
            tail_res = await svc.upsert_hour_segment(
                conn,
                "char_a",
                target_date,
                14,
                30,
                30,
                {
                    "room_id": "park_lake",
                    "activity": "下半小时湖边散步",
                    "status": "modified",
                    "source": "user_interaction",
                    "locked_by_user": False,
                },
                respect_locked=True,
            )
        assert tail_res["written"] is True
        segs_14_after = await _fetch_hour_segments(db, "char_a", target_date, 14)
        _assert_valid_hour_partition(segs_14_after)
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"]) for s in segs_14_after] == [
            (0, 15, "home_living"),
            (15, 15, "cafe_window"),
            (30, 30, "park_lake"),
        ]

        # 3. Partial lock protection: lock [0, 30) of hour 15, then attempt full-hour [0, 60) write
        async with db.write_transaction() as conn:
            await svc.upsert_hour_segment(
                conn,
                "char_a",
                target_date,
                15,
                0,
                30,
                {
                    "room_id": "bookstore_terrace",
                    "activity": "用户锁定的露台阅读",
                    "status": "planned",
                    "source": "manual",
                    "locked_by_user": True,
                },
                respect_locked=False,
            )
            partial_res = await svc.upsert_hour_segment(
                conn,
                "char_a",
                target_date,
                15,
                0,
                60,
                {
                    "room_id": "cafe_bar",
                    "activity": "尝试整点改去咖啡吧台",
                    "status": "modified",
                    "source": "user_interaction",
                    "locked_by_user": False,
                },
                respect_locked=True,
            )
        assert partial_res["written"] is True
        assert partial_res["clipped_by_lock"] is True
        assert [(int(s["start_minute"]), int(s["duration_minutes"])) for s in partial_res["written_segments"]] == [
            (30, 30)
        ]

        segs_15 = await _fetch_hour_segments(db, "char_a", target_date, 15)
        _assert_valid_hour_partition(segs_15)
        assert segs_15[0]["start_minute"] == 0 and segs_15[0]["duration_minutes"] == 30
        assert segs_15[0]["room_id"] == "bookstore_terrace"
        assert segs_15[0]["activity"] == "用户锁定的露台阅读"
        assert int(segs_15[0]["locked_by_user"]) == 1
        assert segs_15[1]["start_minute"] == 30 and segs_15[1]["duration_minutes"] == 30
        assert segs_15[1]["room_id"] == "cafe_bar"
        assert segs_15[1]["activity"] == "尝试整点改去咖啡吧台"

        # 4. Fully locked target [0, 30) under respect_locked=True must be safely skipped
        async with db.write_transaction() as conn:
            blocked_res = await svc.upsert_hour_segment(
                conn,
                "char_a",
                target_date,
                15,
                0,
                30,
                {
                    "room_id": "park_path",
                    "activity": "非法覆盖锁定段",
                    "status": "modified",
                    "source": "user_interaction",
                },
                respect_locked=True,
            )
        assert blocked_res["written"] is False
        assert blocked_res["skipped_reason"] == "locked_by_user"
        assert blocked_res["written_segments"] == []
        segs_15_still = await _fetch_hour_segments(db, "char_a", target_date, 15)
        assert segs_15_still[0]["room_id"] == "bookstore_terrace"
        assert segs_15_still[0]["activity"] == "用户锁定的露台阅读"

        # 5. Empty hour partial write with fallback_fields preserves seamless [0, 60)
        async with db.write_transaction() as conn:
            empty_res = await svc.upsert_hour_segment(
                conn,
                "char_a",
                target_date,
                16,
                15,
                30,
                {
                    "room_id": "cafe_window",
                    "activity": "精准邀约半小时",
                    "source": "manual",
                    "locked_by_user": True,
                },
                respect_locked=False,
                fallback_fields={
                    "room_id": "home_living",
                    "activity": "自由活动",
                    "source": "daily_gen",
                    "locked_by_user": False,
                },
            )
        assert empty_res["written"] is True
        segs_16 = await _fetch_hour_segments(db, "char_a", target_date, 16)
        _assert_valid_hour_partition(segs_16)
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"], int(s["locked_by_user"])) for s in segs_16] == [
            (0, 15, "home_living", 0),
            (15, 30, "cafe_window", 1),
            (45, 15, "home_living", 0),
        ]

        # Reverse validation: invalid grid arguments raise AppError(400)
        async with db.write_transaction() as conn:
            with pytest.raises(AppError) as exc_min:
                await svc.upsert_hour_segment(
                    conn, "char_a", target_date, 16, 7, 15, {"room_id": "home_living", "activity": "非法"}
                )
            assert exc_min.value.status_code == 400
            with pytest.raises(AppError) as exc_dur:
                await svc.upsert_hour_segment(
                    conn, "char_a", target_date, 16, 45, 30, {"room_id": "home_living", "activity": "超界"}
                )
            assert exc_dur.value.status_code == 400
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# T3: Chat Real-Time Reschedule 0s Sync (14:03 & 14:20) & Scheduled 14:30 [STUB: LLM]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t3_chat_immediate_reschedule_zero_delay_and_scheduled_subslot(tmp_path: Path) -> None:
    """[STUB: LLM] Verify 14:03 & 14:20 timing='now' 0s sync and 14:10->14:30 deferred scheduled move."""
    settings, db, ws_hub = await _setup_base_db(tmp_path)
    try:
        target_date = "2026-12-06"
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={14: ("home_char_a_bedroom", "在卧室午睡补觉", "planned", 0, "daily_gen")},
        )
        await _seed_24h_schedule(
            db,
            "char_b",
            target_date,
            overrides={14: ("home_char_b_bedroom", "在卧室画草图", "planned", 0, "daily_gen")},
        )
        # Put char_a asleep in bedroom so 14:03 timing='now' verifies immediate wakeup + move
        await db.execute_write(
            """
            UPDATE character_states
            SET room_id = 'home_char_a_bedroom', activity_text = '在卧室午睡补觉', sleep_state = 'asleep'
            WHERE character_id = 'char_a'
            """
        )

        # --- Case 1: 14:03 timing="now" -> 14:00-15:00 immediately wakes, moves & broadcasts ---
        msg_1 = await _insert_timeline_message(
            db,
            sender_type="user",
            sender_id="user",
            content="现在来客厅陪我聊会儿天吧",
            visible_char_ids=["char_a"],
        )
        # [STUB: LLM]
        stub_llm_1 = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "now",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "home_living",
                            "activity": "在客厅陪你聊天喝茶",
                            "companion_with": ["user"],
                            "reason": "用户邀请现在来客厅聊天",
                        }
                    ],
                }
            ]
        )
        svc_1 = ScheduleService(db=db, settings=settings, llm_client=stub_llm_1, ws_hub=ws_hub)
        res_1403 = await svc_1.revise_from_interaction(
            "char_a",
            "现在来客厅陪我聊会儿天吧",
            trigger_message_id=msg_1,
            expected_epoch=1,
            now=datetime(2026, 12, 6, 14, 3, tzinfo=TZ),
        )
        assert res_1403["revised"] is True
        assert len(res_1403["applied"]) == 1
        assert res_1403["applied"][0]["start_minute"] == 0
        assert res_1403["applied"][0]["duration_minutes"] == 60
        assert res_1403["applied"][0]["time_label"] == "14:00"

        st_a_1403 = await db.fetchone(
            "SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id='char_a'"
        )
        assert st_a_1403 is not None
        assert st_a_1403["room_id"] == "home_living"
        assert st_a_1403["activity_text"] == "在客厅陪你聊天喝茶"
        assert st_a_1403["sleep_state"] == "awake"

        moved_1403 = ws_hub.by_type("character.moved")
        assert len(moved_1403) == 1
        assert moved_1403[0]["character_id"] == "char_a"
        assert moved_1403[0]["from_room_id"] == "home_char_a_bedroom"
        assert moved_1403[0]["to_room_id"] == "home_living"
        assert moved_1403[0]["activity_text"] == "在客厅陪你聊天喝茶"

        woke_1403 = ws_hub.by_type("character.woke_up")
        assert len(woke_1403) == 1 and woke_1403[0]["character_id"] == "char_a"

        sched_evts_1403 = ws_hub.by_type("schedule.updated")
        assert len(sched_evts_1403) == 1
        evt_1403 = sched_evts_1403[0]
        assert evt_1403["character_id"] == "char_a"
        assert evt_1403["character_name"] == "林晚"
        assert evt_1403["date"] == target_date
        assert evt_1403["source"] == "user_interaction"
        assert isinstance(evt_1403["summary"], str) and evt_1403["summary"]
        assert len(evt_1403["changed_slots"]) == 1
        assert evt_1403["changed_slots"][0]["room_id"] == "home_living"
        assert evt_1403["changed_slots"][0]["start_minute"] == 0
        assert evt_1403["changed_slots"][0]["duration_minutes"] == 60

        # --- Case 2: 14:20 timing="now" -> preserves 14:00-14:15 old slot, writes 14:15-15:00 & 0s syncs ---
        ws_hub.clear()
        msg_2 = await _insert_timeline_message(
            db,
            sender_type="user",
            sender_id="user",
            content="我们现在去街角咖啡馆窗边坐坐吧",
            visible_char_ids=["char_a"],
        )
        # [STUB: LLM]
        stub_llm_2 = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "now",
                            "start_minute": 15,
                            "duration_minutes": 45,
                            "room_id": "cafe_window",
                            "activity": "在咖啡馆窗边喝手冲聊天",
                            "companion_with": ["user"],
                            "reason": "14:20临时决定立刻去咖啡馆",
                        }
                    ],
                }
            ]
        )
        svc_2 = ScheduleService(db=db, settings=settings, llm_client=stub_llm_2, ws_hub=ws_hub)
        res_1420 = await svc_2.revise_from_interaction(
            "char_a",
            "我们现在去街角咖啡馆窗边坐坐吧",
            trigger_message_id=msg_2,
            expected_epoch=1,
            now=datetime(2026, 12, 6, 14, 20, tzinfo=TZ),
        )
        assert res_1420["revised"] is True
        assert len(res_1420["applied"]) == 1
        assert res_1420["applied"][0]["time_label"] == "14:15–15:00"

        segs_a_14 = await _fetch_hour_segments(db, "char_a", target_date, 14)
        _assert_valid_hour_partition(segs_a_14)
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"], s["activity"]) for s in segs_a_14] == [
            (0, 15, "home_living", "在客厅陪你聊天喝茶"),
            (15, 45, "cafe_window", "在咖啡馆窗边喝手冲聊天"),
        ]

        st_a_1420 = await db.fetchone(
            "SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id='char_a'"
        )
        assert st_a_1420 is not None
        assert st_a_1420["room_id"] == "cafe_window"
        assert st_a_1420["activity_text"] == "在咖啡馆窗边喝手冲聊天"
        assert st_a_1420["sleep_state"] == "awake"

        moved_1420 = ws_hub.by_type("character.moved")
        assert len(moved_1420) == 1
        assert moved_1420[0]["from_room_id"] == "home_living"
        assert moved_1420[0]["to_room_id"] == "cafe_window"

        sched_evts_1420 = ws_hub.by_type("schedule.updated")
        assert len(sched_evts_1420) == 1
        assert sched_evts_1420[0]["changed_slots"][0]["time_label"] == "14:15–15:00"
        assert "14:15–15:00" in sched_evts_1420[0]["summary"]

        # --- Case 3: 14:10 schedules 14:30 cafe (timing="scheduled") -> no early teleport; moves at 14:30 tick ---
        ws_hub.clear()
        msg_3 = await _insert_timeline_message(
            db,
            sender_type="user",
            sender_id="user",
            content="苏禾，14:30一起去街角咖啡馆吧台喝咖啡吧",
            visible_char_ids=["char_b"],
        )
        # [STUB: LLM]
        stub_llm_3 = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "scheduled",
                            "start_minute": 30,
                            "duration_minutes": 30,
                            "room_id": "cafe_bar",
                            "activity": "在咖啡馆吧台喝拿铁",
                            "companion_with": ["user"],
                            "reason": "约好14:30去街角咖啡馆",
                        }
                    ],
                }
            ]
        )
        svc_3 = ScheduleService(db=db, settings=settings, llm_client=stub_llm_3, ws_hub=ws_hub)
        res_1410 = await svc_3.revise_from_interaction(
            "char_b",
            "苏禾，14:30一起去街角咖啡馆吧台喝咖啡吧",
            trigger_message_id=msg_3,
            expected_epoch=1,
            now=datetime(2026, 12, 6, 14, 10, tzinfo=TZ),
        )
        assert res_1410["revised"] is True
        assert res_1410["moved"] is None

        segs_b_14 = await _fetch_hour_segments(db, "char_b", target_date, 14)
        _assert_valid_hour_partition(segs_b_14)
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"]) for s in segs_b_14] == [
            (0, 30, "home_char_b_bedroom"),
            (30, 30, "cafe_bar"),
        ]

        # At 14:10, char_b MUST NOT teleport early!
        st_b_1410 = await db.fetchone("SELECT room_id, activity_text FROM character_states WHERE character_id='char_b'")
        assert st_b_1410 is not None
        assert st_b_1410["room_id"] == "home_char_b_bedroom"
        assert ws_hub.by_type("character.moved") == []
        assert len(ws_hub.by_type("schedule.updated")) == 1

        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=svc_3,
            ws_hub=ws_hub,
        )

        # At 14:29, still stays in bedroom
        ws_hub.clear()
        await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 6, 14, 29, tzinfo=TZ))
        st_b_1429 = await db.fetchone("SELECT room_id FROM character_states WHERE character_id='char_b'")
        assert st_b_1429 is not None and st_b_1429["room_id"] == "home_char_b_bedroom"
        assert not any(m["character_id"] == "char_b" for m in ws_hub.by_type("character.moved"))

        # At 14:30, precisely moves to cafe_bar!
        ws_hub.clear()
        tick_1430 = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 6, 14, 30, tzinfo=TZ))
        st_b_1430 = await db.fetchone("SELECT room_id, activity_text FROM character_states WHERE character_id='char_b'")
        assert st_b_1430 is not None
        assert st_b_1430["room_id"] == "cafe_bar"
        assert st_b_1430["activity_text"] == "在咖啡馆吧台喝拿铁"
        assert any(
            m["character_id"] == "char_b"
            and m["from_room_id"] == "home_char_b_bedroom"
            and m["to_room_id"] == "cafe_bar"
            for m in tick_1430["moved_characters"]
        )
        assert any(
            m["character_id"] == "char_b" and m["to_room_id"] == "cafe_bar"
            for m in ws_hub.by_type("character.moved")
        )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# T4: Gate 1 Reply Joint Scan + Fence 1 Rapid-Fire & Recall + Fence 2 Minute Clipping [STUB: LLM]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t4_gate1_reply_scan_fence1_anti_false_kill_recall_and_fence2_clipping(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: LLM] Verify Gate 1 reply scanning, Fence 1 consecutive-turn & recall guards, and Fence 2 minute clipping."""
    settings, db, ws_hub = await _setup_base_db(tmp_path)
    try:
        target_date = "2026-12-06"
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={
                14: ("cafe_window", "在咖啡馆看杂志", "planned", 0, "daily_gen"),
                15: ("park_lake", "湖边写生", "planned", 0, "daily_gen"),
            },
        )
        await db.execute_write(
            "UPDATE character_states SET room_id = 'cafe_window', input_epoch = 10 WHERE character_id = 'char_a'"
        )

        # --- 1. Gate 1 reply joint scan vs pure chitchat / static RP 0-LLM skip ---
        rooms = ("客厅", "街角咖啡馆", "窗边卡座", "咖啡馆")
        assert _match_schedule_revision_trigger("好累啊", rooms) is None
        # User text keeps full place/room detection
        assert _match_schedule_revision_trigger("客厅里有点冷", rooms) == "place_room:客厅"
        assert needs_schedule_revision("街角咖啡馆今天开门吗", rooms) is True

        # Reply static RP descriptions with bare place/room names MUST NOT false-trigger
        for static_reply in (
            "（在客厅沙发上翻画册）今天真舒服",
            "小雨正在客厅看画册呢。",
            "（在客厅沙发上伸了个懒腰）",
            "在咖啡馆里喝茶，阳光真暖和",
            "（坐下来在客厅看画册）",
            "（聊到街角咖啡馆的猫笑了起来）",
        ):
            assert _match_reply_schedule_revision_trigger(static_reply, rooms) is None, (
                f"Static RP reply must not trigger Gate 1: {static_reply!r}"
            )
            assert needs_schedule_revision("哈哈今天天气真不错", rooms, reply_content=static_reply) is False

        # Reply explicit schedule/movement commitments (including movement-verb + room) MUST trigger
        assert needs_schedule_revision("好累啊", rooms, reply_content="再翻两页画册就出去陪你") is True
        assert needs_schedule_revision("好累啊", rooms, reply_content="马上就飞奔回家") is True
        assert needs_schedule_revision("好累啊", rooms, reply_content="马上飞奔回家陪你") is True
        assert needs_schedule_revision("好累啊", rooms, reply_content="等下给你泡杯热可可") is True
        assert _match_reply_schedule_revision_trigger("走去街角咖啡馆买杯拿铁", rooms) == "place_move:去街角咖啡馆"
        assert _match_reply_schedule_revision_trigger("（合上画册起身）溜去窗边卡座透透气", rooms) == "place_move:溜去窗边卡座"
        assert needs_schedule_revision("哈哈今天真好玩", rooms, reply_content="对呀") is False

        # Pure chitchat -> strictly 0 LLM calls
        # [STUB: LLM]
        stub_chitchat = _StubLLM([{"should_revise": True, "revisions": []}])
        svc_chitchat = ScheduleService(db=db, settings=settings, llm_client=stub_chitchat, ws_hub=ws_hub)
        res_chit = await svc_chitchat.revise_from_interaction(
            "char_a",
            "哈哈今天真好玩",
            reply_content="对呀",
            expected_epoch=10,
            now=datetime(2026, 12, 6, 14, 5, tzinfo=TZ),
        )
        assert res_chit["revised"] is False
        assert res_chit["skipped_reason"] == "no_schedule_intent"
        assert len(stub_chitchat.calls) == 0

        # Chitchat + static RP description mentioning bare room ('客厅') -> strictly 0 LLM calls + INFO skip log
        # [STUB: LLM]
        stub_static_rp = _StubLLM([{"should_revise": True, "revisions": []}])
        svc_static_rp = ScheduleService(db=db, settings=settings, llm_client=stub_static_rp, ws_hub=ws_hub)
        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            caplog.clear()
            res_static_rp = await svc_static_rp.revise_from_interaction(
                "char_a",
                "今天真清闲呀",
                reply_content="（在客厅沙发上翻画册）今天真舒服",
                expected_epoch=10,
                now=datetime(2026, 12, 6, 14, 5, tzinfo=TZ),
            )
        assert res_static_rp["revised"] is False
        assert res_static_rp["skipped_reason"] == "no_schedule_intent"
        assert len(stub_static_rp.calls) == 0
        assert any(
            "schedule_revisor skipped at gate1: reason=no_schedule_intent" in rec.message
            for rec in caplog.records
        )

        # Implicit user line + explicit reply ("再翻两页画册就出去陪你") -> passes Gate 1 via reply_content!
        msg_accompany = await _insert_timeline_message(
            db,
            sender_type="user",
            sender_id="user",
            content="好累啊",
            visible_char_ids=["char_a"],
        )
        # [STUB: LLM]
        stub_reply_accompany = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "now",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "home_living",
                            "activity": "放下画册出来客厅陪你",
                            "companion_with": ["user"],
                            "reason": "角色主动表示再翻两页画册就出去陪用户",
                        }
                    ],
                }
            ]
        )
        svc_reply_accompany = ScheduleService(db=db, settings=settings, llm_client=stub_reply_accompany, ws_hub=ws_hub)
        res_accompany = await svc_reply_accompany.revise_from_interaction(
            "char_a",
            "好累啊",
            reply_content="再翻两页画册就出去陪你",
            trigger_message_id=msg_accompany,
            expected_epoch=10,
            now=datetime(2026, 12, 6, 14, 5, tzinfo=TZ),
        )
        assert res_accompany["revised"] is True
        assert len(stub_reply_accompany.calls) == 1
        assert stub_reply_accompany.calls[0]["manifest"]["gate1_source"] == "reply"

        # Implicit user line + explicit reply ("马上就飞奔回家") -> passes Gate 1 via reply_content!
        msg_tired = await _insert_timeline_message(
            db,
            sender_type="user",
            sender_id="user",
            content="好累啊",
            visible_char_ids=["char_a"],
        )
        # [STUB: LLM]
        stub_reply_hit = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "now",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "home_living",
                            "activity": "飞奔回客厅陪你休息",
                            "companion_with": ["user"],
                            "reason": "角色主动表示马上就飞奔回家陪用户",
                        }
                    ],
                }
            ]
        )
        svc_reply = ScheduleService(db=db, settings=settings, llm_client=stub_reply_hit, ws_hub=ws_hub)
        res_reply = await svc_reply.revise_from_interaction(
            "char_a",
            "好累啊",
            reply_content="马上就飞奔回家",
            trigger_message_id=msg_tired,
            expected_epoch=10,
            now=datetime(2026, 12, 6, 14, 5, tzinfo=TZ),
        )
        assert res_reply["revised"] is True
        assert len(stub_reply_hit.calls) == 1
        assert stub_reply_hit.calls[0]["manifest"]["gate1_source"] == "reply"
        st_after_reply = await db.fetchone("SELECT room_id, activity_text FROM character_states WHERE character_id='char_a'")
        assert st_after_reply is not None
        assert st_after_reply["room_id"] == "home_living"
        assert st_after_reply["activity_text"] == "飞奔回客厅陪你休息"

        # --- 2. Fence 1: rapid-fire 2nd user message bumps input_epoch +1 -> MUST NOT false-kill ---
        msg_rapid_1 = await _insert_timeline_message(
            db,
            sender_type="user",
            sender_id="user",
            content="下午3点去书店二楼露台吧",
            visible_char_ids=["char_a"],
        )
        llm_started = asyncio.Event()
        allow_return = asyncio.Event()
        # [STUB: LLM]
        stub_rapid = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 15,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "bookstore_terrace",
                            "activity": "和你在书店露台吹风",
                            "companion_with": ["user"],
                            "reason": "用户约好下午3点去书店露台",
                        }
                    ],
                }
            ],
            on_start=llm_started,
            allow_return=allow_return,
        )
        svc_rapid = ScheduleService(db=db, settings=settings, llm_client=stub_rapid, ws_hub=ws_hub)

        task_rapid = asyncio.create_task(
            svc_rapid.revise_from_interaction(
                "char_a",
                "下午3点去书店二楼露台吧",
                trigger_message_id=msg_rapid_1,
                expected_epoch=10,
                now=datetime(2026, 12, 6, 14, 10, tzinfo=TZ),
            )
        )
        await llm_started.wait()

        # Simulate user immediately sending a 2nd normal message -> input_epoch advances 10 -> 11
        await _insert_timeline_message(
            db,
            sender_type="user",
            sender_id="user",
            content="顺便带上相机哈",
            visible_char_ids=["char_a"],
        )
        await db.execute_write("UPDATE character_states SET input_epoch = 11 WHERE character_id = 'char_a'")
        allow_return.set()

        res_rapid = await task_rapid
        assert res_rapid["revised"] is True, f"Rapid consecutive message falsely killed revision: {res_rapid}"
        slot_15 = await db.fetchone(
            "SELECT room_id, activity FROM schedule_slots WHERE character_id='char_a' AND local_date=? AND hour=15",
            (target_date,),
        )
        assert slot_15 is not None
        assert slot_15["room_id"] == "bookstore_terrace"
        assert slot_15["activity"] == "和你在书店露台吹风"

        # --- 3. Fence 1 recall guard: recalled trigger_message_id MUST be strictly dropped ---
        # 3a. Recalled mid-flight while LLM is running
        msg_recall = await _insert_timeline_message(
            db,
            sender_type="user",
            sender_id="user",
            content="下午4点改去咖啡馆吧台吧",
            visible_char_ids=["char_a"],
        )
        recall_started = asyncio.Event()
        recall_allow = asyncio.Event()
        # [STUB: LLM]
        stub_recall = _StubLLM(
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
                            "room_id": "cafe_bar",
                            "activity": "被撤回消息企图写入的活动",
                            "companion_with": ["user"],
                            "reason": "撤回测试",
                        }
                    ],
                }
            ],
            on_start=recall_started,
            allow_return=recall_allow,
        )
        svc_recall = ScheduleService(db=db, settings=settings, llm_client=stub_recall, ws_hub=ws_hub)
        task_recall = asyncio.create_task(
            svc_recall.revise_from_interaction(
                "char_a",
                "下午4点改去咖啡馆吧台吧",
                trigger_message_id=msg_recall,
                expected_epoch=11,
                now=datetime(2026, 12, 6, 14, 12, tzinfo=TZ),
            )
        )
        await recall_started.wait()
        await db.execute_write(
            "UPDATE timeline_messages SET recalled_at = ? WHERE id = ?",
            (utc_now_iso(), msg_recall),
        )
        recall_allow.set()

        res_recalled_mid = await task_recall
        assert res_recalled_mid["revised"] is False
        assert res_recalled_mid["skipped_reason"] == "trigger_message_recalled"

        slot_16 = await db.fetchone(
            "SELECT room_id, activity FROM schedule_slots WHERE character_id='char_a' AND local_date=? AND hour=16",
            (target_date,),
        )
        assert slot_16 is not None
        assert slot_16["room_id"] == "home_living"
        assert slot_16["activity"] == "16点客厅日常"

        # 3b. Already recalled before LLM -> short-circuits with 0 LLM calls
        # [STUB: LLM]
        stub_recall_pre = _StubLLM([{"should_revise": True, "revisions": []}])
        svc_recall_pre = ScheduleService(db=db, settings=settings, llm_client=stub_recall_pre, ws_hub=ws_hub)
        res_recalled_pre = await svc_recall_pre.revise_from_interaction(
            "char_a",
            "下午4点改去咖啡馆吧台吧",
            trigger_message_id=msg_recall,
            expected_epoch=11,
            now=datetime(2026, 12, 6, 14, 13, tzinfo=TZ),
        )
        assert res_recalled_pre["revised"] is False
        assert res_recalled_pre["skipped_reason"] == "trigger_message_recalled"
        assert len(stub_recall_pre.calls) == 0

        # --- 4. Fence 2 minute-level past guard & automatic forward clipping at now=14:35 ---
        # Reset hour 14 cleanly to full-hour [0, 60)
        async with db.write_transaction() as conn:
            await svc_reply.upsert_hour_segment(
                conn,
                "char_a",
                target_date,
                14,
                0,
                60,
                {
                    "room_id": "home_living",
                    "activity": "原午后客厅读书",
                    "status": "in_progress",
                    "source": "daily_gen",
                    "locked_by_user": False,
                },
                respect_locked=False,
            )

        msg_clip = await _insert_timeline_message(
            db,
            sender_type="user",
            sender_id="user",
            content="现在两点半了去咖啡馆窗边吧",
            visible_char_ids=["char_a"],
        )
        # [STUB: LLM] Returns one past sub-slot [0, 15) and one crossing sub-slot [0, 60) at 14:35 (bucket=30)
        stub_fence2 = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 15,
                            "room_id": "park_lake",
                            "activity": "企图篡改已过去的14:00-14:15",
                            "reason": "非法回溯过去子段",
                        },
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "cafe_window",
                            "activity": "跨刻度整点改去咖啡馆",
                            "companion_with": ["user"],
                            "reason": "14:35跨刻度调整",
                        },
                    ],
                }
            ]
        )
        svc_fence2 = ScheduleService(db=db, settings=settings, llm_client=stub_fence2, ws_hub=ws_hub)
        res_fence2 = await svc_fence2.revise_from_interaction(
            "char_a",
            "现在两点半了去咖啡馆窗边吧",
            trigger_message_id=msg_clip,
            expected_epoch=11,
            now=datetime(2026, 12, 6, 14, 35, tzinfo=TZ),
        )
        assert res_fence2["revised"] is True

        # Past sub-slot [0, 15) strictly blocked by Fence 2
        assert any(
            s.get("hour") == 14
            and s.get("start_minute") == 0
            and s.get("duration_minutes") == 15
            and s.get("reason") == "past_slot"
            for s in res_fence2["skipped"]
        ), f"Expected Fence 2 past_slot block, got skipped={res_fence2['skipped']}"

        # Crossing [0, 60) automatically forward-clipped to [30, 60) protecting [0, 30) history
        assert len(res_fence2["applied"]) == 1
        assert res_fence2["applied"][0]["start_minute"] == 30
        assert res_fence2["applied"][0]["duration_minutes"] == 30
        assert res_fence2["applied"][0]["time_label"] == "14:30–15:00"

        segs_14_clipped = await _fetch_hour_segments(db, "char_a", target_date, 14)
        _assert_valid_hour_partition(segs_14_clipped)
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"], s["activity"]) for s in segs_14_clipped] == [
            (0, 30, "home_living", "原午后客厅读书"),
            (30, 30, "cafe_window", "跨刻度整点改去咖啡馆"),
        ]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# T5: FastAPI Routes End-to-End (TestClient)
# ---------------------------------------------------------------------------


def test_t5_api_routes_subslots_split_merge_and_invite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end FastAPI TestClient verification of v6 schedule GET/split/merge/invite contracts."""
    from fastapi.testclient import TestClient

    from app.api import schedule as schedule_api
    from app.main import create_app
    from app.world import schedule_service

    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    fixed_now = datetime(2026, 12, 10, 14, 22, tzinfo=TZ)
    target_date = "2026-12-10"
    monkeypatch.setattr(schedule_api, "get_local_now", lambda _tz=None: fixed_now)
    monkeypatch.setattr(schedule_service, "get_local_now", lambda _tz=None: fixed_now)

    password = "ApiSubSlotsV6Pass!2026"
    settings = Settings(data_dir=tmp_path / "api_v6", admin_password=password)
    app = create_app(settings)

    def _run_loop(client: TestClient, coro_factory: Callable[[], Any]) -> Any:
        portal = getattr(client, "portal", None)
        assert portal is not None
        return portal.call(coro_factory)

    with TestClient(app) as client:
        container = app.state.container

        # Capture real WS broadcasts from both api/schedule.py and ScheduleService
        broadcasts: list[tuple[str, dict[str, Any]]] = []
        orig_broadcast = container.ws_hub.broadcast

        async def _spy_broadcast(event_type: str, payload: dict[str, Any]) -> Any:
            broadcasts.append((event_type, dict(payload)))
            return await orig_broadcast(event_type, payload)

        container.ws_hub.broadcast = _spy_broadcast  # type: ignore[method-assign]

        async def _seed_api_world() -> None:
            now_iso = utc_now_iso()
            async with container.db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO characters (
                      id, name, short_bio, persona_text, default_routine_json,
                      sort_order, enabled, created_at, updated_at
                    )
                    VALUES
                      ('char_a', '林晚', '温和室友', '林晚人设', '{"wake_hour":7,"sleep_hour":23}', 0, 1, ?, ?),
                      ('char_b', '苏禾', '画手室友', '苏禾人设', '{"wake_hour":8,"sleep_hour":23}', 1, 1, ?, ?)
                    """,
                    (now_iso, now_iso, now_iso, now_iso),
                )
                # Both start asleep in bedrooms so current-hour invites prove immediate wakeup + move
                await conn.execute(
                    """
                    INSERT INTO character_states (
                      character_id, room_id, activity_text, activity_basis,
                      sleep_state, input_epoch, mood_updated_at, updated_at
                    )
                    VALUES
                      ('char_a', 'home_char_a_bedroom', '在卧室午睡', 'planned', 'asleep', 1, ?, ?),
                      ('char_b', 'home_char_b_bedroom', '在卧室补觉', 'planned', 'asleep', 1, ?, ?)
                    """,
                    (now_iso, now_iso, now_iso, now_iso),
                )
            # char_a has full 24h schedule; char_b intentionally has NO schedule rows (empty-hour invite branch!)
            await _seed_24h_schedule(
                container.db,
                "char_a",
                target_date,
                overrides={
                    14: ("home_char_a_bedroom", "在卧室午睡", "planned", 0, "daily_gen"),
                    15: ("home_living", "客厅整理画册", "planned", 0, "daily_gen"),
                    16: ("bookstore_reading", "静读区看小说", "planned", 0, "daily_gen"),
                    17: ("park_path", "林荫步道散步", "planned", 0, "daily_gen"),
                },
            )

        _run_loop(client, _seed_api_world)

        # 0. Unauthenticated requests strictly return 401
        assert client.post(
            "/api/schedules/char_a/split-hour",
            json={"date": target_date, "hour": 15, "mode": "split_at", "split_at_minute": 30},
        ).status_code == 401
        assert client.post(
            "/api/schedules/char_a/merge-hour",
            json={"date": target_date, "hour": 15},
        ).status_code == 401
        assert client.post(
            "/api/schedule/invite",
            json={"character_id": "char_a", "date": target_date, "hour": 14},
        ).status_code == 401

        # Authenticate
        login = client.post("/api/auth/login", json={"password": password, "issue_token": True})
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['token']}"}

        # 1. GET /api/schedules & GET /api/schedules/{char_id} expose current_minute & sub-slot fields
        all_resp = client.get(f"/api/schedules?date={target_date}", headers=headers)
        assert all_resp.status_code == 200
        all_body = all_resp.json()
        assert all_body["local_date"] == target_date
        sched_a_from_all = next(s for s in all_body["schedules"] if s["character_id"] == "char_a")
        assert isinstance(sched_a_from_all["current_minute"], int)
        assert 0 <= sched_a_from_all["current_minute"] <= 59

        one_resp = client.get(f"/api/schedules/char_a?date={target_date}", headers=headers)
        assert one_resp.status_code == 200
        one_body = one_resp.json()
        assert isinstance(one_body["current_minute"], int)
        assert 0 <= one_body["current_minute"] <= 59
        slot_14_init = next(s for s in one_body["slots"] if s["hour"] == 14)
        assert slot_14_init["start_minute"] == 0
        assert slot_14_init["duration_minutes"] == 60
        assert slot_14_init["end_minute"] == 60
        assert slot_14_init["time_label"] == "14:00"

        # 2. POST /api/schedules/{char_id}/split-hour (invalid minute 400, split_at, quarters)
        bad_split = client.post(
            "/api/schedules/char_a/split-hour",
            json={"date": target_date, "hour": 15, "mode": "split_at", "split_at_minute": 7},
            headers=headers,
        )
        assert bad_split.status_code == 400
        assert bad_split.json()["error"]["code"] == "ERR_INVALID_SPLIT_MINUTE"

        split_15 = client.post(
            "/api/schedules/char_a/split-hour",
            json={
                "date": target_date,
                "hour": 15,
                "mode": "split_at",
                "split_at_minute": 30,
                "second_room_id": "cafe_window",
                "second_activity": "下半小时去窗边喝拿铁",
            },
            headers=headers,
        )
        assert split_15.status_code == 200
        split_15_slots = split_15.json()["slots"]
        assert [(s["start_minute"], s["duration_minutes"], s["end_minute"], s["time_label"]) for s in split_15_slots] == [
            (0, 30, 30, "15:00–15:30"),
            (30, 30, 60, "15:30–16:00"),
        ]
        assert split_15_slots[0]["room_id"] == "home_living"
        assert split_15_slots[0]["activity"] == "客厅整理画册"
        assert split_15_slots[1]["room_id"] == "cafe_window"
        assert split_15_slots[1]["activity"] == "下半小时去窗边喝拿铁"

        quarters_16 = client.post(
            "/api/schedules/char_a/split-hour",
            json={"date": target_date, "hour": 16, "mode": "quarters"},
            headers=headers,
        )
        assert quarters_16.status_code == 200
        q_slots = quarters_16.json()["slots"]
        assert [(s["start_minute"], s["duration_minutes"], s["end_minute"], s["time_label"]) for s in q_slots] == [
            (0, 15, 15, "16:00–16:15"),
            (15, 15, 30, "16:15–16:30"),
            (30, 15, 45, "16:30–16:45"),
            (45, 15, 60, "16:45–17:00"),
        ]

        # 3. POST /api/schedules/{char_id}/merge-hour preserves chosen keep_slot_id content
        keep_id = int(split_15_slots[1]["id"])
        bad_merge = client.post(
            "/api/schedules/char_a/merge-hour",
            json={"date": target_date, "hour": 15, "keep_slot_id": 999999},
            headers=headers,
        )
        assert bad_merge.status_code == 400

        merge_15 = client.post(
            "/api/schedules/char_a/merge-hour",
            json={"date": target_date, "hour": 15, "keep_slot_id": keep_id},
            headers=headers,
        )
        assert merge_15.status_code == 200
        merged_slot = merge_15.json()["slot"]
        assert merged_slot["start_minute"] == 0
        assert merged_slot["duration_minutes"] == 60
        assert merged_slot["end_minute"] == 60
        assert merged_slot["time_label"] == "15:00"
        assert merged_slot["room_id"] == "cafe_window"
        assert merged_slot["activity"] == "下半小时去窗边喝拿铁"

        # 4a. POST /api/schedule/invite on current hour (14:22) without start_minute -> auto-aligns 14:15-15:00, wakes & moves
        broadcasts.clear()
        inv_cur = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_a",
                "date": target_date,
                "hour": 14,
                "room_id": "cafe_window",
                "activity": "一起在窗边喝下午茶",
            },
            headers=headers,
        )
        assert inv_cur.status_code == 200
        inv_cur_slot = inv_cur.json()["slot"]
        assert inv_cur_slot["start_minute"] == 15
        assert inv_cur_slot["duration_minutes"] == 45
        assert inv_cur_slot["end_minute"] == 60
        assert inv_cur_slot["time_label"] == "14:15–15:00"
        assert inv_cur_slot["locked_by_user"] is True
        assert "user" in inv_cur_slot["companion_with"]

        async def _read_state_and_hour(char_id: str, hr: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            st = await container.db.fetchone(
                "SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id = ?",
                (char_id,),
            )
            segs = await _fetch_hour_segments(container.db, char_id, target_date, hr)
            assert st is not None
            return dict(st), segs

        st_a, segs_a_14 = _run_loop(client, lambda: _read_state_and_hour("char_a", 14))
        assert st_a == {
            "room_id": "cafe_window",
            "activity_text": "一起在窗边喝下午茶",
            "sleep_state": "awake",
        }
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"]) for s in segs_a_14] == [
            (0, 15, "home_char_a_bedroom"),
            (15, 45, "cafe_window"),
        ]
        assert any(et == "schedule.updated" and p["source"] == "manual" for et, p in broadcasts)
        assert any(
            et == "character.moved"
            and p["character_id"] == "char_a"
            and p["from_room_id"] == "home_char_a_bedroom"
            and p["to_room_id"] == "cafe_window"
            for et, p in broadcasts
        )
        assert any(et == "character.woke_up" and p["character_id"] == "char_a" for et, p in broadcasts)

        # 4b. POST /api/schedule/invite by exact slot_id (only targets that sub-slot)
        split_17 = client.post(
            "/api/schedules/char_a/split-hour",
            json={"date": target_date, "hour": 17, "mode": "split_at", "split_at_minute": 30},
            headers=headers,
        )
        assert split_17.status_code == 200
        slot_17_second_id = int(split_17.json()["slots"][1]["id"])
        inv_by_id = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_a",
                "date": target_date,
                "hour": 17,
                "slot_id": slot_17_second_id,
                "room_id": "bookstore_terrace",
                "activity": "露台一起看晚霞",
            },
            headers=headers,
        )
        assert inv_by_id.status_code == 200
        assert inv_by_id.json()["slot"]["id"] == slot_17_second_id
        assert inv_by_id.json()["slot"]["time_label"] == "17:30–18:00"
        assert inv_by_id.json()["slot"]["locked_by_user"] is True
        assert "user" in inv_by_id.json()["slot"]["companion_with"]

        _, segs_a_17 = _run_loop(client, lambda: _read_state_and_hour("char_a", 17))
        assert int(segs_a_17[0]["locked_by_user"]) == 0 and segs_a_17[0]["room_id"] == "park_path"
        assert int(segs_a_17[1]["locked_by_user"]) == 1 and segs_a_17[1]["room_id"] == "bookstore_terrace"

        # 4c. Past sub-slot at 14:22 (14:00-14:15 ended at 15 <= 22) MUST return 400
        past_slot_id = int(segs_a_14[0]["id"])
        inv_past_id = client.post(
            "/api/schedule/invite",
            json={"character_id": "char_a", "date": target_date, "hour": 14, "slot_id": past_slot_id},
            headers=headers,
        )
        assert inv_past_id.status_code == 400
        assert inv_past_id.json()["error"]["code"] == "ERR_PAST_SCHEDULE_SLOT"

        inv_past_min = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_a",
                "date": target_date,
                "hour": 14,
                "start_minute": 0,
                "duration_minutes": 15,
            },
            headers=headers,
        )
        assert inv_past_min.status_code == 400
        assert inv_past_min.json()["error"]["code"] == "ERR_PAST_SCHEDULE_SLOT"

        # 4d. Empty (ungenerated) current hour invite branch syncs sleep_state & broadcasts character.moved
        broadcasts.clear()
        inv_empty = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_b",
                "date": target_date,
                "hour": 14,
                "room_id": "park_lake",
                "activity": "湖边散步吹风",
            },
            headers=headers,
        )
        assert inv_empty.status_code == 200
        inv_empty_slot = inv_empty.json()["slot"]
        assert inv_empty_slot["start_minute"] == 15
        assert inv_empty_slot["duration_minutes"] == 45
        assert inv_empty_slot["time_label"] == "14:15–15:00"
        assert inv_empty_slot["locked_by_user"] is True
        assert inv_empty_slot["companion_with"] == ["user"]

        st_b, segs_b_14 = _run_loop(client, lambda: _read_state_and_hour("char_b", 14))
        _assert_valid_hour_partition(segs_b_14)
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"], int(s["locked_by_user"])) for s in segs_b_14] == [
            (0, 15, "home_char_b_bedroom", 0),
            (15, 45, "park_lake", 1),
        ]
        assert st_b == {
            "room_id": "park_lake",
            "activity_text": "湖边散步吹风",
            "sleep_state": "awake",
        }
        assert any(
            et == "character.moved"
            and p["character_id"] == "char_b"
            and p["from_room_id"] == "home_char_b_bedroom"
            and p["to_room_id"] == "park_lake"
            for et, p in broadcasts
        )
        assert any(et == "character.woke_up" and p["character_id"] == "char_b" for et, p in broadcasts)
        assert any(et == "schedule.updated" and p["character_id"] == "char_b" for et, p in broadcasts)


# ---------------------------------------------------------------------------
# T6: 60s Minute Sync, Missing-Hour Detection, Prompt Context, Repeat Motifs & Diary
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t6_minute_sync_progression_zero_ws_spam_and_missing_hour_detection(tmp_path: Path) -> None:
    """Verify run_minute_sync_tick progression, steady-state 0 WS spam, and 23h/26-row missing-hour detection."""
    settings, db, ws_hub = await _setup_base_db(tmp_path)
    try:
        target_date = "2026-12-06"
        await _seed_24h_schedule(db, "char_a", target_date)
        # Split hour 14 of char_a into 3 sub-slots: [0,15), [15,30), [30,60)
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                "DELETE FROM schedule_slots WHERE character_id='char_a' AND local_date=? AND hour=14",
                (target_date,),
            )
            for sm, dm, rid, act in (
                (0, 15, "home_living", "喝热红茶"),
                (15, 15, "cafe_window", "窗边翻画报"),
                (30, 30, "park_lake", "湖边喂鸽子"),
            ):
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', ?, 14, ?, ?, ?, ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                    """,
                    (target_date, sm, dm, rid, act, now_iso),
                )

        # Seed char_b with ONLY 23 distinct hours (0..22, missing hour 23), but split hour 14 into 4 quarters -> 26 rows!
        await _seed_24h_schedule(db, "char_b", target_date, skip_hours={23})
        async with db.write_transaction() as conn:
            await conn.execute(
                "DELETE FROM schedule_slots WHERE character_id='char_b' AND local_date=? AND hour=14",
                (target_date,),
            )
            for sm in (0, 15, 30, 45):
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_b', ?, 14, ?, 15, 'home_char_b_bedroom', '画草图分段', '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                    """,
                    (target_date, sm, now_iso),
                )
        b_row_count = await db.fetchone(
            "SELECT COUNT(*) AS cnt, COUNT(DISTINCT hour) AS distinct_h FROM schedule_slots WHERE character_id='char_b' AND local_date=?",
            (target_date,),
        )
        assert b_row_count is not None
        assert int(b_row_count["cnt"]) == 26 and int(b_row_count["distinct_h"]) == 23

        # [STUB: LLM] Planner used only when heavy run_tick heals missing hour 23 for char_b
        stub_llm = _StubLLM(
            [
                {
                    "town_weather": "初冬晴朗",
                    "daily_outfit": "焦糖色厚针织衫",
                    "slots": _make_24h_planner_slots("home_living", "补齐第24小时"),
                }
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)
        scheduler = BackgroundLifeScheduler(db=db, settings=settings, schedule_service=svc, ws_hub=ws_hub)

        # 1. Minute sync at 14:15: marks earlier hours & 14:00-14:15 completed (no fake receipt), 14:15-14:30 in_progress
        ws_hub.clear()
        sync_1415 = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 6, 14, 15, tzinfo=TZ))
        assert len(stub_llm.calls) == 0, "run_minute_sync_tick must make 0 LLM calls"
        assert sync_1415["completed_past_slots"] >= 15

        segs_a_14 = await _fetch_hour_segments(db, "char_a", target_date, 14)
        assert [(s["start_minute"], s["status"], s["execution_receipt"]) for s in segs_a_14] == [
            (0, "completed", None),
            (15, "in_progress", None),
            (30, "planned", None),
        ]
        st_a = await db.fetchone("SELECT room_id, activity_text FROM character_states WHERE character_id='char_a'")
        assert st_a is not None and st_a["room_id"] == "cafe_window" and st_a["activity_text"] == "窗边翻画报"
        assert any(
            et == "character.moved" and p["character_id"] == "char_a" and p["to_room_id"] == "cafe_window"
            for et, p in ws_hub.events
        )
        assert any(
            et == "schedule.updated" and p["character_id"] == "char_a" and p["source"] == "minute_sync"
            for et, p in ws_hub.events
        )

        # 2. Steady-state re-run at 14:20 -> strictly 0 WS broadcasts (zero spam!)
        ws_hub.clear()
        sync_1420 = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 6, 14, 20, tzinfo=TZ))
        assert sync_1420["changed_count"] == 0
        assert sync_1420["moved_characters"] == []
        assert sync_1420["schedule_updates"] == []
        assert ws_hub.events == []

        # 3. Heavy run_tick detects missing 24th hour for char_b despite 26 total rows!
        tick_res = await scheduler.run_tick(now=datetime(2026, 12, 6, 14, 25, tzinfo=TZ))
        assert "char_b" in tick_res["generated_schedules"]
        assert "char_a" not in tick_res["generated_schedules"]
        b_hours = {
            int(r["hour"])
            for r in await db.fetchall(
                "SELECT DISTINCT hour FROM schedule_slots WHERE character_id='char_b' AND local_date=?",
                (target_date,),
            )
        }
        assert b_hours == set(range(24))
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t6_prompt_context_repeat_motifs_and_diary_subslots(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify prompt multi-sub-slot rendering, non-inflated repeat motifs, and ordered 32-line diary sampling."""
    settings, db, ws_hub = await _setup_base_db(tmp_path)
    try:
        target_date = "2026-12-06"
        svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub)

        # --- 1. build_prompt_schedule_context: multi sub-slots in same hour without collision ---
        await _seed_24h_schedule(db, "char_a", target_date)
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                "DELETE FROM schedule_slots WHERE character_id='char_a' AND local_date=? AND hour IN (14, 15)",
                (target_date,),
            )
            # Hour 14 has [0, 15) and [15, 60) -> exact 14:15–15:00 label; Hour 15 has [0, 30) and [30, 60)
            for hr, sm, dm, rid, act in (
                (14, 0, 15, "home_living", "客厅泡乌龙茶"),
                (14, 15, 45, "cafe_window", "窗边读诗集"),
                (15, 0, 30, "bookstore_reading", "静读区挑画册"),
                (15, 30, 30, "park_lake", "湖边看日落"),
            ):
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', ?, ?, ?, ?, ?, ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                    """,
                    (target_date, hr, sm, dm, rid, act, now_iso),
                )

        assert format_slot_time_label(14, 15, 45) == "14:15–15:00"
        assert format_slot_time_label(23, 45, 15) == "23:45–24:00"

        ctx = await svc.build_prompt_schedule_context(
            "char_a",
            "今天天气真不错",
            now=datetime(2026, 12, 6, 14, 20, tzinfo=TZ),
        )
        live_txt = ctx["live_schedule_text"]
        assert "14:15–15:00" in live_txt and "窗边读诗集" in live_txt
        assert "15:00–15:30" in live_txt and "静读区挑画册" in live_txt
        assert "15:30–16:00" in live_txt and "湖边看日落" in live_txt
        assert "\n\n" not in live_txt

        # Asking earlier-today timeline exposes completed/past sub-slot 14:00–14:15
        ctx_tl = await svc.build_prompt_schedule_context(
            "char_a",
            "你刚才在干嘛呀？",
            now=datetime(2026, 12, 6, 14, 20, tzinfo=TZ),
        )
        assert "14:00–14:15" in ctx_tl["on_demand_timeline_text"]
        assert "客厅泡乌龙茶" in ctx_tl["on_demand_timeline_text"]

        # --- 2. extract_recent_repeat_motifs: 4 quarters in ONE hour must NOT inflate motif count ---
        async with db.write_transaction() as conn:
            for sm in (0, 15, 30, 45):
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_b', '2026-12-05', 14, ?, 15, 'cafe_window',
                            '点一杯抹茶拿铁配草莓蛋糕', '靠窗品尝抹茶拿铁', '[]',
                            'planned', NULL, 'daily_gen', 0, ?)
                    """,
                    (sm, now_iso),
                )

        motifs_single_hour = await extract_recent_repeat_motifs(db, "char_b", "2026-12-06", days=3)
        assert motifs_single_hour == [], f"4 split quarters in 1 hour inflated motif counts: {motifs_single_hour}"

        # Reverse positive control: adding a 2nd distinct hour triggers repeat motif detection
        await db.execute_write(
            """
            INSERT INTO schedule_slots (
              character_id, local_date, hour, start_minute, duration_minutes,
              room_id, activity, detail_note, companion_with_json,
              status, execution_receipt, source, locked_by_user, updated_at
            )
            VALUES ('char_b', '2026-12-04', 15, 0, 60, 'cafe_window',
                    '点一杯抹茶拿铁配草莓蛋糕', '', '[]',
                    'planned', NULL, 'daily_gen', 0, ?)
            """,
            (now_iso,),
        )
        motifs_two_hours = await extract_recent_repeat_motifs(db, "char_b", "2026-12-06", days=3)
        assert any("抹茶" in m or "拿铁" in m for m in motifs_two_hours), f"Expected repeat motif, got {motifs_two_hours}"

        # --- 3. backstage_service diary: ordered by (hour, start_minute), 14:15-15:00 label, 32-line sampling keeps evening ---
        diary_date = "2026-12-07"
        async with db.write_transaction() as conn:
            # Hours 0..7 full-hour (8 rows)
            for h in range(0, 8):
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, source, status, locked_by_user, updated_at
                    )
                    VALUES ('char_a', ?, ?, 0, 60, 'home_char_a_bedroom', ?, 'daily_gen', 'planned', 0, ?)
                    """,
                    (diary_date, h, f"清晨作息_{h:02d}", now_iso),
                )
            # Hours 8..13 each split into 4 quarters (24 rows -> pushes total > 32!)
            for h in range(8, 14):
                for sm in (0, 15, 30, 45):
                    await conn.execute(
                        """
                        INSERT INTO schedule_slots (
                          character_id, local_date, hour, start_minute, duration_minutes,
                          room_id, activity, source, status, locked_by_user, updated_at
                        )
                        VALUES ('char_a', ?, ?, ?, 15, 'home_living', ?, 'daily_gen', 'planned', 0, ?)
                        """,
                        (diary_date, h, sm, f"上午细分活动_{h:02d}_{sm:02d}", now_iso),
                    )
            # Hour 14: insert [15, 45) BEFORE [0, 15) deliberately to verify SQL ORDER BY (hour, start_minute)!
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, source, status, locked_by_user, updated_at
                )
                VALUES
                  ('char_a', ?, 14, 15, 45, 'cafe_window', '午后窗边手冲约定', 'user_interaction', 'modified', 0, ?),
                  ('char_a', ?, 14, 0, 15, 'home_living', '出发前整理小包', 'user_interaction', 'modified', 0, ?)
                """,
                (diary_date, now_iso, diary_date, now_iso),
            )
            # Hours 15..23 (9 rows, with hour 21 modified priority + hour 23 regular evening end-of-day)
            for h in range(15, 24):
                src = "user_interaction" if h == 21 else "daily_gen"
                st = "modified" if h == 21 else "planned"
                act = "晚间露台观星约定" if h == 21 else ("深夜睡前阅读收尾" if h == 23 else f"午晚常规_{h:02d}")
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, source, status, locked_by_user, updated_at
                    )
                    VALUES ('char_a', ?, ?, 0, 60, 'home_living', ?, ?, ?, 0, ?)
                    """,
                    (diary_date, h, act, src, st, now_iso),
                )

        # [STUB: LLM] Diary generator returns a valid truthful short diary so we inspect the real ledger prompt
        diary_stub = _StubLLM(["今晚静静回想这一天，虽然日程里原本打算了不少事，但安安静静待在家里也很舒心，晚安。"])
        backstage = BackstageService(db=db, settings=settings, llm_client=diary_stub, ws_hub=ws_hub)

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.backstage_service"):
            now_utc = datetime(2026, 12, 7, 22, 30, tzinfo=TZ).astimezone(timezone.utc)
            evidence = await backstage._collect_diary_evidence("char_a", diary_date, TZ, now_utc)

        planned_lines = evidence["planned_only_lines"]
        assert len(planned_lines) == DIARY_PLANNED_LINES_LIMIT == 32
        assert any("Diary planned_only_lines truncated" in r.message for r in caplog.records)

        # Verify strict chronological (hour, start_minute) ordering across all 32 selected lines
        time_re = re.compile(r"\] (\d{2}):(\d{2})")
        extracted_times = []
        for line in planned_lines:
            m = time_re.search(line)
            assert m is not None, f"Missing time prefix in diary line: {line}"
            extracted_times.append((int(m.group(1)), int(m.group(2))))
        assert extracted_times == sorted(extracted_times), f"Diary lines out of chronological order: {extracted_times}"

        # Verify hour 14 sub-slots ordered 14:00-14:15 before 14:15-15:00 despite reversed insertion order
        idx_1400 = next(i for i, l in enumerate(planned_lines) if "14:00–14:15" in l and "出发前整理小包" in l)
        idx_1415 = next(i for i, l in enumerate(planned_lines) if "14:15–15:00" in l and "午后窗边手冲约定" in l)
        assert idx_1400 < idx_1415

        # Verify evening plans (21:00 priority + 23:00 tail) are preserved and NOT truncated!
        assert any("21:00" in l and "晚间露台观星约定" in l for l in planned_lines)
        assert any("23:00" in l and "深夜睡前阅读收尾" in l for l in planned_lines)

        # Also run full generate_daily_diary end-to-end and verify LLM prompt receives 14:15–15:00 & evening plan
        diary_res = await backstage.generate_daily_diary(
            "char_a",
            local_date=diary_date,
            now=datetime(2026, 12, 7, 22, 30, tzinfo=TZ),
        )
        assert diary_res["created"] is True
        assert len(diary_stub.calls) == 1
        sent_ledger = diary_stub.calls[0]["messages"][-1]["content"]
        assert "14:15–15:00" in sent_ledger
        assert "晚间露台观星约定" in sent_ledger
        assert "深夜睡前阅读收尾" in sent_ledger
    finally:
        await db.close()
