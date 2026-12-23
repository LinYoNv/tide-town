"""Unit and end-to-end tests for native 15-minute sub-slot support in daily 24h schedule generation.

All SQLite persistence, migrations, 15-minute grid normalization, payload parsing, A-4 guardrails,
revision auditing, character state sync, and BackgroundLifeScheduler minute progression run for real.
Only external LLM completions use explicit ``[STUB: LLM]``.

Coverage:
1. Pure 15-minute grid helpers (``_iter_hour_slot_segments``, ``_normalize_planner_hour_segments``,
   ``_build_default_24h_slots``):
   - Lossless preservation of all valid 15-minute partitions (3x, 2x, 4x, ``end_minute``, unordered starts).
   - Auto-repair matrix for malformed minute arithmetic (non-15 multiples, sum < 60, sum > 60,
     overlap, gap, >4 truncation with info log, missing minute fields for 2/3/4 segments,
     empty list fallback, single sub-hour stretch).
   - Adjacent identical fingerprint coalescing (while preserving non-adjacent A-B-A segments).
   - Sub-segment excluded private/basement room interception and invalid room_id fallback.
2. ``_parse_planner_payload``:
   - All 3 valid JSON shapes (traditional whole-hour, nested ``segments``, flat multi-row sub-hour).
   - Legacy duplicate full-hour overwrite semantics vs flat sub-hour collection.
3. ``_evaluate_schedule_guard``:
   - 15-minute brief bathroom/living-room co-occupancy (including 2 simultaneous peers at the same
     15-minute slice) does NOT count toward ``same_room_hours``.
   - Staggered same-hour bathroom usage (08:00-08:15 vs 08:30-08:45) does NOT count.
   - Cumulative >= 30m overlap (contiguous or disjoint 15m slices) counts toward ``same_room_hours``.
   - Fallback path without ``peer_segments_by_hour`` still enforces >= 30m threshold and supports
     legacy ``dict[int, dict]`` entries.
   - Any 15-minute segment in ``user_bedroom_id`` immediately counts toward ``wrong_my_bedroom_hours``.
4. End-to-end ``generate_daily_schedule`` + ``BackgroundLifeScheduler.run_minute_sync_tick``:
   - Full 24h schedule with 3-segment morning wake transition (08:00-08:15 drowsy / 08:15-08:30 bath
     awake / 08:30-09:00 living awake), late-night 15m water trip, and 45m hot bath: DB partition
     invariants, manifest counters, Scheme A prompt instructions, and sub-hour peer_text formatting.
   - ``force_unlocked=True`` regeneration at 08:20 immediately syncs ``character_states`` to the
     08:15-08:30 bathroom segment (``awake``), writes full ``segments`` into
     ``schedule_revisions.after_json``, preserves past hours 0..7, and skips ``locked_by_user=1``.
   - ``BackgroundLifeScheduler.run_minute_sync_tick`` at 08:05 -> 08:20 -> 08:35 transitions room
     and ``sleep_state`` (``drowsy`` -> ``awake``) cleanly on 15-minute boundaries.
   - A-4 duplicate household kitchen cooking guard formats sub-hour conflict times as ``HH:MM``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pytest

from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.world.background_life import BackgroundLifeScheduler
from app.world.schedule_service import (
    ScheduleService,
    VALID_DURATION_MINUTES,
    VALID_START_MINUTES,
    _assert_valid_hour_partition,
    _build_default_24h_slots,
    _evaluate_schedule_guard,
    _iter_hour_slot_segments,
    _normalize_planner_hour_segments,
)

TZ = ZoneInfo("Asia/Shanghai")


def _sample_valid_rooms() -> dict[str, dict[str, Any]]:
    return {
        "home_living": {
            "id": "home_living",
            "room_id": "home_living",
            "place_id": "home",
            "place_name": "主角的家",
            "floor_id": "1f",
            "room_name": "客厅",
            "category": "residential",
            "room_role": "living",
            "auto_schedule_excluded": False,
        },
        "home_kitchen": {
            "id": "home_kitchen",
            "room_id": "home_kitchen",
            "place_id": "home",
            "place_name": "主角的家",
            "floor_id": "1f",
            "room_name": "厨房",
            "category": "residential",
            "room_role": "kitchen",
            "auto_schedule_excluded": False,
        },
        "home_bath": {
            "id": "home_bath",
            "room_id": "home_bath",
            "place_id": "home",
            "place_name": "主角的家",
            "floor_id": "1f",
            "room_name": "浴室",
            "category": "residential",
            "room_role": "bath",
            "auto_schedule_excluded": False,
        },
        "home_my_bedroom": {
            "id": "home_my_bedroom",
            "room_id": "home_my_bedroom",
            "place_id": "home",
            "place_name": "主角的家",
            "floor_id": "2f",
            "room_name": "我的卧室",
            "category": "residential",
            "room_role": "user_bedroom",
            "auto_schedule_excluded": False,
        },
        "home_char_a_bedroom": {
            "id": "home_char_a_bedroom",
            "room_id": "home_char_a_bedroom",
            "place_id": "home",
            "place_name": "主角的家",
            "floor_id": "2f",
            "room_name": "林晚的卧室",
            "category": "residential",
            "room_role": "char_bedroom",
            "auto_schedule_excluded": False,
        },
        "home_char_b_bedroom": {
            "id": "home_char_b_bedroom",
            "room_id": "home_char_b_bedroom",
            "place_id": "home",
            "place_name": "主角的家",
            "floor_id": "2f",
            "room_name": "白桃的卧室",
            "category": "residential",
            "room_role": "char_bedroom",
            "auto_schedule_excluded": False,
        },
        "home_secret_basement": {
            "id": "home_secret_basement",
            "room_id": "home_secret_basement",
            "place_id": "home",
            "place_name": "主角的家",
            "floor_id": "b1",
            "room_name": "地下室",
            "category": "residential",
            "room_role": "private_excluded",
            "auto_schedule_excluded": True,
        },
        "cafe_window": {
            "id": "cafe_window",
            "room_id": "cafe_window",
            "place_id": "cafe",
            "place_name": "海风咖啡馆",
            "floor_id": "1f",
            "room_name": "窗边座",
            "category": "commercial",
            "room_role": "public",
            "auto_schedule_excluded": False,
        },
        "park_lake": {
            "id": "park_lake",
            "room_id": "park_lake",
            "place_id": "park",
            "place_name": "潮汐公园",
            "floor_id": "1f",
            "room_name": "湖畔步道",
            "category": "outdoor",
            "room_role": "public",
            "auto_schedule_excluded": False,
        },
    }


def _default_slot(hour: int, room_id: str = "home_living", activity: str = "默认日常活动") -> dict[str, Any]:
    return {
        "hour": hour,
        "start_minute": 0,
        "duration_minutes": 60,
        "room_id": room_id,
        "activity": activity,
        "detail_note": "",
        "companion_with": [],
    }


class _StubLLM:
    """[STUB: LLM] Scripted LLM double recording calls and manifests."""

    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def complete(self, **kwargs: Any) -> LLMResult:
        record = {
            "seq": len(self.calls) + 1,
            "purpose": kwargs.get("purpose"),
            "character_id": kwargs.get("character_id"),
            "system_prompt": kwargs.get("system_prompt", ""),
            "messages": list(kwargs.get("messages") or []),
            "manifest": dict(kwargs["manifest"]) if isinstance(kwargs.get("manifest"), dict) else None,
            "raw_manifest": kwargs.get("manifest"),
        }
        self.calls.append(record)
        out = self._handler(record)
        if asyncio.iscoroutine(out):
            out = await out
        if isinstance(out, Exception):
            raise out
        content = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_subslot_stub_{record['seq']}",
            provider_id="stub_prov",
            model_id="stub-planner",
        )


async def _init_test_db(tmp_path: Path, name: str = "subslot_data") -> tuple[Settings, Database]:
    settings = Settings(data_dir=tmp_path / name, admin_password="SubslotTestPass!1")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    await db.set_config("system_timezone", "Asia/Shanghai")
    await db.set_config("user_room_id", "home_my_bedroom")

    now_iso = utc_now_iso()
    try:
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, aliases_json, short_bio, persona_text, default_routine_json,
                  tts_provider, tts_voice_id, tts_config_json, sort_order, enabled, created_at, updated_at
                )
                VALUES
                  (
                    'char_a', '林晚', '[]', '作息规律的插画师室友',
                    '<Role_Profile>林晚温柔细腻，喜欢在清晨赖床十来分钟再洗漱，晚上爱泡热水澡放松。</Role_Profile>',
                    '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom","favorite_rooms":["bookstore_reading","home_living"]}',
                    'fish_audio', 'v_a', '{}', 0, 1, ?, ?
                  ),
                  (
                    'char_b', '白桃', '[]', '活力满满的烘焙学徒室友',
                    '<Role_Profile>白桃元气爱笑，喜欢早起喝温水并去咖啡馆寻找甜点灵感。</Role_Profile>',
                    '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom","favorite_rooms":["cafe_window","park_lake"]}',
                    'fish_audio', 'v_b', '{}', 1, 1, ?, ?
                  )
                """,
                (now_iso, now_iso, now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO character_states (
                  character_id, room_id, activity_text, activity_basis,
                  energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
                  mood_updated_at, sleep_state, busy_until, conditions_json,
                  input_epoch, updated_at
                )
                VALUES
                  ('char_a', 'home_char_a_bedroom', '在卧室熟睡', 'planned', 80, 6.0, 6.0, 6.0, 6.0, ?, 'asleep', NULL, '[]', 0, ?),
                  ('char_b', 'home_char_b_bedroom', '在卧室熟睡', 'planned', 80, 6.0, 6.0, 6.0, 6.0, ?, 'asleep', NULL, '[]', 0, ?)
                """,
                (now_iso, now_iso, now_iso, now_iso),
            )
    except Exception:
        await db.close()
        raise

    return settings, db


def _build_realistic_subslot_payload(
    *,
    bedroom_id: str = "home_char_a_bedroom",
    day_room_id: str = "bookstore_reading",
) -> dict[str, Any]:
    """Build a realistic 24h Scheme A payload with 3 transitioned hours + 21 whole hours."""
    slots: list[dict[str, Any]] = []
    for h in range(24):
        if h == 2:
            slots.append(
                {
                    "hour": 2,
                    "segments": [
                        {
                            "start_minute": 0,
                            "duration_minutes": 45,
                            "room_id": bedroom_id,
                            "activity": "在卧室熟睡",
                            "detail_note": "盖好被子睡得很沉",
                            "companion_with": [],
                        },
                        {
                            "start_minute": 45,
                            "duration_minutes": 15,
                            "room_id": "home_kitchen",
                            "activity": "凌晨起来去厨房倒杯温水喝",
                            "detail_note": "轻手轻脚解解渴",
                            "companion_with": [],
                        },
                    ],
                }
            )
        elif h == 8:
            slots.append(
                {
                    "hour": 8,
                    "segments": [
                        {
                            "start_minute": 0,
                            "duration_minutes": 15,
                            "room_id": bedroom_id,
                            "activity": "在卧室赖床醒神",
                            "detail_note": "裹着被子半梦半醒缓缓神",
                            "companion_with": [],
                        },
                        {
                            "start_minute": 15,
                            "duration_minutes": 15,
                            "room_id": "home_bath",
                            "activity": "在浴室刷牙洗漱换装",
                            "detail_note": "冷水拍拍脸清醒下来",
                            "companion_with": [],
                        },
                        {
                            "start_minute": 30,
                            "duration_minutes": 30,
                            "room_id": "home_living",
                            "activity": "在客厅喝温水看手机消息",
                            "detail_note": "顺手看看今日天气和待办",
                            "companion_with": [],
                        },
                    ],
                }
            )
        elif h == 21:
            slots.append(
                {
                    "hour": 21,
                    "segments": [
                        {
                            "start_minute": 0,
                            "duration_minutes": 45,
                            "room_id": "home_bath",
                            "activity": "在浴室放满热水舒舒服服泡热水澡",
                            "detail_note": "点上香薰蜡烛卸下一天疲惫",
                            "companion_with": [],
                        },
                        {
                            "start_minute": 45,
                            "duration_minutes": 15,
                            "room_id": bedroom_id,
                            "activity": "回卧室吹头发护肤准备睡前放松",
                            "detail_note": "换上柔软家居睡衣",
                            "companion_with": [],
                        },
                    ],
                }
            )
        elif h < 8 or h >= 23:
            slots.append(
                {
                    "hour": h,
                    "room_id": bedroom_id,
                    "activity": "在卧室熟睡",
                    "detail_note": "",
                    "companion_with": [],
                }
            )
        elif h == 22:
            slots.append(
                {
                    "hour": h,
                    "room_id": bedroom_id,
                    "activity": "在卧室看会儿闲书听轻音乐准备睡",
                    "detail_note": "",
                    "companion_with": [],
                }
            )
        else:
            slots.append(
                {
                    "hour": h,
                    "room_id": day_room_id,
                    "activity": f"安静画草图与翻阅画册_{h:02d}",
                    "detail_note": "",
                    "companion_with": [],
                }
            )
    return {
        "town_weather": "冬日微晴",
        "daily_outfit": "燕麦色高领针织衫配深灰百褶长裙与短靴",
        "slots": slots,
    }


# ---------------------------------------------------------------------------
# 1. Pure Helpers: _iter_hour_slot_segments, _build_default_24h_slots & Normalizer
# ---------------------------------------------------------------------------


def test_iter_hour_slot_segments_unifies_all_shapes() -> None:
    s1 = {"room_id": "home_bath", "activity": "洗漱"}
    s2 = {"room_id": "home_living", "activity": "喝水"}
    assert _iter_hour_slot_segments([s1, s2]) == [s1, s2]
    assert _iter_hour_slot_segments({"hour": 8, "segments": [s1, s2]}) == [s1, s2]
    assert _iter_hour_slot_segments(s1) == [s1]
    assert _iter_hour_slot_segments({"hour": 8, "segments": []}) == []
    assert _iter_hour_slot_segments(None) == []
    assert _iter_hour_slot_segments("invalid") == []


def test_build_default_24h_slots_carries_start_and_duration_minutes() -> None:
    rooms = _sample_valid_rooms()
    slots = _build_default_24h_slots(
        {"id": "char_a", "name": "林晚", "sort_order": 0},
        rooms,
        {
            "wake_hour": 8,
            "sleep_hour": 23,
            "bedroom_room_id": "home_char_a_bedroom",
            "slots": {"10": {"room_id": "cafe_window", "activity": "手冲咖啡"}},
        },
        char_idx=0,
        bedroom_id_override="home_char_a_bedroom",
    )
    assert set(slots.keys()) == set(range(24))
    for h in range(24):
        assert slots[h]["start_minute"] == 0
        assert slots[h]["duration_minutes"] == 60
    assert slots[10]["room_id"] == "cafe_window"


@pytest.mark.parametrize(
    "spec,expected_pairs",
    [
        ([(0, 15), (15, 15), (30, 30)], [(0, 15), (15, 15), (30, 30)]),
        ([(0, 30), (30, 15), (45, 15)], [(0, 30), (30, 15), (45, 15)]),
        ([(0, 15), (15, 30), (45, 15)], [(0, 15), (15, 30), (45, 15)]),
        ([(0, 45), (45, 15)], [(0, 45), (45, 15)]),
        ([(0, 15), (15, 45)], [(0, 15), (15, 45)]),
        ([(0, 30), (30, 30)], [(0, 30), (30, 30)]),
        ([(0, 15), (15, 15), (30, 15), (45, 15)], [(0, 15), (15, 15), (30, 15), (45, 15)]),
    ],
)
def test_normalize_preserves_valid_15m_partitions_losslessly(
    spec: list[tuple[int, int]],
    expected_pairs: list[tuple[int, int]],
) -> None:
    rooms = _sample_valid_rooms()
    raw = [
        {
            "start_minute": sm,
            "duration_minutes": dm,
            "room_id": ["home_char_a_bedroom", "home_bath", "home_living", "home_kitchen"][idx % 4],
            "activity": f"活动_{idx}",
            "detail_note": "",
            "companion_with": [],
        }
        for idx, (sm, dm) in enumerate(spec)
    ]
    out = _normalize_planner_hour_segments(
        8,
        raw,
        valid_rooms=rooms,
        default_slot=_default_slot(8),
        character_id="char_a",
        target_date="2026-12-23",
    )
    _assert_valid_hour_partition(out)
    assert [(s["start_minute"], s["duration_minutes"]) for s in out] == expected_pairs


def test_normalize_repairs_malformed_minutes_matrix_and_merges_adjacent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rooms = _sample_valid_rooms()
    dflt = _default_slot(8, room_id="home_living", activity="默认活动")

    def _run(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = _normalize_planner_hour_segments(
            8,
            raw,
            valid_rooms=rooms,
            default_slot=dflt,
            character_id="char_a",
            target_date="2026-12-23",
        )
        _assert_valid_hour_partition(out)
        assert sum(s["duration_minutes"] for s in out) == 60
        for s in out:
            assert s["start_minute"] in VALID_START_MINUTES
            assert s["duration_minutes"] in VALID_DURATION_MINUTES
        return out

    # 1. Non-15 multiples: (0,10), (10,20), (30,30) -> (0,15), (15,15), (30,30)
    out = _run(
        [
            {"start_minute": 0, "duration_minutes": 10, "room_id": "home_char_a_bedroom", "activity": "赖床"},
            {"start_minute": 10, "duration_minutes": 20, "room_id": "home_bath", "activity": "洗漱"},
            {"start_minute": 30, "duration_minutes": 30, "room_id": "home_living", "activity": "喝水"},
        ]
    )
    assert [(s["start_minute"], s["duration_minutes"]) for s in out] == [(0, 15), (15, 15), (30, 30)]

    # 2. Sum < 60: (0,20), (20,20) -> (0,30), (30,30)
    out = _run(
        [
            {"start_minute": 0, "duration_minutes": 20, "room_id": "home_bath", "activity": "洗漱"},
            {"start_minute": 20, "duration_minutes": 20, "room_id": "home_living", "activity": "喝水"},
        ]
    )
    assert [(s["start_minute"], s["duration_minutes"]) for s in out] == [(0, 30), (30, 30)]

    # 3. Sum > 60: (0,45), (45,30) -> (0,45), (45,15)
    out = _run(
        [
            {"start_minute": 0, "duration_minutes": 45, "room_id": "home_bath", "activity": "泡澡"},
            {"start_minute": 45, "duration_minutes": 30, "room_id": "home_char_a_bedroom", "activity": "吹发"},
        ]
    )
    assert [(s["start_minute"], s["duration_minutes"]) for s in out] == [(0, 45), (45, 15)]

    # 4. Overlapping segments: (0,40), (20,40) -> clean seamless (0,30), (30,30)
    out = _run(
        [
            {"start_minute": 0, "duration_minutes": 40, "room_id": "home_bath", "activity": "洗漱"},
            {"start_minute": 20, "duration_minutes": 40, "room_id": "home_living", "activity": "喝水"},
        ]
    )
    assert [(s["start_minute"], s["duration_minutes"]) for s in out] == [(0, 30), (30, 30)]

    # 5. Gap between segments: (0,15), (30,30) -> (0,15), (15,45)
    out = _run(
        [
            {"start_minute": 0, "duration_minutes": 15, "room_id": "home_bath", "activity": "洗漱"},
            {"start_minute": 30, "duration_minutes": 30, "room_id": "home_living", "activity": "看书"},
        ]
    )
    assert [(s["start_minute"], s["duration_minutes"]) for s in out] == [(0, 15), (15, 45)]

    # 6. Out-of-order start_minute + end_minute support
    out = _run(
        [
            {"start_minute": 30, "end_minute": 60, "room_id": "home_living", "activity": "喝水"},
            {"start_minute": 0, "end_minute": 15, "room_id": "home_char_a_bedroom", "activity": "赖床"},
            {"start_minute": 15, "end_minute": 30, "room_id": "home_bath", "activity": "洗漱"},
        ]
    )
    assert [(s["start_minute"], s["duration_minutes"], s["activity"]) for s in out] == [
        (0, 15, "赖床"),
        (15, 15, "洗漱"),
        (30, 30, "喝水"),
    ]

    # 7. >4 segments truncated with info log
    with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
        out = _run(
            [
                {"room_id": "home_char_a_bedroom", "activity": "A"},
                {"room_id": "home_bath", "activity": "B"},
                {"room_id": "home_living", "activity": "C"},
                {"room_id": "home_kitchen", "activity": "D"},
                {"room_id": "cafe_window", "activity": "E_should_drop"},
            ]
        )
    assert [(s["start_minute"], s["duration_minutes"], s["activity"]) for s in out] == [
        (0, 15, "A"),
        (15, 15, "B"),
        (30, 15, "C"),
        (45, 15, "D"),
    ]
    assert any("truncated 5 segments to 4" in r.message for r in caplog.records)

    # 8. Missing minute fields for 2 / 3 / 4 items
    out2 = _run([{"room_id": "home_bath", "activity": "A"}, {"room_id": "home_living", "activity": "B"}])
    assert [(s["start_minute"], s["duration_minutes"]) for s in out2] == [(0, 30), (30, 30)]

    out3 = _run(
        [
            {"room_id": "home_char_a_bedroom", "activity": "A"},
            {"room_id": "home_bath", "activity": "B"},
            {"room_id": "home_living", "activity": "C"},
        ]
    )
    assert [(s["start_minute"], s["duration_minutes"]) for s in out3] == [(0, 15), (15, 15), (30, 30)]

    out4 = _run(
        [
            {"room_id": "home_char_a_bedroom", "activity": "A"},
            {"room_id": "home_bath", "activity": "B"},
            {"room_id": "home_living", "activity": "C"},
            {"room_id": "home_kitchen", "activity": "D"},
        ]
    )
    assert [(s["start_minute"], s["duration_minutes"]) for s in out4] == [
        (0, 15),
        (15, 15),
        (30, 15),
        (45, 15),
    ]

    # 9. Empty list -> default full hour; single sub-hour item -> stretched to full hour
    out_empty = _run([])
    assert [(s["start_minute"], s["duration_minutes"], s["room_id"], s["activity"]) for s in out_empty] == [
        (0, 60, "home_living", "默认活动")
    ]
    out_single = _run([{"start_minute": 15, "duration_minutes": 15, "room_id": "home_bath", "activity": "洗漱"}])
    assert [(s["start_minute"], s["duration_minutes"], s["room_id"]) for s in out_single] == [(0, 60, "home_bath")]

    # 10. Adjacent identical fingerprint merging (both full merge and partial merge; A-B-A stays split)
    out_full_merge = _run(
        [
            {"start_minute": 0, "duration_minutes": 15, "room_id": "home_living", "activity": "看书", "detail_note": "小说"},
            {"start_minute": 15, "duration_minutes": 15, "room_id": "home_living", "activity": "看书", "detail_note": "小说"},
            {"start_minute": 30, "duration_minutes": 30, "room_id": "home_living", "activity": "看书", "detail_note": "小说"},
        ]
    )
    assert [(s["start_minute"], s["duration_minutes"], s["activity"]) for s in out_full_merge] == [(0, 60, "看书")]

    out_aba = _run(
        [
            {"start_minute": 0, "duration_minutes": 15, "room_id": "home_living", "activity": "看书"},
            {"start_minute": 15, "duration_minutes": 15, "room_id": "home_kitchen", "activity": "倒水"},
            {"start_minute": 30, "duration_minutes": 30, "room_id": "home_living", "activity": "看书"},
        ]
    )
    assert [(s["start_minute"], s["duration_minutes"], s["room_id"]) for s in out_aba] == [
        (0, 15, "home_living"),
        (15, 15, "home_kitchen"),
        (30, 30, "home_living"),
    ]


def test_normalize_intercepts_excluded_basement_and_invalid_room_in_subsegments(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rooms = _sample_valid_rooms()
    dflt = _default_slot(9, room_id="cafe_window", activity="喝咖啡看书")

    with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
        out = _normalize_planner_hour_segments(
            9,
            [
                {
                    "start_minute": 0,
                    "duration_minutes": 15,
                    "room_id": "home_secret_basement",
                    "activity": "去地下室翻东西",
                },
                {
                    "start_minute": 15,
                    "duration_minutes": 15,
                    "room_id": "nonexistent_room_999",
                    "activity": "",
                },
                {
                    "start_minute": 30,
                    "duration_minutes": 30,
                    "room_id": "park_lake",
                    "activity": "湖边散步",
                },
            ],
            valid_rooms=rooms,
            default_slot=dflt,
            character_id="char_a",
            target_date="2026-12-23",
        )

    _assert_valid_hour_partition(out)
    assert out[0]["room_id"] == "home_living"  # intercepted excluded basement -> safe fallback living
    assert out[0]["activity"] == "去地下室翻东西"
    assert out[1]["room_id"] == "cafe_window"  # invalid room -> default_slot room
    assert out[1]["activity"] == "喝咖啡看书"  # empty activity -> default_slot activity
    assert out[2]["room_id"] == "park_lake"
    assert any("intercepted excluded private/basement room_id='home_secret_basement'" in r.message for r in caplog.records)
    assert any("invalid room_id='nonexistent_room_999'" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# 2. _parse_planner_payload: 3 JSON Shapes + Legacy Duplicate Overwrite
# ---------------------------------------------------------------------------


def test_parse_planner_payload_supports_three_shapes_and_legacy_overwrite() -> None:
    rooms = _sample_valid_rooms()
    defaults = {h: _default_slot(h, room_id="home_living", activity=f"默认_{h:02d}") for h in range(24)}
    svc = ScheduleService(db=None, settings=None, llm_client=None)  # type: ignore[arg-type]

    payload = {
        "town_weather": "晴朗微风",
        "daily_outfit": "米色毛衣配牛仔裤",
        "slots": [
            # Shape 1: traditional whole-hour object (with legacy duplicate overwrite on hour 10)
            {"hour": 10, "room_id": "home_living", "activity": "旧安排会被覆盖"},
            {"hour": 10, "room_id": "cafe_window", "activity": "新安排覆盖旧的"},
            # Shape 2: nested segments object on hour 8
            {
                "hour": 8,
                "segments": [
                    {"start_minute": 0, "duration_minutes": 15, "room_id": "home_char_a_bedroom", "activity": "赖床"},
                    {"start_minute": 15, "duration_minutes": 15, "room_id": "home_bath", "activity": "洗漱"},
                    {"start_minute": 30, "duration_minutes": 30, "room_id": "home_living", "activity": "喝水"},
                ],
            },
            # Shape 3: flat multi-row same-hour sub-hour entries on hour 21
            {"hour": 21, "start_minute": 0, "duration_minutes": 45, "room_id": "home_bath", "activity": "泡热水澡"},
            {"hour": 21, "start_minute": 45, "duration_minutes": 15, "room_id": "home_char_a_bedroom", "activity": "吹发护肤"},
        ],
    }

    parsed, missing, weather, outfit, outfit_item_id = svc._parse_planner_payload(
        json.dumps(payload, ensure_ascii=False),
        valid_rooms=rooms,
        default_slots=defaults,
        character_id="char_a",
        target_date="2026-12-23",
        existing_weather="",
    )

    assert weather == "晴朗微风"
    assert outfit == "米色毛衣配牛仔裤"
    assert outfit_item_id is None
    assert set(parsed.keys()) == set(range(24))
    assert set(missing) == set(range(24)) - {8, 10, 21}

    # Verify every hour satisfies strict [0, 60) partition invariant
    for h in range(24):
        _assert_valid_hour_partition(parsed[h])

    # Shape 1 overwrite preserved
    assert len(parsed[10]) == 1
    assert parsed[10][0]["room_id"] == "cafe_window"
    assert parsed[10][0]["activity"] == "新安排覆盖旧的"
    assert (parsed[10][0]["start_minute"], parsed[10][0]["duration_minutes"]) == (0, 60)

    # Shape 2 nested segments preserved
    assert [(s["start_minute"], s["duration_minutes"], s["room_id"]) for s in parsed[8]] == [
        (0, 15, "home_char_a_bedroom"),
        (15, 15, "home_bath"),
        (30, 30, "home_living"),
    ]

    # Shape 3 flat multi-row sub-hour preserved
    assert [(s["start_minute"], s["duration_minutes"], s["room_id"]) for s in parsed[21]] == [
        (0, 45, "home_bath"),
        (45, 15, "home_char_a_bedroom"),
    ]


# ---------------------------------------------------------------------------
# 3. _evaluate_schedule_guard: 15m Overlap Tolerance & User Bedroom Guard
# ---------------------------------------------------------------------------


def test_evaluate_schedule_guard_quarter_union_staggered_and_user_bedroom() -> None:
    slots: dict[int, list[dict[str, Any]]] = {
        # Hour 8: staggered bathroom (A 08:00-08:15 bath, peer B 08:30-08:45 bath) -> 0m overlap
        8: [
            {"hour": 8, "start_minute": 0, "duration_minutes": 15, "room_id": "home_bath", "activity": "洗漱"},
            {"hour": 8, "start_minute": 15, "duration_minutes": 45, "room_id": "home_char_a_bedroom", "activity": "收拾"},
        ],
        # Hour 9: brief 15m living crossing with TWO peers simultaneously at 09:00-09:15 -> union is 15m (< 30m)
        9: [
            {"hour": 9, "start_minute": 0, "duration_minutes": 15, "room_id": "home_living", "activity": "倒水打招呼"},
            {"hour": 9, "start_minute": 15, "duration_minutes": 45, "room_id": "cafe_window", "activity": "出门写生"},
        ],
        # Hour 10: real 30m overlap (10:30-11:00 living with peer) -> 30m (>= 30m) -> COUNTED
        10: [
            {"hour": 10, "start_minute": 0, "duration_minutes": 30, "room_id": "home_char_a_bedroom", "activity": "画草图"},
            {"hour": 10, "start_minute": 30, "duration_minutes": 30, "room_id": "home_living", "activity": "一起看剧"},
        ],
        # Hour 11: two disjoint 15m overlaps with peers (11:00-11:15 kitchen + 11:45-12:00 living) -> 30m -> COUNTED
        11: [
            {"hour": 11, "start_minute": 0, "duration_minutes": 15, "room_id": "home_kitchen", "activity": "拿水果"},
            {"hour": 11, "start_minute": 15, "duration_minutes": 30, "room_id": "home_char_a_bedroom", "activity": "回房画画"},
            {"hour": 11, "start_minute": 45, "duration_minutes": 15, "room_id": "home_living", "activity": "客厅聊天"},
        ],
        # Hour 12: 15m segment landing in user's bedroom -> IMMEDIATELY flagged in wrong_my_bedroom_hours
        12: [
            {"hour": 12, "start_minute": 0, "duration_minutes": 45, "room_id": "home_living", "activity": "看杂志"},
            {"hour": 12, "start_minute": 45, "duration_minutes": 15, "room_id": "home_my_bedroom", "activity": "进主卧"},
        ],
        # Hour 13: locked hour with both overlap and user bedroom -> skipped
        13: [
            {"hour": 13, "start_minute": 0, "duration_minutes": 60, "room_id": "home_my_bedroom", "activity": "约定聊天"},
        ],
    }

    peer_segments_by_hour: dict[int, list[tuple[int, int, str]]] = {
        8: [(30, 45, "home_bath")],
        9: [(0, 15, "home_living"), (0, 15, "home_living")],  # two peers at the exact same 15m slice
        10: [(30, 60, "home_living")],
        11: [(0, 15, "home_kitchen"), (45, 60, "home_living")],
        13: [(0, 60, "home_my_bedroom")],
    }
    peer_rooms_by_hour = {h: {rid for _, _, rid in segs} for h, segs in peer_segments_by_hour.items()}

    same_hours, wrong_bed_hours = _evaluate_schedule_guard(
        slots,
        peer_rooms_by_hour,
        own_bedroom="home_char_a_bedroom",
        locked_hours={13},
        user_bedroom_id="home_my_bedroom",
        peer_segments_by_hour=peer_segments_by_hour,
    )
    assert same_hours == [10, 11]
    assert wrong_bed_hours == [12]

    # Fallback mode (peer_segments_by_hour=None): still enforces >=30m threshold and supports legacy dict[int, dict]
    same_fallback, wrong_fallback = _evaluate_schedule_guard(
        slots,
        {8: {"home_bath"}, 9: {"home_living"}, 10: {"home_living"}},
        own_bedroom="home_char_a_bedroom",
        locked_hours={13},
        user_bedroom_id="home_my_bedroom",
    )
    assert same_fallback == [10]  # 8 (15m) and 9 (15m) are < 30m; 10 (30m) is >= 30m
    assert wrong_fallback == [12]

    legacy_slots = {
        10: {"hour": 10, "room_id": "home_living", "activity": "看剧"},
        12: {"hour": 12, "room_id": "home_my_bedroom", "activity": "睡觉"},
    }
    same_legacy, wrong_legacy = _evaluate_schedule_guard(
        legacy_slots,
        {10: {"home_living"}},
        own_bedroom="home_char_a_bedroom",
        locked_hours=set(),
        user_bedroom_id="home_my_bedroom",
    )
    assert same_legacy == [10]
    assert wrong_legacy == [12]


# ---------------------------------------------------------------------------
# 4. E2E: generate_daily_schedule, Regen Sync/Revisions/Locks & Minute Progression
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_generate_daily_schedule_subslots_db_invariants_and_peer_rendering(
    tmp_path: Path,
) -> None:
    """[STUB: LLM] End-to-end daily generation with 15m sub-slots, DB validation, manifest & peer formatting."""
    settings, db = await _init_test_db(tmp_path, "e2e_gen_subslots")
    try:
        target_date = "2026-12-23"
        now_dt = datetime(2026, 12, 23, 6, 30, tzinfo=TZ)

        def _handler(call: dict[str, Any]) -> dict[str, Any]:
            if call["character_id"] == "char_a":
                return _build_realistic_subslot_payload(
                    bedroom_id="home_char_a_bedroom",
                    day_room_id="bookstore_reading",
                )
            return _build_realistic_subslot_payload(
                bedroom_id="home_char_b_bedroom",
                day_room_id="cafe_window",
            )

        stub_llm = _StubLLM(_handler)
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)

        sched_a = await svc.generate_daily_schedule("char_a", local_date=target_date, now=now_dt)
        assert sched_a["generated"] is True
        assert sched_a["fallback_used"] is False

        # Verify Scheme A guidance in system_prompt and manifest observability counters
        call_a = stub_llm.calls[0]
        assert "segments" in call_a["system_prompt"]
        assert "start_minute" in call_a["system_prompt"]
        assert "3~6 个过渡/短事小时" in call_a["system_prompt"]
        assert call_a["raw_manifest"]["subslot_hours_count"] == 3
        assert call_a["raw_manifest"]["total_segments_count"] == 28  # 21*1 + 2 + 3 + 2

        # Verify DB rows directly: all 24 hours seamlessly cover [0, 60)
        db_rows = await db.fetchall(
            """
            SELECT * FROM schedule_slots
            WHERE character_id = 'char_a' AND local_date = ?
            ORDER BY hour ASC, start_minute ASC
            """,
            (target_date,),
        )
        assert len(db_rows) == 28
        by_hour: dict[int, list[dict[str, Any]]] = {}
        for r in db_rows:
            rd = dict(r)
            assert rd["status"] == "planned"
            assert rd["execution_receipt"] is None
            assert int(rd["locked_by_user"]) == 0
            by_hour.setdefault(int(rd["hour"]), []).append(rd)

        assert set(by_hour.keys()) == set(range(24))
        for h in range(24):
            _assert_valid_hour_partition(by_hour[h])

        # Verify exact wake-up 3 segments, late-night 15m water trip, and 45m hot bath
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"]) for s in by_hour[8]] == [
            (0, 15, "home_char_a_bedroom"),
            (15, 15, "home_bath"),
            (30, 30, "home_living"),
        ]
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"]) for s in by_hour[2]] == [
            (0, 45, "home_char_a_bedroom"),
            (45, 15, "home_kitchen"),
        ]
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"]) for s in by_hour[21]] == [
            (0, 45, "home_bath"),
            (45, 15, "home_char_a_bedroom"),
        ]

        # Verify get_schedule sleep_state inference across hour 8 segments
        hour8_api = [s for s in sched_a["slots"] if s["hour"] == 8]
        assert [s["sleep_state"] for s in hour8_api] == ["drowsy", "awake", "awake"]

        # Generate char_b to verify peer_text renders sub-hour anchors as HH:MM-HH:MM and whole hours as HH:00
        # Seed a single public sub-hour peer anchor by inspecting char_b's prompt after char_a is persisted
        sched_b = await svc.generate_daily_schedule("char_b", local_date=target_date, now=now_dt)
        assert sched_b["generated"] is True
        user_prompt_b = stub_llm.calls[1]["messages"][0]["content"]
        # At least one sampled peer line from char_a exists (either HH:00 or HH:MM-HH:MM)
        assert "林晚 预计在" in user_prompt_b
        # Direct verification with only sub-hour peer anchors in DB for a fresh date
        target_date_2 = "2026-12-24"
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES
                  ('char_a', ?, 8, 15, 15, 'home_bath', '刷牙洗漱', '', '[]', 'planned', NULL, 'daily_gen', 0, ?),
                  ('char_a', ?, 14, 0, 60, 'bookstore_reading', '翻阅画册', '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                """,
                (target_date_2, now_iso, target_date_2, now_iso),
            )
        await svc.generate_daily_schedule("char_b", local_date=target_date_2, now=datetime(2026, 12, 24, 6, 30, tzinfo=TZ))
        user_prompt_b2 = stub_llm.calls[-1]["messages"][0]["content"]
        assert "- 08:15-08:30 林晚 预计在" in user_prompt_b2
        assert "- 14:00 林晚 预计在" in user_prompt_b2
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_e2e_force_regen_at_0820_syncs_exact_subslot_writes_revision_segments_and_skips_locked(
    tmp_path: Path,
) -> None:
    """[STUB: LLM] force_unlocked=True at 08:20 syncs 08:15-08:30 bath awake, audits segments, skips locked."""
    settings, db = await _init_test_db(tmp_path, "e2e_regen_0820")
    try:
        target_date = "2026-12-23"
        now_iso = utc_now_iso()
        # Seed existing 24h schedule (hour 8 whole-hour drowsy in bedroom; hour 12 locked by user)
        async with db.write_transaction() as conn:
            for h in range(24):
                if h < 8 or h >= 23:
                    rid, act, locked = "home_char_a_bedroom", "在卧室熟睡", 0
                elif h == 8:
                    rid, act, locked = "home_char_a_bedroom", "在卧室赖床不起", 0
                elif h == 12:
                    rid, act, locked = "cafe_window", "和用户约好喝下午茶", 1
                else:
                    rid, act, locked = "home_living", f"旧日常_{h:02d}", 0
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES (?, ?, ?, 0, 60, ?, ?, '', '[]', 'planned', NULL, 'daily_gen', ?, ?)
                    """,
                    ("char_a", target_date, h, rid, act, locked, now_iso),
                )

        stub_llm = _StubLLM(
            lambda _call: _build_realistic_subslot_payload(
                bedroom_id="home_char_a_bedroom",
                day_room_id="bookstore_reading",
            )
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)

        regen_dt = datetime(2026, 12, 23, 8, 20, tzinfo=TZ)
        sched = await svc.generate_daily_schedule(
            "char_a",
            local_date=target_date,
            force_unlocked=True,
            now=regen_dt,
        )

        # 1. Past hours 0..7 preserved, locked hour 12 skipped
        assert sched["skipped_past_hours"] == list(range(8))
        assert sched["skipped_locked_hours"] == [12]

        # 2. character_states immediately synced to 08:15-08:30 bathroom awake (NOT 08:00-08:15 bedroom drowsy!)
        state_row = await db.fetchone(
            "SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id = 'char_a'"
        )
        assert state_row is not None
        assert state_row["room_id"] == "home_bath"
        assert state_row["activity_text"] == "在浴室刷牙洗漱换装"
        assert state_row["sleep_state"] == "awake"

        # 3. schedule_revisions for hour 8 has complete after_json['segments']
        rev_row = await db.fetchone(
            """
            SELECT before_json, after_json, trigger_type
            FROM schedule_revisions
            WHERE character_id = 'char_a' AND local_date = ? AND hour = 8
            ORDER BY id DESC LIMIT 1
            """,
            (target_date,),
        )
        assert rev_row is not None
        assert rev_row["trigger_type"] == "daily_regen"
        before_obj = json.loads(rev_row["before_json"])
        after_obj = json.loads(rev_row["after_json"])
        assert before_obj["room_id"] == "home_char_a_bedroom"
        assert after_obj["room_id"] == "home_char_a_bedroom"
        assert after_obj["start_minute"] == 0
        assert after_obj["duration_minutes"] == 15
        assert isinstance(after_obj.get("segments"), list)
        assert len(after_obj["segments"]) == 3
        assert [(s["start_minute"], s["duration_minutes"], s["room_id"]) for s in after_obj["segments"]] == [
            (0, 15, "home_char_a_bedroom"),
            (15, 15, "home_bath"),
            (30, 30, "home_living"),
        ]

        # 4. Locked hour 12 untouched in DB and has no revision
        locked_rows = await db.fetchall(
            "SELECT * FROM schedule_slots WHERE character_id = 'char_a' AND local_date = ? AND hour = 12",
            (target_date,),
        )
        assert len(locked_rows) == 1
        assert locked_rows[0]["room_id"] == "cafe_window"
        assert locked_rows[0]["activity"] == "和用户约好喝下午茶"
        assert int(locked_rows[0]["locked_by_user"]) == 1
        rev_12 = await db.fetchone(
            "SELECT id FROM schedule_revisions WHERE character_id = 'char_a' AND local_date = ? AND hour = 12",
            (target_date,),
        )
        assert rev_12 is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_e2e_background_minute_sync_tick_switches_room_and_sleep_state_across_15m_subslots(
    tmp_path: Path,
) -> None:
    """[STUB: LLM] BackgroundLifeScheduler.run_minute_sync_tick progresses 08:05 -> 08:20 -> 08:35 cleanly."""
    settings, db = await _init_test_db(tmp_path, "e2e_minute_sync_subslots")
    try:
        target_date = "2026-12-23"
        stub_llm = _StubLLM(
            lambda call: _build_realistic_subslot_payload(
                bedroom_id="home_char_a_bedroom" if call["character_id"] == "char_a" else "home_char_b_bedroom",
                day_room_id="bookstore_reading" if call["character_id"] == "char_a" else "cafe_window",
            )
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)
        await svc.generate_daily_schedule("char_a", local_date=target_date, now=datetime(2026, 12, 23, 7, 0, tzinfo=TZ))
        await svc.generate_daily_schedule("char_b", local_date=target_date, now=datetime(2026, 12, 23, 7, 0, tzinfo=TZ))

        scheduler = BackgroundLifeScheduler(db=db, settings=settings, schedule_service=svc)

        # 08:05 -> segment 0: bedroom 赖床醒神 (drowsy)
        await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 23, 8, 5, tzinfo=TZ))
        st_0805 = await db.fetchone(
            "SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id = 'char_a'"
        )
        assert st_0805["room_id"] == "home_char_a_bedroom"
        assert "赖床" in st_0805["activity_text"]
        assert st_0805["sleep_state"] == "drowsy"

        # 08:20 -> segment 1: bath 刷牙洗漱换装 (awake)
        await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 23, 8, 20, tzinfo=TZ))
        st_0820 = await db.fetchone(
            "SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id = 'char_a'"
        )
        assert st_0820["room_id"] == "home_bath"
        assert "洗漱" in st_0820["activity_text"]
        assert st_0820["sleep_state"] == "awake"

        # 08:35 -> segment 2: living 喝温水看手机消息 (awake)
        await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 23, 8, 35, tzinfo=TZ))
        st_0835 = await db.fetchone(
            "SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id = 'char_a'"
        )
        assert st_0835["room_id"] == "home_living"
        assert "喝温水" in st_0835["activity_text"]
        assert st_0835["sleep_state"] == "awake"

        # Verify DB slot status progression within hour 8
        h8_rows = await db.fetchall(
            """
            SELECT start_minute, duration_minutes, status
            FROM schedule_slots
            WHERE character_id = 'char_a' AND local_date = ? AND hour = 8
            ORDER BY start_minute ASC
            """,
            (target_date,),
        )
        assert [(int(r["start_minute"]), int(r["duration_minutes"]), str(r["status"])) for r in h8_rows] == [
            (0, 15, "completed"),
            (15, 15, "completed"),
            (30, 30, "in_progress"),
        ]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_e2e_a4_duplicate_cooking_rewrite_formats_subhour_hhmm(tmp_path: Path) -> None:
    """[STUB: LLM] Sub-hour cooking conflict triggers A-4 rewrite prompt with exact HH:MM timestamps."""
    settings, db = await _init_test_db(tmp_path, "e2e_subhour_cook_guard")
    try:
        target_date = "2026-12-23"
        now_iso = utc_now_iso()
        # Seed peer char_b with a sub-hour cooking segment 18:30-19:00
        async with db.write_transaction() as conn:
            for h in range(24):
                if h == 18:
                    await conn.execute(
                        """
                        INSERT INTO schedule_slots (
                          character_id, local_date, hour, start_minute, duration_minutes,
                          room_id, activity, detail_note, companion_with_json,
                          status, execution_receipt, source, locked_by_user, updated_at
                        )
                        VALUES
                          ('char_b', ?, 18, 0, 30, 'home_living', '在客厅歇脚刷手机', '', '[]', 'planned', NULL, 'daily_gen', 0, ?),
                          ('char_b', ?, 18, 30, 30, 'home_kitchen', '下厨炖萝卜排骨汤做晚饭', '顺手焖米饭', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                        """,
                        (target_date, now_iso, target_date, now_iso),
                    )
                else:
                    rid = "home_char_b_bedroom" if (h < 8 or h >= 23) else "cafe_window"
                    act = "在卧室熟睡" if (h < 8 or h >= 23) else f"独立日常_{h:02d}"
                    await conn.execute(
                        """
                        INSERT INTO schedule_slots (
                          character_id, local_date, hour, start_minute, duration_minutes,
                          room_id, activity, detail_note, companion_with_json,
                          status, execution_receipt, source, locked_by_user, updated_at
                        )
                        VALUES ('char_b', ?, ?, 0, 60, ?, ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                        """,
                        (target_date, h, rid, act, now_iso),
                    )

        def _make_char_a_draft(*, duplicate_cook: bool) -> dict[str, Any]:
            base = _build_realistic_subslot_payload(
                bedroom_id="home_char_a_bedroom",
                day_room_id="bookstore_reading",
            )
            for idx, item in enumerate(base["slots"]):
                if item["hour"] == 18:
                    if duplicate_cook:
                        base["slots"][idx] = {
                            "hour": 18,
                            "segments": [
                                {
                                    "start_minute": 0,
                                    "duration_minutes": 15,
                                    "room_id": "home_living",
                                    "activity": "回家换鞋放包",
                                    "detail_note": "",
                                    "companion_with": [],
                                },
                                {
                                    "start_minute": 15,
                                    "duration_minutes": 45,
                                    "room_id": "home_kitchen",
                                    "activity": "自己开火炒菜做晚饭",
                                    "detail_note": "炒两个家常菜",
                                    "companion_with": [],
                                },
                            ],
                        }
                    else:
                        base["slots"][idx] = {
                            "hour": 18,
                            "segments": [
                                {
                                    "start_minute": 0,
                                    "duration_minutes": 30,
                                    "room_id": "home_living",
                                    "activity": "回家换鞋整理画夹",
                                    "detail_note": "",
                                    "companion_with": [],
                                },
                                {
                                    "start_minute": 30,
                                    "duration_minutes": 30,
                                    "room_id": "home_kitchen",
                                    "activity": "帮白桃打下手洗菜摆碗筷",
                                    "detail_note": "一起准备晚饭",
                                    "companion_with": ["char_b"],
                                },
                            ],
                        }
                    break
            return base

        stub_llm = _StubLLM(lambda call: _make_char_a_draft(duplicate_cook=(call["seq"] == 1)))
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)

        sched = await svc.generate_daily_schedule(
            "char_a",
            local_date=target_date,
            now=datetime(2026, 12, 23, 6, 30, tzinfo=TZ),
        )
        assert sched["guard_rewritten"] is True
        assert len(stub_llm.calls) == 2

        rewrite_prompt = stub_llm.calls[1]["messages"][0]["content"]
        assert "18:15" in rewrite_prompt
        assert "18:30" in rewrite_prompt
        assert "重复开火" in rewrite_prompt

        h18_rows = await db.fetchall(
            """
            SELECT start_minute, duration_minutes, room_id, activity
            FROM schedule_slots
            WHERE character_id = 'char_a' AND local_date = ? AND hour = 18
            ORDER BY start_minute ASC
            """,
            (target_date,),
        )
        assert [(int(r["start_minute"]), int(r["duration_minutes"]), str(r["room_id"])) for r in h18_rows] == [
            (0, 30, "home_living"),
            (30, 30, "home_kitchen"),
        ]
        assert "打下手" in h18_rows[1]["activity"]
    finally:
        await db.close()
