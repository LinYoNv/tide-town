"""End-to-end integration tests for household meal-table coordination in ScheduleService.

All SQLite persistence, migrations, household grouping, meal-plan caching, prompt building,
A-4 duplicate cooking guardrails, and coordinated batch orchestration run for real.
Only external LLM completions use explicit ``[STUB: LLM]``.

Covers:
1. 3-member household coordinated generation: 1x household_meal_plan call + DB cache reuse
   (0 extra calls on 2nd run), deterministic date-rotated strict intra-household serialization,
   full peer kitchen/meal prompt injection, original input order preservation, and cross-place
   concurrency with solo residents.
2. A-4 duplicate cooking guard: catches same-meal-window (±1h) independent cooking in home kitchen,
   rewrites to shared eating/leftovers/non-cooking, keeps initial draft if rewrite worsens, and
   respects user-locked kitchen hours.
3. Bathroom encounter preservation: home_bath peer slots stay in peer_public_refs and same-hour
   bathroom co-occupancy NEVER triggers any guard rewrite or restriction.
4. Night-owl schedule respect: >=3h staggered meal cooking (10:00 vs 15:00), light drinks, and
   collaborative helper slots do NOT trigger false cooking conflicts.
5. force_unlocked=True full household regen: first movers ignore later roommates' stale unlocked
   schedules while preserving user-locked (locked_by_user=1) meal slots in both meal-plan anchors
   and peer visibility.
6. Graceful degradation to Scheme A when household_meal_plan LLM errors or times out: serial
   execution, full kitchen visibility, and A-4 duplicate cooking guard remain active.
7. Per-member timeout isolation (0.15s): one hung roommate times out cleanly without blocking
   the remaining roommates in the household.
8. Backwards compatibility: direct single-character generate_daily_schedule makes ZERO extra
   household_meal_plan LLM calls (both when cache is absent and when reading existing cache).
"""

from __future__ import annotations

import asyncio
import json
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
from app.world.household_meal_planner import (
    HOUSEHOLD_MEAL_PLANS_CONFIG_KEY,
    order_household_members_for_date,
)
from app.world.schedule_service import ScheduleService

TZ = ZoneInfo("Asia/Shanghai")


def _make_24h_slots(
    room_fn: Callable[[int], str],
    activity_fn: Callable[[int], str] | None = None,
    detail_fn: Callable[[int], str] | None = None,
) -> list[dict[str, Any]]:
    return [
        {
            "hour": h,
            "room_id": room_fn(h),
            "activity": activity_fn(h) if callable(activity_fn) else f"活动_{h:02d}",
            "detail_note": detail_fn(h) if callable(detail_fn) else "",
            "companion_with": [],
        }
        for h in range(24)
    ]


def _make_schedule_payload(
    *,
    bedroom_id: str,
    day_room_id: str,
    overrides: dict[int, tuple[str, str, str]] | None = None,
    weather: str = "冬日晴冷",
    outfit: str = "米白针织毛衣配格纹半裙",
) -> dict[str, Any]:
    ov = overrides or {}

    def _room(h: int) -> str:
        if h in ov:
            return ov[h][0]
        return bedroom_id if (h < 7 or h >= 23) else day_room_id

    def _act(h: int) -> str:
        if h in ov:
            return ov[h][1]
        return "在卧室熟睡" if (h < 7 or h >= 23) else f"在房间独立日常_{h:02d}"

    def _detail(h: int) -> str:
        if h in ov:
            return ov[h][2]
        return ""

    return {
        "town_weather": weather,
        "daily_outfit": outfit,
        "slots": _make_24h_slots(_room, _act, _detail),
    }


class _DynamicStubLLM:
    """[STUB: LLM] Async callable router recording every prompt, manifest, and concurrency trace."""

    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self._seq = 0

    async def complete(self, **kwargs: Any) -> LLMResult:
        self._seq += 1
        call_record = {
            "seq": self._seq,
            "purpose": kwargs.get("purpose"),
            "character_id": kwargs.get("character_id"),
            "system_prompt": kwargs.get("system_prompt", ""),
            "messages": list(kwargs.get("messages") or []),
            "manifest": dict(kwargs["manifest"]) if isinstance(kwargs.get("manifest"), dict) else None,
            "raw_manifest": kwargs.get("manifest"),
            "params": kwargs.get("params"),
        }
        self.calls.append(call_record)
        out = self._handler(call_record)
        if asyncio.iscoroutine(out):
            out = await out
        if isinstance(out, Exception):
            raise out
        content = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_meal_trace_{call_record['seq']}",
            provider_id="stub_util",
            model_id="stub-fast",
        )


async def _init_household_db(
    tmp_path: Path,
    *,
    include_solo_house: bool = False,
) -> tuple[Settings, Database]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="MealCoordTestPass!1")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    await db.set_config("system_timezone", "Asia/Shanghai")

    now_iso = utc_now_iso()
    try:
        async with db.write_transaction() as conn:
            # Add a 3rd bedroom in 'home' so 3 cohabiting characters each have a distinct dedicated bedroom.
            await conn.execute(
                """
                INSERT INTO rooms (
                  id, place_id, floor_id, name, description, icon, room_role,
                  auto_schedule_excluded, sort_order, enabled, room_x, room_y, created_at
                )
                VALUES (
                  'home_char_c_bedroom', 'home', '2f', '角色C的卧室',
                  '靠露台一侧的温暖卧室，书桌上摆着手工台灯。', 'bed-double', 'char_bedroom',
                  0, 7, 1, 50.0, 50.0, ?
                )
                """,
                (now_iso,),
            )

            # Seed 3 cohabiting characters sharing 'home' (home_kitchen + home_living + home_bath).
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, short_bio, persona_text, default_routine_json,
                  sort_order, enabled, created_at, updated_at
                )
                VALUES
                  (
                    'char_a', '林晚', '擅长煮暖汤甜点的细心室友',
                    '林晚温和细心，喜欢在上午下厨煮红豆汤圆或暖汤，总记得给晚起的室友留一碗热饭。',
                    '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom","favorite_rooms":["home_kitchen","bookstore_reading"]}',
                    0, 1, ?, ?
                  ),
                  (
                    'char_b', '白桃', '爱帮忙备菜的元气烘焙学徒',
                    '白桃性格活泼粘人，喜欢在厨房打下手切菜摆碗筷，下午常去咖啡馆尝甜品。',
                    '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom","favorite_rooms":["cafe_window","home_living"]}',
                    1, 1, ?, ?
                  ),
                  (
                    'char_c', '苏晴', '习惯熬夜画插画的夜猫子室友',
                    '苏晴是典型夜猫子插画师，常画画到凌晨三点，中午或下午才起床，起床后喜欢热留好的饭或自己煮水饺。',
                    '{"wake_hour":13,"sleep_hour":3,"bedroom_room_id":"home_char_c_bedroom","favorite_rooms":["park_lake","home_living"]}',
                    2, 1, ?, ?
                  )
                """,
                (now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
            )

            if include_solo_house:
                await conn.execute(
                    """
                    INSERT INTO town_places (id, world_id, name, category, description, sort_order, enabled, created_at)
                    VALUES ('solo_loft', 'tide_town', '海边阁楼', 'residential', '临海独立小阁楼', 99, 1, ?)
                    """,
                    (now_iso,),
                )
                await conn.execute(
                    """
                    INSERT INTO rooms (
                      id, place_id, floor_id, name, description, icon, room_role,
                      auto_schedule_excluded, sort_order, enabled, room_x, room_y, created_at
                    )
                    VALUES (
                      'solo_loft_bedroom', 'solo_loft', '1f', '阁楼卧室',
                      '独立安静的独居小卧室。', 'bed-double', 'char_bedroom',
                      0, 1, 1, 50.0, 50.0, ?
                    )
                    """,
                    (now_iso,),
                )
                await conn.execute(
                    """
                    INSERT INTO characters (
                      id, name, short_bio, persona_text, default_routine_json,
                      sort_order, enabled, created_at, updated_at
                    )
                    VALUES (
                      'char_solo', '陆明', '独居海边阁楼的自由摄影师',
                      '陆明独居海边阁楼，常独自在公园与咖啡馆之间游走采风。',
                      '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"solo_loft_bedroom"}',
                      3, 1, ?, ?
                    )
                    """,
                    (now_iso, now_iso),
                )
    except Exception:
        await db.close()
        raise

    return settings, db


async def _seed_slots(
    db: Database,
    *,
    character_id: str,
    local_date: str,
    bedroom_id: str,
    default_day_room: str = "park_lake",
    overrides: dict[int, tuple[str, str, str, int]] | None = None,
) -> None:
    """Seed a full 24h schedule into schedule_slots.

    Each override is ``hour -> (room_id, activity, detail_note, locked_by_user)``.
    """
    ov = overrides or {}
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for h in range(24):
            if h in ov:
                rid, act, note, locked = ov[h]
            elif h < 7 or h >= 23:
                rid, act, note, locked = bedroom_id, "在卧室熟睡", "", 0
            else:
                rid, act, note, locked = default_day_room, f"日常活动_{h:02d}", "", 0
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 0, 60, ?, ?, ?, '[]', 'planned', NULL, 'daily_gen', ?, ?)
                """,
                (character_id, local_date, h, rid, act, note, locked, now_iso),
            )


# ---------------------------------------------------------------------------
# 1. 3-Member Coordinated Generation: Meal Plan Card, Cache Reuse & Serial Order
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_coordinated_three_roommates_meal_plan_cache_serial_rotation_and_visibility(
    tmp_path: Path,
) -> None:
    settings, db = await _init_household_db(tmp_path, include_solo_house=True)
    try:
        target_date = "2026-12-22"
        now_dt = datetime(2026, 12, 22, 6, 30, tzinfo=TZ)
        expected_order = order_household_members_for_date(["char_a", "char_b", "char_c"], target_date, "home")
        assert len(expected_order) == 3

        first_cid, second_cid, third_cid = expected_order
        bedrooms = {
            "char_a": "home_char_a_bedroom",
            "char_b": "home_char_b_bedroom",
            "char_c": "home_char_c_bedroom",
            "char_solo": "solo_loft_bedroom",
        }
        day_rooms = {
            "char_a": "bookstore_reading",
            "char_b": "cafe_window",
            "char_c": "park_lake",
            "char_solo": "park_path",
        }

        active_household_in_flight = 0
        max_household_concurrency = 0
        observed_household_order: list[str] = []
        solo_in_llm = asyncio.Event()
        household_in_llm = asyncio.Event()
        solo_overlapped_household = False

        meal_plan_response = {
            "summary": "早午餐轮值主厨煮红豆汤圆，晚饭清炖萝卜排骨汤，夜猫子晚起自由热留饭。",
            "meals": [
                {
                    "meal_type": "breakfast_brunch",
                    "meal_label": "早午餐",
                    "cook_hour": 10,
                    "eat_hour": 11,
                    "menu": "红豆桂花汤圆",
                    "chef_id": first_cid,
                    "helper_ids": [second_cid],
                    "diner_ids": [first_cid, second_cid],
                    "eat_room_id": "home_living",
                    "note": "多煮一碗保温留给午后起床的室友",
                },
                {
                    "meal_type": "dinner",
                    "meal_label": "晚饭",
                    "cook_hour": 18,
                    "eat_hour": 19,
                    "menu": "冬日萝卜排骨汤配米饭",
                    "chef_id": second_cid,
                    "helper_ids": [],
                    "diner_ids": [first_cid, second_cid, third_cid],
                    "eat_room_id": "home_living",
                    "note": "大家晚上一起在客厅围桌吃热汤饭",
                },
            ],
            "solo_notes": {
                third_cid: "若午后起床错开早午餐，可直接热锅里留好的红豆桂花汤圆或煮点心。",
            },
        }

        async def _handler(call: dict[str, Any]) -> dict[str, Any]:
            nonlocal active_household_in_flight, max_household_concurrency, solo_overlapped_household
            manifest = call["manifest"] or {}
            if manifest.get("task") == "household_meal_plan":
                household_in_llm.set()
                try:
                    await asyncio.wait_for(solo_in_llm.wait(), timeout=0.5)
                    solo_overlapped_household = True
                except asyncio.TimeoutError:
                    pass
                return meal_plan_response

            cid = str(call["character_id"] or "")
            if cid in ("char_a", "char_b", "char_c"):
                household_in_llm.set()
                active_household_in_flight += 1
                max_household_concurrency = max(max_household_concurrency, active_household_in_flight)
                observed_household_order.append(cid)
                try:
                    await asyncio.sleep(0.02)
                finally:
                    active_household_in_flight -= 1
            elif cid == "char_solo":
                solo_in_llm.set()
                try:
                    await asyncio.wait_for(household_in_llm.wait(), timeout=0.5)
                    solo_overlapped_household = True
                except asyncio.TimeoutError:
                    pass

            if cid == first_cid:
                return _make_schedule_payload(
                    bedroom_id=bedrooms[cid],
                    day_room_id=day_rooms[cid],
                    overrides={
                        10: ("home_kitchen", "煮红豆桂花汤圆", "多煮了一锅给同住室友留饭"),
                        11: ("home_living", "和室友一起吃红豆桂花汤圆", "热气腾腾一起开饭"),
                        19: ("home_living", "同桌吃萝卜排骨汤晚饭", ""),
                    },
                )
            if cid == second_cid:
                return _make_schedule_payload(
                    bedroom_id=bedrooms[cid],
                    day_room_id=day_rooms[cid],
                    overrides={
                        10: ("home_kitchen", "帮室友打下手备菜摆碗筷", "帮忙盛桂花蜜"),
                        11: ("home_living", "和室友一起吃红豆桂花汤圆", ""),
                        18: ("home_kitchen", "炖萝卜排骨汤做晚饭", "顺手焖一锅白米饭"),
                        19: ("home_living", "和大家围桌吃晚饭", ""),
                    },
                )
            if cid == third_cid:
                return _make_schedule_payload(
                    bedroom_id=bedrooms[cid],
                    day_room_id=day_rooms[cid],
                    overrides={
                        14: ("home_kitchen", "热一下室友留好的红豆汤圆", "午后起床吃留好的热饭"),
                        19: ("home_living", "一起吃萝卜排骨汤晚饭", ""),
                    },
                )
            return _make_schedule_payload(
                bedroom_id=bedrooms[cid],
                day_room_id=day_rooms[cid],
            )

        stub_llm = _DynamicStubLLM(_handler)
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)

        # Pass tasks_spec in deliberately reversed order to prove output preserves exact input order!
        input_tasks = [
            (third_cid, False, "missing_slots"),
            ("char_solo", False, "missing_slots"),
            (first_cid, False, "missing_slots"),
            (second_cid, False, "missing_slots"),
        ]
        results = await svc.generate_coordinated_daily_schedules(
            input_tasks,
            local_date=target_date,
            now=now_dt,
        )

        # 1. Exact input order & contract preserved
        assert [r["character_id"] for r in results] == [t[0] for t in input_tasks]
        for r in results:
            assert set(r.keys()) == {"character_id", "reason", "ok", "timed_out", "error", "schedule"}
            assert r["ok"] is True
            assert r["timed_out"] is False
            assert r["error"] is None
            assert isinstance(r["schedule"], dict)
            assert len(r["schedule"]["slots"]) == 24

        # 2. Strictly 1 household_meal_plan call, persisted to system_config
        meal_plan_calls = [
            c for c in stub_llm.calls if (c["manifest"] or {}).get("task") == "household_meal_plan"
        ]
        assert len(meal_plan_calls) == 1
        cached_store = await db.get_config(HOUSEHOLD_MEAL_PLANS_CONFIG_KEY, {})
        assert f"{target_date}:home" in cached_store
        assert len(cached_store[f"{target_date}:home"]["meals"]) == 2

        # 3. Strict intra-household serialization in exact date-rotated order (concurrency == 1)
        assert max_household_concurrency == 1, f"Expected serial execution inside household, got max={max_household_concurrency}"
        assert observed_household_order == expected_order
        # Solo resident ran concurrently with household group (not blocked behind the whole group)
        assert solo_overlapped_household is True

        # 4. Prompt inspection: later roommates receive BOTH meal plan card AND full earlier kitchen slots
        calls_by_char = {
            str(c["character_id"]): c
            for c in stub_llm.calls
            if (c["manifest"] or {}).get("task") != "household_meal_plan"
        }

        # First mover gets rule 9 + chef role on meal plan card
        first_call = calls_by_char[first_cid]
        assert "9. 同住共餐与厨房分工" in first_call["system_prompt"]
        assert "浴室、客厅等其他家里公共房间照常自然偶遇，不受限制" in first_call["system_prompt"]
        first_prompt = first_call["messages"][-1]["content"]
        assert "今日同住家庭餐桌分工" in first_prompt
        assert "【你是主厨】" in first_prompt
        assert "红豆桂花汤圆" in first_prompt
        assert first_call["manifest"]["household_place_id"] == "home"
        assert first_call["manifest"]["household_meal_plan_used"] is True

        # Second mover sees meal plan (helper for brunch, chef for dinner) AND first mover's persisted kitchen/dining slots
        second_call = calls_by_char[second_cid]
        second_prompt = second_call["messages"][-1]["content"]
        assert "今日同住家庭餐桌分工" in second_prompt
        assert "【你是打下手】" in second_prompt
        assert "同住室友已排定的今日厨房与用餐时段" in second_prompt
        assert "煮红豆桂花汤圆" in second_prompt
        assert "和室友一起吃红豆桂花汤圆" in second_prompt
        assert second_call["manifest"]["peer_household_kitchen_count"] >= 2
        # Verify meal_plan_block & peer_kitchen_block appear BEFORE 同伴当日零星动向参考
        assert second_prompt.index("今日同住家庭餐桌分工") < second_prompt.index("同住室友已排定的今日厨房与用餐时段")
        assert second_prompt.index("同住室友已排定的今日厨房与用餐时段") < second_prompt.index("同伴当日零星动向参考")

        # Third mover sees BOTH first & second movers' persisted kitchen slots AND its solo_notes hint
        third_call = calls_by_char[third_cid]
        third_prompt = third_call["messages"][-1]["content"]
        assert "煮红豆桂花汤圆" in third_prompt
        assert "炖萝卜排骨汤做晚饭" in third_prompt
        assert "【你的个人作息/自由用餐提示】" in third_prompt
        assert third_call["manifest"]["peer_household_kitchen_count"] >= 4

        # Solo resident in separate place gets NO household meal rules or blocks
        solo_call = calls_by_char["char_solo"]
        assert "9. 同住共餐与厨房分工" not in solo_call["system_prompt"]
        assert "今日同住家庭餐桌分工" not in solo_call["messages"][-1]["content"]
        assert solo_call["manifest"]["household_place_id"] is None
        assert solo_call["manifest"]["household_meal_plan_used"] is False

        # 5. Second coordinated run (force_unlocked=True, force_meal_plan_regen=False) reuses cache: ZERO new meal_plan LLM calls!
        stub_llm.calls.clear()
        observed_household_order.clear()
        res_second = await svc.generate_coordinated_daily_schedules(
            [
                ("char_a", True, "manual_regen"),
                ("char_b", True, "manual_regen"),
                ("char_c", True, "manual_regen"),
            ],
            local_date=target_date,
            now=now_dt,
            force_meal_plan_regen=False,
        )
        assert all(r["ok"] for r in res_second)
        meal_plan_calls_2 = [
            c for c in stub_llm.calls if (c["manifest"] or {}).get("task") == "household_meal_plan"
        ]
        assert len(meal_plan_calls_2) == 0, "Second run must reuse cached meal plan with 0 extra meal-plan LLM calls"
        assert observed_household_order == expected_order
        assert all((c["manifest"] or {}).get("household_meal_plan_used") is True for c in stub_llm.calls)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. A-4 Duplicate Cooking Guard: Auto-Rewrite, Keep-Initial & Locked Immunity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a4_duplicate_cooking_guard_rewrites_and_adopts_fix(tmp_path: Path) -> None:
    settings, db = await _init_household_db(tmp_path)
    try:
        target_date = "2026-12-22"
        now_dt = datetime(2026, 12, 22, 8, 0, tzinfo=TZ)

        # Front-runner char_a already persisted 10:00 independent cooking in home_kitchen
        await _seed_slots(
            db,
            character_id="char_a",
            local_date=target_date,
            bedroom_id="home_char_a_bedroom",
            default_day_room="bookstore_reading",
            overrides={
                10: ("home_kitchen", "煮红豆汤圆", "多煮了一锅给室友留饭", 0),
                11: ("home_living", "在客厅吃红豆汤圆", "", 0),
            },
        )

        # Case A: char_b's 1st draft independently cooks black-sesame tangyuan at 11:00 (±1h of 10:00)
        # -> triggers A-4 rewrite -> 2nd draft switches 11:00 to eating leftovers in living room -> adopted!
        bad_dup_draft = _make_schedule_payload(
            bedroom_id="home_char_b_bedroom",
            day_room_id="cafe_window",
            overrides={
                11: ("home_kitchen", "另起炉灶煮黑芝麻汤圆", "自己重新煮一锅"),
            },
        )
        fixed_rewrite = _make_schedule_payload(
            bedroom_id="home_char_b_bedroom",
            day_room_id="cafe_window",
            overrides={
                11: ("home_living", "吃林晚留好的热红豆汤圆", "和林晚在客厅聊聊天"),
            },
        )
        responses = [bad_dup_draft, fixed_rewrite]
        stub_llm = _DynamicStubLLM(lambda _c: responses.pop(0))
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)

        sched_b = await svc.generate_daily_schedule("char_b", local_date=target_date, now=now_dt)

        assert len(stub_llm.calls) == 2, "Duplicate cooking conflict must trigger exactly 1 guard rewrite"
        assert sched_b["guard_rewritten"] is True
        assert stub_llm.calls[1]["manifest"]["guard_rewrite"] is True
        assert stub_llm.calls[1]["manifest"]["duplicate_meal_conflicts_initial"] == 1

        rewrite_prompt = stub_llm.calls[1]["messages"][-1]["content"]
        assert "11:00" in rewrite_prompt
        assert "另起炉灶煮黑芝麻汤圆" in rewrite_prompt
        assert "林晚" in rewrite_prompt
        assert "10:00" in rewrite_prompt
        assert "煮红豆汤圆" in rewrite_prompt

        slot_11 = next(s for s in sched_b["slots"] if s["hour"] == 11)
        assert slot_11["room_id"] == "home_living"
        assert "红豆汤圆" in slot_11["activity"]

        # Case B: If rewrite STILL has >= as many duplicate conflicts (no improvement), keep initial draft!
        still_bad_rewrite = _make_schedule_payload(
            bedroom_id="home_char_b_bedroom",
            day_room_id="cafe_window",
            overrides={
                10: ("home_kitchen", "另起炉灶煮牛肉面", ""),
                11: ("home_kitchen", "继续炒两个热菜做午饭", ""),
            },
        )
        responses_b = [bad_dup_draft, still_bad_rewrite]
        stub_keep = _DynamicStubLLM(lambda _c: responses_b.pop(0))
        svc_keep = ScheduleService(db=db, settings=settings, llm_client=stub_keep)
        sched_kept = await svc_keep.generate_daily_schedule(
            "char_b", local_date=target_date, force_unlocked=True, now=now_dt
        )
        assert len(stub_keep.calls) == 2
        assert sched_kept["guard_rewritten"] is False
        kept_11 = next(s for s in sched_kept["slots"] if s["hour"] == 11)
        assert kept_11["activity"] == "另起炉灶煮黑芝麻汤圆"

        # Case C: User-locked 11:00 kitchen slot must NOT trigger A-4 duplicate cooking rewrite!
        await _seed_slots(
            db,
            character_id="char_c",
            local_date=target_date,
            bedroom_id="home_char_c_bedroom",
            default_day_room="park_lake",
            overrides={
                11: ("home_kitchen", "用户锁定自煮黑芝麻汤圆", "", 1),
            },
        )
        locked_draft = _make_schedule_payload(
            bedroom_id="home_char_c_bedroom",
            day_room_id="park_lake",
            overrides={
                11: ("home_kitchen", "煮黑芝麻汤圆", ""),
            },
        )
        stub_locked = _DynamicStubLLM(lambda _c: locked_draft)
        svc_locked = ScheduleService(db=db, settings=settings, llm_client=stub_locked)
        sched_locked = await svc_locked.generate_daily_schedule(
            "char_c", local_date=target_date, force_unlocked=True, now=now_dt
        )
        assert len(stub_locked.calls) == 1
        assert sched_locked["guard_rewritten"] is False
        assert 11 in sched_locked["skipped_locked_hours"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Bathroom Encounters Strictly Preserved (Never Filtered or Blocked)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bathroom_encounters_preserved_in_peer_refs_and_never_blocked(tmp_path: Path) -> None:
    settings, db = await _init_household_db(tmp_path)
    try:
        target_date = "2026-12-22"
        now_dt = datetime(2026, 12, 22, 8, 0, tzinfo=TZ)

        # char_a has 20:00 in home_bath and 10:00 in home_kitchen (all other hours in private bedroom)
        await _seed_slots(
            db,
            character_id="char_a",
            local_date=target_date,
            bedroom_id="home_char_a_bedroom",
            default_day_room="home_char_a_bedroom",
            overrides={
                10: ("home_kitchen", "煮红豆汤圆", "留一份给室友", 0),
                20: ("home_bath", "在浴室泡热水澡放松", "", 0),
            },
        )

        # char_b ALSO enters home_bath at exact same hour 20:00 (and eats leftovers at 11:00)
        bath_co_payload = _make_schedule_payload(
            bedroom_id="home_char_b_bedroom",
            day_room_id="cafe_window",
            overrides={
                11: ("home_living", "吃林晚留好的热红豆汤圆", ""),
                20: ("home_bath", "去浴室泡热水澡和室友聊聊天", ""),
            },
        )
        stub_llm = _DynamicStubLLM(lambda _c: bath_co_payload)
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)

        sched_b = await svc.generate_daily_schedule("char_b", local_date=target_date, now=now_dt)

        # Zero guard rewrite triggered by same-hour bathroom encounter!
        assert len(stub_llm.calls) == 1
        assert sched_b["guard_rewritten"] is False
        assert stub_llm.calls[0]["manifest"]["duplicate_meal_conflicts_initial"] == 0

        prompt_b = stub_llm.calls[0]["messages"][-1]["content"]
        # 20:00 bathroom slot is preserved in peer_public_refs (同伴当日零星动向参考)
        peer_ref_section = prompt_b.split("同伴当日零星动向参考", 1)[1].split("合法房间列表", 1)[0]
        assert "20:00 林晚 预计在" in peer_ref_section
        assert "home_bath" in peer_ref_section
        assert "泡热水澡" in peer_ref_section
        # 10:00 kitchen meal slot is in dedicated household kitchen section and NOT duplicated in peer_public_refs
        assert "10:00 | 林晚" in prompt_b
        assert "10:00 林晚 预计在" not in peer_ref_section

        slot_20 = next(s for s in sched_b["slots"] if s["hour"] == 20)
        assert slot_20["room_id"] == "home_bath"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Night-Owl Respect, Light Drinks & Collaborative Helper (No False Conflicts)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_night_owl_staggered_cooking_helper_and_light_drinks_never_false_conflict(
    tmp_path: Path,
) -> None:
    settings, db = await _init_household_db(tmp_path)
    try:
        target_date = "2026-12-22"
        now_dt = datetime(2026, 12, 22, 8, 0, tzinfo=TZ)

        await _seed_slots(
            db,
            character_id="char_a",
            local_date=target_date,
            bedroom_id="home_char_a_bedroom",
            default_day_room="bookstore_reading",
            overrides={
                10: ("home_kitchen", "煮红豆汤圆", "留一碗在锅里保温", 0),
            },
        )

        # Night-owl char_c sleeps 03:00..13:00, gets water at 10:00? No, sleeps at 10:00,
        # wakes up at 14:00 and cooks dumplings for brunch at 15:00 (5h after 10:00 -> zero conflict!)
        night_owl_payload = _make_schedule_payload(
            bedroom_id="home_char_c_bedroom",
            day_room_id="park_lake",
            overrides={
                **{h: ("home_char_c_bedroom", "拉紧窗帘补觉", "") for h in range(3, 14)},
                14: ("home_kitchen", "倒杯温水顺便拿点小零食", ""),
                15: ("home_kitchen", "煮水饺当早午餐", "夜猫子刚起床自己煮一碗"),
            },
        )
        stub_owl = _DynamicStubLLM(lambda _c: night_owl_payload)
        svc_owl = ScheduleService(db=db, settings=settings, llm_client=stub_owl)
        sched_c = await svc_owl.generate_daily_schedule("char_c", local_date=target_date, now=now_dt)

        assert len(stub_owl.calls) == 1
        assert sched_c["guard_rewritten"] is False
        assert stub_owl.calls[0]["manifest"]["duplicate_meal_conflicts_initial"] == 0
        slot_15 = next(s for s in sched_c["slots"] if s["hour"] == 15)
        assert slot_15["room_id"] == "home_kitchen"
        assert slot_15["activity"] == "煮水饺当早午餐"

        # Helper char_b helping at 10:00 AND grabbing warm milk at 11:00 -> zero conflict!
        helper_payload = _make_schedule_payload(
            bedroom_id="home_char_b_bedroom",
            day_room_id="cafe_window",
            overrides={
                10: ("home_kitchen", "帮林晚打下手备菜摆碗筷", "帮忙递汤碗"),
                11: ("home_kitchen", "热牛奶配红豆汤圆吃", "顺便热一下林晚留好的汤圆"),
            },
        )
        stub_helper = _DynamicStubLLM(lambda _c: helper_payload)
        svc_helper = ScheduleService(db=db, settings=settings, llm_client=stub_helper)
        sched_b = await svc_helper.generate_daily_schedule("char_b", local_date=target_date, now=now_dt)

        assert len(stub_helper.calls) == 1
        assert sched_b["guard_rewritten"] is False
        assert stub_helper.calls[0]["manifest"]["duplicate_meal_conflicts_initial"] == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. force_unlocked=True Regen Ignores Pending Unlocked Peers, Preserves Locked
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_force_unlocked_regen_ignores_later_stale_unlocked_keeps_locked(tmp_path: Path) -> None:
    settings, db = await _init_household_db(tmp_path)
    try:
        target_date = "2026-12-23"  # Future date so all 0..23 hours are writable on force_unlocked
        now_dt = datetime(2026, 12, 22, 10, 0, tzinfo=TZ)
        ordered = order_household_members_for_date(["char_a", "char_b", "char_c"], target_date, "home")
        first_cid, second_cid, third_cid = ordered

        bedrooms = {
            "char_a": "home_char_a_bedroom",
            "char_b": "home_char_b_bedroom",
            "char_c": "home_char_c_bedroom",
        }
        day_rooms = {
            "char_a": "bookstore_reading",
            "char_b": "cafe_window",
            "char_c": "park_lake",
        }

        # Seed old schedules for ALL 3 roommates:
        # - Everyone has a stale UNLOCKED kitchen slot at 12:00 ("旧日程煮咖喱饭_<cid>")
        # - Third roommate ALSO has a USER-LOCKED kitchen slot at 18:00 ("用户锁定煮寿喜锅")
        for cid in ordered:
            ov: dict[int, tuple[str, str, str, int]] = {
                12: ("home_kitchen", f"旧日程煮咖喱饭_{cid}", "待覆写旧排班", 0),
            }
            if cid == third_cid:
                ov[18] = ("home_kitchen", "用户锁定煮寿喜锅", "不可被覆写", 1)
            await _seed_slots(
                db,
                character_id=cid,
                local_date=target_date,
                bedroom_id=bedrooms[cid],
                default_day_room=day_rooms[cid],
                overrides=ov,
            )

        def _handler(call: dict[str, Any]) -> dict[str, Any]:
            manifest = call["manifest"] or {}
            if manifest.get("task") == "household_meal_plan":
                return {
                    "summary": "中午新排番茄蛋面，晚上配合已锁定的寿喜锅。",
                    "meals": [
                        {
                            "meal_type": "lunch",
                            "meal_label": "午饭",
                            "cook_hour": 12,
                            "eat_hour": 12,
                            "menu": "番茄鸡蛋面",
                            "chef_id": first_cid,
                            "helper_ids": [],
                            "diner_ids": [first_cid, second_cid],
                            "eat_room_id": "home_living",
                            "note": "新排定的午饭",
                        }
                    ],
                    "solo_notes": {},
                }
            cid = str(call["character_id"] or "")
            if cid == first_cid:
                # First mover cooks at 12:00 -> must NOT falsely conflict with second/third's stale unlocked 12:00!
                return _make_schedule_payload(
                    bedroom_id=bedrooms[cid],
                    day_room_id=day_rooms[cid],
                    overrides={12: ("home_kitchen", "新排煮番茄鸡蛋面", "新鲜出锅")},
                )
            if cid == second_cid:
                return _make_schedule_payload(
                    bedroom_id=bedrooms[cid],
                    day_room_id=day_rooms[cid],
                    overrides={12: ("home_living", "和室友一起吃番茄鸡蛋面", "")},
                )
            return _make_schedule_payload(
                bedroom_id=bedrooms[cid],
                day_room_id=day_rooms[cid],
                overrides={19: ("home_living", "围桌吃寿喜锅", "")},
            )

        stub_llm = _DynamicStubLLM(_handler)
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)

        results = await svc.generate_coordinated_daily_schedules(
            [
                ("char_a", True, "manual_regen"),
                ("char_b", True, "manual_regen"),
                ("char_c", True, "manual_regen"),
            ],
            local_date=target_date,
            now=now_dt,
            force_meal_plan_regen=True,
        )
        assert all(r["ok"] for r in results)

        # 1. Meal plan prompt saw locked 18:00 anchor, NOT stale unlocked 12:00 slots
        mp_call = next(c for c in stub_llm.calls if (c["manifest"] or {}).get("task") == "household_meal_plan")
        mp_prompt = mp_call["messages"][-1]["content"]
        assert "用户锁定煮寿喜锅" in mp_prompt
        assert "旧日程煮咖喱饭_" not in mp_prompt

        # 2. First mover did NOT see second/third stale unlocked 12:00, DID see third's locked 18:00, and had 0 guard rewrites!
        first_calls = [c for c in stub_llm.calls if c["character_id"] == first_cid]
        assert len(first_calls) == 1, "Stale unlocked peers must not trigger false duplicate cooking conflict!"
        first_prompt = first_calls[0]["messages"][-1]["content"]
        assert f"旧日程煮咖喱饭_{second_cid}" not in first_prompt
        assert f"旧日程煮咖喱饭_{third_cid}" not in first_prompt
        assert "用户锁定煮寿喜锅" in first_prompt

        # 3. Second mover saw first mover's NEW 12:00 slot AND third's locked 18:00, but NOT third's stale unlocked 12:00!
        second_calls = [c for c in stub_llm.calls if c["character_id"] == second_cid]
        assert len(second_calls) == 1
        second_prompt = second_calls[0]["messages"][-1]["content"]
        assert "新排煮番茄鸡蛋面" in second_prompt
        assert "用户锁定煮寿喜锅" in second_prompt
        assert f"旧日程煮咖喱饭_{third_cid}" not in second_prompt

        # 4. Third mover's locked 18:00 slot survived intact in DB
        third_res = next(r for r in results if r["character_id"] == third_cid)
        assert 18 in third_res["schedule"]["skipped_locked_hours"]
        slot_18 = next(s for s in third_res["schedule"]["slots"] if s["hour"] == 18)
        assert slot_18["activity"] == "用户锁定煮寿喜锅"
        assert slot_18["locked_by_user"] is True
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Meal Plan Failure / Timeout Degrades Cleanly to Scheme A
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_meal_plan_failure_and_timeout_degrade_to_scheme_a_with_guard(tmp_path: Path) -> None:
    settings, db = await _init_household_db(tmp_path)
    try:
        bedrooms = {
            "char_a": "home_char_a_bedroom",
            "char_b": "home_char_b_bedroom",
            "char_c": "home_char_c_bedroom",
        }
        day_rooms = {
            "char_a": "bookstore_reading",
            "char_b": "cafe_window",
            "char_c": "park_lake",
        }

        for case_idx, (target_date, mode) in enumerate(
            [("2026-12-24", "error"), ("2026-12-25", "timeout")]
        ):
            now_dt = datetime(2026, 12, 24 + case_idx, 7, 0, tzinfo=TZ)
            ordered = order_household_members_for_date(["char_a", "char_b", "char_c"], target_date, "home")
            first_cid, second_cid, third_cid = ordered
            second_attempt = 0

            async def _handler(
                call: dict[str, Any],
                *,
                _mode: str = mode,
                _first: str = first_cid,
                _second: str = second_cid,
            ) -> dict[str, Any]:
                nonlocal second_attempt
                manifest = call["manifest"] or {}
                if manifest.get("task") == "household_meal_plan":
                    if _mode == "error":
                        raise RuntimeError("meal plan upstream 503")
                    await asyncio.sleep(0.5)
                    return {"meals": []}

                cid = str(call["character_id"] or "")
                if cid == _first:
                    return _make_schedule_payload(
                        bedroom_id=bedrooms[cid],
                        day_room_id=day_rooms[cid],
                        overrides={10: ("home_kitchen", "煮红豆汤圆", "留一锅给室友")},
                    )
                if cid == _second:
                    second_attempt += 1
                    if second_attempt == 1:
                        # Duplicate cooking draft -> Scheme A's A-4 guard MUST still catch and rewrite it!
                        return _make_schedule_payload(
                            bedroom_id=bedrooms[cid],
                            day_room_id=day_rooms[cid],
                            overrides={11: ("home_kitchen", "另起炉灶煮黑芝麻汤圆", "")},
                        )
                    return _make_schedule_payload(
                        bedroom_id=bedrooms[cid],
                        day_room_id=day_rooms[cid],
                        overrides={11: ("home_living", "吃室友留好的红豆汤圆", "")},
                    )
                return _make_schedule_payload(
                    bedroom_id=bedrooms[cid],
                    day_room_id=day_rooms[cid],
                    overrides={15: ("home_kitchen", "煮水饺当早午餐", "")},
                )

            stub_llm = _DynamicStubLLM(_handler)
            svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)

            results = await svc.generate_coordinated_daily_schedules(
                [
                    ("char_a", False, "missing_slots"),
                    ("char_b", False, "missing_slots"),
                    ("char_c", False, "missing_slots"),
                ],
                local_date=target_date,
                now=now_dt,
                char_timeout_seconds=0.15 if mode == "timeout" else None,
            )

            assert all(r["ok"] is True and r["timed_out"] is False for r in results)

            # No meal plan card used, but Scheme A still provided full kitchen visibility & A-4 guard rewrite!
            second_calls = [c for c in stub_llm.calls if c["character_id"] == second_cid]
            assert len(second_calls) == 2, f"Scheme A guard must rewrite duplicate cooking in mode={mode}"
            assert second_calls[0]["manifest"]["household_meal_plan_used"] is False
            assert "同住室友已排定的今日厨房与用餐时段" in second_calls[0]["messages"][-1]["content"]
            assert "煮红豆汤圆" in second_calls[0]["messages"][-1]["content"]
            assert second_calls[1]["manifest"]["duplicate_meal_conflicts_initial"] == 1

            second_res = next(r for r in results if r["character_id"] == second_cid)
            assert second_res["schedule"]["guard_rewritten"] is True
            slot_11 = next(s for s in second_res["schedule"]["slots"] if s["hour"] == 11)
            assert slot_11["room_id"] == "home_living"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. Single-Member Timeout Isolation (0.15s) Inside Household
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_member_timeout_isolated_other_roommates_succeed(tmp_path: Path) -> None:
    settings, db = await _init_household_db(tmp_path)
    try:
        target_date = "2026-12-26"
        now_dt = datetime(2026, 12, 26, 7, 0, tzinfo=TZ)
        ordered = order_household_members_for_date(["char_a", "char_b", "char_c"], target_date, "home")
        hung_cid, ok_cid_1, ok_cid_2 = ordered

        bedrooms = {
            "char_a": "home_char_a_bedroom",
            "char_b": "home_char_b_bedroom",
            "char_c": "home_char_c_bedroom",
        }
        day_rooms = {
            "char_a": "bookstore_reading",
            "char_b": "cafe_window",
            "char_c": "park_lake",
        }

        async def _handler(call: dict[str, Any]) -> dict[str, Any]:
            manifest = call["manifest"] or {}
            if manifest.get("task") == "household_meal_plan":
                await asyncio.sleep(0.01)
                return {
                    "summary": "简单分工",
                    "meals": [
                        {
                            "meal_type": "lunch",
                            "meal_label": "午饭",
                            "cook_hour": 12,
                            "eat_hour": 12,
                            "menu": "蛋炒饭",
                            "chef_id": ok_cid_1,
                            "helper_ids": [],
                            "diner_ids": [ok_cid_1, ok_cid_2],
                            "eat_room_id": "home_living",
                            "note": "",
                        }
                    ],
                    "solo_notes": {},
                }
            cid = str(call["character_id"] or "")
            if cid == hung_cid:
                await asyncio.sleep(1.5)  # Far exceeds 0.15s per-char timeout
            await asyncio.sleep(0.01)
            return _make_schedule_payload(
                bedroom_id=bedrooms[cid],
                day_room_id=day_rooms[cid],
                overrides={12: ("home_kitchen", "做蛋炒饭", "")} if cid == ok_cid_1 else {},
            )

        stub_llm = _DynamicStubLLM(_handler)
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)

        t0 = time.perf_counter()
        results = await svc.generate_coordinated_daily_schedules(
            [
                ("char_a", False, "missing_slots"),
                ("char_b", False, "missing_slots"),
                ("char_c", False, "missing_slots"),
            ],
            local_date=target_date,
            now=now_dt,
            char_timeout_seconds=0.15,
        )
        elapsed = time.perf_counter() - t0

        assert elapsed < 1.0, f"Hung member should time out around 0.15s without blocking group, took {elapsed:.2f}s"
        assert [r["character_id"] for r in results] == ["char_a", "char_b", "char_c"]

        by_cid = {r["character_id"]: r for r in results}
        assert by_cid[hung_cid]["ok"] is False
        assert by_cid[hung_cid]["timed_out"] is True
        assert by_cid[hung_cid]["schedule"] is None
        assert by_cid[hung_cid]["error"]

        for cid in (ok_cid_1, ok_cid_2):
            assert by_cid[cid]["ok"] is True
            assert by_cid[cid]["timed_out"] is False
            assert by_cid[cid]["error"] is None
            assert len(by_cid[cid]["schedule"]["slots"]) == 24
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 8. Single-Character Direct Call: Zero Extra LLM Requests (100% Backwards Compat)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_character_generate_daily_schedule_makes_zero_extra_llm_calls(
    tmp_path: Path,
) -> None:
    settings, db = await _init_household_db(tmp_path, include_solo_house=True)
    try:
        target_date = "2026-12-27"
        now_dt = datetime(2026, 12, 27, 8, 0, tzinfo=TZ)

        # Case 1: Cohabiting character called directly with empty meal-plan cache -> strictly 1 LLM call
        stub_1 = _DynamicStubLLM(
            lambda _c: _make_schedule_payload(
                bedroom_id="home_char_a_bedroom",
                day_room_id="bookstore_reading",
            )
        )
        svc_1 = ScheduleService(db=db, settings=settings, llm_client=stub_1)
        res_a = await svc_1.generate_daily_schedule("char_a", local_date=target_date, now=now_dt)

        assert len(stub_1.calls) == 1
        assert res_a["generated"] is True
        assert stub_1.calls[0]["character_id"] == "char_a"
        assert (stub_1.calls[0]["manifest"] or {}).get("task") != "household_meal_plan"
        assert stub_1.calls[0]["manifest"]["household_place_id"] == "home"
        assert stub_1.calls[0]["manifest"]["household_meal_plan_used"] is False

        # Case 2: Pre-populated cache in DB -> single-character direct call reads cache with STILL strictly 1 LLM call
        await db.set_config(
            HOUSEHOLD_MEAL_PLANS_CONFIG_KEY,
            {
                f"{target_date}:home": {
                    "target_date": target_date,
                    "place_id": "home",
                    "place_name": "主角的家",
                    "member_ids": ["char_a", "char_b", "char_c"],
                    "meals": [
                        {
                            "meal_type": "dinner",
                            "meal_label": "晚饭",
                            "cook_hour": 18,
                            "eat_hour": 19,
                            "menu": "番茄牛腩炖土豆",
                            "chef_id": "char_a",
                            "helper_ids": [],
                            "diner_ids": ["char_a", "char_b"],
                            "eat_room_id": "home_living",
                            "note": "直接读缓存",
                        }
                    ],
                    "solo_notes": {},
                    "summary": "缓存测试餐桌分工",
                }
            },
        )
        stub_2 = _DynamicStubLLM(
            lambda _c: _make_schedule_payload(
                bedroom_id="home_char_b_bedroom",
                day_room_id="cafe_window",
            )
        )
        svc_2 = ScheduleService(db=db, settings=settings, llm_client=stub_2)
        await svc_2.generate_daily_schedule("char_b", local_date=target_date, now=now_dt)

        assert len(stub_2.calls) == 1
        assert stub_2.calls[0]["manifest"]["household_meal_plan_used"] is True
        assert "番茄牛腩炖土豆" in stub_2.calls[0]["messages"][-1]["content"]

        # Case 3: Solo resident in separate place -> strictly 1 LLM call, no household meal prompt pollution
        stub_3 = _DynamicStubLLM(
            lambda _c: _make_schedule_payload(
                bedroom_id="solo_loft_bedroom",
                day_room_id="park_path",
            )
        )
        svc_3 = ScheduleService(db=db, settings=settings, llm_client=stub_3)
        await svc_3.generate_daily_schedule("char_solo", local_date=target_date, now=now_dt)

        assert len(stub_3.calls) == 1
        assert stub_3.calls[0]["manifest"]["household_place_id"] is None
        assert stub_3.calls[0]["manifest"]["household_meal_plan_used"] is False
        assert "9. 同住共餐与厨房分工" not in stub_3.calls[0]["system_prompt"]
    finally:
        await db.close()
