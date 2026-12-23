"""Comprehensive unit tests for ``app.world.household_meal_planner`` (Scheme B foundation)."""

from __future__ import annotations

import ast
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.db.database import Database
from app.db.migrations import run_migrations
from app.world.household_meal_planner import (
    HOUSEHOLD_MEAL_PLANS_CONFIG_KEY,
    MAX_RETAINED_MEAL_PLAN_DAYS,
    HouseholdGroup,
    _iter_hour_slot_segments,
    ensure_household_meal_plan,
    find_duplicate_meal_cooking_conflicts,
    format_household_meal_plan_for_character,
    format_peer_household_kitchen_text,
    is_household_meal_reference_slot,
    is_independent_cooking_slot,
    is_kitchen_room,
    is_living_room,
    load_cached_household_meal_plan,
    order_household_members_for_date,
    parse_and_validate_meal_plan,
    resolve_household_groups,
)


@dataclass
class _FakeLLMResult:
    content: str
    trace_id: str = "trace_meal_001"


async def _init_test_db(tmp_path: Path) -> Database:
    settings = Settings(data_dir=tmp_path / "data")
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    return db


def _sample_tide_home_rooms() -> dict[str, dict[str, Any]]:
    return {
        "home_living": {
            "id": "home_living",
            "place_id": "home",
            "place_name": "海边小屋",
            "room_name": "客厅",
            "room_role": "living",
            "auto_schedule_excluded": False,
        },
        "home_kitchen": {
            "id": "home_kitchen",
            "place_id": "home",
            "place_name": "海边小屋",
            "room_name": "厨房",
            "room_role": "kitchen",
            "auto_schedule_excluded": False,
        },
        "home_bath": {
            "id": "home_bath",
            "place_id": "home",
            "place_name": "海边小屋",
            "room_name": "浴室",
            "room_role": "bath",
            "auto_schedule_excluded": False,
        },
        "home_bed_a": {
            "id": "home_bed_a",
            "place_id": "home",
            "place_name": "海边小屋",
            "room_name": "林小满卧室",
            "room_role": "char_bedroom",
            "auto_schedule_excluded": False,
        },
        "home_bed_b": {
            "id": "home_bed_b",
            "place_id": "home",
            "place_name": "海边小屋",
            "room_name": "苏清禾卧室",
            "room_role": "char_bedroom",
            "auto_schedule_excluded": False,
        },
        "home_bed_c": {
            "id": "home_bed_c",
            "place_id": "home",
            "place_name": "海边小屋",
            "room_name": "沈夜卧室",
            "room_role": "char_bedroom",
            "auto_schedule_excluded": False,
        },
        "cafe_main": {
            "id": "cafe_main",
            "place_id": "cafe",
            "place_name": "海风咖啡馆",
            "room_name": "咖啡厅大堂",
            "room_role": "public",
            "auto_schedule_excluded": False,
        },
    }


def _sample_plan_json(
    *,
    chef_a: str = "char_a",
    helper_b: str = "char_b",
    diners: list[str] | None = None,
    eat_room_id: str = "home_living",
    summary: str = "林小满负责早午餐汤圆，苏清禾晚饭掌勺、林小满打下手，沈夜夜猫子错峰吃留饭。",
) -> str:
    payload = {
        "summary": summary,
        "meals": [
            {
                "meal_type": "breakfast_brunch",
                "meal_label": "冬至早午餐",
                "cook_hour": 10,
                "eat_hour": 11,
                "menu": "红豆汤圆配热豆浆",
                "chef_id": chef_a,
                "helper_ids": [],
                "diner_ids": diners if diners is not None else [chef_a, helper_b],
                "eat_room_id": eat_room_id,
                "note": "多煮一碗放保温锅给晚起的室友留着",
            },
            {
                "meal_type": "dinner",
                "meal_label": "冬至晚饭",
                "cook_hour": 18,
                "eat_hour": 19,
                "menu": "冬至水饺配冬瓜排骨汤",
                "chef_id": helper_b,
                "helper_ids": [chef_a],
                "diner_ids": [helper_b, chef_a, "char_c"],
                "eat_room_id": eat_room_id,
                "note": "18点一起备菜下锅，19点准时开饭",
            },
        ],
        "solo_notes": {
            "char_c": "作息偏晚，下午15点醒来可自行热保温锅里留好的红豆汤圆，晚上19点刚好一起吃水饺。"
        },
    }
    return json.dumps(payload, ensure_ascii=False)


# =====================================================================
# 1. Zero Circular Dependency & Room Predicates
# =====================================================================


def test_zero_circular_dependency_no_schedule_service_import() -> None:
    module_path = (
        Path(__file__).resolve().parent.parent / "app" / "world" / "household_meal_planner.py"
    )
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    assert all("schedule_service" not in mod for mod in imported_modules)
    assert all("background_life" not in mod for mod in imported_modules)


def test_room_predicates_role_priority_and_fallbacks() -> None:
    assert is_kitchen_room(None) is False
    assert is_living_room(None) is False

    # Explicit role takes priority over misleading name/id
    assert is_kitchen_room({"room_role": "kitchen", "id": "r1", "room_name": "灶台"}) is True
    assert is_living_room({"room_role": "kitchen", "id": "living_1", "room_name": "客厅"}) is False
    assert is_kitchen_room({"room_role": "bath", "id": "kitchen_bath", "room_name": "厨房浴室"}) is False
    assert is_living_room({"room_role": "public", "id": "cafe_dining", "room_name": "餐厅"}) is False
    assert is_living_room({"room_role": "living", "id": "hall", "room_name": "大厅"}) is True

    # General / absent role falls back to id and room_name / name
    assert is_kitchen_room({"room_role": "general", "id": "home_kitchen", "room_name": "烹饪区"}) is True
    assert is_kitchen_room({"id": "r2", "name": "开放式厨房"}) is True
    assert is_living_room({"room_role": "general", "id": "home_dining", "room_name": "起居室"}) is True
    assert is_living_room({"id": "r3", "name": "阳光客厅"}) is True
    assert is_living_room({"id": "r4", "room_name": "小餐厅"}) is True
    assert is_kitchen_room({"room_role": "general", "id": "home_bath", "room_name": "浴室"}) is False


# =====================================================================
# 2. Household Grouping & Daily Rotation
# =====================================================================


def test_resolve_household_groups_three_roommates_in_one_home() -> None:
    rooms = _sample_tide_home_rooms()
    bedrooms = {
        "char_c": "home_bed_c",
        "char_a": "home_bed_a",
        "char_b": "home_bed_b",
    }
    groups = resolve_household_groups(bedrooms, rooms)
    assert set(groups.keys()) == {"home"}
    grp = groups["home"]
    assert grp == HouseholdGroup(
        place_id="home",
        place_name="海边小屋",
        kitchen_room_ids=("home_kitchen",),
        living_room_ids=("home_living",),
        # Preserves input iteration order
        member_ids=("char_c", "char_a", "char_b"),
    )


def test_resolve_household_groups_two_separate_houses() -> None:
    rooms = {
        "v1_kitchen": {"id": "v1_kitchen", "place_id": "villa_1", "place_name": "一号别墅", "room_role": "kitchen"},
        "v1_living": {"id": "v1_living", "place_id": "villa_1", "place_name": "一号别墅", "room_role": "living"},
        "v1_bed1": {"id": "v1_bed1", "place_id": "villa_1", "place_name": "一号别墅", "room_role": "char_bedroom"},
        "v1_bed2": {"id": "v1_bed2", "place_id": "villa_1", "place_name": "一号别墅", "room_role": "char_bedroom"},
        "v2_kitchen": {"id": "v2_kitchen", "place_id": "villa_2", "place_name": "二号小院", "room_role": "kitchen"},
        "v2_bed1": {"id": "v2_bed1", "place_id": "villa_2", "place_name": "二号小院", "room_role": "char_bedroom"},
        "v2_bed2": {"id": "v2_bed2", "place_id": "villa_2", "place_name": "二号小院", "room_role": "char_bedroom"},
    }
    bedrooms = {
        "char_a": "v1_bed1",
        "char_b": "v1_bed2",
        "char_c": "v2_bed1",
        "char_d": "v2_bed2",
    }
    groups = resolve_household_groups(bedrooms, rooms)
    assert set(groups.keys()) == {"villa_1", "villa_2"}
    assert groups["villa_1"].member_ids == ("char_a", "char_b")
    assert groups["villa_1"].kitchen_room_ids == ("v1_kitchen",)
    assert groups["villa_1"].living_room_ids == ("v1_living",)
    assert groups["villa_2"].member_ids == ("char_c", "char_d")
    assert groups["villa_2"].kitchen_room_ids == ("v2_kitchen",)
    assert groups["villa_2"].living_room_ids == ()


def test_resolve_household_groups_solo_or_no_kitchen_or_excluded_kitchen() -> None:
    rooms = _sample_tide_home_rooms()
    # Solo resident -> {}
    assert resolve_household_groups({"char_a": "home_bed_a"}, rooms) == {}

    # World with no kitchen -> {}
    no_kitchen_rooms = {k: v for k, v in rooms.items() if k != "home_kitchen"}
    assert (
        resolve_household_groups(
            {"char_a": "home_bed_a", "char_b": "home_bed_b"},
            no_kitchen_rooms,
        )
        == {}
    )

    # Excluded kitchen only -> {}
    excluded_kitchen_rooms = dict(rooms)
    excluded_kitchen_rooms["home_kitchen"] = {
        **rooms["home_kitchen"],
        "auto_schedule_excluded": True,
    }
    assert (
        resolve_household_groups(
            {"char_a": "home_bed_a", "char_b": "home_bed_b"},
            excluded_kitchen_rooms,
        )
        == {}
    )


def test_order_household_members_for_date_idempotent_and_rotating() -> None:
    members = ["char_c", "char_a", "char_b"]
    # Same date + place_id is strictly idempotent regardless of input order
    day1_a = order_household_members_for_date(members, "2026-12-22", "home")
    day1_b = order_household_members_for_date(["char_a", "char_b", "char_c"], "2026-12-22", "home")
    assert day1_a == day1_b
    assert set(day1_a) == {"char_a", "char_b", "char_c"}

    # Consecutive days rotate first-mover cleanly across all 3 members
    day2 = order_household_members_for_date(members, "2026-12-23", "home")
    day3 = order_household_members_for_date(members, "2026-12-24", "home")
    assert len({day1_a[0], day2[0], day3[0]}) == 3

    # Non-ISO fallback remains deterministic
    fallback_1 = order_household_members_for_date(members, "winter_solstice", "home")
    fallback_2 = order_household_members_for_date(list(reversed(members)), "winter_solstice", "home")
    assert fallback_1 == fallback_2


# =====================================================================
# 3. Independent Cooking Recognition & Reference Slot Detection
# =====================================================================


@pytest.mark.parametrize(
    ("room_id", "activity", "detail_note", "expected"),
    [
        # Real winter solstice bug cases (positive)
        ("home_kitchen", "在厨房煮红豆汤圆", "", True),
        ("home_kitchen", "在厨房煮冬至黑芝麻汤圆，冲一杯温蜂蜜水", "", True),
        ("home_kitchen", "在厨房炖冬瓜排骨汤、炒两个素菜", "煮好后端菜上桌叫大家一起吃", True),
        ("home_kitchen", "在厨房准备今天的冬至晚餐", "", True),
        ("home_kitchen", "在厨房开火炒蛋炒饭", "", True),
        ("home_kitchen", "在厨房下厨做午饭", "多做一份留给晚起的室友", True),
        ("home_kitchen", "在厨房煎蛋配吐司做早餐", "", True),
        # Real winter solstice bug cases (negative: collaboration / drink / leftover / non-kitchen)
        ("home_kitchen", "在厨房帮忙备菜", "", False),
        ("home_kitchen", "在厨房帮林小满备菜洗菜", "", False),
        ("home_kitchen", "在厨房给苏清禾打下手切菜", "", False),
        ("home_kitchen", "去厨房热一杯温热的红莓汁解渴", "", False),
        ("home_kitchen", "去厨房吃留好的汤圆", "", False),
        ("home_kitchen", "去厨房热一下苏清禾留好的红豆汤圆", "", False),
        ("home_kitchen", "在厨房和大家一起煮水饺", "", False),
        ("home_living", "在客厅吃饺子", "", False),
        ("home_bath", "在浴室泡澡", "", False),
        ("cafe_main", "在咖啡馆吃简餐", "", False),
        # Additional guardrails against false positives
        ("home_kitchen", "去厨房倒一杯温水喝", "", False),
        ("home_kitchen", "在厨房泡茶、拿零食吃点心", "", False),
        ("home_kitchen", "在厨房煮一壶红茶", "", False),
        ("home_kitchen", "在厨房煮一碗姜茶暖身", "", False),
        ("home_kitchen", "在厨房热牛奶配小水果", "", False),
        ("home_kitchen", "在厨房切水果、调蘸料", "", False),
        ("home_kitchen", "在厨房端菜摆碗筷", "", False),
        ("home_kitchen", "在厨房洗碗收拾碗筷", "", False),
        ("home_kitchen", "在厨房擦拭台面", "", False),
        ("home_kitchen", "在厨房准备出门买菜", "", False),
        ("home_kitchen", "在厨房准备饭后茶点", "", False),
        ("home_kitchen", "在厨房吃现成的午饭", "", False),
        ("home_kitchen", "在厨房回温留好的排骨汤", "", False),
        ("home_kitchen", "在厨房准备晚饭", "帮林小满打下手洗菜", False),
    ],
)
def test_is_independent_cooking_slot_cases(
    room_id: str,
    activity: str,
    detail_note: str,
    expected: bool,
) -> None:
    assert (
        is_independent_cooking_slot(
            room_id,
            activity,
            detail_note,
            kitchen_room_ids={"home_kitchen"},
        )
        is expected
    )


def test_is_household_meal_reference_slot() -> None:
    kitchens = {"home_kitchen"}
    livings = {"home_living"}

    # Kitchen meal/cooking/helping/leftover slots are included
    assert is_household_meal_reference_slot(
        "home_kitchen", "在厨房煮红豆汤圆", kitchen_room_ids=kitchens, living_room_ids=livings
    ) is True
    assert is_household_meal_reference_slot(
        "home_kitchen", "在厨房帮忙备菜、摆碗筷", kitchen_room_ids=kitchens, living_room_ids=livings
    ) is True
    assert is_household_meal_reference_slot(
        "home_kitchen", "去厨房吃留好的汤圆", kitchen_room_ids=kitchens, living_room_ids=livings
    ) is True
    assert is_household_meal_reference_slot(
        "home_kitchen", "在厨房煮黑芝麻汤圆，冲一杯温蜂蜜水", kitchen_room_ids=kitchens, living_room_ids=livings
    ) is True

    # Trivial kitchen hydration / light drink trips filtered out
    assert is_household_meal_reference_slot(
        "home_kitchen", "去厨房倒一杯温水喝", kitchen_room_ids=kitchens, living_room_ids=livings
    ) is False
    assert is_household_meal_reference_slot(
        "home_kitchen", "去厨房热一杯温热的红莓汁解渴", kitchen_room_ids=kitchens, living_room_ids=livings
    ) is False

    # Living room dining included; casual TV/chat excluded
    assert is_household_meal_reference_slot(
        "home_living", "在客厅一起吃晚饭", kitchen_room_ids=kitchens, living_room_ids=livings
    ) is True
    assert is_household_meal_reference_slot(
        "home_living", "在客厅吃冬至饺子", kitchen_room_ids=kitchens, living_room_ids=livings
    ) is True
    assert is_household_meal_reference_slot(
        "home_living", "在客厅看电视聊天", kitchen_room_ids=kitchens, living_room_ids=livings
    ) is False

    # Bathroom and outside places excluded
    assert is_household_meal_reference_slot(
        "home_bath", "在浴室泡澡", kitchen_room_ids=kitchens, living_room_ids=livings
    ) is False
    assert is_household_meal_reference_slot(
        "cafe_main", "在咖啡馆吃午饭", kitchen_room_ids=kitchens, living_room_ids=livings
    ) is False


# =====================================================================
# 4. Duplicate Cooking Conflict Detection (and Bathroom Never Blocked)
# =====================================================================


def test_find_duplicate_meal_cooking_conflicts_matrix() -> None:
    kitchens = {"home_kitchen"}
    peer_slots = [
        {
            "character_id": "char_a",
            "character_name": "林小满",
            "hour": 10,
            "room_id": "home_kitchen",
            "activity": "在厨房煮红豆汤圆",
            "detail_note": "",
        },
        {
            "character_id": "char_a",
            "character_name": "林小满",
            "hour": 12,
            "room_id": "home_kitchen",
            "activity": "在厨房炒菜做午饭",
            "detail_note": "",
        },
        {
            "character_id": "char_a",
            "character_name": "林小满",
            "hour": 18,
            "room_id": "home_kitchen",
            "activity": "在厨房炖排骨汤准备晚饭",
            "detail_note": "",
        },
        {
            "character_id": "char_a",
            "character_name": "林小满",
            "hour": 2,
            "room_id": "home_kitchen",
            "activity": "在厨房煮一碗宵夜面",
            "detail_note": "",
        },
        # Peer in bathroom at 21:00 must NEVER cause any conflict
        {
            "character_id": "char_a",
            "character_name": "林小满",
            "hour": 21,
            "room_id": "home_bath",
            "activity": "在浴室泡澡",
            "detail_note": "",
        },
    ]

    # 1) 10:00 vs 11:00, 12:00 vs 12:00, 18:00 vs 19:00 -> all 3 conflict
    char_slots = {
        11: {
            "room_id": "home_kitchen",
            "activity": "在厨房煮冬至黑芝麻汤圆，冲一杯温蜂蜜水",
            "detail_note": "",
        },
        12: {
            "room_id": "home_kitchen",
            "activity": "在厨房做蛋炒饭",
            "detail_note": "",
        },
        19: {
            "room_id": "home_kitchen",
            "activity": "在厨房煮水饺做晚饭",
            "detail_note": "",
        },
        # Night owl staggered 5 hours from 10:00 (15:00) -> NO conflict
        15: {
            "room_id": "home_kitchen",
            "activity": "在厨房煮番茄鸡蛋面",
            "detail_note": "",
        },
        # Late night 02:00 -> NO conflict (outside 06..22)
        2: {
            "room_id": "home_kitchen",
            "activity": "在厨房煮宵夜水饺",
            "detail_note": "",
        },
        # Same hour in bathroom -> NO conflict ever!
        21: {
            "room_id": "home_bath",
            "activity": "在浴室洗漱泡澡",
            "detail_note": "",
        },
    }
    conflicts = find_duplicate_meal_cooking_conflicts(
        char_slots,
        peer_slots,
        kitchen_room_ids=kitchens,
    )
    assert [c["hour"] for c in conflicts] == [11, 12, 19]
    assert conflicts[0]["peer_character_id"] == "char_a"
    assert conflicts[0]["peer_name"] == "林小满"
    assert conflicts[0]["peer_hour"] == 10
    assert conflicts[0]["start_minute"] == 0
    assert conflicts[0]["duration_minutes"] == 60
    assert conflicts[0]["peer_start_minute"] == 0
    assert conflicts[0]["peer_duration_minutes"] == 60
    assert conflicts[1]["peer_hour"] == 12
    assert conflicts[2]["peer_hour"] == 18

    # 2) User-locked hours are skipped
    locked_conflicts = find_duplicate_meal_cooking_conflicts(
        char_slots,
        peer_slots,
        kitchen_room_ids=kitchens,
        locked_hours={11, 19},
    )
    assert [c["hour"] for c in locked_conflicts] == [12]

    # 3) Collaboration / helper / eating leftovers never conflict
    collab_slots = {
        10: {
            "room_id": "home_kitchen",
            "activity": "在厨房帮林小满备菜打下手",
            "detail_note": "",
        },
        12: {
            "room_id": "home_kitchen",
            "activity": "去厨房吃林小满留好的午饭",
            "detail_note": "",
        },
        18: {
            "room_id": "home_kitchen",
            "activity": "在厨房和林小满一起煮水饺",
            "detail_note": "",
        },
    }
    assert (
        find_duplicate_meal_cooking_conflicts(
            collab_slots,
            peer_slots,
            kitchen_room_ids=kitchens,
        )
        == []
    )


def test_iter_hour_slot_segments_all_shapes() -> None:
    seg_a = {"room_id": "home_kitchen", "start_minute": 0, "duration_minutes": 30, "activity": "倒水"}
    seg_b = {"room_id": "home_living", "start_minute": 30, "duration_minutes": 30, "activity": "看书"}

    # List & tuple preserve only Mapping elements
    assert _iter_hour_slot_segments([seg_a, None, "bad", seg_b]) == [seg_a, seg_b]
    assert _iter_hour_slot_segments((seg_a, seg_b)) == [seg_a, seg_b]

    # Single dict without segments returns [entry]
    assert _iter_hour_slot_segments(seg_a) == [seg_a]

    # Dict with non-empty segments list extracts only Mapping items
    assert _iter_hour_slot_segments({"hour": 10, "segments": [seg_a, 123, seg_b]}) == [seg_a, seg_b]

    # Dict with empty segments list falls back to [entry]
    empty_seg_dict = {"room_id": "home_kitchen", "activity": "煮面", "segments": []}
    assert _iter_hour_slot_segments(empty_seg_dict) == [empty_seg_dict]

    # Unsupported types -> []
    assert _iter_hour_slot_segments(None) == []
    assert _iter_hour_slot_segments("invalid") == []
    assert _iter_hour_slot_segments(42) == []


def test_find_duplicate_meal_cooking_conflicts_sub_hour_segments() -> None:
    kitchens = {"home_kitchen"}
    peer_slots = [
        {
            "character_id": "char_a",
            "character_name": "林小满",
            "hour": 8,
            "start_minute": 0,
            "duration_minutes": 30,
            "room_id": "home_kitchen",
            "activity": "在厨房煎蛋配吐司做早餐",
            "detail_note": "",
        },
        {
            "character_id": "char_a",
            "character_name": "林小满",
            "hour": 10,
            "start_minute": 0,
            "duration_minutes": 45,
            "room_id": "home_kitchen",
            "activity": "在厨房煮红豆汤圆",
            "detail_note": "",
        },
        {
            "character_id": "char_a",
            "character_name": "林小满",
            "hour": 21,
            "start_minute": 0,
            "duration_minutes": 45,
            "room_id": "home_bath",
            "activity": "在浴室泡澡",
            "detail_note": "",
        },
    ]

    # 1) Hidden main-meal cooking inside 10:30-11:00 sub-segment is detected with exact minutes
    char_segments: dict[int, Any] = {
        10: [
            {
                "room_id": "home_living",
                "start_minute": 0,
                "duration_minutes": 30,
                "activity": "在客厅画画",
                "detail_note": "",
            },
            {
                "room_id": "home_kitchen",
                "start_minute": 30,
                "duration_minutes": 30,
                "activity": "在厨房煮番茄鸡蛋面",
                "detail_note": "",
            },
        ],
        # Also verify {"segments": [...]} envelope format works identically (11:15-11:30 conflicts with peer 10:00)
        11: {
            "segments": [
                {
                    "room_id": "home_living",
                    "start_minute": 0,
                    "duration_minutes": 15,
                    "activity": "在客厅收快递",
                    "detail_note": "",
                },
                {
                    "room_id": "home_kitchen",
                    "start_minute": 15,
                    "duration_minutes": 15,
                    "activity": "在厨房煮面条",
                    "detail_note": "",
                },
                {
                    "room_id": "home_living",
                    "start_minute": 30,
                    "duration_minutes": 30,
                    "activity": "在客厅看书",
                    "detail_note": "",
                },
            ]
        },
        # Bathroom sub-segments at 08:15-08:30 and 21:00-21:45 must NEVER conflict
        8: [
            {
                "room_id": "home_bath",
                "start_minute": 15,
                "duration_minutes": 15,
                "activity": "在浴室洗漱",
                "detail_note": "",
            },
            {
                "room_id": "home_bed_b",
                "start_minute": 30,
                "duration_minutes": 30,
                "activity": "在卧室整理衣服",
                "detail_note": "",
            },
        ],
        21: [
            {
                "room_id": "home_bath",
                "start_minute": 0,
                "duration_minutes": 45,
                "activity": "在浴室泡澡",
                "detail_note": "",
            },
            {
                "room_id": "home_bed_b",
                "start_minute": 45,
                "duration_minutes": 15,
                "activity": "吹头发准备睡了",
                "detail_note": "",
            },
        ],
    }

    conflicts = find_duplicate_meal_cooking_conflicts(
        char_segments,
        peer_slots,
        kitchen_room_ids=kitchens,
    )
    assert len(conflicts) == 2
    assert conflicts[0] == {
        "hour": 10,
        "start_minute": 30,
        "duration_minutes": 30,
        "activity": "在厨房煮番茄鸡蛋面",
        "peer_character_id": "char_a",
        "peer_name": "林小满",
        "peer_hour": 10,
        "peer_start_minute": 0,
        "peer_duration_minutes": 45,
        "peer_activity": "在厨房煮红豆汤圆",
    }
    assert conflicts[1] == {
        "hour": 11,
        "start_minute": 15,
        "duration_minutes": 15,
        "activity": "在厨房煮面条",
        "peer_character_id": "char_a",
        "peer_name": "林小满",
        "peer_hour": 10,
        "peer_start_minute": 0,
        "peer_duration_minutes": 45,
        "peer_activity": "在厨房煮红豆汤圆",
    }

    # 2) Non-cooking kitchen sub-segments (pouring water / reheating leftovers) + living room -> NO false positive
    non_conflict_segments = {
        10: [
            {
                "room_id": "home_kitchen",
                "start_minute": 0,
                "duration_minutes": 15,
                "activity": "去厨房倒一杯温水、热一下林小满留好的汤圆",
                "detail_note": "",
            },
            {
                "room_id": "home_living",
                "start_minute": 15,
                "duration_minutes": 45,
                "activity": "在客厅画画",
                "detail_note": "",
            },
        ],
    }
    assert (
        find_duplicate_meal_cooking_conflicts(
            non_conflict_segments,
            peer_slots,
            kitchen_room_ids=kitchens,
        )
        == []
    )

    # 3) Multiple conflicting cooking sub-segments in the same hour -> keep at most 1 representative
    # 3a) Peer at 11:00 -> 10:30-11:00 is closer to peer_hour=11 than 10:00-10:30
    multi_seg_hour = {
        10: [
            {
                "room_id": "home_kitchen",
                "start_minute": 0,
                "duration_minutes": 30,
                "activity": "在厨房煮鸡蛋面",
                "detail_note": "",
            },
            {
                "room_id": "home_kitchen",
                "start_minute": 30,
                "duration_minutes": 30,
                "activity": "在厨房炒蛋炒饭",
                "detail_note": "",
            },
        ],
    }
    peer_at_11 = [
        {
            "character_id": "char_a",
            "character_name": "林小满",
            "hour": 11,
            "room_id": "home_kitchen",
            "activity": "在厨房炒菜做午饭",
            "detail_note": "",
        }
    ]
    res_near_11 = find_duplicate_meal_cooking_conflicts(
        multi_seg_hour,
        peer_at_11,
        kitchen_room_ids=kitchens,
    )
    assert len(res_near_11) == 1
    assert res_near_11[0]["hour"] == 10
    assert res_near_11[0]["start_minute"] == 30
    assert res_near_11[0]["duration_minutes"] == 30
    assert res_near_11[0]["peer_start_minute"] == 0
    assert res_near_11[0]["peer_duration_minutes"] == 60

    # 3b) Equidistant from peer at 10:15 (10:00 vs 10:30, unsorted input) -> tie-break by start_minute ASC
    equidistant_hour = {
        10: [
            {
                "room_id": "home_kitchen",
                "start_minute": 30,
                "duration_minutes": 15,
                "activity": "在厨房炒蛋炒饭",
                "detail_note": "",
            },
            {
                "room_id": "home_kitchen",
                "start_minute": 0,
                "duration_minutes": 15,
                "activity": "在厨房煮鸡蛋面",
                "detail_note": "",
            },
        ],
    }
    peer_at_1015 = [
        {
            "character_id": "char_a",
            "character_name": "林小满",
            "hour": 10,
            "start_minute": 15,
            "duration_minutes": 15,
            "room_id": "home_kitchen",
            "activity": "在厨房煮红豆汤圆",
            "detail_note": "",
        }
    ]
    res_tie = find_duplicate_meal_cooking_conflicts(
        equidistant_hour,
        peer_at_1015,
        kitchen_room_ids=kitchens,
    )
    assert len(res_tie) == 1
    assert res_tie[0]["start_minute"] == 0
    assert res_tie[0]["duration_minutes"] == 15
    assert res_tie[0]["peer_start_minute"] == 15
    assert res_tie[0]["peer_duration_minutes"] == 15

    # 4) Locked hour suppresses all sub-hour cooking segments in that hour
    assert (
        find_duplicate_meal_cooking_conflicts(
            char_segments,
            peer_slots,
            kitchen_room_ids=kitchens,
            locked_hours={10, 11},
        )
        == []
    )


# =====================================================================
# 5. Parse & Validate Meal Plan JSON
# =====================================================================


def test_parse_and_validate_meal_plan_normal_fenced_name_mapping_and_clamping() -> None:
    valid_members = ["char_a", "char_b", "char_c"]
    name_to_id = {"林小满": "char_a", "苏清禾": "char_b", "沈夜": "char_c"}
    valid_rooms = {"home_living", "home_kitchen", "home_bath"}

    # 1) Normal JSON
    parsed = parse_and_validate_meal_plan(
        _sample_plan_json(),
        valid_member_ids=valid_members,
        char_name_to_id=name_to_id,
        valid_room_ids=valid_rooms,
        default_eat_room_id="home_living",
    )
    assert parsed is not None
    assert len(parsed["meals"]) == 2
    assert parsed["meals"][0]["cook_hour"] == 10
    assert parsed["meals"][0]["eat_hour"] == 11
    assert parsed["meals"][1]["chef_id"] == "char_b"
    assert parsed["meals"][1]["helper_ids"] == ["char_a"]
    assert "char_c" in parsed["solo_notes"]

    # 2) Markdown ```json fenced + Chinese names + abnormal eat_hour + invalid room + chef in helpers
    fenced_raw = (
        "好的，这是今日的家庭餐桌分工：\n"
        "```json\n"
        + json.dumps(
            {
                "summary": "  今天分工轻松自然  ",
                "meals": [
                    {
                        "meal_type": "晚饭",
                        "meal_label": "丰盛冬至晚饭超长标签截断测试测试",
                        "cook_hour": 18,
                        "eat_hour": 16,  # earlier than cook_hour -> normalized to 18
                        "menu": "红烧肉配青菜",
                        "chef_id": "苏清禾",
                        "helper_ids": ["苏清禾", "林小满", "林小满", "陌生路人"],
                        "diner_ids": ["林小满", "苏清禾", "沈夜", "不存在"],
                        "eat_room_id": "unknown_room_999",
                        "note": "一起开饭",
                    },
                    {
                        "meal_type": "breakfast",
                        "meal_label": "早饭",
                        "cook_hour": 9,
                        "eat_hour": 14,  # > cook_hour + 2 -> normalized to 10
                        "menu": "小米粥煎蛋",
                        "chef_id": "林小满",
                        "helper_ids": [],
                        "diner_ids": ["林小满", "苏清禾"],
                        "eat_room_id": "home_kitchen",
                        "note": "",
                    },
                ],
                "solo_notes": {
                    "沈夜": "下午起床热留饭",
                    "路人甲": "应被过滤",
                },
            },
            ensure_ascii=False,
        )
        + "\n```\n希望满意！"
    )
    parsed_fenced = parse_and_validate_meal_plan(
        fenced_raw,
        valid_member_ids=valid_members,
        char_name_to_id=name_to_id,
        valid_room_ids=valid_rooms,
        default_eat_room_id="home_living",
    )
    assert parsed_fenced is not None
    # Sorted chronologically by (cook_hour, eat_hour)
    assert [m["cook_hour"] for m in parsed_fenced["meals"]] == [9, 18]
    m_breakfast, m_dinner = parsed_fenced["meals"]
    assert m_breakfast["meal_type"] == "breakfast_brunch"
    assert m_breakfast["eat_hour"] == 10
    assert m_breakfast["chef_id"] == "char_a"
    assert m_breakfast["eat_room_id"] == "home_kitchen"

    assert m_dinner["meal_type"] == "dinner"
    assert len(m_dinner["meal_label"]) <= 12
    assert m_dinner["eat_hour"] == 18
    assert m_dinner["chef_id"] == "char_b"
    # Chef stripped from helper_ids, duplicates & unknown removed
    assert m_dinner["helper_ids"] == ["char_a"]
    assert m_dinner["diner_ids"] == ["char_a", "char_b", "char_c"]
    assert m_dinner["eat_room_id"] == "home_living"
    assert parsed_fenced["solo_notes"] == {"char_c": "下午起床热留饭"}


def test_parse_and_validate_meal_plan_rejects_24h_slots_and_invalid_payloads() -> None:
    valid_members = ["char_a", "char_b"]
    name_to_id = {"林小满": "char_a", "苏清禾": "char_b"}
    valid_rooms = {"home_living", "home_kitchen"}

    # Ordinary 24h schedule JSON with "slots" must be rejected
    schedule_24h_json = json.dumps(
        {
            "weather": "多云转晴",
            "slots": [
                {"hour": 8, "room_id": "home_kitchen", "activity": "做早饭"},
                {"hour": 12, "room_id": "home_living", "activity": "看书"},
            ],
        },
        ensure_ascii=False,
    )
    assert (
        parse_and_validate_meal_plan(
            schedule_24h_json,
            valid_member_ids=valid_members,
            char_name_to_id=name_to_id,
            valid_room_ids=valid_rooms,
            default_eat_room_id="home_living",
        )
        is None
    )

    # Empty meals list -> None
    assert (
        parse_and_validate_meal_plan(
            '{"meals": [], "summary": "空"}',
            valid_member_ids=valid_members,
            char_name_to_id=name_to_id,
            valid_room_ids=valid_rooms,
            default_eat_room_id="home_living",
        )
        is None
    )

    # All chefs unknown -> None
    assert (
        parse_and_validate_meal_plan(
            '{"meals": [{"cook_hour": 12, "eat_hour": 12, "menu": "炒饭", "chef_id": "stranger"}]}',
            valid_member_ids=valid_members,
            char_name_to_id=name_to_id,
            valid_room_ids=valid_rooms,
            default_eat_room_id="home_living",
        )
        is None
    )

    # Garbage non-JSON -> None
    assert (
        parse_and_validate_meal_plan(
            "对不起我无法生成",
            valid_member_ids=valid_members,
            char_name_to_id=name_to_id,
            valid_room_ids=valid_rooms,
            default_eat_room_id="home_living",
        )
        is None
    )


# =====================================================================
# 6. ensure_household_meal_plan: Real SQLite Caching, Pruning & Fallbacks
# =====================================================================


async def test_ensure_household_meal_plan_sqlite_cache_force_and_pruning(tmp_path: Path) -> None:
    db = await _init_test_db(tmp_path)
    try:
        rooms = _sample_tide_home_rooms()
        group = resolve_household_groups(
            {"char_a": "home_bed_a", "char_b": "home_bed_b", "char_c": "home_bed_c"},
            rooms,
        )["home"]

        # Pre-seed an 8-day-old entry (should be pruned) and a 3-day-old entry (should be retained)
        await db.set_config(
            HOUSEHOLD_MEAL_PLANS_CONFIG_KEY,
            {
                "2026-12-10:home": {
                    "target_date": "2026-12-10",
                    "place_id": "home",
                    "member_ids": ["char_a", "char_b", "char_c"],
                    "meals": [{"cook_hour": 12, "eat_hour": 12, "menu": "旧餐", "chef_id": "char_a"}],
                },
                "2026-12-19:home": {
                    "target_date": "2026-12-19",
                    "place_id": "home",
                    "member_ids": ["char_a", "char_b", "char_c"],
                    "meals": [{"cook_hour": 12, "eat_hour": 12, "menu": "近餐", "chef_id": "char_b"}],
                },
            },
        )

        class _CountingLLM:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            async def complete(
                self,
                *,
                purpose: str,
                system_prompt: str,
                messages: list[dict[str, Any]],
                manifest: dict[str, Any],
                character_id: str | None = None,
                params: dict[str, Any] | None = None,
            ) -> _FakeLLMResult:
                self.calls.append(
                    {
                        "purpose": purpose,
                        "system_prompt": system_prompt,
                        "messages": messages,
                        "manifest": manifest,
                        "character_id": character_id,
                        "params": params,
                    }
                )
                version = len(self.calls)
                return _FakeLLMResult(
                    content=_sample_plan_json(summary=f"第{version}版家庭餐桌分工"),
                    trace_id=f"trace_v{version}",
                )

        llm = _CountingLLM()
        briefs = [
            {"character_id": "char_a", "name": "林小满", "routine_hint": "早睡早起"},
            {"character_id": "char_b", "name": "苏清禾", "routine_hint": "正常作息，擅长炖汤"},
            {"character_id": "char_c", "name": "沈夜", "routine_hint": "夜猫子，下午15点起床"},
        ]

        # First call -> invokes LLM once and persists to SQLite
        plan1 = await ensure_household_meal_plan(
            db,
            llm,
            group=group,
            target_date="2026-12-22",
            world_name="潮汐小镇",
            calendar_summary="2026-12-22 冬至",
            existing_weather="晴冷有微风",
            fridge_notes=["冰箱里有冬至黑芝麻和红豆汤圆"],
            member_briefs=briefs,
            valid_room_ids=set(rooms.keys()),
        )
        assert plan1 is not None
        assert len(llm.calls) == 1
        assert llm.calls[0]["purpose"] == "schedule_planner"
        assert llm.calls[0]["character_id"] is None
        assert llm.calls[0]["params"]["disable_thinking"] is True
        assert plan1["target_date"] == "2026-12-22"
        assert plan1["place_id"] == "home"
        assert plan1["trace_id"] == "trace_v1"
        assert plan1["summary"] == "第1版家庭餐桌分工"

        # Old (>7d) cache pruned; recent (<=7d) and new cache retained in SQLite
        raw_store = await db.get_config(HOUSEHOLD_MEAL_PLANS_CONFIG_KEY, {})
        assert "2026-12-10:home" not in raw_store
        assert "2026-12-19:home" in raw_store
        assert "2026-12-22:home" in raw_store
        assert MAX_RETAINED_MEAL_PLAN_DAYS == 7

        # Second call -> hits SQLite cache, 0 extra LLM calls
        plan2 = await ensure_household_meal_plan(
            db,
            llm,
            group=group,
            target_date="2026-12-22",
            world_name="潮汐小镇",
            calendar_summary="2026-12-22 冬至",
            existing_weather="晴冷有微风",
            fridge_notes=[],
            member_briefs=briefs,
            valid_room_ids=set(rooms.keys()),
        )
        assert plan2 == plan1
        assert len(llm.calls) == 1

        # Cache loader rejects mismatched member_ids set
        assert (
            await load_cached_household_meal_plan(db, "2026-12-22", "home", ["char_a", "char_b"])
            is None
        )
        # Cache loader accepts same member set regardless of order
        assert (
            await load_cached_household_meal_plan(
                db, "2026-12-22", "home", ["char_c", "char_b", "char_a"]
            )
            == plan1
        )

        # force_regenerate=True refreshes cache via LLM
        plan3 = await ensure_household_meal_plan(
            db,
            llm,
            group=group,
            target_date="2026-12-22",
            world_name="潮汐小镇",
            calendar_summary="2026-12-22 冬至",
            existing_weather="晴冷有微风",
            fridge_notes=[],
            member_briefs=briefs,
            valid_room_ids=set(rooms.keys()),
            force_regenerate=True,
        )
        assert plan3 is not None
        assert len(llm.calls) == 2
        assert plan3["summary"] == "第2版家庭餐桌分工"
        assert plan3["trace_id"] == "trace_v2"
        cached_after = await load_cached_household_meal_plan(
            db, "2026-12-22", "home", group.member_ids
        )
        assert cached_after is not None
        assert cached_after["summary"] == "第2版家庭餐桌分工"
    finally:
        await db.close()


async def test_ensure_household_meal_plan_concurrent_lock_and_stub_without_params(
    tmp_path: Path,
) -> None:
    db = await _init_test_db(tmp_path)
    try:
        rooms = _sample_tide_home_rooms()
        group = resolve_household_groups(
            {"char_a": "home_bed_a", "char_b": "home_bed_b", "char_c": "home_bed_c"},
            rooms,
        )["home"]

        class _MinimalSignatureSlowLLM:
            """Deliberately omits ``params`` kwarg to verify inspect.signature filtering."""

            def __init__(self) -> None:
                self.call_count = 0

            async def complete(
                self,
                *,
                purpose: str,
                system_prompt: str,
                messages: list[dict[str, Any]],
                manifest: dict[str, Any],
                character_id: str | None = None,
            ) -> _FakeLLMResult:
                self.call_count += 1
                await asyncio.sleep(0.05)
                return _FakeLLMResult(content=_sample_plan_json(), trace_id="trace_concurrent")

        llm = _MinimalSignatureSlowLLM()
        briefs = [
            {"character_id": "char_a", "name": "林小满"},
            {"character_id": "char_b", "name": "苏清禾"},
            {"character_id": "char_c", "name": "沈夜"},
        ]

        results = await asyncio.gather(
            *(
                ensure_household_meal_plan(
                    db,
                    llm,
                    group=group,
                    target_date="2026-12-23",
                    world_name="潮汐小镇",
                    calendar_summary="",
                    existing_weather="",
                    fridge_notes=[],
                    member_briefs=briefs,
                    valid_room_ids=set(rooms.keys()),
                )
                for _ in range(3)
            )
        )
        assert llm.call_count == 1
        assert all(r is not None and r["trace_id"] == "trace_concurrent" for r in results)
    finally:
        await db.close()


async def test_ensure_household_meal_plan_graceful_degradation(tmp_path: Path) -> None:
    db = await _init_test_db(tmp_path)
    try:
        rooms = _sample_tide_home_rooms()
        group = resolve_household_groups(
            {"char_a": "home_bed_a", "char_b": "home_bed_b", "char_c": "home_bed_c"},
            rooms,
        )["home"]
        briefs = [
            {"character_id": "char_a", "name": "林小满"},
            {"character_id": "char_b", "name": "苏清禾"},
            {"character_id": "char_c", "name": "沈夜"},
        ]

        # 1) Timeout -> returns None
        class _TimeoutLLM:
            async def complete(self, **kwargs: Any) -> _FakeLLMResult:
                await asyncio.sleep(0.5)
                return _FakeLLMResult(content=_sample_plan_json())

        assert (
            await ensure_household_meal_plan(
                db,
                _TimeoutLLM(),
                group=group,
                target_date="2026-12-24",
                world_name="潮汐小镇",
                calendar_summary="",
                existing_weather="",
                fridge_notes=[],
                member_briefs=briefs,
                valid_room_ids=set(rooms.keys()),
                timeout_seconds=0.05,
            )
            is None
        )

        # 2) Exception -> returns None
        class _ErrorLLM:
            async def complete(self, **kwargs: Any) -> _FakeLLMResult:
                raise RuntimeError("upstream 503")

        assert (
            await ensure_household_meal_plan(
                db,
                _ErrorLLM(),
                group=group,
                target_date="2026-12-24",
                world_name="潮汐小镇",
                calendar_summary="",
                existing_weather="",
                fridge_notes=[],
                member_briefs=briefs,
                valid_room_ids=set(rooms.keys()),
            )
            is None
        )

        # 3) Malformed / invalid JSON -> returns None
        class _InvalidJSONLLM:
            async def complete(self, **kwargs: Any) -> _FakeLLMResult:
                return _FakeLLMResult(content='{"slots": [{"hour": 9, "activity": "做饭"}]}')

        assert (
            await ensure_household_meal_plan(
                db,
                _InvalidJSONLLM(),
                group=group,
                target_date="2026-12-24",
                world_name="潮汐小镇",
                calendar_summary="",
                existing_weather="",
                fridge_notes=[],
                member_briefs=briefs,
                valid_room_ids=set(rooms.keys()),
            )
            is None
        )

        # 4) llm_client is None -> returns None
        assert (
            await ensure_household_meal_plan(
                db,
                None,
                group=group,
                target_date="2026-12-24",
                world_name="潮汐小镇",
                calendar_summary="",
                existing_weather="",
                fridge_notes=[],
                member_briefs=briefs,
                valid_room_ids=set(rooms.keys()),
            )
            is None
        )
    finally:
        await db.close()


# =====================================================================
# 7. Formatting Helpers (4 Perspectives + Peer Kitchen Timeline)
# =====================================================================


def test_format_household_meal_plan_for_character_all_perspectives() -> None:
    rooms = _sample_tide_home_rooms()
    group = resolve_household_groups(
        {"char_a": "home_bed_a", "char_b": "home_bed_b", "char_c": "home_bed_c"},
        rooms,
    )["home"]
    char_names = {"char_a": "林小满", "char_b": "苏清禾", "char_c": "沈夜"}

    plan = parse_and_validate_meal_plan(
        _sample_plan_json(),
        valid_member_ids=["char_a", "char_b", "char_c"],
        char_name_to_id={v: k for k, v in char_names.items()},
        valid_room_ids=set(rooms.keys()),
        default_eat_room_id="home_living",
    )
    assert plan is not None
    plan["place_name"] = "海边小屋"

    # Empty / None -> ""
    assert (
        format_household_meal_plan_for_character(
            None, character_id="char_a", char_name_map=char_names, valid_rooms=rooms, group=group
        )
        == ""
    )
    assert (
        format_household_meal_plan_for_character(
            {"meals": []}, character_id="char_a", char_name_map=char_names, valid_rooms=rooms, group=group
        )
        == ""
    )

    # Perspective 1: char_a (Chef for brunch, Helper for dinner)
    text_a = format_household_meal_plan_for_character(
        plan, character_id="char_a", char_name_map=char_names, valid_rooms=rooms, group=group
    )
    assert "【你是主厨】" in text_a
    assert "红豆汤圆配热豆浆" in text_a
    assert "【你是打下手】" in text_a
    assert "帮 苏清禾 备菜打下手" in text_a
    assert "不要在饭还没熟时提前吃完" in text_a
    assert "你的个人作息/自由用餐提示" not in text_a

    # Perspective 2: char_b (Diner/leftover for brunch, Chef for dinner)
    text_b = format_household_meal_plan_for_character(
        plan, character_id="char_b", char_name_map=char_names, valid_rooms=rooms, group=group
    )
    assert "【你一起吃/吃留好的热饭】" in text_b
    assert "林小满" in text_b
    assert "【你是主厨】" in text_b
    assert "林小满会来打下手" in text_b

    # Perspective 3: char_c (Non-participant for brunch + Night owl solo_notes + Diner for dinner)
    text_c = format_household_meal_plan_for_character(
        plan, character_id="char_c", char_name_map=char_names, valid_rooms=rooms, group=group
    )
    assert "【你不参与本餐】" in text_c
    assert "【你一起吃/吃留好的热饭】" in text_c
    assert "【你的个人作息/自由用餐提示】" in text_c
    assert "下午15点醒来" in text_c


def test_format_peer_household_kitchen_text_sorted_and_clean() -> None:
    rooms = _sample_tide_home_rooms()
    assert format_peer_household_kitchen_text([], rooms) == ""

    rendered = format_peer_household_kitchen_text(
        [
            {
                "character_id": "char_b",
                "character_name": "苏清禾",
                "hour": 18,
                "room_id": "home_kitchen",
                "activity": "在厨房炖排骨汤准备晚饭",
                "detail_note": "等19点开饭",
            },
            {
                "character_id": "char_a",
                "character_name": "林小满",
                "hour": 10,
                "room_id": "home_kitchen",
                "activity": "在厨房煮红豆汤圆",
                "detail_note": "",
            },
            {
                "character_id": "char_a",
                "character_name": "林小满",
                "hour": 19,
                "room_id": "home_living",
                "activity": "在客厅一起吃晚饭",
                "detail_note": "",
            },
        ],
        rooms,
    )
    lines = rendered.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("- 10:00 | 林小满 | 厨房(home_kitchen) | 在厨房煮红豆汤圆")
    assert lines[1].startswith("- 18:00 | 苏清禾 | 厨房(home_kitchen) | 在厨房炖排骨汤准备晚饭（等19点开饭）")
    assert lines[2].startswith("- 19:00 | 林小满 | 客厅(home_living) | 在客厅一起吃晚饭")


def test_format_peer_household_kitchen_text_sub_hour_and_midnight_boundary() -> None:
    rooms = _sample_tide_home_rooms()
    rendered = format_peer_household_kitchen_text(
        [
            {
                "character_id": "char_c",
                "character_name": "沈夜",
                "hour": 23,
                "start_minute": 30,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "在厨房煮宵夜面",
                "detail_note": "",
            },
            {
                "character_id": "char_b",
                "character_name": "苏清禾",
                "hour": 10,
                "start_minute": 30,
                "duration_minutes": 30,
                "room_id": "home_living",
                "activity": "在客厅一起吃早午餐",
                "detail_note": "",
            },
            {
                "character_id": "char_a",
                "character_name": "林小满",
                "hour": 12,
                "room_id": "home_kitchen",
                "activity": "在厨房炒菜做午饭",
                "detail_note": "",
            },
            {
                "character_id": "char_a",
                "character_name": "林小满",
                "hour": 10,
                "start_minute": 0,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "在厨房煮红豆汤圆",
                "detail_note": "留了一碗在保温锅",
            },
            {
                "character_id": "char_b",
                "character_name": "苏清禾",
                "hour": 10,
                "start_minute": 0,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "在厨房帮忙摆碗筷",
                "detail_note": "",
            },
            {
                "character_id": "char_a",
                "character_name": "林小满",
                "hour": 23,
                "start_minute": 0,
                "duration_minutes": 60,
                "room_id": "home_kitchen",
                "activity": "在厨房收拾台面",
                "detail_note": "",
            },
        ],
        rooms,
    )
    lines = rendered.splitlines()
    assert lines == [
        "- 10:00-10:30 | 林小满 | 厨房(home_kitchen) | 在厨房煮红豆汤圆（留了一碗在保温锅）",
        "- 10:00-10:30 | 苏清禾 | 厨房(home_kitchen) | 在厨房帮忙摆碗筷",
        "- 10:30-11:00 | 苏清禾 | 客厅(home_living) | 在客厅一起吃早午餐",
        "- 12:00 | 林小满 | 厨房(home_kitchen) | 在厨房炒菜做午饭",
        "- 23:00 | 林小满 | 厨房(home_kitchen) | 在厨房收拾台面",
        "- 23:30-24:00 | 沈夜 | 厨房(home_kitchen) | 在厨房煮宵夜面",
    ]
