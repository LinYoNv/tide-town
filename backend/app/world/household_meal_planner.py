"""Single-source-of-truth household meal coordination & duplicate cooking detector (Scheme B).

Design guarantees:
- Zero circular dependency: completely standalone, never imports ``ScheduleService``.
- Strictly scoped to shared home kitchen / dining table coordination; NEVER restricts or
  blocks bathroom (``bath``) or other non-kitchen encounters between cohabiting family members.
- Deterministic daily first-mover rotation per ``(target_date, place_id)``.
- Single-source predicate ``is_independent_cooking_slot`` separating true independent meal
  cooking from collaboration (打下手/帮忙/一起做), eating/reheating leftovers, and light drinks.
- Graceful fail-open degradation: any timeout, LLM error, or malformed response in
  ``ensure_household_meal_plan`` logs a warning and returns ``None`` so scheduling falls back
  cleanly without ever crashing.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable
from weakref import WeakKeyDictionary

logger = logging.getLogger(__name__)

HOUSEHOLD_MEAL_PLANS_CONFIG_KEY = "household_meal_plans_by_date"
MAX_RETAINED_MEAL_PLAN_DAYS = 7

__all__ = [
    "HOUSEHOLD_MEAL_PLANS_CONFIG_KEY",
    "MAX_RETAINED_MEAL_PLAN_DAYS",
    "HouseholdGroup",
    "ensure_household_meal_plan",
    "find_duplicate_meal_cooking_conflicts",
    "format_household_meal_plan_for_character",
    "format_peer_household_kitchen_text",
    "is_household_meal_reference_slot",
    "is_independent_cooking_slot",
    "is_kitchen_room",
    "is_living_room",
    "load_cached_household_meal_plan",
    "order_household_members_for_date",
    "parse_and_validate_meal_plan",
    "resolve_household_groups",
]

_MAX_MEALS_PER_PLAN = 6
_COOKING_CONFLICT_MIN_HOUR = 6
_COOKING_CONFLICT_MAX_HOUR = 22
_COOKING_CONFLICT_HOUR_WINDOW = 1

_BASEMENT_FLOOR_ID_RE = re.compile(r"^b\d+")
_AUTO_SCHEDULE_EXCLUDED_ROOM_ID_TOKENS: tuple[str, ...] = ("secret_basement", "basement")
_AUTO_SCHEDULE_EXCLUDED_ROOM_NAME_TOKENS: tuple[str, ...] = ("地下室", "密室")

# Per-event-loop locks keyed by (target_date, place_id) to coalesce concurrent plan requests
# without leaking locks across short-lived test loops.
_MEAL_PLAN_LOCKS: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[tuple[str, str], asyncio.Lock]
] = WeakKeyDictionary()
_MAX_LOCK_ENTRIES_PER_LOOP = 64

_VALID_MEAL_TYPES: frozenset[str] = frozenset({"breakfast_brunch", "lunch", "dinner", "other"})
_MEAL_TYPE_ALIASES: dict[str, str] = {
    "breakfast_brunch": "breakfast_brunch",
    "breakfast": "breakfast_brunch",
    "brunch": "breakfast_brunch",
    "早饭": "breakfast_brunch",
    "早餐": "breakfast_brunch",
    "早午餐": "breakfast_brunch",
    "lunch": "lunch",
    "午饭": "lunch",
    "午餐": "lunch",
    "中饭": "lunch",
    "中餐": "lunch",
    "dinner": "dinner",
    "supper": "dinner",
    "晚饭": "dinner",
    "晚餐": "dinner",
    "other": "other",
}
_DEFAULT_MEAL_LABELS: dict[str, str] = {
    "breakfast_brunch": "早午餐",
    "lunch": "午饭",
    "dinner": "晚饭",
    "other": "正餐",
}

# ---------------------------------------------------------------------------
# Kitchen Cooking & Household Meal Recognition Regexes (Single Source of Truth)
# ---------------------------------------------------------------------------

# Tier 1: Unambiguous collaboration, co-cooking, or eating/reheating leftovers.
# Matching anywhere in activity or detail_note excludes the slot from independent cooking.
_STRONG_NON_INDEPENDENT_RE = re.compile(
    r"打下手"
    r"|帮.{0,4}(?:备菜|做饭|煮|洗菜|切菜|下厨|忙)"
    r"|帮忙"
    r"|一起(?:在厨房)?(?:做|煮|炒|炖|煲|包|准备|下厨)"
    r"|合做"
    r"|蹭饭"
    r"|吃.{0,6}留"
    r"|热.{0,6}留"
    r"|吃现成"
    r"|热现成"
    r"|回温"
    r"|热一下"
)

# Tier 2: Shared dining & auxiliary kitchen chores.
# Matching in activity always excludes the slot; matching only in detail_note excludes the slot
# unless activity itself already clearly denotes independent main-meal cooking (so a chef's
# detail_note like "煮好后端菜叫大家一起吃" does not erase their cooking slot).
_CHORE_OR_DINING_EXCLUSION_RE = re.compile(
    r"一起(?:吃|享用|开饭)"
    r"|同桌"
    r"|端菜"
    r"|摆碗筷"
    r"|洗碗"
    r"|收拾碗筷"
    r"|刷碗"
    r"|调蘸料"
    r"|切水果"
)

_DIRECT_MEAL_COOKING_RE = re.compile(
    r"做饭|做早饭|做早餐|做早午餐|做午饭|做午餐|做晚饭|做晚餐"
    r"|下厨|炒菜|煮面|煮饺子|煮水饺|煮汤圆|煮馄饨|煮粥|煮饭"
    r"|炖菜|炖汤|煲汤|煲粥|煎蛋|炒饭|包饺子|包水饺|包馄饨"
    r"|备菜做饭|准备晚餐|准备晚饭|准备午餐|准备午饭|准备早餐|准备早饭|准备早午餐"
)

_COOKING_VERB_PART = r"(?:做|煮|炒|炖|煲|煎|烤|蒸|焖|熬|准备|下厨|开火|包)"
_STAPLE_OR_MEAL_NOUN_PART = (
    r"(?:"
    r"(?:早饭|早餐|早午餐|午饭|午餐|晚饭|晚餐|正餐|饭)(?!后|盒|卡|票|桌|厅|馆|店)"
    r"|主食|便当|简餐|餐食|火锅|饭菜"
    r"|汤圆|水饺|饺子|馄饨|云吞|三明治|意面|面条|汤面|拌面|炒面|拉面|米粉|米线|包子|馒头|煎饼|吐司"
    r"|(?<!买)(?<!择)(?<!洗)(?<!切)菜(?!谱|单|市|场|篮)"
    r"|粥|肉|鱼"
    r"|(?<![台桌地里外前后上表水门方界画局封页])面(?![具巾膜积前部向对])"
    r"|(?<!酸梅)(?<!姜)汤(?!匙|勺)"
    r"|(?<!蛋)蛋(?!糕|挞|卷)"
    r"|(?:一锅|一碗|一盘|一顿)(?!.{0,4}(?:牛奶|红莓汁|果茶|奶茶|花茶|红茶|绿茶|姜茶|姜汤|酸梅汤|糖水|咖啡|可可|蜂蜜水|温水|白水|茶|热饮|水果|点心|零食))"
    r")"
)
_CLAUSE_MEAL_COOKING_RE = re.compile(
    rf"{_COOKING_VERB_PART}[^，,。；;！!？?\n]{{0,12}}{_STAPLE_OR_MEAL_NOUN_PART}"
)

_LIGHT_DRINK_OR_SNACK_RE = re.compile(
    r"热牛奶|热红莓汁|倒水|喝水|接水|泡茶|冲茶|煮茶|喝茶|泡咖啡|冲咖啡|热可可|蜂蜜水|热饮"
    r"|拿零食|找宵夜|吃点心|切水果|吃水果|温水|白开水|倒杯|果茶|奶茶|花茶|红茶|解渴|润喉"
)

_KITCHEN_MEAL_OR_PREP_CUE_RE = re.compile(
    r"做饭|下厨|开火|备菜|打下手|帮.{0,4}(?:备菜|做饭|煮|洗菜|切菜|下厨|厨|忙)|帮忙"
    r"|早饭|早餐|早午餐|午饭|午餐|晚饭|晚餐|正餐|主食|饭菜|简餐|便当|餐食|火锅"
    r"|汤圆|水饺|饺子|馄饨|面条|煮面|炒菜|炖汤|煲汤|煮粥|煮饭|炒饭|煎蛋"
    r"|开饭|吃饭|用餐|享用|留饭|留好|留着|热饭|现成|回温|端菜|摆碗筷|洗碗|收拾碗筷"
)

_LIVING_DINING_CUE_RE = re.compile(
    r"开饭|吃饭|用餐|聚餐|吃正餐"
    r"|(?:吃|用|享用)(?:早饭|早餐|早午餐|午饭|午餐|晚饭|晚餐|正餐|简餐|便当|热饭)"
    r"|(?:吃|享用).{0,6}(?:汤圆|水饺|饺子|馄饨|面条|饭菜|火锅|留好|炒菜|热菜|粥|面)"
    r"|一起吃(?:饭|早|午|晚|饺子|汤圆|面|火锅)"
    r"|围桌|同桌.{0,6}(?:吃|饭|餐)|摆碗筷|端菜上桌"
)


# ---------------------------------------------------------------------------
# Public Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HouseholdGroup:
    place_id: str
    place_name: str
    kitchen_room_ids: tuple[str, ...]
    living_room_ids: tuple[str, ...]
    member_ids: tuple[str, ...]


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _truncate_clean(text: str, max_len: int) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "").strip())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len].rstrip()


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Tolerantly extract a JSON object from LLM text (strips markdown fences/prose)."""
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response")

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        fenced = fence_match.group(1).strip()
        try:
            parsed_fenced = json.loads(fenced)
            if isinstance(parsed_fenced, dict):
                return parsed_fenced
        except json.JSONDecodeError:
            text = fenced

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in LLM response")
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : idx + 1]
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                    break

    raise ValueError("Failed to parse valid JSON object from LLM response")


def _is_room_excluded_for_auto_schedule(
    room: Mapping[str, Any] | None,
    *,
    fallback_room_id: str = "",
) -> bool:
    """Mirror ``is_auto_schedule_excluded_room`` semantics without importing schedule_service."""
    if not isinstance(room, Mapping):
        return False
    excluded_flag = room.get("auto_schedule_excluded")
    if excluded_flag is not None and bool(excluded_flag):
        return True

    norm_role = str(room.get("room_role") or "").strip().lower()
    if norm_role == "private_excluded":
        return True
    if norm_role and norm_role != "general":
        return False

    norm_rid = str(room.get("id") or room.get("room_id") or fallback_room_id or "").strip().lower()
    if norm_rid == "home_secret_basement" or any(
        tok in norm_rid for tok in _AUTO_SCHEDULE_EXCLUDED_ROOM_ID_TOKENS
    ):
        return True

    norm_fid = str(room.get("floor_id") or "").strip().lower()
    if norm_fid == "b1" or (bool(norm_fid) and _BASEMENT_FLOOR_ID_RE.match(norm_fid) is not None):
        return True

    norm_name = str(room.get("room_name") or room.get("name") or "").strip()
    if norm_name and any(tok in norm_name for tok in _AUTO_SCHEDULE_EXCLUDED_ROOM_NAME_TOKENS):
        return True

    return False


def _parse_hour_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    text = str(value).strip()
    if not text:
        return None
    if ":" in text:
        text = text.split(":", 1)[0].strip()
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    return None


def _parse_int_value(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    text = str(value).strip()
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    return None


def _extract_slot_minutes(slot: Mapping[str, Any]) -> tuple[int, int]:
    """Extract normalized ``(start_minute, duration_minutes)`` defaulting to ``(0, 60)``."""
    raw_sm = _parse_int_value(slot.get("start_minute"))
    start_minute = raw_sm if raw_sm is not None and 0 <= raw_sm <= 59 else 0

    raw_dm = _parse_int_value(slot.get("duration_minutes"))
    duration_minutes = raw_dm if raw_dm is not None and raw_dm > 0 else 60
    return start_minute, min(60, duration_minutes)


def _format_slot_time_prefix(
    hour: int,
    start_minute: int = 0,
    duration_minutes: int = 60,
) -> str:
    """Format ``HH:00`` for full-hour slots or ``HH:MM-HH:MM`` for sub-hour segments."""
    if start_minute == 0 and duration_minutes == 60:
        return f"{hour:02d}:00"
    end_total = min(60, start_minute + duration_minutes)
    if end_total >= 60:
        end_h = hour + 1
        end_m = 0
    else:
        end_h = hour
        end_m = end_total
    return f"{hour:02d}:{start_minute:02d}-{end_h:02d}:{end_m:02d}"


def _iter_hour_slot_segments(hour_entry: Any) -> list[Mapping[str, Any]]:
    """Normalize an hour slot entry (single dict, ``segments`` envelope, or list/tuple) to mappings."""
    if isinstance(hour_entry, (list, tuple)):
        return [item for item in hour_entry if isinstance(item, Mapping)]
    if isinstance(hour_entry, Mapping):
        raw_segments = hour_entry.get("segments")
        if isinstance(raw_segments, list) and raw_segments:
            return [item for item in raw_segments if isinstance(item, Mapping)]
        return [hour_entry]
    return []


def _parse_iso_date(raw: str) -> date | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _filter_callable_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs to parameters accepted by ``fn`` (safe for stubbed ``llm_client.complete``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    accepted = {
        name
        for name, param in sig.parameters.items()
        if param.kind != inspect.Parameter.POSITIONAL_ONLY
    }
    return {k: v for k, v in kwargs.items() if k in accepted}


def _get_meal_plan_lock(target_date: str, place_id: str) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    bucket = _MEAL_PLAN_LOCKS.get(loop)
    if bucket is None:
        bucket = {}
        _MEAL_PLAN_LOCKS[loop] = bucket
    if len(bucket) >= _MAX_LOCK_ENTRIES_PER_LOOP:
        stale_keys = [k for k, lk in bucket.items() if not lk.locked() and k != (target_date, place_id)]
        for k in stale_keys[: max(1, len(bucket) // 2)]:
            bucket.pop(k, None)
    key = (str(target_date), str(place_id))
    lock = bucket.get(key)
    if lock is None:
        lock = asyncio.Lock()
        bucket[key] = lock
    return lock


def _matches_main_meal_cooking_text(text: str) -> bool:
    if not text:
        return False
    if _DIRECT_MEAL_COOKING_RE.search(text):
        return True
    return bool(_CLAUSE_MEAL_COOKING_RE.search(text))


# ---------------------------------------------------------------------------
# 1. Household Grouping & Daily Rotation (Pure Functions)
# ---------------------------------------------------------------------------


def is_kitchen_room(room: dict[str, Any] | None) -> bool:
    """Return True iff ``room`` represents a kitchen room."""
    if not isinstance(room, Mapping):
        return False
    role = str(room.get("room_role") or "").strip().lower()
    if role == "kitchen":
        return True
    if role and role != "general":
        return False
    rid = str(room.get("id") or room.get("room_id") or "").strip().lower()
    rname = str(room.get("room_name") or room.get("name") or "").strip()
    return ("kitchen" in rid) or ("厨房" in rname)


def is_living_room(room: dict[str, Any] | None) -> bool:
    """Return True iff ``room`` represents a living/dining room."""
    if not isinstance(room, Mapping):
        return False
    role = str(room.get("room_role") or "").strip().lower()
    if role == "living":
        return True
    if role and role != "general":
        return False
    rid = str(room.get("id") or room.get("room_id") or "").strip().lower()
    rname = str(room.get("room_name") or room.get("name") or "").strip()
    return (
        ("living" in rid)
        or ("dining" in rid)
        or ("客厅" in rname)
        or ("餐厅" in rname)
    )


def resolve_household_groups(
    bedroom_by_char: dict[str, str],
    valid_rooms: dict[str, dict[str, Any]],
) -> dict[str, HouseholdGroup]:
    """Group cohabiting characters by shared ``place_id`` when >=2 share a non-excluded kitchen."""
    if not bedroom_by_char or not valid_rooms:
        return {}

    members_by_place: dict[str, list[str]] = {}
    for raw_cid, raw_bed_id in bedroom_by_char.items():
        cid = str(raw_cid or "").strip()
        bed_id = str(raw_bed_id or "").strip()
        if not cid or not bed_id:
            continue
        bed_room = valid_rooms.get(bed_id)
        if not isinstance(bed_room, Mapping):
            continue
        place_id = str(bed_room.get("place_id") or "").strip()
        if not place_id:
            continue
        bucket = members_by_place.setdefault(place_id, [])
        if cid not in bucket:
            bucket.append(cid)

    if not members_by_place:
        return {}

    kitchens_by_place: dict[str, list[str]] = {}
    livings_by_place: dict[str, list[str]] = {}
    place_names: dict[str, str] = {}

    for room_key, room in valid_rooms.items():
        if not isinstance(room, Mapping):
            continue
        place_id = str(room.get("place_id") or "").strip()
        if not place_id:
            continue
        rid = str(room.get("id") or room.get("room_id") or room_key or "").strip()
        if not rid:
            continue
        pname = str(room.get("place_name") or "").strip()
        if pname and place_id not in place_names:
            place_names[place_id] = pname

        # Ensure id fallback is visible to room predicates even when caller omits room["id"].
        room_view: dict[str, Any] = dict(room)
        room_view.setdefault("id", rid)
        if _is_room_excluded_for_auto_schedule(room_view, fallback_room_id=rid):
            continue

        if is_kitchen_room(room_view):
            k_list = kitchens_by_place.setdefault(place_id, [])
            if rid not in k_list:
                k_list.append(rid)
        elif is_living_room(room_view):
            l_list = livings_by_place.setdefault(place_id, [])
            if rid not in l_list:
                l_list.append(rid)

    groups: dict[str, HouseholdGroup] = {}
    for place_id, members in members_by_place.items():
        if len(members) < 2:
            continue
        kitchens = kitchens_by_place.get(place_id) or []
        if not kitchens:
            continue
        livings = livings_by_place.get(place_id) or []
        groups[place_id] = HouseholdGroup(
            place_id=place_id,
            place_name=place_names.get(place_id) or place_id,
            kitchen_room_ids=tuple(kitchens),
            living_room_ids=tuple(livings),
            member_ids=tuple(members),
        )
    return groups


def order_household_members_for_date(
    member_ids: list[str] | tuple[str, ...],
    target_date: str,
    place_id: str = "",
) -> list[str]:
    """Deterministically rotate household member order by ``(target_date, place_id)``.

    Guarantees strict idempotence on the same ``(target_date, place_id)`` regardless of input
    ordering, and guarantees fair daily first-mover rotation across consecutive dates.
    """
    sorted_members = sorted({str(cid).strip() for cid in member_ids if str(cid or "").strip()})
    count = len(sorted_members)
    if count <= 1:
        return sorted_members

    parsed_date = _parse_iso_date(target_date)
    if parsed_date is not None:
        place_digest = hashlib.sha256(f"household:{place_id}".encode("utf-8")).digest()
        place_seed = int.from_bytes(place_digest[:8], "big")
        offset = (parsed_date.toordinal() + place_seed) % count
    else:
        digest = hashlib.sha256(f"{target_date}:{place_id}".encode("utf-8")).digest()
        offset = int.from_bytes(digest[:8], "big") % count

    return sorted_members[offset:] + sorted_members[:offset]


# ---------------------------------------------------------------------------
# 2. Kitchen Cooking Recognition & Duplicate Cooking Conflict Detection
# ---------------------------------------------------------------------------


def is_independent_cooking_slot(
    room_id: str,
    activity: str,
    detail_note: str = "",
    *,
    kitchen_room_ids: set[str] | tuple[str, ...] = (),
) -> bool:
    """Return True iff a slot represents independently firing up the home kitchen for a main meal."""
    norm_room = str(room_id or "").strip()
    norm_kitchens = {str(rid).strip() for rid in kitchen_room_ids if str(rid or "").strip()}
    if norm_kitchens and norm_room not in norm_kitchens:
        return False

    act = str(activity or "").strip()
    note = str(detail_note or "").strip()
    combined = f"{act} {note}".strip()
    if not combined:
        return False

    # Tier 1: Strong collaboration / co-cooking / eating or reheating leftovers -> always False.
    if _STRONG_NON_INDEPENDENT_RE.search(combined):
        return False

    # Tier 2: Shared dining / kitchen chores in activity -> always False.
    if act and _CHORE_OR_DINING_EXCLUSION_RE.search(act):
        return False

    act_cooks = _matches_main_meal_cooking_text(act)
    if act_cooks:
        return True

    # If activity alone did not denote independent cooking, inspect detail_note while still
    # respecting Tier 2 chore/dining exclusions on detail_note.
    if note and _CHORE_OR_DINING_EXCLUSION_RE.search(note):
        return False

    return _matches_main_meal_cooking_text(combined)


def is_household_meal_reference_slot(
    room_id: str,
    activity: str,
    detail_note: str = "",
    *,
    kitchen_room_ids: set[str] | tuple[str, ...] = (),
    living_room_ids: set[str] | tuple[str, ...] = (),
) -> bool:
    """Return True for home kitchen / dining slots that should be shown in full to cohabiting peers."""
    norm_room = str(room_id or "").strip()
    norm_kitchens = {str(rid).strip() for rid in kitchen_room_ids if str(rid or "").strip()}
    norm_livings = {str(rid).strip() for rid in living_room_ids if str(rid or "").strip()}

    act = str(activity or "").strip()
    note = str(detail_note or "").strip()
    combined = f"{act} {note}".strip()
    if not combined:
        return False

    if norm_room in norm_kitchens:
        if is_independent_cooking_slot(norm_room, act, note, kitchen_room_ids=norm_kitchens):
            return True
        if _KITCHEN_MEAL_OR_PREP_CUE_RE.search(combined):
            return True
        # Keep non-trivial kitchen activities while filtering pure hydration / light drink trips.
        if _LIGHT_DRINK_OR_SNACK_RE.search(combined):
            return False
        return True

    if norm_room in norm_livings:
        return bool(_LIVING_DINING_CUE_RE.search(combined))

    return False


def find_duplicate_meal_cooking_conflicts(
    slots_by_hour: Mapping[int, Any],
    peer_kitchen_slots: list[dict[str, Any]],
    *,
    kitchen_room_ids: set[str] | tuple[str, ...],
    locked_hours: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Detect same-meal-window (``abs(h - peer_h) <= 1``) duplicate independent cooking conflicts.

    Supports both legacy whole-hour ``dict[int, dict]`` entries and sub-hour segmented entries
    (``dict[int, list[dict]]`` or ``{"segments": [...]}``). Only evaluates kitchen slots within
    06:00..22:00 that are not user-locked, keeping at most one representative conflict per hour.
    Never inspects or flags non-kitchen rooms (such as bathrooms or living rooms).
    """
    norm_kitchens = {str(rid).strip() for rid in kitchen_room_ids if str(rid or "").strip()}
    if not slots_by_hour or not peer_kitchen_slots or not norm_kitchens:
        return []

    norm_locked: set[int] = set()
    for raw_h in locked_hours or set():
        parsed_h = _parse_hour_int(raw_h)
        if parsed_h is not None:
            norm_locked.add(parsed_h)

    peer_cooking: list[dict[str, Any]] = []
    for item in peer_kitchen_slots:
        if not isinstance(item, Mapping):
            continue
        peer_hour = _parse_hour_int(item.get("hour"))
        if peer_hour is None or not (_COOKING_CONFLICT_MIN_HOUR <= peer_hour <= _COOKING_CONFLICT_MAX_HOUR):
            continue
        peer_room_id = str(item.get("room_id") or "").strip()
        peer_activity = str(item.get("activity") or "").strip()
        peer_detail = str(item.get("detail_note") or "").strip()
        if not is_independent_cooking_slot(
            peer_room_id,
            peer_activity,
            peer_detail,
            kitchen_room_ids=norm_kitchens,
        ):
            continue
        peer_cid = str(item.get("character_id") or "").strip()
        peer_name = str(item.get("character_name") or peer_cid).strip()
        peer_start_minute, peer_duration_minutes = _extract_slot_minutes(item)
        peer_cooking.append(
            {
                "character_id": peer_cid,
                "character_name": peer_name,
                "hour": peer_hour,
                "start_minute": peer_start_minute,
                "duration_minutes": peer_duration_minutes,
                "activity": peer_activity,
            }
        )

    if not peer_cooking:
        return []

    segments_by_hour: dict[int, list[Mapping[str, Any]]] = {}
    for raw_h, slot_entry in slots_by_hour.items():
        parsed_h = _parse_hour_int(raw_h)
        if parsed_h is None:
            continue
        segments = _iter_hour_slot_segments(slot_entry)
        if segments:
            segments_by_hour.setdefault(parsed_h, []).extend(segments)

    conflicts: list[dict[str, Any]] = []
    for hour in sorted(segments_by_hour):
        if hour in norm_locked or not (_COOKING_CONFLICT_MIN_HOUR <= hour <= _COOKING_CONFLICT_MAX_HOUR):
            continue

        matches = [
            peer
            for peer in peer_cooking
            if abs(hour - peer["hour"]) <= _COOKING_CONFLICT_HOUR_WINDOW
        ]
        if not matches:
            continue

        best_candidate: tuple[tuple[int, int, int, int, int, str], dict[str, Any]] | None = None
        for seg in segments_by_hour[hour]:
            room_id = str(seg.get("room_id") or "").strip()
            activity = str(seg.get("activity") or "").strip()
            detail_note = str(seg.get("detail_note") or "").strip()
            if not is_independent_cooking_slot(
                room_id,
                activity,
                detail_note,
                kitchen_room_ids=norm_kitchens,
            ):
                continue

            seg_start_minute, seg_duration_minutes = _extract_slot_minutes(seg)
            seg_total_minute = hour * 60 + seg_start_minute
            best_peer = min(
                matches,
                key=lambda p: (
                    abs(hour - p["hour"]),
                    abs(seg_total_minute - (p["hour"] * 60 + p["start_minute"])),
                    p["hour"],
                    p["start_minute"],
                    p["character_id"],
                ),
            )
            rank = (
                abs(hour - best_peer["hour"]),
                abs(seg_total_minute - (best_peer["hour"] * 60 + best_peer["start_minute"])),
                seg_start_minute,
                best_peer["hour"],
                best_peer["start_minute"],
                best_peer["character_id"],
            )
            conflict = {
                "hour": hour,
                "start_minute": seg_start_minute,
                "duration_minutes": seg_duration_minutes,
                "activity": activity,
                "peer_character_id": best_peer["character_id"],
                "peer_name": best_peer["character_name"],
                "peer_hour": best_peer["hour"],
                "peer_start_minute": best_peer["start_minute"],
                "peer_duration_minutes": best_peer["duration_minutes"],
                "peer_activity": best_peer["activity"],
            }
            if best_candidate is None or rank < best_candidate[0]:
                best_candidate = (rank, conflict)

        if best_candidate is not None:
            conflicts.append(best_candidate[1])

    return conflicts


# ---------------------------------------------------------------------------
# 3. Daily Household Meal Plan Card: Parse, Cache, Coordinate & Render
# ---------------------------------------------------------------------------


def _resolve_member_id(
    raw_val: Any,
    valid_member_set: set[str],
    name_to_id: dict[str, str],
    lower_name_to_id: dict[str, str],
) -> str | None:
    token = str(raw_val or "").strip()
    if not token:
        return None
    if token in valid_member_set:
        return token
    mapped = name_to_id.get(token) or lower_name_to_id.get(token.lower())
    if mapped and mapped in valid_member_set:
        return mapped
    return None


def _normalize_member_id_list(
    raw_items: Any,
    valid_member_set: set[str],
    name_to_id: dict[str, str],
    lower_name_to_id: dict[str, str],
    *,
    exclude_id: str | None = None,
) -> list[str]:
    if raw_items is None:
        return []
    seq = [raw_items] if isinstance(raw_items, str) else (list(raw_items) if isinstance(raw_items, (list, tuple, set)) else [])
    result: list[str] = []
    for item in seq:
        cid = _resolve_member_id(item, valid_member_set, name_to_id, lower_name_to_id)
        if cid is None or cid == exclude_id or cid in result:
            continue
        result.append(cid)
    return result


def _normalize_meal_type(raw_type: Any, meal_label: str) -> str:
    token = str(raw_type or "").strip().lower()
    if token:
        mapped = _MEAL_TYPE_ALIASES.get(token)
        if mapped:
            return mapped
        return "other"
    if "早" in meal_label:
        return "breakfast_brunch"
    if "午" in meal_label or "中" in meal_label:
        return "lunch"
    if "晚" in meal_label:
        return "dinner"
    return "other"


def parse_and_validate_meal_plan(
    raw_text: str,
    *,
    valid_member_ids: list[str],
    char_name_to_id: dict[str, str],
    valid_room_ids: set[str],
    default_eat_room_id: str,
) -> dict[str, Any] | None:
    """Parse and strictly validate a daily household meal plan JSON response."""
    try:
        parsed = _extract_json_object(raw_text)
    except Exception:
        return None

    raw_meals = parsed.get("meals")
    if not isinstance(raw_meals, list) or not raw_meals:
        return None

    valid_member_set = {str(cid).strip() for cid in valid_member_ids if str(cid or "").strip()}
    if not valid_member_set:
        return None

    name_to_id = {
        str(k).strip(): str(v).strip()
        for k, v in (char_name_to_id or {}).items()
        if str(k or "").strip() and str(v or "").strip()
    }
    lower_name_to_id = {k.lower(): v for k, v in name_to_id.items()}
    norm_valid_rooms = {str(rid).strip() for rid in (valid_room_ids or set()) if str(rid or "").strip()}
    norm_default_eat_room = str(default_eat_room_id or "").strip()

    valid_meals: list[dict[str, Any]] = []
    for raw_item in raw_meals:
        if not isinstance(raw_item, Mapping):
            continue
        cook_hour = _parse_hour_int(raw_item.get("cook_hour"))
        if cook_hour is None or not (0 <= cook_hour <= 23):
            continue

        raw_eat_hour = _parse_hour_int(raw_item.get("eat_hour"))
        if raw_eat_hour is None:
            eat_hour = min(23, cook_hour + 1)
        elif raw_eat_hour < cook_hour:
            eat_hour = cook_hour
        elif raw_eat_hour > min(23, cook_hour + 2):
            eat_hour = min(23, cook_hour + 1)
        else:
            eat_hour = raw_eat_hour

        menu = _truncate_clean(str(raw_item.get("menu") or "").strip(), 40)
        if not menu:
            continue

        raw_chef = raw_item.get("chef_id")
        if raw_chef is None or not str(raw_chef).strip():
            raw_chef = raw_item.get("chef") or raw_item.get("chef_name")
        chef_id = _resolve_member_id(raw_chef, valid_member_set, name_to_id, lower_name_to_id)
        if chef_id is None:
            continue

        raw_label = _truncate_clean(str(raw_item.get("meal_label") or "").strip(), 12)
        meal_type = _normalize_meal_type(raw_item.get("meal_type"), raw_label)
        meal_label = raw_label or _DEFAULT_MEAL_LABELS.get(meal_type, "正餐")

        helper_ids = _normalize_member_id_list(
            raw_item.get("helper_ids"),
            valid_member_set,
            name_to_id,
            lower_name_to_id,
            exclude_id=chef_id,
        )
        if raw_item.get("diner_ids") is None:
            diner_ids = [chef_id, *helper_ids]
        else:
            diner_ids = _normalize_member_id_list(
                raw_item.get("diner_ids"),
                valid_member_set,
                name_to_id,
                lower_name_to_id,
            )

        raw_eat_room = str(raw_item.get("eat_room_id") or "").strip()
        if raw_eat_room and (not norm_valid_rooms or raw_eat_room in norm_valid_rooms):
            eat_room_id = raw_eat_room
        else:
            eat_room_id = norm_default_eat_room

        note = _truncate_clean(str(raw_item.get("note") or "").strip(), 100)

        valid_meals.append(
            {
                "meal_type": meal_type,
                "meal_label": meal_label,
                "cook_hour": cook_hour,
                "eat_hour": eat_hour,
                "menu": menu,
                "chef_id": chef_id,
                "helper_ids": helper_ids,
                "diner_ids": diner_ids,
                "eat_room_id": eat_room_id,
                "note": note,
            }
        )
        if len(valid_meals) >= _MAX_MEALS_PER_PLAN:
            break

    if not valid_meals:
        return None

    valid_meals.sort(key=lambda m: (m["cook_hour"], m["eat_hour"]))

    solo_notes: dict[str, str] = {}
    raw_solo = parsed.get("solo_notes")
    if isinstance(raw_solo, Mapping):
        for raw_k, raw_v in raw_solo.items():
            cid = _resolve_member_id(raw_k, valid_member_set, name_to_id, lower_name_to_id)
            note_text = _truncate_clean(str(raw_v or "").strip(), 100)
            if cid and note_text:
                solo_notes[cid] = note_text

    summary = _truncate_clean(str(parsed.get("summary") or "").strip(), 120)

    return {
        "meals": valid_meals,
        "solo_notes": solo_notes,
        "summary": summary,
    }


async def load_cached_household_meal_plan(
    db: Any,
    target_date: str,
    place_id: str,
    member_ids: list[str] | tuple[str, ...],
) -> dict[str, Any] | None:
    """Load cached meal plan from ``system_config`` iff key exists and ``member_ids`` set matches."""
    if db is None or not hasattr(db, "get_config"):
        return None
    try:
        store = await db.get_config(HOUSEHOLD_MEAL_PLANS_CONFIG_KEY, {})
    except Exception as exc:
        logger.warning(
            "Failed to read cached household meal plans from system_config: %s",
            exc,
        )
        return None
    if not isinstance(store, Mapping):
        return None

    cache_key = f"{target_date}:{place_id}"
    cached = store.get(cache_key)
    if not isinstance(cached, Mapping):
        return None

    cached_members = sorted(
        str(cid).strip() for cid in (cached.get("member_ids") or []) if str(cid or "").strip()
    )
    expected_members = sorted(
        str(cid).strip() for cid in member_ids if str(cid or "").strip()
    )
    if not expected_members or cached_members != expected_members:
        return None

    meals = cached.get("meals")
    if not isinstance(meals, list) or not meals:
        return None

    return copy.deepcopy(dict(cached))


def _prune_old_meal_plans(
    store: Mapping[str, Any],
    *,
    target_date: str,
    max_retained_days: int = MAX_RETAINED_MEAL_PLAN_DAYS,
) -> dict[str, Any]:
    ref_date = _parse_iso_date(target_date)
    if ref_date is None:
        return dict(store)
    cutoff = ref_date - timedelta(days=max(1, int(max_retained_days)))
    kept: dict[str, Any] = {}
    for key, entry in store.items():
        raw_date = ""
        if isinstance(entry, Mapping):
            raw_date = str(entry.get("target_date") or "").strip()
        if not raw_date and ":" in str(key):
            raw_date = str(key).split(":", 1)[0].strip()
        entry_date = _parse_iso_date(raw_date)
        if entry_date is not None and entry_date < cutoff:
            continue
        kept[str(key)] = entry
    return kept


def _build_meal_plan_prompts(
    *,
    group: HouseholdGroup,
    ordered_member_ids: list[str],
    member_brief_map: dict[str, Mapping[str, Any]],
    target_date: str,
    world_name: str,
    calendar_summary: str,
    existing_weather: str,
    fridge_notes: list[str],
    default_eat_room_id: str,
    existing_kitchen_anchors: list[dict[str, Any]] | None,
) -> tuple[str, str]:
    kitchen_ids_str = "、".join(group.kitchen_room_ids)
    living_ids_str = "、".join(group.living_room_ids) if group.living_room_ids else "（无独立客厅，可用厨房）"

    system_prompt = (
        f"你是「{world_name}」的家庭餐桌协调助手，负责为同住「{group.place_name}」并共用厨房的室友们"
        "制定一份简明、自然、贴合各自作息与人设的「今日家庭餐桌分工卡」。\n"
        "核心原则：\n"
        "1. 同一餐段只安排 1 位主厨(chef_id)开火做主食/热菜，可选 1 位室友打下手(helper_ids)一起备菜，"
        "其他作息接近的室友一起吃或吃留好的热饭(diner_ids)，避免同一餐段多人分别重复开火。\n"
        "2. 严格尊重夜猫子/昼伏夜出等作息差异：若某成员作息与他人错开 ≥3 小时，或已有明确外出用餐约定，"
        "不要强行凑桌，请写入 solo_notes 说明其自由热留好的饭、做简餐或外出吃。\n"
        "3. 时间顺序必须合理：cook_hour 为开火做饭时间，eat_hour 为开饭时间，满足 cook_hour <= eat_hour <= cook_hour + 2"
        "（常规为同小时或 +1 小时），绝不让打下手或同吃的人在饭没熟前提前吃完。\n"
        "4. 今日成员顺序已按日期轮换，请自然照顾轮换靠前的成员或符合人设/约定的人担任主厨，不要每天总固定同一人。\n"
        "5. 只协调共享厨房与餐桌分工，严禁限制或干预浴室、客厅日常、卧室串门等非餐厨房间的自由活动与偶遇。\n"
        "6. 仅输出一个合法 JSON 对象，不要输出任何额外解释或 markdown 以外的多余文字。\n"
        "JSON 结构：\n"
        "{\n"
        '  "summary": "今日家庭餐桌分工一句话概述（<=60字）",\n'
        '  "meals": [\n'
        "    {\n"
        '      "meal_type": "breakfast_brunch | lunch | dinner | other",\n'
        '      "meal_label": "早午餐/午饭/晚饭",\n'
        '      "cook_hour": 10,\n'
        '      "eat_hour": 11,\n'
        '      "menu": "菜品或主食（<=30字）",\n'
        '      "chef_id": "主厨character_id",\n'
        '      "helper_ids": ["打下手character_id（可为空列表）"],\n'
        '      "diner_ids": ["一起吃或吃留饭的character_id列表"],\n'
        f'      "eat_room_id": "{default_eat_room_id}",\n'
        '      "note": "分工与留饭说明（<=80字）"\n'
        "    }\n"
        "  ],\n"
        '  "solo_notes": {"character_id": "若某成员错峰/外出/晚起，写明自由用餐提示"}\n'
        "}"
    )

    lines: list[str] = [
        f"日期：{target_date}",
        f"住处：{group.place_name}（place_id={group.place_id}）",
        f"共用厨房房间ID：{kitchen_ids_str}",
        f"可用客厅/餐厅房间ID：{living_ids_str}（默认开饭房间：{default_eat_room_id}）",
    ]
    if calendar_summary:
        lines.append(f"今日历法/节日：{_truncate_clean(calendar_summary, 160)}")
    if existing_weather:
        lines.append(f"今日天气：{_truncate_clean(existing_weather, 80)}")
    if fridge_notes:
        cleaned_notes = [_truncate_clean(n, 80) for n in fridge_notes if str(n or "").strip()]
        if cleaned_notes:
            lines.append("冰箱便签/家中备忘：")
            for note in cleaned_notes[:8]:
                lines.append(f"- {note}")

    lines.append("同住成员（已按今日轮换排序，越靠前今日越优先考虑牵头/主厨，具体仍结合人设与作息）：")
    for idx, cid in enumerate(ordered_member_ids, start=1):
        brief = member_brief_map.get(cid) or {}
        name = _truncate_clean(str(brief.get("name") or brief.get("character_name") or cid), 24)
        parts: list[str] = [f"{idx}. {name} (character_id={cid})"]
        persona = _truncate_clean(
            str(
                brief.get("persona_hint")
                or brief.get("persona_summary")
                or brief.get("persona")
                or ""
            ),
            120,
        )
        routine = _truncate_clean(
            str(
                brief.get("routine_hint")
                or brief.get("routine")
                or brief.get("sleep_window")
                or brief.get("schedule_hint")
                or ""
            ),
            100,
        )
        commitments = brief.get("commitments") or brief.get("appointments") or brief.get("notes")
        locked = brief.get("locked_kitchen_slots") or brief.get("locked_slots")
        if persona:
            parts.append(f"人设={persona}")
        if routine:
            parts.append(f"作息={routine}")
        if isinstance(commitments, str) and commitments.strip():
            parts.append(f"今日约定={_truncate_clean(commitments, 100)}")
        elif isinstance(commitments, (list, tuple)):
            c_items = [_truncate_clean(str(x), 40) for x in commitments if str(x or "").strip()]
            if c_items:
                parts.append(f"今日约定={'；'.join(c_items[:4])}")
        if isinstance(locked, (list, tuple)) and locked:
            l_items: list[str] = []
            for item in locked[:6]:
                if isinstance(item, Mapping):
                    h = _parse_hour_int(item.get("hour"))
                    act = _truncate_clean(str(item.get("activity") or ""), 40)
                    h_str = (
                        _format_slot_time_prefix(h, *_extract_slot_minutes(item))
                        if h is not None
                        else "?"
                    )
                    l_items.append(f"{h_str} {act}".strip())
                elif str(item or "").strip():
                    l_items.append(_truncate_clean(str(item), 40))
            if l_items:
                parts.append(f"已锁定餐厨时段={'；'.join(l_items)}")
        lines.append(" | ".join(parts))

    if existing_kitchen_anchors:
        anchor_lines: list[str] = []
        for anchor in existing_kitchen_anchors[:12]:
            if not isinstance(anchor, Mapping):
                continue
            h = _parse_hour_int(anchor.get("hour"))
            h_str = (
                _format_slot_time_prefix(h, *_extract_slot_minutes(anchor))
                if h is not None
                else "??:00"
            )
            cname = _truncate_clean(
                str(anchor.get("character_name") or anchor.get("character_id") or "室友"),
                24,
            )
            rid = str(anchor.get("room_id") or "").strip()
            act = _truncate_clean(str(anchor.get("activity") or ""), 60)
            if act:
                anchor_lines.append(f"- {h_str} {cname} ({rid}): {act}")
        if anchor_lines:
            lines.append("已排定/已锁定的厨房或用餐锚点（务必尊重并围绕其协调，避免同餐段撞锅）：")
            lines.extend(anchor_lines)

    lines.append("请直接输出今日家庭餐桌分工 JSON。")
    return system_prompt, "\n".join(lines)


async def ensure_household_meal_plan(
    db: Any,
    llm_client: Any,
    *,
    group: HouseholdGroup,
    target_date: str,
    world_name: str,
    calendar_summary: str,
    existing_weather: str,
    fridge_notes: list[str],
    member_briefs: list[dict[str, Any]],
    valid_room_ids: set[str],
    existing_kitchen_anchors: list[dict[str, Any]] | None = None,
    force_regenerate: bool = False,
    timeout_seconds: float = 20.0,
) -> dict[str, Any] | None:
    """Ensure a cached daily household meal plan exists (1 LLM call per day & household).

    Returns the validated plan dict or ``None`` on disabled/single-member/timeout/error so the
    caller seamlessly degrades without blocking schedule generation.
    """
    if group is None or len(group.member_ids) < 2 or not group.kitchen_room_ids:
        return None

    if not force_regenerate:
        cached = await load_cached_household_meal_plan(
            db, target_date, group.place_id, group.member_ids
        )
        if cached is not None:
            return cached

    if llm_client is None or not hasattr(llm_client, "complete"):
        return None

    lock = _get_meal_plan_lock(target_date, group.place_id)
    async with lock:
        if not force_regenerate:
            cached = await load_cached_household_meal_plan(
                db, target_date, group.place_id, group.member_ids
            )
            if cached is not None:
                return cached

        ordered_ids = order_household_members_for_date(
            group.member_ids, target_date, group.place_id
        )

        member_brief_map: dict[str, Mapping[str, Any]] = {}
        char_name_to_id: dict[str, str] = {}
        for brief in member_briefs or []:
            if not isinstance(brief, Mapping):
                continue
            cid = str(brief.get("character_id") or brief.get("id") or "").strip()
            if not cid:
                continue
            member_brief_map[cid] = brief
            cname = str(brief.get("name") or brief.get("character_name") or "").strip()
            if cname:
                char_name_to_id[cname] = cid

        norm_valid_rooms = {str(rid).strip() for rid in (valid_room_ids or set()) if str(rid or "").strip()}
        default_eat_room_id = ""
        for candidate in (*group.living_room_ids, *group.kitchen_room_ids):
            if not norm_valid_rooms or candidate in norm_valid_rooms:
                default_eat_room_id = candidate
                break
        if not default_eat_room_id and norm_valid_rooms:
            default_eat_room_id = sorted(norm_valid_rooms)[0]

        system_prompt, user_prompt = _build_meal_plan_prompts(
            group=group,
            ordered_member_ids=ordered_ids,
            member_brief_map=member_brief_map,
            target_date=target_date,
            world_name=world_name or "小镇",
            calendar_summary=calendar_summary or "",
            existing_weather=existing_weather or "",
            fridge_notes=list(fridge_notes or []),
            default_eat_room_id=default_eat_room_id,
            existing_kitchen_anchors=existing_kitchen_anchors,
        )

        effective_timeout = max(0.05, float(timeout_seconds))
        param_timeout = min(20.0, max(1.0, float(timeout_seconds)))
        raw_kwargs: dict[str, Any] = {
            "purpose": "schedule_planner",
            "system_prompt": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "manifest": {
                "purpose": "schedule_planner",
                "task": "household_meal_plan",
                "local_date": target_date,
                "place_id": group.place_id,
                "member_ids": list(group.member_ids),
            },
            "character_id": None,
            "params": {"disable_thinking": True, "timeout_s": param_timeout},
        }
        call_kwargs = _filter_callable_kwargs(llm_client.complete, raw_kwargs)

        try:
            llm_res = await asyncio.wait_for(
                llm_client.complete(**call_kwargs),
                timeout=effective_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Household meal plan LLM timed out after %.2fs (date=%s place=%s)",
                effective_timeout,
                target_date,
                group.place_id,
            )
            return None
        except Exception as exc:
            logger.warning(
                "Household meal plan LLM call failed (date=%s place=%s): %s",
                target_date,
                group.place_id,
                exc,
            )
            return None

        raw_content = (
            llm_res
            if isinstance(llm_res, str)
            else str(getattr(llm_res, "content", "") or "")
        )
        trace_id = None if isinstance(llm_res, str) else getattr(llm_res, "trace_id", None)

        parsed = parse_and_validate_meal_plan(
            raw_content,
            valid_member_ids=list(group.member_ids),
            char_name_to_id=char_name_to_id,
            valid_room_ids=norm_valid_rooms,
            default_eat_room_id=default_eat_room_id,
        )
        if parsed is None:
            logger.warning(
                "Household meal plan response failed validation (date=%s place=%s trace_id=%s preview=%r)",
                target_date,
                group.place_id,
                trace_id,
                _truncate_clean(raw_content, 160),
            )
            return None

        plan: dict[str, Any] = {
            "target_date": target_date,
            "place_id": group.place_id,
            "place_name": group.place_name,
            "member_ids": list(group.member_ids),
            "ordered_member_ids": list(ordered_ids),
            "meals": parsed["meals"],
            "solo_notes": parsed["solo_notes"],
            "summary": parsed["summary"],
            "trace_id": str(trace_id) if trace_id else None,
        }

        if db is not None and hasattr(db, "get_config") and hasattr(db, "set_config"):
            try:
                existing_store = await db.get_config(HOUSEHOLD_MEAL_PLANS_CONFIG_KEY, {})
                if not isinstance(existing_store, Mapping):
                    existing_store = {}
                pruned_store = _prune_old_meal_plans(
                    existing_store,
                    target_date=target_date,
                    max_retained_days=MAX_RETAINED_MEAL_PLAN_DAYS,
                )
                pruned_store[f"{target_date}:{group.place_id}"] = plan
                await db.set_config(HOUSEHOLD_MEAL_PLANS_CONFIG_KEY, pruned_store)
            except Exception as exc:
                logger.warning(
                    "Failed to persist household meal plan to system_config (date=%s place=%s): %s",
                    target_date,
                    group.place_id,
                    exc,
                )

        return copy.deepcopy(plan)


# ---------------------------------------------------------------------------
# 4. Prompt Rendering Formatters (Pure Functions)
# ---------------------------------------------------------------------------


def _format_room_display(room_id: str, valid_rooms: Mapping[str, Mapping[str, Any]]) -> str:
    rid = str(room_id or "").strip()
    if not rid:
        return "家里"
    info = valid_rooms.get(rid)
    if isinstance(info, Mapping):
        rname = str(info.get("room_name") or info.get("name") or "").strip()
        if rname:
            return f"{rname}({rid})"
    return rid


def format_household_meal_plan_for_character(
    plan: dict[str, Any] | None,
    *,
    character_id: str,
    char_name_map: dict[str, str],
    valid_rooms: dict[str, dict[str, Any]],
    group: HouseholdGroup | None = None,
) -> str:
    """Render a household meal plan into clear second-person Chinese guidance for ``character_id``."""
    if not isinstance(plan, Mapping):
        return ""
    meals = plan.get("meals")
    if not isinstance(meals, list) or not meals:
        return ""

    cid = str(character_id or "").strip()
    if not cid:
        return ""

    def _cname(member_id: str) -> str:
        return str((char_name_map or {}).get(member_id) or member_id).strip()

    place_name = (
        str(plan.get("place_name") or "").strip()
        or (group.place_name if group is not None else "")
        or "家里"
    )
    kitchen_display = (
        _format_room_display(group.kitchen_room_ids[0], valid_rooms)
        if group is not None and group.kitchen_room_ids
        else "厨房"
    )

    meal_lines: list[str] = []
    for meal in meals:
        if not isinstance(meal, Mapping):
            continue
        label = str(meal.get("meal_label") or "正餐").strip()
        cook_hour = _parse_hour_int(meal.get("cook_hour"))
        eat_hour = _parse_hour_int(meal.get("eat_hour"))
        if cook_hour is None:
            continue
        if eat_hour is None:
            eat_hour = cook_hour
        menu = str(meal.get("menu") or "").strip()
        chef_id = str(meal.get("chef_id") or "").strip()
        helper_ids = [str(x).strip() for x in (meal.get("helper_ids") or []) if str(x or "").strip()]
        diner_ids = [str(x).strip() for x in (meal.get("diner_ids") or []) if str(x or "").strip()]
        eat_room_display = _format_room_display(str(meal.get("eat_room_id") or ""), valid_rooms)
        note = str(meal.get("note") or "").strip()

        chef_name = _cname(chef_id)
        helper_names = "、".join(_cname(h) for h in helper_ids)
        other_diners = [_cname(d) for d in diner_ids if d != cid]
        other_diners_str = "、".join(other_diners)
        time_brief = (
            f"{cook_hour:02d}:00做饭并开饭"
            if cook_hour == eat_hour
            else f"{cook_hour:02d}:00开火备菜 → {eat_hour:02d}:00开饭"
        )

        if cid == chef_id:
            helper_clause = f"（{helper_names}会来打下手）" if helper_names else ""
            diner_clause = f"与{other_diners_str}一起开饭或留饭" if other_diners_str else "享用"
            role_line = (
                f"- {label}（{time_brief}）｜菜式：{menu}｜【你是主厨】："
                f"由你在 {cook_hour:02d}:00 到 {kitchen_display} 开火制作{helper_clause}，"
                f"{eat_hour:02d}:00 左右在 {eat_room_display} {diner_clause}。"
            )
        elif cid in helper_ids:
            role_line = (
                f"- {label}（{time_brief}）｜菜式：{menu}｜【你是打下手】："
                f"本餐由 {chef_name} 当主厨，你在 {cook_hour:02d}:00 到 {kitchen_display} 帮 {chef_name} 备菜打下手"
                f"（不要另开炉灶重复做主食），{eat_hour:02d}:00 在 {eat_room_display} 一起开饭（不要在饭还没熟时提前吃完）。"
            )
        elif cid in diner_ids:
            role_line = (
                f"- {label}（{time_brief}）｜菜式：{menu}｜【你一起吃/吃留好的热饭】："
                f"本餐已由 {chef_name} 在 {cook_hour:02d}:00 开火做饭，你无需在同餐段重复开火，"
                f"可在 {eat_hour:02d}:00 左右到 {eat_room_display} 同桌开饭，或晚些去热着吃留好的热饭。"
            )
        else:
            role_line = (
                f"- {label}（{time_brief}）｜菜式：{menu}｜【你不参与本餐】："
                f"本餐由 {chef_name} 负责，你按自己的作息自由安排即可；若时段相近，请避免再去厨房独立开火撞锅。"
            )

        if note:
            role_line = f"{role_line}（备注：{note}）"
        meal_lines.append(role_line)

    if not meal_lines:
        return ""

    lines: list[str] = [f"【今日家庭餐桌分工（{place_name}，同住共用厨房）】"]
    summary = str(plan.get("summary") or "").strip()
    if summary:
        lines.append(f"今日餐桌总览：{summary}")
    lines.extend(meal_lines)

    solo_notes = plan.get("solo_notes")
    if isinstance(solo_notes, Mapping):
        my_solo = str(solo_notes.get(cid) or "").strip()
        if my_solo:
            lines.append(f"【你的个人作息/自由用餐提示】{my_solo}")

    lines.append(
        "分工提醒：他人已主厨的餐段，请勿在 ±1 小时内另起炉灶重复做一份正餐；可选择帮忙打下手、同桌吃、晚点热留饭，或按自身作息错峰/外出。"
    )
    return "\n".join(lines)


def format_peer_household_kitchen_text(
    peer_kitchen_slots: list[dict[str, Any]],
    valid_rooms: dict[str, dict[str, Any]],
) -> str:
    """Format all cohabiting peers' scheduled kitchen/meal slots chronologically."""
    if not peer_kitchen_slots:
        return ""

    normalized: list[tuple[int, int, int, str, str, str, str]] = []
    for item in peer_kitchen_slots:
        if not isinstance(item, Mapping):
            continue
        hour = _parse_hour_int(item.get("hour"))
        if hour is None or not (0 <= hour <= 23):
            continue
        start_minute, duration_minutes = _extract_slot_minutes(item)
        char_name = str(item.get("character_name") or item.get("character_id") or "室友").strip()
        room_id = str(item.get("room_id") or "").strip()
        activity = _truncate_clean(str(item.get("activity") or "").strip(), 80)
        detail_note = _truncate_clean(str(item.get("detail_note") or "").strip(), 100)
        if not activity and not detail_note:
            continue
        normalized.append(
            (hour, start_minute, duration_minutes, char_name, room_id, activity, detail_note)
        )

    if not normalized:
        return ""

    normalized.sort(key=lambda row: (row[0], row[1], row[3], row[4], row[5]))
    lines: list[str] = []
    for hour, start_minute, duration_minutes, char_name, room_id, activity, detail_note in normalized:
        time_prefix = _format_slot_time_prefix(hour, start_minute, duration_minutes)
        room_display = _format_room_display(room_id, valid_rooms)
        body = activity or detail_note
        if detail_note and activity and detail_note not in activity:
            body = f"{activity}（{detail_note}）"
        lines.append(f"- {time_prefix} | {char_name} | {room_display} | {body}")
    return "\n".join(lines)
