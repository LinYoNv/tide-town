"""In-memory async character walking state machine with atomic SQLite arrival commits.

Pure in-memory timers (zero DB migrations); server restart falls back to persisted
``schedule_slots``. Generates smooth floor/corridor/stairs/town-road waypoints normalized
to ``t_start..t_end in [0.0, 1.0]`` with mid-walk rerouting and early arrival.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import re
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Callable, Iterable

from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_WORLD_ID, DEFAULT_FALLBACK_FLOORS, DEFAULT_PLACE_FLOORS

logger = logging.getLogger(__name__)
Point = tuple[float, float]
Leg = tuple[str, str, str | None, list[Point]]

FAST_SUMMON_WALK_SOURCES: frozenset[str] = frozenset(
    {"move_tag", "user_interaction", "invite", "follow_user"}
)
DEFAULT_FAST_SUMMON_SECONDS_PER_HOP: float = 2.0
DEFAULT_FAST_SUMMON_MAX_DURATION_SEC: float = 6.0
DEFAULT_DRESS_TIDY_SECONDS: float = 10.0
DEFAULT_DRESS_CHANGE_SECONDS: float = 18.0
MAX_DRESS_SECONDS: float = 600.0
DEFAULT_FAST_SUMMON_TIDY_MAX_SECONDS: float = 6.0
DEFAULT_FAST_SUMMON_DRESS_MAX_SECONDS: float = 10.0


@dataclass(frozen=True)
class RoomArrivalEvent:
    """Unified arrival payload emitted on both timed walk completion and direct room moves."""

    character_id: str
    from_room_id: str | None
    to_room_id: str
    source: str
    walk_id: str | None
    early_arrival: bool
    arrived_at: float

_VALID_BASIS = frozenset({"planned", "observed", "confirmed"})
_VALID_SLEEP = frozenset({"awake", "drowsy", "asleep"})
_FLOOR_NUM_RE = re.compile(r"^(\d+)f$")
_BASEMENT_FLOOR_NUM_RE = re.compile(r"^b(\d+)f?$")
_HOME_1F_X, _HOME_2F_Y = 50.0, 55.0
_HOME_STAIRS: dict[str, Point] = {
    "1f": (50.0, 28.0),
    "2f": (50.0, 72.0),
    "b1": (50.0, 24.0),
}
_HOME_1F_BASEMENT_STAIRS: Point = (50.0, 62.0)
_DEFAULT_STAIRS: Point = (50.0, 50.0)
_BUILDING_DOOR: Point = (50.0, 90.0)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _iso_utc(dt: datetime) -> str:
    return _to_utc(dt).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _norm_enum(raw: str | None, valid: frozenset[str], default: str, label: str, silent: frozenset[str] = frozenset()) -> str:
    val = str(raw or "").strip().lower()
    if val in valid:
        return val
    if val and val not in silent:
        logger.warning("Invalid %s=%r in transit_service; normalizing to %r", label, raw, default)
    return default


def _parse_nonneg_float(raw: Any, default: float, label: str, *, max_value: float | None = None) -> float:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if math.isfinite(val) and val >= 0.0 and (max_value is None or val <= max_value):
            return val
    logger.warning("Invalid %s=%r in transit_service; falling back to %.2f", label, raw, default)
    return default


def _parse_active_world_id(raw_value_json: Any) -> str:
    """Decode system_config.active_world_id safely (handles JSON-encoded or raw string)."""
    if raw_value_json is None:
        return BUILTIN_TIDE_TOWN_WORLD_ID
    if isinstance(raw_value_json, str):
        text = raw_value_json.strip()
        if not text:
            return BUILTIN_TIDE_TOWN_WORLD_ID
        try:
            parsed = json.loads(text)
            if isinstance(parsed, str) and parsed.strip():
                return parsed.strip()
        except (TypeError, ValueError):
            pass
        return text
    return str(raw_value_json).strip() or BUILTIN_TIDE_TOWN_WORLD_ID


def _superseded_payload(character_id: str, reason: str) -> dict[str, Any]:
    return {
        "superseded": True,
        "skipped": True,
        "reason": reason,
        "character_id": character_id,
    }


def _floor_level_for_id(fid: str, ordered: list[str], ground: str) -> int:
    if fid == ground:
        return 0
    if bm := _BASEMENT_FLOOR_NUM_RE.fullmatch(fid):
        return -max(1, int(bm.group(1)))
    if fm := _FLOOR_NUM_RE.fullmatch(fid):
        return max(0, int(fm.group(1)) - 1)
    above_ground = [f for f in ordered if not _BASEMENT_FLOOR_NUM_RE.fullmatch(f)]
    if fid in above_ground:
        return above_ground.index(fid)
    return ordered.index(fid) if fid in ordered else 0


def _resolve_floor_meta(place_id: str, raw_floors_json: Any, raw_floor_id: Any) -> tuple[str, int, str]:
    parsed: Any = raw_floors_json if isinstance(raw_floors_json, list) else None
    if isinstance(raw_floors_json, str) and (s := raw_floors_json.strip()) not in ("", "[]"):
        with suppress(json.JSONDecodeError):
            parsed = json.loads(s)
    rows: dict[str, tuple[int, int]] = {}
    for i, it in enumerate(parsed if isinstance(parsed, list) else ()):
        if isinstance(it, dict) and isinstance(it.get("id"), str) and (fid := it["id"].strip().lower()) and fid not in rows:
            so = it.get("sort_order")
            rows[fid] = (so if isinstance(so, int) and not isinstance(so, bool) else i + 1, i)
    ordered = [fid for fid, _ in sorted(rows.items(), key=lambda kv: kv[1])]
    has_explicit = bool(ordered)
    if not ordered:
        preset = DEFAULT_PLACE_FLOORS.get(place_id)
        ordered, has_explicit = [str(f["id"]).lower() for f in (preset or DEFAULT_FALLBACK_FLOORS)], preset is not None
    if "1f" in ordered:
        ground = "1f"
    else:
        ground = next((f for f in ordered if not _BASEMENT_FLOOR_NUM_RE.fullmatch(f)), ordered[0] if ordered else "1f")
    cand = str(raw_floor_id or "").strip().lower()
    if cand in ordered:
        return cand, _floor_level_for_id(cand, ordered, ground), ground
    if cand and (bm := _BASEMENT_FLOOR_NUM_RE.fullmatch(cand)):
        return cand, -max(1, int(bm.group(1))), ground
    if cand and not has_explicit and (m := _FLOOR_NUM_RE.fullmatch(cand)):
        return cand, max(0, int(m.group(1)) - 1), ground
    return ground, 0, ground


def _parse_optional_point(raw: Any) -> Point | None:
    """Parse an optional [x, y] or {'x': ..., 'y': ...} coordinate in [0, 100]."""
    x_val: Any = None
    y_val: Any = None
    if isinstance(raw, dict):
        x_val = raw.get("x")
        y_val = raw.get("y")
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        x_val, y_val = raw[0], raw[1]
    if isinstance(x_val, bool) or isinstance(y_val, bool):
        return None
    if isinstance(x_val, (int, float)) and isinstance(y_val, (int, float)):
        fx, fy = float(x_val), float(y_val)
        if math.isfinite(fx) and math.isfinite(fy) and 0.0 <= fx <= 100.0 and 0.0 <= fy <= 100.0:
            return (round(fx, 2), round(fy, 2))
    return None


def _extract_floor_nav(raw_floors_json: Any) -> dict[str, dict[str, Point]]:
    """Extract optional per-floor custom 'stairs' and 'door' coordinates from town_places.floors_json."""
    parsed: Any = raw_floors_json if isinstance(raw_floors_json, list) else None
    if isinstance(raw_floors_json, str) and (s := raw_floors_json.strip()) not in ("", "[]"):
        with suppress(json.JSONDecodeError):
            parsed = json.loads(s)
    nav: dict[str, dict[str, Point]] = {}
    if not isinstance(parsed, list):
        return nav
    for item in parsed:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        fid = item["id"].strip().lower()
        if not fid:
            continue
        entry: dict[str, Point] = {}
        stairs_pt = _parse_optional_point(item.get("stairs"))
        if stairs_pt is None and "stairs_x" in item and "stairs_y" in item:
            stairs_pt = _parse_optional_point((item.get("stairs_x"), item.get("stairs_y")))
        if stairs_pt is not None:
            entry["stairs"] = stairs_pt
        door_pt = _parse_optional_point(item.get("door"))
        if door_pt is None and "door_x" in item and "door_y" in item:
            door_pt = _parse_optional_point((item.get("door_x"), item.get("door_y")))
        if door_pt is not None:
            entry["door"] = door_pt
        if entry:
            nav[fid] = entry
    return nav


def _use_tide_home_geometry(
    place_id: str,
    *,
    world_id: str | None = None,
    floor_nav: dict[str, dict[str, Point]] | None = None,
    floor_id: str | None = None,
) -> bool:
    """Use built-in Tide Town 'home' corridor/stairs geometry only when place_id=='home' without custom nav."""
    if place_id != "home":
        return False
    if world_id and world_id != BUILTIN_TIDE_TOWN_WORLD_ID:
        return False
    if floor_nav:
        if floor_id is not None:
            if floor_id in floor_nav:
                return False
        elif any(floor_nav.values()):
            return False
    return True


def _floor_polyline(
    place_id: str,
    floor_id: str,
    start: Point,
    end: Point,
    *,
    world_id: str | None = None,
    floor_nav: dict[str, dict[str, Point]] | None = None,
) -> list[Point]:
    sx, sy, ex, ey = start[0], start[1], end[0], end[1]
    if math.hypot(ex - sx, ey - sy) < 0.25:
        return [(round(sx, 2), round(sy, 2)), (round(ex, 2), round(ey, 2))]
    raw: list[Point] = [start, end]
    if _use_tide_home_geometry(place_id, world_id=world_id, floor_nav=floor_nav, floor_id=floor_id):
        if floor_id == "1f":
            raw = [start, *([(_HOME_1F_X, sy)] if abs(sx - _HOME_1F_X) >= 1.0 else []), *([(_HOME_1F_X, ey)] if abs(ex - _HOME_1F_X) >= 1.0 else []), end]
        elif floor_id == "2f":
            raw = [start, *([(sx, _HOME_2F_Y)] if abs(sy - _HOME_2F_Y) >= 1.0 else []), *([(ex, _HOME_2F_Y)] if abs(ey - _HOME_2F_Y) >= 1.0 else []), end]
    out: list[Point] = []
    for x, y in raw:
        pt = (round(float(x), 2), round(float(y), 2))
        if not out or math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) >= 0.25:
            out.append(pt)
    return out


def _build_waypoints(legs: list[Leg], fallback: tuple[str, str, str | None, Point, Point]) -> list[dict[str, Any]]:
    def _seg(sc: str, pid: str, fid: str | None, p0: Point, p1: Point, t0: float, t1: float) -> dict[str, Any]:
        d: dict[str, Any] = {"scope": sc, "place_id": pid, "from_x": round(p0[0], 2), "from_y": round(p0[1], 2), "to_x": round(p1[0], 2), "to_y": round(p1[1], 2), "t_start": round(t0, 4), "t_end": round(t1, 4)}
        if sc == "floor" and fid is not None:
            d["floor_id"] = fid
        return d

    active = [
        (sc, pid, fid, segs) for sc, pid, fid, pts in legs
        if (segs := [(pts[i], pts[i + 1], d) for i in range(len(pts) - 1) if (d := math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])) >= 0.05])
    ]
    if not active:
        return [_seg(*fallback, 0.0, 1.0)]
    n, out = len(active), []
    for i, (sc, pid, fid, segs) in enumerate(active):
        t0, t1, total_d, cur = i / n, (1.0 if i == n - 1 else (i + 1) / n), (sum(d for _, _, d in segs) or 1.0), i / n
        for j, (p0, p1, dist) in enumerate(segs):
            nxt = t1 if j == len(segs) - 1 else cur + (t1 - t0) * (dist / total_d)
            out.append(_seg(sc, pid, fid, p0, p1, cur, nxt))
            cur = nxt
    out[0]["t_start"], out[-1]["t_end"] = 0.0, 1.0
    for k in range(1, len(out)):
        out[k]["t_start"] = out[k - 1]["t_end"]
    return out


def _prepend_dressing_waypoint(
    walk_waypoints: list[dict[str, Any]],
    *,
    from_place_id: str,
    from_floor_id: str,
    from_x: float,
    from_y: float,
    dress_duration_ms: int,
    walk_duration_ms: int,
) -> list[dict[str, Any]]:
    """Prepend a stationary dressing segment [0.0, t_dress] and linearly remap walking segments to [t_dress, 1.0]."""
    if dress_duration_ms <= 0 or walk_duration_ms <= 0 or not walk_waypoints:
        return [dict(seg) for seg in walk_waypoints]
    k = len(walk_waypoints)
    total_ms = dress_duration_ms + walk_duration_ms
    min_walk_span = min(0.5, max(0.001, 0.0002 * k))
    raw_t_dress = round(dress_duration_ms / total_ms, 4)
    t_dress = max(0.0001, min(round(1.0 - min_walk_span, 4), raw_t_dress))
    stay_seg: dict[str, Any] = {
        "scope": "floor",
        "place_id": from_place_id,
        "floor_id": from_floor_id,
        "from_x": round(from_x, 2),
        "from_y": round(from_y, 2),
        "to_x": round(from_x, 2),
        "to_y": round(from_y, 2),
        "t_start": 0.0,
        "t_end": t_dress,
    }
    src_start = float(walk_waypoints[0].get("t_start", 0.0))
    src_span = max(1e-9, 1.0 - src_start)
    dst_span = 1.0 - t_dress
    out: list[dict[str, Any]] = [stay_seg]
    prev = t_dress
    for i, seg in enumerate(walk_waypoints):
        new_seg = dict(seg)
        new_seg["t_start"] = prev
        if i == k - 1:
            nxt = 1.0
        else:
            frac_end = max(0.0, min(1.0, (float(seg["t_end"]) - src_start) / src_span))
            raw_end = round(t_dress + dst_span * frac_end, 4)
            min_end = round(prev + 0.0001, 4)
            max_end = round(1.0 - 0.0001 * (k - 1 - i), 4)
            nxt = max(min_end, min(max_end, raw_end))
        new_seg["t_end"] = nxt
        out.append(new_seg)
        prev = nxt
    return out


def _slice_remaining_waypoints(waypoints: list[dict[str, Any]], prog: float) -> list[dict[str, Any]]:
    """Slice ``waypoints`` starting at normalized progress ``prog`` and remap remaining path onto [0.0, 1.0]."""
    if not waypoints:
        return []
    clamped = max(0.0, min(1.0, float(prog)))
    idx = next(
        (i for i, seg in enumerate(waypoints) if float(seg["t_start"]) <= clamped < float(seg["t_end"])),
        len(waypoints) - 1,
    )
    seg = waypoints[idx]
    t0, t1 = float(seg["t_start"]), float(seg["t_end"])
    span = t1 - t0
    frac = (clamped - t0) / span if span > 1e-9 else 1.0
    cur_x = round(float(seg["from_x"]) + (float(seg["to_x"]) - float(seg["from_x"])) * frac, 2)
    cur_y = round(float(seg["from_y"]) + (float(seg["to_y"]) - float(seg["from_y"])) * frac, 2)

    rem_raw: list[tuple[dict[str, Any], float, float]] = []
    if t1 - clamped > 1e-9 or idx == len(waypoints) - 1:
        first_seg = dict(seg)
        first_seg["from_x"] = cur_x
        first_seg["from_y"] = cur_y
        rem_raw.append((first_seg, clamped, max(clamped + 1e-6, t1)))
    for tail_seg in waypoints[idx + 1 :]:
        rem_raw.append((dict(tail_seg), float(tail_seg["t_start"]), float(tail_seg["t_end"])))

    if not rem_raw:
        last_seg = dict(waypoints[-1])
        last_seg["from_x"] = cur_x
        last_seg["from_y"] = cur_y
        last_seg["t_start"] = 0.0
        last_seg["t_end"] = 1.0
        return [last_seg]

    src_start = rem_raw[0][1]
    src_end = rem_raw[-1][2]
    src_span = max(1e-9, src_end - src_start)
    k = len(rem_raw)
    out: list[dict[str, Any]] = []
    prev = 0.0
    for i, (item, _s0, s1) in enumerate(rem_raw):
        item["t_start"] = prev
        if i == k - 1:
            nxt = 1.0
        else:
            raw_end = round(max(0.0, min(1.0, (s1 - src_start) / src_span)), 4)
            min_end = round(prev + 0.0001, 4)
            max_end = round(1.0 - 0.0001 * (k - 1 - i), 4)
            nxt = max(min_end, min(max_end, raw_end))
        item["t_end"] = nxt
        out.append(item)
        prev = nxt
    out[0]["t_start"] = 0.0
    out[-1]["t_end"] = 1.0
    return out


def _stairs(
    pid: str,
    fid: str,
    *,
    toward_basement: bool = False,
    world_id: str | None = None,
    floor_nav: dict[str, dict[str, Point]] | None = None,
) -> Point:
    if floor_nav and fid in floor_nav and "stairs" in floor_nav[fid]:
        return floor_nav[fid]["stairs"]
    if not _use_tide_home_geometry(pid, world_id=world_id, floor_nav=floor_nav, floor_id=fid):
        return _DEFAULT_STAIRS
    if fid == "1f" and toward_basement:
        return _HOME_1F_BASEMENT_STAIRS
    if fid in _HOME_STAIRS:
        return _HOME_STAIRS[fid]
    if _BASEMENT_FLOOR_NUM_RE.fullmatch(fid):
        return _HOME_STAIRS["b1"]
    return _DEFAULT_STAIRS


def _door(gid: str, *, floor_nav: dict[str, dict[str, Point]] | None = None) -> Point:
    if floor_nav and gid in floor_nav and "door" in floor_nav[gid]:
        return floor_nav[gid]["door"]
    return _BUILDING_DOOR


def _building_legs(
    pid: str,
    fid: str,
    fidx: int,
    gid: str,
    xy: Point,
    *,
    entering: bool,
    world_id: str | None = None,
    floor_nav: dict[str, dict[str, Point]] | None = None,
) -> list[Leg]:
    door_pt = _door(gid, floor_nav=floor_nav)
    if fid == gid or fidx == 0:
        a, b = (door_pt, xy) if entering else (xy, door_pt)
        return [("floor", pid, fid, _floor_polyline(pid, fid, a, b, world_id=world_id, floor_nav=floor_nav))]
    is_basement = fidx < 0
    g_st = _stairs(pid, gid, toward_basement=is_basement, world_id=world_id, floor_nav=floor_nav)
    u_st = _stairs(pid, fid, world_id=world_id, floor_nav=floor_nav)
    pair = [(gid, door_pt, g_st), (fid, u_st, xy)] if entering else [(fid, xy, u_st), (gid, g_st, door_pt)]
    return [("floor", pid, fl, _floor_polyline(pid, fl, a, b, world_id=world_id, floor_nav=floor_nav)) for fl, a, b in pair]


def _assemble_route(
    s_scope: str, s_place: str, s_floor: str | None, s_fidx: int, s_ground: str,
    s_xy: Point, s_map_xy: Point, dest: dict[str, Any], max_hops: int,
    *,
    s_world_id: str | None = None,
    s_floor_nav: dict[str, dict[str, Point]] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    d_pid, d_fid, d_fidx, d_gid = dest["place_id"], dest["floor_id"], dest["floor_idx"], dest["ground_floor_id"]
    d_wid = dest.get("world_id")
    d_nav = dest.get("floor_nav")
    s_wid = s_world_id if s_world_id is not None else d_wid
    dest_xy, dest_map, fid = (dest["room_x"], dest["room_y"]), (dest["map_x"], dest["map_y"]), s_floor or s_ground
    if s_scope == "town":
        hops = min(max_hops, 1 + (1 if d_fidx == 0 else 2))
        legs = [
            ("town", "", None, [s_xy, dest_map]),
            *_building_legs(d_pid, d_fid, d_fidx, d_gid, dest_xy, entering=True, world_id=d_wid, floor_nav=d_nav),
        ]
    elif s_place == d_pid and fid == d_fid:
        hops, legs = 1, [("floor", d_pid, d_fid, _floor_polyline(d_pid, d_fid, s_xy, dest_xy, world_id=d_wid, floor_nav=d_nav))]
    elif s_place == d_pid:
        hops = min(max_hops, 1 + abs(s_fidx - d_fidx))
        if (s_fidx > 0 and d_fidx < 0) or (s_fidx < 0 and d_fidx > 0):
            g_from = _stairs(s_place, s_ground, toward_basement=(s_fidx < 0), world_id=d_wid, floor_nav=d_nav)
            g_to = _stairs(d_pid, d_gid, toward_basement=(d_fidx < 0), world_id=d_wid, floor_nav=d_nav)
            legs = [
                ("floor", s_place, fid, _floor_polyline(s_place, fid, s_xy, _stairs(s_place, fid, world_id=d_wid, floor_nav=d_nav), world_id=d_wid, floor_nav=d_nav)),
                ("floor", s_place, s_ground, _floor_polyline(s_place, s_ground, g_from, g_to, world_id=d_wid, floor_nav=d_nav)),
                ("floor", d_pid, d_fid, _floor_polyline(d_pid, d_fid, _stairs(d_pid, d_fid, world_id=d_wid, floor_nav=d_nav), dest_xy, world_id=d_wid, floor_nav=d_nav)),
            ]
        else:
            going_basement = s_fidx < 0 or d_fidx < 0
            legs = [
                ("floor", s_place, fid, _floor_polyline(s_place, fid, s_xy, _stairs(s_place, fid, toward_basement=going_basement, world_id=d_wid, floor_nav=d_nav), world_id=d_wid, floor_nav=d_nav)),
                ("floor", d_pid, d_fid, _floor_polyline(d_pid, d_fid, _stairs(d_pid, d_fid, toward_basement=going_basement, world_id=d_wid, floor_nav=d_nav), dest_xy, world_id=d_wid, floor_nav=d_nav)),
            ]
    else:
        hops = min(max_hops, (1 if s_fidx == 0 else 2) + 1 + (1 if d_fidx == 0 else 2))
        legs = [
            *_building_legs(s_place, fid, s_fidx, s_ground, s_xy, entering=False, world_id=s_wid, floor_nav=s_floor_nav),
            ("town", "", None, [s_map_xy, dest_map]),
            *_building_legs(d_pid, d_fid, d_fidx, d_gid, dest_xy, entering=True, world_id=d_wid, floor_nav=d_nav),
        ]
    return hops, _build_waypoints(legs, ("floor", d_pid, d_fid, s_xy, dest_xy))


@dataclass(slots=True)
class _ActiveTransit:
    walk_id: str
    character_id: str
    character_name: str
    from_meta: tuple[str, str, str, str, str]
    to_geo: dict[str, Any]
    started_at: datetime
    arrive_at: datetime
    duration_ms: int
    hops: int
    source: str
    waypoints: list[dict[str, Any]]
    target_activity: str
    target_sleep_state: str
    target_activity_basis: str
    callbacks: list[Callable[..., Any]] = field(default_factory=list)
    task: asyncio.Task[None] | None = None
    committing: bool = False
    timer_gen: int = 0
    timeline_revision: int = 1
    transit_seq: int = 0
    transit_instance_id: str = ""
    owner_token: str = ""
    created_req_gen: int = 0
    world_epoch: int = 0
    world_id: str = BUILTIN_TIDE_TOWN_WORLD_ID
    phase: str = "walking"
    dress_duration_ms: int = 0
    dress_ends_at: datetime | None = None
    dress_reason: str = ""
    dress_label: str = ""
    dress_plan: Any = None
    dress_applied: bool = False
    walk_duration_ms: int = 0
    dress_deadline_mono: float | None = None
    arrive_deadline_mono: float | None = None

    def sample_position(self, now_utc: datetime) -> tuple[str, str, str | None, float, float]:
        if self.phase == "dressing" and not self.dress_applied and self.waypoints:
            seg0 = self.waypoints[0]
            return (
                str(seg0["scope"]),
                str(seg0["place_id"]),
                seg0.get("floor_id"),
                round(float(seg0["from_x"]), 2),
                round(float(seg0["from_y"]), 2),
            )
        prog = max(0.0, min(1.0, (now_utc - self.started_at).total_seconds() / max(1e-6, self.duration_ms / 1000.0)))
        seg = next((s for s in self.waypoints if s["t_start"] <= prog <= s["t_end"]), self.waypoints[-1])
        span = seg["t_end"] - seg["t_start"]
        t = (prog - seg["t_start"]) / span if span > 1e-9 else 1.0
        return (str(seg["scope"]), str(seg["place_id"]), seg.get("floor_id"), round(seg["from_x"] + (seg["to_x"] - seg["from_x"]) * t, 2), round(seg["from_y"] + (seg["to_y"] - seg["from_y"]) * t, 2))

    def to_dict(self, now: datetime | None = None) -> dict[str, Any]:
        cur = _utc_now() if now is None else _to_utc(now)
        started_utc, arrive_utc = _to_utc(self.started_at), _to_utc(self.arrive_at)
        dress_ends_utc = _to_utc(self.dress_ends_at) if self.dress_ends_at is not None else None
        elapsed_ms = int(max(0, min(self.duration_ms, round((cur - started_utc).total_seconds() * 1000))))
        remaining_ms = int(max(0, round((arrive_utc - cur).total_seconds() * 1000)))
        # P1-03: Never switch to "walking" by wall-clock alone before dressing DB write completes.
        effective_phase = (
            "dressing"
            if (self.phase == "dressing" and not self.dress_applied)
            else "walking"
        )
        dress_remaining_ms = (
            int(max(0, round((dress_ends_utc - cur).total_seconds() * 1000)))
            if (effective_phase == "dressing" and dress_ends_utc is not None)
            else 0
        )
        fr_id, fr_name, fp_id, fp_name, ff_id = self.from_meta
        to = self.to_geo
        return {
            "walk_id": self.walk_id, "character_id": self.character_id, "character_name": self.character_name,
            "from_room_id": fr_id, "from_room_name": fr_name, "from_place_id": fp_id, "from_place_name": fp_name, "from_floor_id": ff_id,
            "to_room_id": to["room_id"], "to_room_name": to["room_name"], "to_place_id": to["place_id"], "to_place_name": to["place_name"], "to_floor_id": to["floor_id"],
            "started_at": _iso_utc(started_utc),
            "arrive_at": _iso_utc(arrive_utc),
            "server_now": _iso_utc(cur),
            "elapsed_ms": elapsed_ms,
            "remaining_ms": remaining_ms,
            "duration_ms": self.duration_ms, "hops": self.hops, "source": self.source, "waypoints": [dict(seg) for seg in self.waypoints],
            "timeline_revision": self.timeline_revision,
            "transit_seq": self.transit_seq,
            "transit_instance_id": self.transit_instance_id,
            "owner_token": self.owner_token,
            "phase": effective_phase,
            "dress_duration_ms": self.dress_duration_ms,
            "dress_ends_at": _iso_utc(dress_ends_utc) if dress_ends_utc is not None else None,
            "dress_remaining_ms": dress_remaining_ms,
            "dress_reason": self.dress_reason,
            "dress_label": self.dress_label,
            "walk_duration_ms": self.walk_duration_ms or self.duration_ms,
        }


def _is_db_closed_error(exc: BaseException) -> bool:
    if isinstance(exc, sqlite3.ProgrammingError):
        return "closed" in str(exc).lower()
    if isinstance(exc, ValueError):
        msg = str(exc).lower()
        return "no active connection" in msg or "closed" in msg
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "not connected" in msg or "closed" in msg
    return False


async def _cancel_and_await(task: asyncio.Task[None] | None) -> None:
    if task is not None and task is not asyncio.current_task():
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def _invoke_callback(cb: Callable[..., Any], moved_event: dict[str, Any]) -> None:
    try:
        has_arg = any(p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL) for p in inspect.signature(cb).parameters.values())
        res = cb(moved_event) if has_arg else cb()
    except (TypeError, ValueError):
        res = cb(moved_event)
    if inspect.isawaitable(res):
        await res


class CharacterTransitService:
    """Manages active character walking transits, WS broadcasts, and atomic arrival commits."""

    def __init__(
        self,
        db: Database,
        ws_hub: Any = None,
        seconds_per_hop: float = 5.0,
        *,
        max_hops: int = 5,
        decision_client: Any = None,
        dress_tidy_seconds: float = DEFAULT_DRESS_TIDY_SECONDS,
        dress_change_seconds: float = DEFAULT_DRESS_CHANGE_SECONDS,
    ) -> None:
        self.db, self.ws_hub = db, ws_hub
        ok = isinstance(seconds_per_hop, (int, float)) and not isinstance(seconds_per_hop, bool) and math.isfinite(float(seconds_per_hop)) and float(seconds_per_hop) >= 0.0
        self.seconds_per_hop, self.max_hops = (float(seconds_per_hop) if ok else 5.0), max(1, int(max_hops))
        self.decision_client = decision_client
        self.dress_tidy_seconds = _parse_nonneg_float(
            dress_tidy_seconds,
            DEFAULT_DRESS_TIDY_SECONDS,
            "dress_tidy_seconds",
            max_value=MAX_DRESS_SECONDS,
        )
        self.dress_change_seconds = _parse_nonneg_float(
            dress_change_seconds,
            DEFAULT_DRESS_CHANGE_SECONDS,
            "dress_change_seconds",
            max_value=MAX_DRESS_SECONDS,
        )
        self._active: dict[str, _ActiveTransit] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._committing_tasks: set[asyncio.Task[None]] = set()
        self._arrival_listeners: list[Callable[[RoomArrivalEvent], Any]] = []
        self._char_request_gen: dict[str, int] = {}
        self._char_last_invalidate_reason: dict[str, str] = {}
        self._char_transit_seq: dict[str, int] = {}
        self._instance_id: str = f"inst_{uuid.uuid4().hex[:8]}"
        self._world_epoch: int = 0
        self._world_switching: int = 0
        self._stopping: bool = False

    def _bump_request_gen(self, character_id: str, *, reason: str = "stale_request") -> int:
        nxt = self._char_request_gen.get(character_id, 0) + 1
        self._char_request_gen[character_id] = nxt
        self._char_last_invalidate_reason[character_id] = reason
        return nxt

    def invalidate_pending_walks(self, character_id: str, *, reason: str = "stay_in_room") -> int:
        """Synchronously invalidate any un-registered lock-free start_walk evaluation for ``character_id``."""
        clean_reason = str(reason or "stay_in_room").strip() or "stay_in_room"
        return self._bump_request_gen(character_id, reason=clean_reason)

    async def begin_world_switch(self) -> int:
        """Enter a world-switch barrier: block new walks, bump world epoch, and cancel all active/pending transits."""
        self._world_switching += 1
        self._world_epoch += 1
        try:
            return await self.cancel_all_transits()
        except BaseException:
            self._world_switching = max(0, self._world_switching - 1)
            self._world_epoch += 1
            raise

    def end_world_switch(self) -> None:
        """Leave a world-switch barrier after new world state is committed."""
        self._world_epoch += 1
        if self._world_switching > 0:
            self._world_switching -= 1

    def _bump_transit_seq(self, character_id: str) -> int:
        nxt = self._char_transit_seq.get(character_id, 0) + 1
        self._char_transit_seq[character_id] = nxt
        return nxt

    def _check_request_superseded(
        self,
        character_id: str,
        req_gen: int,
        world_epoch: int,
    ) -> dict[str, Any] | None:
        if self._world_switching > 0:
            return _superseded_payload(character_id, "world_switching")
        if self._world_epoch != world_epoch:
            return _superseded_payload(character_id, "world_changed")
        if self._char_request_gen.get(character_id) != req_gen:
            inv_reason = self._char_last_invalidate_reason.get(character_id, "stale_request")
            return _superseded_payload(character_id, inv_reason)
        return None

    def add_arrival_listener(self, listener: Callable[[RoomArrivalEvent], Any]) -> Callable[[], None]:
        """Register a global async/sync RoomArrivalEvent listener (deduped); returns an unregister callback."""
        if listener not in self._arrival_listeners:
            self._arrival_listeners.append(listener)

        def _unregister() -> None:
            with suppress(ValueError):
                self._arrival_listeners.remove(listener)

        return _unregister

    def remove_arrival_listener(self, listener: Callable[[RoomArrivalEvent], Any]) -> None:
        """Unregister a previously registered RoomArrivalEvent listener if present."""
        with suppress(ValueError):
            self._arrival_listeners.remove(listener)

    async def _dispatch_arrival_event(self, event: RoomArrivalEvent) -> None:
        """Safely fan out a RoomArrivalEvent to all registered global arrival listeners."""
        listeners = list(self._arrival_listeners)
        if not listeners:
            return
        for listener in listeners:
            try:
                res = listener(event)
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "CharacterTransitService arrival listener failed: char=%s %s->%s source=%s walk_id=%s err_type=%s",
                    event.character_id,
                    event.from_room_id,
                    event.to_room_id,
                    event.source,
                    event.walk_id,
                    type(exc).__name__,
                )

    async def emit_direct_arrival(self, event: RoomArrivalEvent) -> None:
        """Emit a RoomArrivalEvent for non-walking direct room transitions (instant teleport / fallback)."""
        if self._stopping:
            logger.debug(
                "emit_direct_arrival skipped (stopping): char=%s %s->%s source=%s",
                event.character_id,
                event.from_room_id,
                event.to_room_id,
                event.source,
            )
            return
        if not event.character_id or not event.to_room_id or event.from_room_id == event.to_room_id:
            logger.debug(
                "emit_direct_arrival skipped (no room change): char=%s from=%r to=%r source=%s",
                event.character_id,
                event.from_room_id,
                event.to_room_id,
                event.source,
            )
            return
        await self._dispatch_arrival_event(event)

    def is_enabled(self) -> bool:
        return self.seconds_per_hop > 0.0

    def _is_db_open(self) -> bool:
        if hasattr(self.db, "_conn"):
            return getattr(self.db, "_conn", None) is not None
        return True

    def _is_transit_active(self, tr: _ActiveTransit, now: datetime) -> bool:
        # T60: Transits belonging to a superseded world epoch are never active/reusable.
        if tr.world_epoch != self._world_epoch:
            return False
        if now < tr.arrive_at:
            return True
        if tr.committing:
            return True
        return tr.task is not None and not tr.task.done()

    def _get_lock(self, character_id: str) -> asyncio.Lock:
        return self._locks.setdefault(character_id, asyncio.Lock())

    @asynccontextmanager
    async def character_lock(self, character_id: str) -> AsyncIterator[None]:
        """Acquire the per-character transit lock shared with start/commit/cancel.

        Callers that also write to SQLite must acquire ``character_lock`` before
        ``db.write_transaction()`` (fixed lock order ``transit_lock -> db._write_lock``).
        """
        async with self._get_lock(character_id):
            yield

    async def _broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        if callable(fn := getattr(self.ws_hub, "broadcast", None)):
            try:
                if inspect.isawaitable(res := fn(event_type, payload)):
                    await res
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "CharacterTransitService broadcast(%s) failed: err_type=%s",
                    event_type,
                    type(exc).__name__,
                )

    async def _load_room_geo(self, room_id: str) -> dict[str, Any] | None:
        row = await self.db.fetchone(
            "SELECT r.id AS room_id, r.name AS room_name, r.place_id, r.floor_id, r.room_x, r.room_y, r.room_role, "
            "p.name AS place_name, p.map_x, p.map_y, p.floors_json, p.world_id "
            "FROM rooms r JOIN town_places p ON p.id = r.place_id WHERE r.id = ?", (room_id,),
        )
        if row is None:
            return None
        pid = str(row["place_id"])
        fid, fidx, gid = _resolve_floor_meta(pid, row["floors_json"], row["floor_id"])
        keys = row.keys() if hasattr(row, "keys") else ()
        wid = str(row["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID) if "world_id" in keys else BUILTIN_TIDE_TOWN_WORLD_ID
        room_role = str(row["room_role"] or "general") if "room_role" in keys else "general"
        return {
            "room_id": str(row["room_id"]),
            "room_name": str(row["room_name"]),
            "room_role": room_role,
            "place_id": pid,
            "place_name": str(row["place_name"]),
            "world_id": wid,
            "floor_id": fid,
            "floor_idx": fidx,
            "ground_floor_id": gid,
            "floor_nav": _extract_floor_nav(row["floors_json"]),
            "room_x": float(row["room_x"]),
            "room_y": float(row["room_y"]),
            "map_x": float(row["map_x"]),
            "map_y": float(row["map_y"]),
        }

    async def _evaluate_neatness_safe(
        self,
        character_id: str,
        from_geo: dict[str, Any],
        to_geo: dict[str, Any],
        *,
        source: str,
    ) -> Any:
        if self.dress_tidy_seconds <= 0.0 and self.dress_change_seconds <= 0.0:
            return None
        try:
            from app.world.wardrobe_neatness import evaluate_departure_neatness
        except ImportError:
            logger.debug("wardrobe_neatness module unavailable; skipping departure neatness check")
            return None
        try:
            return await evaluate_departure_neatness(
                self.db,
                character_id,
                from_geo,
                to_geo,
                source=source,
                decision_client=self.decision_client,
                tidy_seconds=self.dress_tidy_seconds,
                change_seconds=self.dress_change_seconds,
                fast_summon_sources=FAST_SUMMON_WALK_SOURCES,
            )
        except Exception as exc:  # noqa: BLE001
            if _is_db_closed_error(exc):
                logger.debug("Departure neatness check skipped (database closed): char=%s", character_id)
                return None
            logger.warning(
                "Departure neatness evaluation failed (fail-open): char=%s from=%s to=%s source=%s err_type=%s",
                character_id,
                from_geo.get("room_id"),
                to_geo.get("room_id"),
                source,
                type(exc).__name__,
            )
            return None

    async def _apply_neatness_safe(
        self,
        character_id: str,
        plan: Any,
        *,
        expected_world_id: str | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        if plan is None or not getattr(plan, "needs_dressing", False):
            return ("skipped_resolved", None)
        try:
            import app.world.wardrobe_neatness as wn_mod
        except ImportError:
            logger.debug("wardrobe_neatness module unavailable; skipping apply_outfit_neatness_plan")
            return ("failed", None)
        try:
            detailed_fn = getattr(wn_mod, "apply_outfit_neatness_plan_detailed", None)
            if callable(detailed_fn):
                call_kwargs: dict[str, Any] = {"ws_hub": None, "source": "auto_dress"}
                if expected_world_id:
                    sig = inspect.signature(detailed_fn)
                    if "expected_world_id" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        call_kwargs["expected_world_id"] = expected_world_id
                status, evt = await detailed_fn(
                    self.db,
                    character_id,
                    plan,
                    **call_kwargs,
                )
                clean_status = str(status or "failed")
                if clean_status == "applied" and isinstance(evt, dict):
                    return ("applied", evt)
                logger.info(
                    "Outfit neatness apply outcome=%s: char=%s mode=%s reason=%s",
                    clean_status,
                    character_id,
                    getattr(plan, "mode", ""),
                    getattr(plan, "reason", ""),
                )
                return (clean_status, None)
            fallback_kwargs: dict[str, Any] = {"ws_hub": None, "source": "auto_dress"}
            if expected_world_id:
                sig = inspect.signature(wn_mod.apply_outfit_neatness_plan)
                if "expected_world_id" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    fallback_kwargs["expected_world_id"] = expected_world_id
            evt = await wn_mod.apply_outfit_neatness_plan(
                self.db,
                character_id,
                plan,
                **fallback_kwargs,
            )
            if isinstance(evt, dict):
                return ("applied", evt)
            return ("skipped_resolved", None)
        except Exception as exc:  # noqa: BLE001
            if _is_db_closed_error(exc):
                logger.debug("Outfit neatness apply skipped (database closed): char=%s", character_id)
                return ("failed", None)
            logger.warning(
                "Outfit neatness apply failed (continuing walk): char=%s mode=%s reason=%s err_type=%s",
                character_id,
                getattr(plan, "mode", ""),
                getattr(plan, "reason", ""),
                type(exc).__name__,
            )
            return ("failed", None)

    def get_transit(self, character_id: str) -> dict[str, Any] | None:
        tr = self._active.get(character_id)
        if tr is None:
            return None
        now = _utc_now()
        return tr.to_dict(now=now) if self._is_transit_active(tr, now) else None

    def get_all_transits(self) -> dict[str, dict[str, Any]]:
        now = _utc_now()
        return {cid: tr.to_dict(now=now) for cid, tr in list(self._active.items()) if self._is_transit_active(tr, now)}

    def get_characters_heading_to(self, room_id: str) -> list[str]:
        now = _utc_now()
        return [cid for cid, tr in list(self._active.items()) if tr.to_geo["room_id"] == room_id and self._is_transit_active(tr, now)]

    def _compute_duration_ms(
        self,
        hops: int,
        clean_source: str,
        character_id: str,
        *,
        seconds_per_hop_override: float | None = None,
        max_duration_sec: float | None = None,
    ) -> int:
        is_fast_summon = clean_source in FAST_SUMMON_WALK_SOURCES
        effective_per_hop = self.seconds_per_hop
        if seconds_per_hop_override is not None:
            valid_override = (
                isinstance(seconds_per_hop_override, (int, float))
                and not isinstance(seconds_per_hop_override, bool)
                and math.isfinite(float(seconds_per_hop_override))
                and float(seconds_per_hop_override) > 0.0
            )
            if valid_override:
                effective_per_hop = float(seconds_per_hop_override)
            else:
                logger.warning(
                    "Invalid seconds_per_hop_override=%r for char=%s source=%s; using default %.2fs",
                    seconds_per_hop_override,
                    character_id,
                    clean_source,
                    self.seconds_per_hop,
                )
        elif is_fast_summon:
            effective_per_hop = min(self.seconds_per_hop, DEFAULT_FAST_SUMMON_SECONDS_PER_HOP)

        effective_max_dur: float | None = None
        if max_duration_sec is not None:
            valid_cap = (
                isinstance(max_duration_sec, (int, float))
                and not isinstance(max_duration_sec, bool)
                and math.isfinite(float(max_duration_sec))
                and float(max_duration_sec) > 0.0
            )
            if valid_cap:
                effective_max_dur = float(max_duration_sec)
            else:
                logger.warning(
                    "Invalid max_duration_sec=%r for char=%s source=%s; ignoring cap",
                    max_duration_sec,
                    character_id,
                    clean_source,
                )
        elif is_fast_summon:
            effective_max_dur = DEFAULT_FAST_SUMMON_MAX_DURATION_SEC

        duration_sec = hops * effective_per_hop
        if effective_max_dur is not None:
            duration_sec = min(duration_sec, effective_max_dur)
        return int(round(duration_sec * 1000))

    async def start_walk(
        self, character_id: str, from_room_id: str | None, to_room_id: str, *,
        target_activity: str = "", target_sleep_state: str = "awake",
        target_activity_basis: str = "schedule", source: str = "schedule",
        on_arrived: Callable[..., Any] | None = None,
        seconds_per_hop_override: float | None = None,
        max_duration_sec: float | None = None,
    ) -> dict[str, Any] | None:
        if self._stopping or not self.is_enabled() or not from_room_id or not to_room_id:
            return None
        if self._world_switching > 0:
            logger.info("start_walk rejected (world_switching): char=%s to=%s", character_id, to_room_id)
            return _superseded_payload(character_id, "world_switching")
        if from_room_id == to_room_id:
            # P0-01A / T37: Synchronously invalidate any in-flight lock-free start_walk evaluation (staying in origin).
            self.invalidate_pending_walks(character_id, reason="stay_in_origin")
            cur_peek = self._active.get(character_id)
            if (
                cur_peek is not None
                and cur_peek.phase == "dressing"
                and not cur_peek.dress_applied
                and cur_peek.from_meta[0] == to_room_id
                and cur_peek.to_geo["room_id"] != to_room_id
            ):
                cancelled = await self.cancel_walk(
                    character_id,
                    reason="returned_to_origin_while_dressing",
                    broadcast=True,
                    expected_walk_id=cur_peek.walk_id,
                )
                if cancelled is not None:
                    return _superseded_payload(character_id, "returned_to_origin_while_dressing")
            return None

        # P0-01A: Synchronously claim request generation & world epoch BEFORE ANY await!
        req_gen = self._bump_request_gen(character_id, reason="stale_request")
        world_epoch = self._world_epoch

        char_row = await self.db.fetchone(
            "SELECT c.id, c.name, c.enabled, cs.room_id AS db_room_id "
            "FROM characters c LEFT JOIN character_states cs ON cs.character_id = c.id WHERE c.id = ?",
            (character_id,),
        )
        if self._stopping:
            return None
        if (sup := self._check_request_superseded(character_id, req_gen, world_epoch)) is not None:
            logger.info("start_walk discarded (%s, pre_geo): char=%s to=%s", sup["reason"], character_id, to_room_id)
            return sup
        if char_row is not None and not bool(char_row["enabled"]):
            logger.info(
                "start_walk aborted (character_disabled, initial): char=%s to=%s source=%s",
                character_id,
                to_room_id,
                str(source or "schedule").strip() or "schedule",
            )
            return None

        from_geo, to_geo = await self._load_room_geo(from_room_id), await self._load_room_geo(to_room_id)
        if self._stopping:
            return None
        if (sup := self._check_request_superseded(character_id, req_gen, world_epoch)) is not None:
            logger.info("start_walk discarded (%s, post_geo): char=%s to=%s", sup["reason"], character_id, to_room_id)
            return sup
        if char_row is None or from_geo is None or to_geo is None:
            logger.warning("start_walk skipped: invalid entity char=%s from=%s to=%s", character_id, from_room_id, to_room_id)
            return None

        norm_basis = _norm_enum(target_activity_basis, _VALID_BASIS, "planned", "activity_basis", frozenset({"schedule"}))
        norm_sleep = _norm_enum(target_sleep_state, _VALID_SLEEP, "awake", "sleep_state")
        clean_source = str(source or "schedule").strip() or "schedule"
        is_fast_summon = clean_source in FAST_SUMMON_WALK_SOURCES
        char_name, old_task = str(char_row["name"]), None
        accelerated_payload: dict[str, Any] | None = None
        cancelled_dressing_payload: dict[str, Any] | None = None
        accel_prev_remaining_ms = 0
        accel_new_remaining_ms = 0
        accel_prev_source = ""
        loop = asyncio.get_running_loop()

        # Phase 1: Briefly hold per-character lock to verify request generation & snapshot active state.
        async with self._get_lock(character_id):
            if self._stopping:
                return None
            if (sup := self._check_request_superseded(character_id, req_gen, world_epoch)) is not None:
                logger.info(
                    "start_walk discarded (%s, phase1): char=%s to=%s source=%s",
                    sup["reason"],
                    character_id,
                    to_room_id,
                    clean_source,
                )
                return sup
            pre_now = _utc_now()
            pre_existing = self._active.get(character_id)
            pre_active = pre_existing is not None and self._is_transit_active(pre_existing, pre_now)
            pre_same_dest = (
                pre_active and pre_existing is not None and pre_existing.to_geo["room_id"] == to_room_id
            )
            pre_in_dressing = (
                pre_active
                and pre_existing is not None
                and pre_existing.phase == "dressing"
                and not pre_existing.dress_applied
            )
            pre_already_walking = pre_active and not pre_in_dressing
            pre_return_to_origin = (
                pre_in_dressing
                and pre_existing is not None
                and pre_existing.from_meta[0] == to_room_id
            )
            pre_origin_room_id = (
                pre_existing.from_meta[0]
                if (pre_in_dressing and pre_existing is not None)
                else None
            )

        # Phase 2: Lock-free departure neatness evaluation (and true-origin geo load if rerouting during dressing).
        effective_from_geo = from_geo
        if pre_origin_room_id and pre_origin_room_id != from_geo["room_id"]:
            loaded_origin = await self._load_room_geo(pre_origin_room_id)
            if self._stopping:
                return None
            if (sup := self._check_request_superseded(character_id, req_gen, world_epoch)) is not None:
                return sup
            if loaded_origin is not None:
                effective_from_geo = loaded_origin

        pre_dress_plan: Any = None
        if (
            not pre_same_dest
            and not pre_already_walking
            and not pre_return_to_origin
            and norm_sleep != "asleep"
        ):
            pre_dress_plan = await self._evaluate_neatness_safe(
                character_id, effective_from_geo, to_geo, source=clean_source
            )

        # Phase 3: Re-acquire per-character lock.
        # T35/T36/T39 invariant: complete ALL async DB reads BEFORE the final synchronous gate,
        # and NEVER cancel old_task or mutate existing / self._active until AFTER the final sync gate passes!
        async with self._get_lock(character_id):
            if self._stopping:
                return None
            if (sup := self._check_request_superseded(character_id, req_gen, world_epoch)) is not None:
                logger.info(
                    "start_walk discarded (%s): char=%s to=%s source=%s",
                    sup["reason"],
                    character_id,
                    to_room_id,
                    clean_source,
                )
                return sup

            # Async read #1: Verify destination room still belongs to current active world.
            wrow = await self.db.fetchone(
                "SELECT value_json FROM system_config WHERE key = 'active_world_id'"
            )
            active_wid = _parse_active_world_id(wrow["value_json"] if wrow is not None else None)
            dest_wid = str(to_geo.get("world_id") or BUILTIN_TIDE_TOWN_WORLD_ID)
            if dest_wid != active_wid:
                logger.info(
                    "start_walk discarded (world_changed: dest_world=%s active_world=%s): char=%s to=%s source=%s",
                    dest_wid,
                    active_wid,
                    character_id,
                    to_room_id,
                    clean_source,
                )
                return _superseded_payload(character_id, "world_changed")

            now, existing = _utc_now(), self._active.get(character_id)
            existing_active = existing is not None and self._is_transit_active(existing, now)

            # P1-01: Returning to origin room while still dressing cancels the unstarted departure cleanly.
            if (
                existing_active
                and existing is not None
                and existing.phase == "dressing"
                and not existing.dress_applied
                and existing.from_meta[0] == to_room_id
            ):
                # Final sync gate after wrow await (T35/T36)
                if self._stopping:
                    return None
                if (sup := self._check_request_superseded(character_id, req_gen, world_epoch)) is not None:
                    return sup
                popped = self._active.pop(character_id, None)
                if popped is not None:
                    old_task = popped.task
                    if old_task is not None and old_task is not asyncio.current_task() and not old_task.done():
                        old_task.cancel()
                    cancel_seq = self._bump_transit_seq(character_id)
                    cancelled_dressing_payload = {
                        "character_id": character_id,
                        "character_name": popped.character_name,
                        "walk_id": popped.walk_id,
                        "transit_seq": cancel_seq,
                        "transit_instance_id": self._instance_id,
                        "from_room_id": popped.from_meta[0],
                        "to_room_id": popped.to_geo["room_id"],
                        "source": popped.source,
                        "reason": "returned_to_origin_while_dressing",
                    }
            elif existing_active and existing is not None and existing.to_geo["room_id"] == to_room_id:
                # T47: While existing is still in dressing phase (not yet left origin),
                # verify authoritative DB room_id AND enabled flag BEFORE mutating existing or cancelling existing.task!
                enabled_row = await self.db.fetchone(
                    "SELECT enabled FROM characters WHERE id = ?",
                    (character_id,),
                )
                if existing.phase == "dressing" and not existing.dress_applied:
                    cur_state_row = await self.db.fetchone(
                        "SELECT room_id FROM character_states WHERE character_id = ?",
                        (character_id,),
                    )
                    cur_db_room_id = (
                        str(cur_state_row["room_id"] or "").strip()
                        if (cur_state_row is not None and cur_state_row["room_id"] is not None)
                        else ""
                    )
                    # Final sync gate after DB await (T35/T36/T47)
                    if self._stopping:
                        return None
                    if (sup := self._check_request_superseded(character_id, req_gen, world_epoch)) is not None:
                        return sup
                    if self._active.get(character_id) is not existing:
                        return _superseded_payload(character_id, "stale_request")
                    if enabled_row is None or not bool(enabled_row["enabled"]):
                        logger.info(
                            "start_walk aborted (character_disabled, same_dest): char=%s to=%s source=%s",
                            character_id,
                            to_room_id,
                            clean_source,
                        )
                        return None
                    if cur_state_row is not None:
                        if not cur_db_room_id:
                            logger.info(
                                "start_walk discarded (origin_room_changed: db_room_null, same_dest_dressing): char=%s to=%s source=%s",
                                character_id,
                                to_room_id,
                                clean_source,
                            )
                            return _superseded_payload(character_id, "origin_room_changed")
                        if cur_db_room_id == to_room_id:
                            logger.info(
                                "start_walk discarded (already_in_target_room, same_dest_dressing): char=%s room=%s source=%s",
                                character_id,
                                to_room_id,
                                clean_source,
                            )
                            return _superseded_payload(character_id, "already_in_target_room")
                        if cur_db_room_id != existing.from_meta[0] or cur_db_room_id != from_geo["room_id"]:
                            logger.info(
                                "start_walk discarded (origin_room_changed, same_dest_dressing: existing_origin=%s req_from=%s actual=%s): char=%s to=%s source=%s",
                                existing.from_meta[0],
                                from_geo["room_id"],
                                cur_db_room_id,
                                character_id,
                                to_room_id,
                                clean_source,
                            )
                            return _superseded_payload(character_id, "origin_room_changed")
                    now = _utc_now()
                else:
                    # Final sync gate after DB awaits (T35/T36) before any mutation on existing
                    if self._stopping:
                        return None
                    if (sup := self._check_request_superseded(character_id, req_gen, world_epoch)) is not None:
                        return sup
                    if self._active.get(character_id) is not existing:
                        return _superseded_payload(character_id, "stale_request")
                    if enabled_row is None or not bool(enabled_row["enabled"]):
                        logger.info(
                            "start_walk aborted (character_disabled, same_dest): char=%s to=%s source=%s",
                            character_id,
                            to_room_id,
                            clean_source,
                        )
                        return None
                existing.target_activity, existing.target_sleep_state, existing.target_activity_basis = str(target_activity or ""), norm_sleep, norm_basis
                if on_arrived is not None and on_arrived not in existing.callbacks:
                    existing.callbacks.append(on_arrived)
                takeover_ownership = is_fast_summon and existing.source != clean_source
                if is_fast_summon and not existing.committing and now < existing.arrive_at:
                    current_remaining_ms = max(0, int(round((existing.arrive_at - now).total_seconds() * 1000)))
                    fast_walk_ms = self._compute_duration_ms(
                        existing.hops,
                        clean_source,
                        character_id,
                        seconds_per_hop_override=seconds_per_hop_override,
                        max_duration_sec=max_duration_sec,
                    )
                    if existing.phase == "dressing" and not existing.dress_applied and existing.dress_ends_at is not None:
                        current_dress_rem_ms = max(
                            0, int(round((existing.dress_ends_at - now).total_seconds() * 1000))
                        )
                        plan_mode = str(getattr(existing.dress_plan, "mode", "") or "")
                        dress_cap_sec = (
                            DEFAULT_FAST_SUMMON_TIDY_MAX_SECONDS
                            if plan_mode == "tidy"
                            else DEFAULT_FAST_SUMMON_DRESS_MAX_SECONDS
                        )
                        fast_dress_full_ms = (
                            min(existing.dress_duration_ms, max(1, int(round(dress_cap_sec * 1000))))
                            if existing.dress_duration_ms > 0
                            else 0
                        )
                        dress_rem_frac = (
                            max(
                                0.0,
                                min(
                                    1.0,
                                    (existing.dress_ends_at - now).total_seconds()
                                    / max(1e-6, existing.dress_duration_ms / 1000.0),
                                ),
                            )
                            if existing.dress_duration_ms > 0
                            else 0.0
                        )
                        fast_dress_rem_ms = int(round(fast_dress_full_ms * dress_rem_frac))
                        new_dress_rem_ms = (
                            min(current_dress_rem_ms, max(1, fast_dress_rem_ms))
                            if current_dress_rem_ms > 0
                            else 0
                        )
                        cur_walk_ms = (
                            existing.walk_duration_ms
                            if existing.walk_duration_ms > 0
                            else max(1, existing.duration_ms - existing.dress_duration_ms)
                        )
                        new_walk_ms = min(cur_walk_ms, fast_walk_ms) if fast_walk_ms > 0 else cur_walk_ms
                        new_total_rem_ms = new_dress_rem_ms + new_walk_ms
                        if new_walk_ms > 0 and current_remaining_ms > new_total_rem_ms:
                            if (old_task := existing.task) is not None and not old_task.done():
                                old_task.cancel()
                            accel_prev_remaining_ms = current_remaining_ms
                            accel_new_remaining_ms = new_total_rem_ms
                            accel_prev_source = existing.source
                            new_dress_full_ms = (
                                max(new_dress_rem_ms, fast_dress_full_ms)
                                if new_dress_rem_ms > 0
                                else existing.dress_duration_ms
                            )
                            new_dress_elapsed_ms = max(0, new_dress_full_ms - new_dress_rem_ms)
                            new_duration_ms = new_dress_full_ms + new_walk_ms
                            now_mono = loop.time()
                            dress_deadline_mono = now_mono + (new_dress_rem_ms / 1000.0)
                            arrive_deadline_mono = now_mono + (new_total_rem_ms / 1000.0)
                            existing.started_at = now - timedelta(milliseconds=new_dress_elapsed_ms)
                            existing.dress_ends_at = now + timedelta(milliseconds=new_dress_rem_ms)
                            existing.arrive_at = existing.dress_ends_at + timedelta(milliseconds=new_walk_ms)
                            existing.dress_duration_ms = new_dress_full_ms
                            existing.walk_duration_ms = new_walk_ms
                            existing.duration_ms = new_duration_ms
                            existing.dress_deadline_mono = dress_deadline_mono
                            existing.arrive_deadline_mono = arrive_deadline_mono
                            existing.source = clean_source
                            if takeover_ownership:
                                existing.owner_token = f"own_{uuid.uuid4().hex[:8]}"
                            existing.created_req_gen = req_gen
                            existing.timeline_revision += 1
                            existing.transit_seq = self._bump_transit_seq(character_id)
                            if len(existing.waypoints) >= 2 and new_dress_full_ms > 0:
                                stay0 = existing.waypoints[0]
                                existing.waypoints = _prepend_dressing_waypoint(
                                    existing.waypoints[1:],
                                    from_place_id=str(stay0.get("place_id") or existing.from_meta[2]),
                                    from_floor_id=str(stay0.get("floor_id") or existing.from_meta[4]),
                                    from_x=float(stay0.get("from_x", effective_from_geo["room_x"])),
                                    from_y=float(stay0.get("from_y", effective_from_geo["room_y"])),
                                    dress_duration_ms=new_dress_full_ms,
                                    walk_duration_ms=new_walk_ms,
                                )
                            existing.timer_gen += 1
                            new_task = asyncio.create_task(
                                self._timer_worker(
                                    character_id,
                                    existing.walk_id,
                                    existing.timer_gen,
                                    new_walk_ms / 1000.0,
                                    has_dressing=True,
                                    dress_delay_s=new_dress_rem_ms / 1000.0,
                                    dress_deadline_mono=dress_deadline_mono,
                                    arrive_deadline_mono=arrive_deadline_mono,
                                ),
                                name=f"transit-{character_id}-{existing.walk_id}-g{existing.timer_gen}",
                            )
                            self._tasks.add(new_task)
                            new_task.add_done_callback(self._tasks.discard)
                            existing.task = new_task
                            accelerated_payload = existing.to_dict(now=now)
                        else:
                            if existing.source not in FAST_SUMMON_WALK_SOURCES:
                                existing.source = clean_source
                            if takeover_ownership:
                                existing.owner_token = f"own_{uuid.uuid4().hex[:8]}"
                                existing.transit_seq = self._bump_transit_seq(character_id)
                            existing.created_req_gen = req_gen
                            return existing.to_dict(now=now)
                    else:
                        old_dur_s = max(1e-6, existing.duration_ms / 1000.0)
                        prog = max(0.0, min(1.0, (now - existing.started_at).total_seconds() / old_dur_s))
                        rem_fraction = 1.0 - prog
                        had_prior_dressing = existing.dress_duration_ms > 0
                        if had_prior_dressing and existing.walk_duration_ms > 0:
                            walk_rem_fraction = max(
                                0.0,
                                min(
                                    1.0,
                                    (existing.arrive_at - now).total_seconds()
                                    / max(1e-6, existing.walk_duration_ms / 1000.0),
                                ),
                            )
                            fast_target_remaining_ms = int(round(fast_walk_ms * walk_rem_fraction))
                        else:
                            fast_target_remaining_ms = int(round(fast_walk_ms * rem_fraction))
                        if fast_walk_ms > 0 and rem_fraction > 1e-6 and current_remaining_ms > fast_target_remaining_ms:
                            new_remaining_ms = max(1, fast_target_remaining_ms)
                            if (old_task := existing.task) is not None and not old_task.done():
                                old_task.cancel()
                            accel_prev_remaining_ms = current_remaining_ms
                            accel_new_remaining_ms = new_remaining_ms
                            accel_prev_source = existing.source
                            now_mono = loop.time()
                            arrive_deadline_mono = now_mono + (new_remaining_ms / 1000.0)
                            if had_prior_dressing:
                                # P1-02: Rebuild remaining walking waypoints cleanly onto [0.0, 1.0] from exact
                                # current interpolated position so spatial continuity & all timeline fields agree.
                                existing.waypoints = _slice_remaining_waypoints(existing.waypoints, prog)
                                existing.started_at = now
                                existing.arrive_at = now + timedelta(milliseconds=new_remaining_ms)
                                existing.duration_ms = new_remaining_ms
                                existing.walk_duration_ms = new_remaining_ms
                                existing.dress_duration_ms = 0
                                existing.dress_ends_at = None
                                existing.dress_reason = ""
                                existing.dress_label = ""
                                existing.dress_deadline_mono = None
                            else:
                                new_duration_ms = max(new_remaining_ms, fast_walk_ms)
                                new_elapsed_ms = max(0, new_duration_ms - new_remaining_ms)
                                existing.started_at = now - timedelta(milliseconds=new_elapsed_ms)
                                existing.arrive_at = now + timedelta(milliseconds=new_remaining_ms)
                                existing.duration_ms = new_duration_ms
                                existing.walk_duration_ms = new_duration_ms
                                existing.dress_duration_ms = 0
                                existing.dress_ends_at = None
                                existing.dress_reason = ""
                                existing.dress_label = ""
                                existing.dress_deadline_mono = None
                            existing.arrive_deadline_mono = arrive_deadline_mono
                            existing.source = clean_source
                            if takeover_ownership:
                                existing.owner_token = f"own_{uuid.uuid4().hex[:8]}"
                            existing.created_req_gen = req_gen
                            existing.timeline_revision += 1
                            existing.transit_seq = self._bump_transit_seq(character_id)
                            existing.timer_gen += 1
                            new_task = asyncio.create_task(
                                self._timer_worker(
                                    character_id,
                                    existing.walk_id,
                                    existing.timer_gen,
                                    new_remaining_ms / 1000.0,
                                    arrive_deadline_mono=arrive_deadline_mono,
                                ),
                                name=f"transit-{character_id}-{existing.walk_id}-g{existing.timer_gen}",
                            )
                            self._tasks.add(new_task)
                            new_task.add_done_callback(self._tasks.discard)
                            existing.task = new_task
                            accelerated_payload = existing.to_dict(now=now)
                        else:
                            if existing.source not in FAST_SUMMON_WALK_SOURCES:
                                existing.source = clean_source
                            if takeover_ownership:
                                existing.owner_token = f"own_{uuid.uuid4().hex[:8]}"
                                existing.transit_seq = self._bump_transit_seq(character_id)
                            existing.created_req_gen = req_gen
                            return existing.to_dict(now=now)
                else:
                    if is_fast_summon and not existing.committing and existing.source not in FAST_SUMMON_WALK_SOURCES:
                        existing.source = clean_source
                    if takeover_ownership and not existing.committing:
                        existing.owner_token = f"own_{uuid.uuid4().hex[:8]}"
                        existing.transit_seq = self._bump_transit_seq(character_id)
                    return existing.to_dict(now=now)

            if accelerated_payload is None and cancelled_dressing_payload is None:
                route_from_geo = effective_from_geo
                s_scope, s_place, s_floor, s_fidx, s_ground = (
                    "floor",
                    route_from_geo["place_id"],
                    route_from_geo["floor_id"],
                    route_from_geo["floor_idx"],
                    route_from_geo["ground_floor_id"],
                )
                s_xy, s_map_xy = (
                    (route_from_geo["room_x"], route_from_geo["room_y"]),
                    (route_from_geo["map_x"], route_from_geo["map_y"]),
                )
                s_world_id, s_floor_nav = route_from_geo.get("world_id"), route_from_geo.get("floor_nav")
                from_meta = (
                    route_from_geo["room_id"],
                    route_from_geo["room_name"],
                    route_from_geo["place_id"],
                    route_from_geo["place_name"],
                    route_from_geo["floor_id"],
                )
                already_walking_midroute = False
                # T39 / T60: Do NOT cancel existing.task yet! Complete all async DB reads first.
                # Ignore any dead-epoch transit for coordinate sampling / origin forcing (it will be replaced after final gate).
                existing_same_epoch = existing is not None and existing.world_epoch == self._world_epoch
                if existing_same_epoch and existing is not None:
                    if existing.phase != "dressing" or existing.dress_applied:
                        if existing_active:
                            already_walking_midroute = True
                        if now < existing.arrive_at:
                            s_scope, cur_place, cur_floor, cx, cy = existing.sample_position(now)
                            s_xy = (cx, cy)
                            if s_scope == "floor" and cur_place and (prow := await self.db.fetchone("SELECT map_x, map_y, floors_json, world_id FROM town_places WHERE id = ?", (cur_place,))):
                                s_floor, s_fidx, s_ground = _resolve_floor_meta(cur_place, prow["floors_json"], cur_floor)
                                s_floor_nav = _extract_floor_nav(prow["floors_json"])
                                pkeys = prow.keys() if hasattr(prow, "keys") else ()
                                s_world_id = str(prow["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID) if "world_id" in pkeys else BUILTIN_TIDE_TOWN_WORLD_ID
                                s_place, s_map_xy, et = cur_place, (float(prow["map_x"]), float(prow["map_y"])), existing.to_geo
                                from_meta = (et["room_id"], et["room_name"], et["place_id"], et["place_name"], s_floor) if cur_place == et["place_id"] else (*existing.from_meta[:4], s_floor)
                    else:
                        # P1-01: Still in dressing phase -> force true origin room coordinates, never unreached to_geo.
                        if existing.from_meta[0] != route_from_geo["room_id"]:
                            true_origin_geo = await self._load_room_geo(existing.from_meta[0])
                            if true_origin_geo is not None:
                                route_from_geo = true_origin_geo
                                s_place = route_from_geo["place_id"]
                                s_floor = route_from_geo["floor_id"]
                                s_fidx = route_from_geo["floor_idx"]
                                s_ground = route_from_geo["ground_floor_id"]
                                s_xy = (route_from_geo["room_x"], route_from_geo["room_y"])
                                s_map_xy = (route_from_geo["map_x"], route_from_geo["map_y"])
                                s_world_id = route_from_geo.get("world_id")
                                s_floor_nav = route_from_geo.get("floor_nav")
                                from_meta = (
                                    route_from_geo["room_id"],
                                    route_from_geo["room_name"],
                                    route_from_geo["place_id"],
                                    route_from_geo["place_name"],
                                    route_from_geo["floor_id"],
                                )

                # Async read #last: Keep exact character_states query contract and verify character enabled status.
                cur_state_row = await self.db.fetchone(
                    "SELECT room_id FROM character_states WHERE character_id = ?",
                    (character_id,),
                )
                enabled_row = await self.db.fetchone(
                    "SELECT enabled FROM characters WHERE id = ?",
                    (character_id,),
                )
                cur_db_room_id = (
                    str(cur_state_row["room_id"] or "").strip()
                    if (cur_state_row is not None and cur_state_row["room_id"] is not None)
                    else ""
                )

                # ======================================================================
                # FINAL SYNCHRONOUS GATE (T35 / T36 / T38 / T39 / T59):
                # ZERO awaits below this point before self._active[character_id] commit!
                # ======================================================================
                if self._stopping:
                    return None
                if (sup := self._check_request_superseded(character_id, req_gen, world_epoch)) is not None:
                    logger.info(
                        "start_walk discarded (%s, final_gate): char=%s to=%s source=%s",
                        sup["reason"],
                        character_id,
                        to_room_id,
                        clean_source,
                    )
                    return sup
                if enabled_row is None or not bool(enabled_row["enabled"]):
                    logger.info(
                        "start_walk aborted (character_disabled, final_gate): char=%s to=%s source=%s",
                        character_id,
                        to_room_id,
                        clean_source,
                    )
                    return None

                # T38 / T59: Universal actual DB position check (including room_id IS NULL on both normal & mid-walk reroute!).
                if cur_state_row is not None and not cur_db_room_id:
                    logger.info(
                        "start_walk discarded (origin_room_changed: db_room_null, expected=%s, midroute=%s): char=%s to=%s source=%s",
                        route_from_geo["room_id"],
                        already_walking_midroute,
                        character_id,
                        to_room_id,
                        clean_source,
                    )
                    return _superseded_payload(character_id, "origin_room_changed")
                if not already_walking_midroute and cur_state_row is not None:
                    if cur_db_room_id == to_room_id:
                        logger.info(
                            "start_walk discarded (already_in_target_room): char=%s room=%s source=%s",
                            character_id,
                            to_room_id,
                            clean_source,
                        )
                        return _superseded_payload(character_id, "already_in_target_room")
                    if cur_db_room_id != route_from_geo["room_id"]:
                        logger.info(
                            "start_walk discarded (origin_room_changed: expected=%s actual=%s): char=%s to=%s source=%s",
                            route_from_geo["room_id"],
                            cur_db_room_id,
                            character_id,
                            to_room_id,
                            clean_source,
                        )
                        return _superseded_payload(character_id, "origin_room_changed")

                hops, waypoints = _assemble_route(
                    s_scope, s_place, s_floor, s_fidx, s_ground, s_xy, s_map_xy, to_geo, self.max_hops,
                    s_world_id=s_world_id, s_floor_nav=s_floor_nav,
                )
                walk_duration_ms = self._compute_duration_ms(
                    hops,
                    clean_source,
                    character_id,
                    seconds_per_hop_override=seconds_per_hop_override,
                    max_duration_sec=max_duration_sec,
                )
                if hops <= 0 or walk_duration_ms <= 0:
                    return None

                # All validations & final sync gate passed -> NOW safe to cancel old_task and commit new transit!
                if existing is not None and existing.task is not None and not existing.task.done():
                    old_task = existing.task
                    old_task.cancel()

                effective_plan = None if already_walking_midroute else pre_dress_plan
                dress_duration_ms = 0
                if effective_plan is not None and getattr(effective_plan, "needs_dressing", False):
                    raw_dress_sec = float(getattr(effective_plan, "duration_sec", 0.0) or 0.0)
                    if math.isfinite(raw_dress_sec) and raw_dress_sec > 0.0:
                        dress_duration_ms = max(1, int(round(raw_dress_sec * 1000)))

                walk_id = f"walk_{uuid.uuid4().hex[:12]}"
                owner_token = f"own_{uuid.uuid4().hex[:8]}"
                transit_seq = self._bump_transit_seq(character_id)
                started_at = _utc_now()
                now_mono = loop.time()
                if dress_duration_ms > 0 and effective_plan is not None:
                    phase = "dressing"
                    duration_ms = dress_duration_ms + walk_duration_ms
                    dress_ends_at: datetime | None = started_at + timedelta(milliseconds=dress_duration_ms)
                    arrive_at = started_at + timedelta(milliseconds=duration_ms)
                    dress_deadline_mono: float | None = now_mono + (dress_duration_ms / 1000.0)
                    arrive_deadline_mono = now_mono + (duration_ms / 1000.0)
                    waypoints = _prepend_dressing_waypoint(
                        waypoints,
                        from_place_id=route_from_geo["place_id"],
                        from_floor_id=route_from_geo["floor_id"],
                        from_x=route_from_geo["room_x"],
                        from_y=route_from_geo["room_y"],
                        dress_duration_ms=dress_duration_ms,
                        walk_duration_ms=walk_duration_ms,
                    )
                    dress_reason = str(getattr(effective_plan, "reason", "") or "")
                    dress_label = str(getattr(effective_plan, "label", "") or "")
                    has_dressing = True
                else:
                    phase = "walking"
                    duration_ms = walk_duration_ms
                    dress_ends_at = None
                    arrive_at = started_at + timedelta(milliseconds=duration_ms)
                    dress_deadline_mono = None
                    arrive_deadline_mono = now_mono + (duration_ms / 1000.0)
                    dress_reason = ""
                    dress_label = ""
                    effective_plan = None
                    has_dressing = False

                transit = _ActiveTransit(
                    walk_id,
                    character_id,
                    char_name,
                    from_meta,
                    to_geo,
                    started_at,
                    arrive_at,
                    duration_ms,
                    hops,
                    clean_source,
                    waypoints,
                    str(target_activity or ""),
                    norm_sleep,
                    norm_basis,
                    [on_arrived] if on_arrived is not None else [],
                    timeline_revision=1,
                    transit_seq=transit_seq,
                    transit_instance_id=self._instance_id,
                    owner_token=owner_token,
                    created_req_gen=req_gen,
                    world_epoch=world_epoch,
                    world_id=dest_wid,
                    phase=phase,
                    dress_duration_ms=dress_duration_ms,
                    dress_ends_at=dress_ends_at,
                    dress_reason=dress_reason,
                    dress_label=dress_label,
                    dress_plan=effective_plan,
                    dress_applied=False,
                    walk_duration_ms=walk_duration_ms,
                    dress_deadline_mono=dress_deadline_mono,
                    arrive_deadline_mono=arrive_deadline_mono,
                )
                task = asyncio.create_task(
                    self._timer_worker(
                        character_id,
                        walk_id,
                        0,
                        walk_duration_ms / 1000.0,
                        has_dressing=has_dressing,
                        dress_delay_s=dress_duration_ms / 1000.0,
                        dress_deadline_mono=dress_deadline_mono,
                        arrive_deadline_mono=arrive_deadline_mono,
                    ),
                    name=f"transit-{character_id}-{walk_id}",
                )
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
                transit.task = task
                self._active[character_id] = transit
                payload = transit.to_dict(now=started_at)

        await _cancel_and_await(old_task)
        if cancelled_dressing_payload is not None:
            logger.info(
                "Character dressing departure cancelled (returned to origin): char=%s (%s) origin=%s prev_to=%s walk_id=%s",
                character_id,
                cancelled_dressing_payload["character_name"],
                cancelled_dressing_payload["from_room_id"],
                cancelled_dressing_payload["to_room_id"],
                cancelled_dressing_payload["walk_id"],
            )
            await self._broadcast("character.walk_cancelled", cancelled_dressing_payload)
            return _superseded_payload(character_id, "returned_to_origin_while_dressing")
        if self._stopping or self._world_switching > 0 or self._world_epoch != world_epoch:
            return _superseded_payload(
                character_id,
                "world_switching" if self._world_switching > 0 else "world_changed",
            )
        if accelerated_payload is not None:
            logger.info(
                "Character walk accelerated: char=%s (%s) -> %s source=%s->%s phase=%s rev=%d remaining_ms=%d->%d duration_ms=%d walk_id=%s",
                character_id,
                char_name,
                to_geo["room_id"],
                accel_prev_source,
                clean_source,
                accelerated_payload.get("phase", "walking"),
                int(accelerated_payload.get("timeline_revision") or 1),
                accel_prev_remaining_ms,
                accel_new_remaining_ms,
                accelerated_payload["duration_ms"],
                accelerated_payload["walk_id"],
            )
            await self._broadcast("character.walking", accelerated_payload)
            return accelerated_payload

        logger.info(
            "Character walking: char=%s (%s) %s -> %s phase=%s dress_ms=%d walk_ms=%d hops=%d duration_ms=%d source=%s walk_id=%s",
            character_id,
            char_name,
            from_meta[0],
            to_geo["room_id"],
            payload.get("phase", "walking"),
            int(payload.get("dress_duration_ms") or 0),
            int(payload.get("walk_duration_ms") or 0),
            hops,
            duration_ms,
            clean_source,
            walk_id,
        )
        await self._broadcast("character.walking", payload)
        return payload

    async def _complete_dressing_phase(
        self,
        character_id: str,
        expected_walk_id: str,
        *,
        expected_timer_gen: int,
    ) -> float | None:
        outfit_evt: dict[str, Any] | None = None
        walk_payload: dict[str, Any] | None = None
        arrive_deadline_mono: float | None = None
        arrive_at_utc: datetime | None = None
        cur_world_epoch: int = 0
        cur_task = asyncio.current_task()
        loop = asyncio.get_running_loop()

        async with self._get_lock(character_id):
            cur = self._active.get(character_id)
            if (
                cur is None
                or cur.walk_id != expected_walk_id
                or cur.timer_gen != expected_timer_gen
            ):
                return None
            if self._stopping or not self._is_db_open():
                return None
            # P0-01C / T40: Verify world barrier, world epoch & active_world_id BEFORE applying outfit plan!
            if self._world_switching > 0 or self._world_epoch != cur.world_epoch:
                if self._active.get(character_id) is cur:
                    self._active.pop(character_id, None)
                logger.info(
                    "Dressing phase aborted (world_epoch/barrier changed): char=%s walk_id=%s",
                    character_id,
                    expected_walk_id,
                )
                return None
            wrow = await self.db.fetchone(
                "SELECT (SELECT value_json FROM system_config WHERE key = 'active_world_id') AS active_world_raw, "
                "(SELECT enabled FROM characters WHERE id = ?) AS c_enabled",
                (character_id,),
            )
            if wrow is None or wrow["c_enabled"] is None or not bool(wrow["c_enabled"]):
                if self._active.get(character_id) is cur:
                    self._active.pop(character_id, None)
                logger.info(
                    "Dressing phase aborted (character_disabled): char=%s walk_id=%s",
                    character_id,
                    expected_walk_id,
                )
                return None
            active_wid = _parse_active_world_id(wrow["active_world_raw"])
            if cur.world_id and cur.world_id != active_wid:
                if self._active.get(character_id) is cur:
                    self._active.pop(character_id, None)
                logger.info(
                    "Dressing phase aborted (active_world_id changed: walk_world=%s active_world=%s): char=%s walk_id=%s",
                    cur.world_id,
                    active_wid,
                    character_id,
                    expected_walk_id,
                )
                return None
            if self._world_switching > 0 or self._world_epoch != cur.world_epoch:
                if self._active.get(character_id) is cur:
                    self._active.pop(character_id, None)
                return None
            if cur.phase != "dressing" or cur.dress_applied:
                if cur.arrive_deadline_mono is not None:
                    return max(0.0, cur.arrive_deadline_mono - loop.time())
                return max(0.0, (cur.arrive_at - _utc_now()).total_seconds())

            apply_status = "skipped_resolved"
            cur.committing = True
            if cur_task is not None:
                self._committing_tasks.add(cur_task)
            try:
                if cur.dress_plan is not None:
                    apply_status, applied_evt = await self._apply_neatness_safe(
                        character_id,
                        cur.dress_plan,
                        expected_world_id=cur.world_id,
                    )
                    if apply_status == "applied" and applied_evt is not None:
                        outfit_evt = applied_evt
            finally:
                cur.committing = False
                if cur_task is not None:
                    self._committing_tasks.discard(cur_task)

            if apply_status == "skipped_world_changed" or self._world_switching > 0 or self._world_epoch != cur.world_epoch:
                if self._active.get(character_id) is cur:
                    self._active.pop(character_id, None)
                logger.info(
                    "Dressing phase aborted after apply check (world_changed): char=%s walk_id=%s",
                    character_id,
                    expected_walk_id,
                )
                return None

            now = _utc_now()
            cur.dress_applied = True
            cur.phase = "walking"
            cur.dress_ends_at = now
            cur.transit_seq = self._bump_transit_seq(character_id)
            cur_world_epoch = cur.world_epoch
            walk_payload = cur.to_dict(now=now)
            arrive_deadline_mono = cur.arrive_deadline_mono
            arrive_at_utc = cur.arrive_at

        if self._stopping or self._world_switching > 0 or self._world_epoch != cur_world_epoch:
            return None
        if outfit_evt is not None:
            await self._broadcast("outfit.updated", {**outfit_evt, "data": dict(outfit_evt)})
        if self._stopping or self._world_switching > 0 or self._world_epoch != cur_world_epoch:
            return None
        if walk_payload is not None:
            logger.info(
                "Character dressing completed; entering walking phase: char=%s (%s) %s -> %s walk_id=%s remaining_ms=%d",
                character_id,
                walk_payload.get("character_name", ""),
                walk_payload.get("from_room_id", ""),
                walk_payload.get("to_room_id", ""),
                expected_walk_id,
                int(walk_payload.get("remaining_ms") or 0),
            )
            await self._broadcast("character.walking", walk_payload)
        # P1-03: Recompute remaining walk sleep AFTER broadcasts against fixed monotonic deadline.
        if arrive_deadline_mono is not None:
            return max(0.0, arrive_deadline_mono - loop.time())
        if arrive_at_utc is not None:
            return max(0.0, (arrive_at_utc - _utc_now()).total_seconds())
        return 0.0

    async def _timer_worker(
        self,
        character_id: str,
        walk_id: str,
        timer_gen: int,
        delay_s: float,
        *,
        has_dressing: bool = False,
        dress_delay_s: float = 0.0,
        dress_deadline_mono: float | None = None,
        arrive_deadline_mono: float | None = None,
    ) -> None:
        try:
            loop = asyncio.get_running_loop()
            if has_dressing:
                rem_dress = (
                    max(0.0, dress_deadline_mono - loop.time())
                    if dress_deadline_mono is not None
                    else max(0.0, dress_delay_s)
                )
                if rem_dress > 0.0:
                    await asyncio.sleep(rem_dress)
                if self._stopping:
                    return
                walk_rem_s = await self._complete_dressing_phase(
                    character_id,
                    walk_id,
                    expected_timer_gen=timer_gen,
                )
                if walk_rem_s is None or self._stopping:
                    return
                if walk_rem_s > 0.0:
                    await asyncio.sleep(walk_rem_s)
            else:
                rem_walk = (
                    max(0.0, arrive_deadline_mono - loop.time())
                    if arrive_deadline_mono is not None
                    else max(0.0, delay_s)
                )
                if rem_walk > 0.0:
                    await asyncio.sleep(rem_walk)
            if self._stopping:
                return
            await self._commit_arrival(character_id, walk_id, expected_timer_gen=timer_gen, early=False)
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001
            if _is_db_closed_error(exc):
                logger.debug(
                    "Transit arrival timer skipped (database closed): char=%s walk_id=%s err_type=%s",
                    character_id,
                    walk_id,
                    type(exc).__name__,
                )
                return
            logger.error(
                "Transit arrival commit failed: char=%s walk_id=%s err_type=%s",
                character_id,
                walk_id,
                type(exc).__name__,
            )

    async def _commit_arrival(
        self,
        character_id: str,
        expected_walk_id: str | None,
        *,
        expected_timer_gen: int | None = None,
        expected_to_room_id: str | None = None,
        expected_owner_token: str | None = None,
        early: bool,
    ) -> dict[str, Any] | None:
        cancelled_task, transit = None, None
        outfit_evt: dict[str, Any] | None = None
        arrived_at: float = 0.0
        final_transit_seq: int = 0
        cur_task = asyncio.current_task()
        is_filtered = (
            expected_walk_id is not None
            or expected_to_room_id is not None
            or expected_owner_token is not None
        )
        async with self._get_lock(character_id):
            cur = self._active.get(character_id)
            if early and not is_filtered:
                self._bump_request_gen(character_id, reason="arrived")
            if (
                cur is None
                or (expected_walk_id is not None and cur.walk_id != expected_walk_id)
                or (expected_timer_gen is not None and cur.timer_gen != expected_timer_gen)
                or (expected_to_room_id is not None and cur.to_geo["room_id"] != expected_to_room_id)
                or (expected_owner_token is not None and cur.owner_token != expected_owner_token)
            ):
                return None
            # P1-10B (T32): Targeted arrive_immediately on an older walk must NOT invalidate a newer pending start_walk!
            if early and is_filtered and cur.created_req_gen >= self._char_request_gen.get(character_id, 0):
                self._bump_request_gen(character_id, reason="arrived")
            if self._stopping or not self._is_db_open() or self._world_switching > 0 or self._world_epoch != cur.world_epoch:
                if self._active.get(character_id) is cur:
                    self._active.pop(character_id, None)
                logger.debug(
                    "Transit arrival commit skipped (stopping=%s, db_open=%s, world_switching=%d): char=%s walk_id=%s",
                    self._stopping,
                    self._is_db_open(),
                    self._world_switching,
                    character_id,
                    cur.walk_id,
                )
                return None
            cur.committing = True
            if cur_task is not None:
                self._committing_tasks.add(cur_task)
            if early and cur.task is not None and cur.task is not cur_task and not cur.task.done():
                cancelled_task = cur.task
                cancelled_task.cancel()
            now_iso, to_room_id = utc_now_iso(), cur.to_geo["room_id"]
            committed = False
            try:
                pre_chk = await self.db.fetchone(
                    "SELECT (SELECT enabled FROM characters WHERE id=?) AS c_enabled, "
                    "(SELECT p.world_id FROM rooms r JOIN town_places p ON p.id = r.place_id WHERE r.id=?) AS room_world_id, "
                    "(SELECT value_json FROM system_config WHERE key='active_world_id') AS active_world_raw",
                    (character_id, to_room_id),
                )
                pre_active_wid = _parse_active_world_id(pre_chk["active_world_raw"] if pre_chk is not None else None)
                pre_room_wid = (
                    str(pre_chk["room_world_id"] or "").strip()
                    if (pre_chk is not None and pre_chk["room_world_id"] is not None)
                    else ""
                )
                if pre_chk is None or pre_chk["c_enabled"] is None or not pre_room_wid:
                    logger.warning("Transit arrival skipped DB write (entity removed): char=%s room=%s", character_id, to_room_id)
                elif not bool(pre_chk["c_enabled"]):
                    logger.info(
                        "Transit arrival skipped DB write (character_disabled): char=%s room=%s walk_id=%s",
                        character_id,
                        to_room_id,
                        cur.walk_id,
                    )
                elif pre_room_wid != pre_active_wid or self._world_switching > 0 or self._world_epoch != cur.world_epoch:
                    logger.warning(
                        "Transit arrival skipped DB write (world mismatch: room_world=%s active_world=%s): char=%s room=%s walk_id=%s",
                        pre_room_wid,
                        pre_active_wid,
                        character_id,
                        to_room_id,
                        cur.walk_id,
                    )
                else:
                    dress_world_aborted = False
                    if cur.phase == "dressing" and not cur.dress_applied and cur.dress_plan is not None:
                        apply_status, applied_evt = await self._apply_neatness_safe(
                            character_id,
                            cur.dress_plan,
                            expected_world_id=cur.world_id,
                        )
                        if apply_status == "skipped_world_changed":
                            dress_world_aborted = True
                        elif apply_status == "applied" and applied_evt is not None:
                            outfit_evt = applied_evt
                        cur.dress_applied = True
                        cur.phase = "walking"
                        cur.dress_ends_at = _utc_now()
                    if dress_world_aborted or self._world_switching > 0 or self._world_epoch != cur.world_epoch:
                        logger.warning(
                            "Transit arrival skipped DB write (world changed during dressing): char=%s room=%s walk_id=%s",
                            character_id,
                            to_room_id,
                            cur.walk_id,
                        )
                    else:
                        async with self.db.write_transaction() as conn:
                            async with conn.execute(
                                "SELECT (SELECT enabled FROM characters WHERE id=?) AS c_enabled, "
                                "(SELECT p.world_id FROM rooms r JOIN town_places p ON p.id = r.place_id WHERE r.id=?) AS room_world_id, "
                                "(SELECT value_json FROM system_config WHERE key='active_world_id') AS active_world_raw",
                                (character_id, to_room_id),
                            ) as c:
                                chk = await c.fetchone()
                            active_wid = _parse_active_world_id(chk["active_world_raw"] if chk is not None else None)
                            room_wid = (
                                str(chk["room_world_id"] or "").strip()
                                if (chk is not None and chk["room_world_id"] is not None)
                                else ""
                            )
                            if chk is None or chk["c_enabled"] is None or not room_wid:
                                logger.warning("Transit arrival skipped DB write (entity removed): char=%s room=%s", character_id, to_room_id)
                            elif not bool(chk["c_enabled"]):
                                logger.info(
                                    "Transit arrival skipped DB write in tx (character_disabled): char=%s room=%s walk_id=%s",
                                    character_id,
                                    to_room_id,
                                    cur.walk_id,
                                )
                            elif room_wid != active_wid or self._world_switching > 0 or self._world_epoch != cur.world_epoch:
                                logger.warning(
                                    "Transit arrival skipped DB write (world mismatch in tx: room_world=%s active_world=%s): char=%s room=%s walk_id=%s",
                                    room_wid,
                                    active_wid,
                                    character_id,
                                    to_room_id,
                                    cur.walk_id,
                                )
                            else:
                                await conn.execute(
                                    "INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, sleep_state, mood_updated_at, updated_at) "
                                    "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(character_id) DO UPDATE SET room_id=excluded.room_id, "
                                    "activity_text=excluded.activity_text, activity_basis=excluded.activity_basis, sleep_state=excluded.sleep_state, updated_at=excluded.updated_at",
                                    (character_id, to_room_id, cur.target_activity, cur.target_activity_basis, cur.target_sleep_state, now_iso, now_iso),
                                )
                                committed = True
                        if committed:
                            # Capture arrival timestamp immediately after DB commit, strictly before any broadcast or callback.
                            arrived_at = time.time()
                            final_transit_seq = self._bump_transit_seq(character_id)
            except Exception as exc:  # noqa: BLE001
                if _is_db_closed_error(exc):
                    logger.debug(
                        "Transit arrival commit aborted (database closed): char=%s walk_id=%s err_type=%s",
                        character_id,
                        cur.walk_id,
                        type(exc).__name__,
                    )
                    return None
                raise
            finally:
                # Pop from _active ONLY after DB write_transaction has committed (or exited)
                if self._active.get(character_id) is cur:
                    self._active.pop(character_id, None)
                cur.committing = False
                if cur_task is not None:
                    self._committing_tasks.discard(cur_task)
            transit = cur if committed else None
        if cancelled_task is not None:
            await _cancel_and_await(cancelled_task)
        if transit is None or self._stopping or self._world_switching > 0 or self._world_epoch != transit.world_epoch:
            return None
        if outfit_evt is not None:
            await self._broadcast("outfit.updated", {**outfit_evt, "data": dict(outfit_evt)})
        if self._stopping or self._world_switching > 0 or self._world_epoch != transit.world_epoch:
            return None
        to = transit.to_geo
        moved_event: dict[str, Any] = {
            "character_id": transit.character_id, "character_name": transit.character_name,
            "from_room_id": transit.from_meta[0], "to_room_id": to["room_id"], "final_room_id": to["room_id"],
            "to_place_id": to["place_id"], "to_place_name": to["place_name"], "to_floor_id": to["floor_id"], "to_room_name": to["room_name"],
            "activity_text": transit.target_activity, "sleep_state": transit.target_sleep_state,
            "reason": transit.source, "via_walk": True, "hops": transit.hops, "walk_id": transit.walk_id,
            "transit_seq": final_transit_seq, "transit_instance_id": self._instance_id, "early_arrival": early,
        }
        logger.info("Character arrived: char=%s -> %s hops=%d early=%s walk_id=%s", transit.character_id, to["room_id"], transit.hops, early, transit.walk_id)
        await self._broadcast("character.moved", moved_event)
        for cb in list(transit.callbacks):
            try:
                await _invoke_callback(cb, moved_event)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Transit on_arrived callback failed: char=%s walk_id=%s err_type=%s",
                    transit.character_id,
                    transit.walk_id,
                    type(exc).__name__,
                )
        arrival_event = RoomArrivalEvent(
            character_id=transit.character_id,
            from_room_id=transit.from_meta[0] or None,
            to_room_id=str(to["room_id"]),
            source=transit.source,
            walk_id=transit.walk_id,
            early_arrival=bool(early),
            arrived_at=arrived_at,
        )
        await self._dispatch_arrival_event(arrival_event)
        return moved_event

    async def arrive_immediately(
        self,
        character_id: str,
        *,
        expected_walk_id: str | None = None,
        expected_to_room_id: str | None = None,
        expected_owner_token: str | None = None,
    ) -> dict[str, Any] | None:
        return await self._commit_arrival(
            character_id,
            expected_walk_id,
            expected_to_room_id=expected_to_room_id,
            expected_owner_token=expected_owner_token,
            early=True,
        )

    async def arrive_immediately_for_room(self, room_id: str) -> list[dict[str, Any]]:
        targets = [
            (cid, tr.walk_id)
            for cid, tr in list(self._active.items())
            if tr.to_geo["room_id"] == room_id
        ]
        results: list[dict[str, Any]] = []
        for cid, wid in targets:
            evt = await self.arrive_immediately(
                cid,
                expected_walk_id=wid,
                expected_to_room_id=room_id,
            )
            if evt is not None:
                results.append(evt)
        return results

    async def cancel_walk(
        self,
        character_id: str,
        *,
        reason: str = "cancelled",
        broadcast: bool = True,
        expected_walk_id: str | None = None,
        expected_from_room_id: str | None = None,
        expected_sources: Iterable[str] | None = None,
        expected_owner_token: str | None = None,
    ) -> dict[str, Any] | None:
        old: _ActiveTransit | None = None
        old_task: asyncio.Task[None] | None = None
        cancel_seq: int = 0
        allowed_sources = (
            {str(s).strip() for s in expected_sources if str(s or "").strip()}
            if expected_sources is not None
            else None
        )
        is_filtered = (
            expected_walk_id is not None
            or expected_from_room_id is not None
            or allowed_sources is not None
            or expected_owner_token is not None
        )
        async with self._get_lock(character_id):
            if not is_filtered:
                # Invalidate any in-flight lock-free start_walk evaluation for this character (T02/T22).
                self._bump_request_gen(character_id, reason="cancelled")
            cur = self._active.get(character_id)
            if cur is None:
                return None
            if expected_walk_id is not None and cur.walk_id != expected_walk_id:
                return None
            if expected_from_room_id is not None and cur.from_meta[0] != expected_from_room_id:
                return None
            if allowed_sources is not None and cur.source not in allowed_sources:
                return None
            if expected_owner_token is not None and cur.owner_token != expected_owner_token:
                return None
            # P1-10B (T32): Targeted cancel on an older walk must NOT invalidate a newer pending start_walk!
            if is_filtered and cur.created_req_gen >= self._char_request_gen.get(character_id, 0):
                self._bump_request_gen(character_id, reason="cancelled")
            old = self._active.pop(character_id, None)
            if old is not None:
                cancel_seq = self._bump_transit_seq(character_id)
                old_task = old.task
                if old_task is not None and old_task is not asyncio.current_task() and not old_task.done():
                    old_task.cancel()
        await _cancel_and_await(old_task)
        if old is None:
            return None
        payload: dict[str, Any] = {
            "character_id": character_id,
            "character_name": old.character_name,
            "walk_id": old.walk_id,
            "transit_seq": cancel_seq,
            "transit_instance_id": self._instance_id,
            "from_room_id": old.from_meta[0],
            "to_room_id": old.to_geo["room_id"],
            "source": old.source,
            "reason": reason,
        }
        logger.info(
            "Character walk cancelled: char=%s (%s) %s -> %s source=%s reason=%s walk_id=%s",
            character_id,
            old.character_name,
            old.from_meta[0],
            old.to_geo["room_id"],
            old.source,
            reason,
            old.walk_id,
        )
        if broadcast:
            await self._broadcast("character.walk_cancelled", payload)
        return payload

    async def cancel_departures_from_room(
        self,
        room_id: str,
        *,
        sources: Iterable[str] = ("user_interaction",),
        reason: str = "in_person_chat_retained",
    ) -> list[dict[str, Any]]:
        """Cancel active walks departing ``room_id`` whose source is in ``sources``."""
        clean_room_id = str(room_id or "").strip()
        if not clean_room_id:
            return []
        allowed_sources = {str(s).strip() for s in sources if str(s or "").strip()}
        if not allowed_sources:
            return []
        now = _utc_now()
        candidates = [
            (cid, tr.walk_id)
            for cid, tr in list(self._active.items())
            if self._is_transit_active(tr, now)
            and tr.from_meta[0] == clean_room_id
            and tr.to_geo["room_id"] != clean_room_id
            and tr.source in allowed_sources
        ]
        cancelled: list[dict[str, Any]] = []
        for cid, wid in candidates:
            evt = await self.cancel_walk(
                cid,
                reason=reason,
                broadcast=True,
                expected_walk_id=wid,
                expected_from_room_id=clean_room_id,
                expected_sources=allowed_sources,
            )
            if evt is not None:
                cancelled.append(evt)
        return cancelled

    async def cancel_all_transits(self) -> int:
        """Cancel all active in-flight walking transits (used on atomic world switch without stopping service)."""
        # Bump world epoch immediately so any lock-free start_walk evaluation in the old world is discarded (T03).
        self._world_epoch += 1
        char_ids = list(set(self._active.keys()) | set(self._char_request_gen.keys()))
        cancelled = 0
        for cid in char_ids:
            old_task, walk_id = None, None
            async with self._get_lock(cid):
                self._bump_request_gen(cid, reason="world_changed")
                if (old := self._active.pop(cid, None)) is not None:
                    old_task, walk_id = old.task, old.walk_id
                    if old_task is not None and old_task is not asyncio.current_task() and not old_task.done():
                        old_task.cancel()
            await _cancel_and_await(old_task)
            if walk_id is not None:
                cancelled += 1
                logger.info("Character walk cancelled (bulk): char=%s walk_id=%s", cid, walk_id)
        return cancelled

    async def cancel_all(self) -> int:
        """Compatibility alias for WorldService.activate_world."""
        return await self.cancel_all_transits()

    async def stop(self) -> None:
        self._stopping = True
        cur_task = asyncio.current_task()
        tracked: set[asyncio.Task[None]] = {
            t for t in self._tasks if not t.done() and t is not cur_task
        }
        for entry in list(self._active.values()):
            if entry.task is not None and not entry.task.done() and entry.task is not cur_task:
                tracked.add(entry.task)
        committing: set[asyncio.Task[None]] = {
            t for t in self._committing_tasks if not t.done() and t is not cur_task
        }
        self._active.clear()

        to_cancel = [t for t in tracked if t not in committing]
        for task in to_cancel:
            task.cancel()
        if to_cancel:
            await asyncio.gather(*to_cancel, return_exceptions=True)

        if committing:
            _, pending = await asyncio.wait(committing, timeout=2.0)
            if pending:
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

        if to_cancel or committing:
            logger.info(
                "CharacterTransitService stopped (cancelled=%d, drained_commits=%d)",
                len(to_cancel),
                len(committing),
            )
