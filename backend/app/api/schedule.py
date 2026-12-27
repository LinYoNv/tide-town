"""Schedule & background life API endpoints (all protected by require_auth)."""

from __future__ import annotations

import inspect
import json
import logging
import re
import time
from datetime import date, datetime, timedelta
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from app.auth.deps import get_container, require_auth
from app.auth.service import AuthSessionInfo
from app.config import AppError
from app.db.database import utc_now_iso
from app.world.background_life import BackgroundLifeScheduler
from app.world.calendar_context import get_local_now
from app.world.schedule_service import (
    VALID_DURATION_MINUTES,
    VALID_START_MINUTES,
    ScheduleService,
    _collect_overlapping_peer_detach_specs,
    _load_character_identity_index,
    _normalize_companion_tokens,
    cancel_walk_safe,
    floor_quarter_minute,
    format_slot_time_label,
    invalidate_pending_walks_safe,
    is_superseded_transit_payload,
    load_active_world_meta,
    resolve_reroute_origin_for_active_transit,
    serialize_slot_row,
    sync_character_state_from_slot,
)
from app.world.transit_service import RoomArrivalEvent

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["schedule"])

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ScheduleGenerateRequest(BaseModel):
    character_id: str | None = None
    date: str | None = None
    force_unlocked: bool = False


class ScheduleSlotPatchRequest(BaseModel):
    room_id: str | None = None
    activity: str | None = None
    detail_note: str | None = None
    companion_with: list[str] | None = None
    locked_by_user: bool | None = None
    status: str | None = None
    execution_receipt: str | None = None
    reason: str | None = Field(default=None, max_length=200)


class ScheduleSplitHourRequest(BaseModel):
    date: str
    hour: int = Field(..., ge=0, le=23)
    mode: Literal["split_at", "quarters"] = "split_at"
    split_at_minute: int | None = None
    second_room_id: str | None = None
    second_activity: str | None = None


class ScheduleMergeHourRequest(BaseModel):
    date: str
    hour: int = Field(..., ge=0, le=23)
    keep_slot_id: int | None = None


class ScheduleInviteRequest(BaseModel):
    character_id: str
    date: str | None = None
    hour: int = Field(..., ge=0, le=23)
    slot_id: int | None = None
    start_minute: int | None = None
    duration_minutes: int | None = None
    activity: str | None = Field(default=None, max_length=200)
    room_id: str | None = None
    detail_note: str | None = Field(default=None, max_length=500)


def _get_schedule_service(request: Request) -> ScheduleService:
    container = get_container(request)
    svc = container.schedule_service
    if svc is None:
        bg_scheduler = getattr(container, "background_life", None)
        wakeup_cb = (
            getattr(bg_scheduler, "handle_external_wakeup", None)
            if bg_scheduler is not None
            else None
        )
        svc = ScheduleService(
            db=container.db,
            settings=container.settings,
            llm_client=container.llm_client,
            ws_hub=container.ws_hub,
            calendar_fn=container.calendar_context,
            state_service=container.state_service,
            transit_service=container.transit_service,
            rest_gate=getattr(container, "rest_gate", None),
            on_character_woke_up=wakeup_cb if callable(wakeup_cb) else None,
            decision_client=getattr(container, "decision_client", None),
        )
        container.schedule_service = svc
    return svc


def _get_background_life(request: Request) -> BackgroundLifeScheduler:
    container = get_container(request)
    scheduler = container.background_life
    if scheduler is None:
        sched_svc = _get_schedule_service(request)
        scheduler = BackgroundLifeScheduler(
            db=container.db,
            settings=container.settings,
            schedule_service=sched_svc,
            state_service=container.state_service,
            rest_gate=container.rest_gate,
            ws_hub=container.ws_hub,
            backstage_service=getattr(container, "backstage_service", None),
            proactive_engine=getattr(container, "proactive_engine", None),
            llm_client=getattr(container, "llm_client", None),
            transit_service=container.transit_service,
            turn_orchestrator=getattr(container, "turn_orchestrator", None),
            push_dispatcher=getattr(container, "push_dispatcher", None),
            decision_client=getattr(container, "decision_client", None),
        )
        if getattr(sched_svc, "on_character_woke_up", None) is None:
            set_cb = getattr(sched_svc, "set_wakeup_callback", None)
            if callable(set_cb):
                set_cb(scheduler.handle_external_wakeup)
        container.background_life = scheduler
    return scheduler


def _validate_optional_date(date_str: str | None) -> str | None:
    if date_str is None:
        return None
    cleaned = date_str.strip()
    if not cleaned:
        return None
    if not _DATE_RE.match(cleaned):
        raise AppError("ERR_INVALID_DATE", f"非法日期格式: {cleaned}（需 YYYY-MM-DD）", status_code=400)
    try:
        date.fromisoformat(cleaned)
    except ValueError as exc:
        raise AppError("ERR_INVALID_DATE", f"无效日期: {cleaned}", status_code=400) from exc
    return cleaned


def _validate_required_date(date_str: str) -> str:
    cleaned = _validate_optional_date(date_str)
    if not cleaned:
        raise AppError("ERR_INVALID_DATE", "date 不能为空（需 YYYY-MM-DD）", status_code=400)
    return cleaned


def _validate_subslot_grid(start_minute: int | None, duration_minutes: int | None) -> None:
    if start_minute is not None:
        if isinstance(start_minute, bool) or start_minute not in VALID_START_MINUTES:
            raise AppError(
                "ERR_INVALID_SLOT_MINUTE",
                f"非法起始分钟：{start_minute}（仅允许 0/15/30/45）",
                status_code=400,
                detail={"start_minute": start_minute},
            )
    if duration_minutes is not None:
        if isinstance(duration_minutes, bool) or duration_minutes not in VALID_DURATION_MINUTES:
            raise AppError(
                "ERR_INVALID_SLOT_DURATION",
                f"非法时段长度：{duration_minutes}（仅允许 15/30/45/60）",
                status_code=400,
                detail={"duration_minutes": duration_minutes},
            )
    if start_minute is not None and duration_minutes is not None and (start_minute + duration_minutes) > 60:
        raise AppError(
            "ERR_INVALID_SLOT_DURATION",
            f"子时段超出整点边界：start_minute={start_minute}, duration_minutes={duration_minutes}（总和不可超过 60）",
            status_code=400,
            detail={"start_minute": start_minute, "duration_minutes": duration_minutes},
        )


def _parse_companions_json(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if isinstance(x, str)]
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        return [str(x) for x in parsed if isinstance(x, str)] if isinstance(parsed, list) else []
    except (TypeError, ValueError):
        return []


def _build_slot_snapshot(seg: dict[str, Any]) -> dict[str, Any]:
    raw_comp = seg.get("companion_with")
    if raw_comp is None:
        raw_comp = _parse_companions_json(seg.get("companion_with_json"))
    return {
        "start_minute": int(seg.get("start_minute") or 0),
        "duration_minutes": int(seg.get("duration_minutes") or 60),
        "room_id": seg.get("room_id"),
        "activity": str(seg.get("activity") or ""),
        "detail_note": str(seg.get("detail_note") or ""),
        "companion_with": [str(x) for x in raw_comp] if isinstance(raw_comp, list) else [],
        "status": str(seg.get("status") or "planned"),
        "execution_receipt": seg.get("execution_receipt"),
        "source": str(seg.get("source") or "daily_gen"),
        "locked_by_user": bool(seg.get("locked_by_user", False)),
    }


def _build_changed_slot_item(slot: dict[str, Any]) -> dict[str, Any]:
    hour = int(slot.get("hour", 0))
    sm = int(slot.get("start_minute") or 0)
    dm = int(slot.get("duration_minutes") or 60)
    return {
        "slot_id": int(slot["id"]) if slot.get("id") is not None else None,
        "hour": hour,
        "start_minute": sm,
        "duration_minutes": dm,
        "time_label": str(slot.get("time_label") or format_slot_time_label(hour, sm, dm)),
        "room_id": slot.get("room_id"),
        "room_name": str(slot.get("room_name") or ""),
        "place_name": str(slot.get("place_name") or ""),
        "activity": str(slot.get("activity") or ""),
    }


def _build_invite_summary(
    changed_slot: dict[str, Any],
    *,
    home_place_name: str | None = None,
) -> str:
    label = str(changed_slot.get("time_label") or "")
    place_name = str(changed_slot.get("place_name") or "").strip()
    room_name = str(changed_slot.get("room_name") or "").strip()
    is_home = bool(
        (home_place_name and place_name == home_place_name)
        or (not home_place_name and place_name == "主角的家")
    )
    if place_name and room_name and not is_home:
        loc = f"{place_name}·{room_name}"
    else:
        loc = room_name or place_name or str(changed_slot.get("room_id") or "")
    act = re.sub(r"\s+", " ", str(changed_slot.get("activity") or "").strip())
    if len(act) > 20:
        act = act[:20].rstrip()
    head = f"{label} · {loc}" if loc else label
    return f"{head}（{act}）" if act else head


async def _resolve_fallback_room_id(db: Any, char_id: str, requested_room_id: str | None) -> str | None:
    if requested_room_id is not None:
        return requested_room_id
    world_meta = await load_active_world_meta(db)
    active_wid = str(world_meta.get("id") or "tide_town")
    default_spawn = world_meta.get("default_spawn_room_id")
    char_state = await db.fetchone(
        "SELECT room_id FROM character_states WHERE character_id = ?",
        (char_id,),
    )
    user_room_cfg = await db.get_config("user_room_id", None)
    for cand in (
        char_state["room_id"] if char_state else None,
        user_room_cfg if isinstance(user_room_cfg, str) else None,
        default_spawn if isinstance(default_spawn, str) else None,
    ):
        if not cand or not str(cand).strip():
            continue
        ok_room = await db.fetchone(
            """
            SELECT r.id
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE r.id = ? AND r.enabled = 1 AND tp.enabled = 1 AND tp.world_id = ?
            """,
            (str(cand).strip(), active_wid),
        )
        if ok_room is not None:
            return str(ok_room["id"])
    living_room = await db.fetchone(
        """
        SELECT r.id
        FROM rooms r
        JOIN town_places tp ON tp.id = r.place_id
        WHERE tp.world_id = ? AND r.enabled = 1 AND tp.enabled = 1 AND r.room_role = 'living'
        ORDER BY tp.sort_order ASC, r.sort_order ASC, r.id ASC
        LIMIT 1
        """,
        (active_wid,),
    )
    if living_room is not None:
        return str(living_room["id"])
    any_room = await db.fetchone(
        """
        SELECT r.id
        FROM rooms r
        JOIN town_places tp ON tp.id = r.place_id
        WHERE tp.world_id = ? AND r.enabled = 1 AND tp.enabled = 1
        ORDER BY tp.sort_order ASC, r.sort_order ASC, r.id ASC
        LIMIT 1
        """,
        (active_wid,),
    )
    return str(any_room["id"]) if any_room is not None else None


def _normalize_companions(raw: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise AppError("ERR_INVALID_COMPANION", "companion_with 元素必须为字符串", status_code=400)
        tok = item.strip()
        if not tok:
            continue
        if len(tok) > 64:
            raise AppError("ERR_INVALID_COMPANION", "companion_with 单项长度不能超过 64 字符", status_code=400)
        if tok not in seen:
            seen.add(tok)
            deduped.append(tok)
        if len(deduped) >= 16:
            break
    return deduped


async def _broadcast_ws(ws_hub: Any, event_type: str, payload: dict[str, Any]) -> None:
    if ws_hub is None:
        return
    broadcast_fn = getattr(ws_hub, "broadcast", None)
    if not callable(broadcast_fn):
        return
    try:
        res = broadcast_fn(event_type, dict(payload))
        if inspect.isawaitable(res):
            await res
    except Exception as exc:  # noqa: BLE001
        logger.warning("Schedule API failed to broadcast %s: %r", event_type, exc)


async def _resolve_request_local_now(request: Request) -> datetime:
    container = get_container(request)
    tz_name = str(
        await container.db.get_config("system_timezone", container.settings.system_timezone)
        or "Asia/Shanghai"
    )
    return get_local_now(tz_name)


@router.get("/schedules")
async def get_schedules(
    request: Request,
    character_id: str | None = Query(default=None),
    date: str | None = Query(default=None),
    _session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    target_date = _validate_optional_date(date)
    svc = _get_schedule_service(request)
    local_now = await _resolve_request_local_now(request)

    if character_id:
        return await svc.get_schedule(character_id, local_date=target_date, now=local_now)

    container = get_container(request)
    chars = await container.db.fetchall(
        "SELECT id FROM characters WHERE enabled = 1 ORDER BY sort_order ASC, id ASC"
    )
    schedules = [
        await svc.get_schedule(str(c["id"]), local_date=target_date, now=local_now)
        for c in chars
    ]
    resolved_date = schedules[0]["local_date"] if schedules else target_date
    return {
        "local_date": resolved_date,
        "schedules": schedules,
    }


@router.post("/schedules/generate")
async def generate_schedules(
    body: ScheduleGenerateRequest,
    request: Request,
    _session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    target_date = _validate_optional_date(body.date)
    svc = _get_schedule_service(request)
    local_now = await _resolve_request_local_now(request)

    if body.character_id:
        container = get_container(request)
        char_row = await container.db.fetchone(
            "SELECT id, name, enabled FROM characters WHERE id = ?",
            (body.character_id,),
        )
        if char_row is not None and not bool(char_row["enabled"]):
            logger.info(
                "POST /api/schedules/generate rejected disabled character: character_id=%s date=%s",
                body.character_id,
                target_date,
            )
            raise AppError(
                "ERR_CHARACTER_DISABLED",
                f"「{char_row['name']}」当前已停用封存，请先在角色页重新启用后再生成日程",
                status_code=409,
                detail={"character_id": body.character_id},
            )
        return await svc.generate_daily_schedule(
            body.character_id,
            local_date=target_date,
            force_unlocked=body.force_unlocked,
            now=local_now,
        )

    container = get_container(request)
    chars = await container.db.fetchall(
        "SELECT id FROM characters WHERE enabled = 1 ORDER BY sort_order ASC, id ASC"
    )
    tasks_spec: list[tuple[str, bool, str]] = [
        (str(c["id"]), bool(body.force_unlocked), "api_generate_all")
        for c in chars
    ]
    coord_fn = getattr(svc, "generate_coordinated_daily_schedules", None)
    if not tasks_spec:
        schedules: list[dict[str, Any]] = []
    elif callable(coord_fn):
        outcomes = await coord_fn(
            tasks_spec,
            local_date=target_date,
            now=local_now,
            force_meal_plan_regen=bool(body.force_unlocked),
        )
        schedules = []
        returned_ids: list[str] = []
        for item in outcomes:
            if not isinstance(item, dict):
                logger.warning(
                    "POST /api/schedules/generate received invalid coordinated outcome: %r",
                    item,
                )
                raise AppError(
                    "ERR_SCHEDULE_GENERATE_FAILED",
                    "批量生成日程失败：协调器返回无效结果",
                    status_code=500,
                )
            cid = str(item.get("character_id") or "")
            if not item.get("ok"):
                exc_obj = item.get("exception")
                if isinstance(exc_obj, AppError):
                    raise exc_obj
                err_raw = item.get("error")
                if isinstance(err_raw, AppError):
                    raise err_raw
                timed_out = bool(item.get("timed_out", False))
                err_msg = str(err_raw or ("timeout" if timed_out else "unknown"))
                logger.warning(
                    "POST /api/schedules/generate failed for char=%s date=%s timed_out=%s err=%s",
                    cid,
                    target_date,
                    timed_out,
                    err_msg,
                )
                raise AppError(
                    "ERR_SCHEDULE_GENERATE_FAILED",
                    f"生成角色 {cid} 日程失败：{err_msg}",
                    status_code=500,
                    detail={
                        "character_id": cid,
                        "timed_out": timed_out,
                        "error": err_msg,
                    },
                )
            sched = item.get("schedule")
            if not isinstance(sched, dict):
                logger.warning(
                    "POST /api/schedules/generate missing schedule payload for char=%s date=%s",
                    cid,
                    target_date,
                )
                raise AppError(
                    "ERR_SCHEDULE_GENERATE_FAILED",
                    f"生成角色 {cid} 日程失败：返回日程为空",
                    status_code=500,
                    detail={"character_id": cid},
                )
            schedules.append(sched)
            returned_ids.append(cid)
        expected_ids = [cid for cid, _force, _reason in tasks_spec]
        if len(schedules) != len(expected_ids):
            missing_ids = [cid for cid in expected_ids if cid not in set(returned_ids)]
            logger.warning(
                "POST /api/schedules/generate incomplete coordinated outcomes: expected=%s returned=%s missing=%s",
                expected_ids,
                returned_ids,
                missing_ids,
            )
            raise AppError(
                "ERR_SCHEDULE_GENERATE_FAILED",
                f"批量生成日程结果不完整，缺少角色：{', '.join(missing_ids) or 'unknown'}",
                status_code=500,
                detail={"expected_ids": expected_ids, "missing_ids": missing_ids},
            )
    else:
        schedules = [
            await svc.generate_daily_schedule(
                str(c["id"]),
                local_date=target_date,
                force_unlocked=body.force_unlocked,
                now=local_now,
            )
            for c in chars
        ]
    resolved_date = schedules[0].get("local_date", target_date) if schedules else target_date
    return {
        "local_date": resolved_date,
        "schedules": schedules,
    }


@router.patch("/schedules/slots/{slot_id}")
async def patch_schedule_slot(
    slot_id: int,
    body: ScheduleSlotPatchRequest,
    request: Request,
    _session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    svc = _get_schedule_service(request)
    local_now = await _resolve_request_local_now(request)
    patch_data = body.model_dump(exclude_unset=True)
    if "companion_with" in patch_data and patch_data["companion_with"] is not None:
        patch_data["companion_with"] = _normalize_companions(patch_data["companion_with"])
    updated = await svc.patch_slot(slot_id, patch_data, now=local_now)
    return {"slot": updated}


@router.post("/schedules/{character_id}/split-hour")
async def split_schedule_hour(
    character_id: str,
    body: ScheduleSplitHourRequest,
    request: Request,
    _session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    char_id = character_id.strip()
    if not char_id:
        raise AppError("ERR_INVALID_CHARACTER", "character_id 不能为空", status_code=400)

    target_date = _validate_required_date(body.date)
    if body.mode == "split_at":
        if isinstance(body.split_at_minute, bool) or body.split_at_minute not in (15, 30, 45):
            logger.info(
                "split_schedule_hour rejected invalid split_at_minute: char=%s date=%s hour=%d split_at_minute=%r",
                char_id,
                target_date,
                body.hour,
                body.split_at_minute,
            )
            raise AppError(
                "ERR_INVALID_SPLIT_MINUTE",
                "split_at 模式必须提供有效的 split_at_minute（15/30/45）",
                status_code=400,
                detail={"split_at_minute": body.split_at_minute},
            )

    svc = _get_schedule_service(request)
    local_now = await _resolve_request_local_now(request)
    try:
        slots = await svc.split_hour(
            char_id,
            target_date,
            body.hour,
            mode=body.mode,
            split_at_minute=body.split_at_minute,
            second_room_id=body.second_room_id,
            second_activity=body.second_activity,
            now=local_now,
        )
    except AppError:
        raise
    except LookupError as exc:
        logger.info("split_schedule_hour lookup error: char=%s date=%s hour=%d err=%s", char_id, target_date, body.hour, exc)
        raise AppError("ERR_SLOT_NOT_FOUND", str(exc) or "目标角色或时段不存在", status_code=404) from exc
    except ValueError as exc:
        logger.info("split_schedule_hour value error: char=%s date=%s hour=%d err=%s", char_id, target_date, body.hour, exc)
        raise AppError("ERR_INVALID_SPLIT", str(exc) or "拆分时段参数无效", status_code=400) from exc

    return {
        "ok": True,
        "date": target_date,
        "hour": body.hour,
        "slots": slots,
    }


@router.post("/schedules/{character_id}/merge-hour")
async def merge_schedule_hour(
    character_id: str,
    body: ScheduleMergeHourRequest,
    request: Request,
    _session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    char_id = character_id.strip()
    if not char_id:
        raise AppError("ERR_INVALID_CHARACTER", "character_id 不能为空", status_code=400)

    target_date = _validate_required_date(body.date)
    svc = _get_schedule_service(request)
    local_now = await _resolve_request_local_now(request)
    try:
        slot = await svc.merge_hour(
            char_id,
            target_date,
            body.hour,
            keep_slot_id=body.keep_slot_id,
            now=local_now,
        )
    except AppError:
        raise
    except LookupError as exc:
        logger.info("merge_schedule_hour lookup error: char=%s date=%s hour=%d err=%s", char_id, target_date, body.hour, exc)
        raise AppError("ERR_SLOT_NOT_FOUND", str(exc) or "目标角色或时段不存在", status_code=404) from exc
    except ValueError as exc:
        logger.info("merge_schedule_hour value error: char=%s date=%s hour=%d err=%s", char_id, target_date, body.hour, exc)
        raise AppError("ERR_INVALID_MERGE", str(exc) or "合并时段参数无效", status_code=400) from exc

    return {
        "ok": True,
        "date": target_date,
        "hour": body.hour,
        "slot": slot,
    }


@router.post("/schedule/invite")
@router.post("/schedules/invite")
async def invite_character_schedule(
    body: ScheduleInviteRequest,
    request: Request,
    _session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Lock a current/future schedule slot or 15-min sub-slot, add 'user' to companion_with, sync live state & broadcast."""
    container = get_container(request)
    db = container.db

    char_id = body.character_id.strip()
    if not char_id:
        raise AppError("ERR_INVALID_CHARACTER", "character_id 不能为空", status_code=400)
    char_row = await db.fetchone("SELECT id, name, enabled FROM characters WHERE id = ?", (char_id,))
    if char_row is None:
        raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{char_id}", status_code=404)
    char_name = str(char_row["name"])
    if not bool(char_row["enabled"]):
        logger.info(
            "invite_character_schedule rejected disabled character: character_id=%s date=%s hour=%d",
            char_id,
            body.date,
            body.hour,
        )
        raise AppError(
            "ERR_CHARACTER_DISABLED",
            f"「{char_name}」当前已停用封存，请先在角色页重新启用后再邀约",
            status_code=409,
            detail={"character_id": char_id},
        )

    tz_name = str(await db.get_config("system_timezone", container.settings.system_timezone) or "Asia/Shanghai")
    local_now = get_local_now(tz_name)
    today_date = local_now.date()
    today_str = today_date.isoformat()
    current_hour = local_now.hour
    current_minute = local_now.minute

    target_date = _validate_optional_date(body.date) or today_str
    if target_date < today_str or (target_date == today_str and body.hour < current_hour):
        logger.info(
            "invite_character_schedule rejected past hour: char=%s date=%s hour=%d now=%s %02d:%02d",
            char_id,
            target_date,
            body.hour,
            today_str,
            current_hour,
            current_minute,
        )
        raise AppError(
            "ERR_PAST_SCHEDULE_SLOT",
            "只能邀约当前或未来的时段，不能修改已过去的日程",
            status_code=400,
            detail={"date": target_date, "hour": body.hour, "today": today_str, "current_hour": current_hour},
        )

    _validate_subslot_grid(body.start_minute, body.duration_minutes)

    world_meta = await load_active_world_meta(db)
    active_wid = str(world_meta.get("id") or "tide_town")
    world_name = str(world_meta.get("name") or "潮汐小镇")
    home_place_name: str | None = None
    raw_home_pid = world_meta.get("home_place_id")
    if isinstance(raw_home_pid, str) and raw_home_pid.strip():
        hp_row = await db.fetchone(
            "SELECT name FROM town_places WHERE id = ? AND world_id = ?",
            (raw_home_pid.strip(), active_wid),
        )
        if hp_row is not None and hp_row["name"]:
            home_place_name = str(hp_row["name"]).strip()

    requested_room_id: str | None = None
    if body.room_id is not None and body.room_id.strip():
        cand_room = body.room_id.strip()
        room_check = await db.fetchone(
            """
            SELECT r.id, r.name AS room_name, r.place_id, p.name AS place_name
            FROM rooms r
            JOIN town_places p ON p.id = r.place_id
            WHERE r.id = ? AND r.enabled = 1 AND p.enabled = 1 AND p.world_id = ?
            """,
            (cand_room, active_wid),
        )
        if room_check is None:
            raise AppError("ERR_INVALID_ROOM", f"房间不存在、未启用或不属于当前世界：{cand_room}", status_code=400)
        requested_room_id = cand_room

    svc = _get_schedule_service(request)
    identity_index = await _load_character_identity_index(db)
    transit_svc = container.transit_service
    walk_enabled = bool(transit_svc is not None and transit_svc.is_enabled())
    transit_payload: dict[str, Any] | None = None
    updated_slot: dict[str, Any]

    # Path 1: Explicit slot_id provided -> validate ownership + not ended, then patch directly via ScheduleService.patch_slot
    if body.slot_id is not None:
        target_slot_row = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (int(body.slot_id),))
        if target_slot_row is None:
            raise AppError(
                "ERR_SLOT_NOT_FOUND",
                f"日程槽位 {body.slot_id} 不存在",
                status_code=404,
                detail={"slot_id": body.slot_id},
            )
        if (
            str(target_slot_row["character_id"]) != char_id
            or str(target_slot_row["local_date"]) != target_date
            or int(target_slot_row["hour"]) != body.hour
        ):
            logger.info(
                "invite_character_schedule rejected mismatched slot_id: slot_id=%d expected=(%s,%s,%d) actual=(%s,%s,%d)",
                int(body.slot_id),
                char_id,
                target_date,
                body.hour,
                target_slot_row["character_id"],
                target_slot_row["local_date"],
                int(target_slot_row["hour"]),
            )
            raise AppError(
                "ERR_SLOT_MISMATCH",
                f"槽位 {body.slot_id} 不属于 {char_id} 的 {target_date} {body.hour:02d}:00",
                status_code=400,
                detail={
                    "slot_id": body.slot_id,
                    "character_id": char_id,
                    "date": target_date,
                    "hour": body.hour,
                },
            )

        slot_sm = int(target_slot_row["start_minute"] or 0)
        slot_dm = int(target_slot_row["duration_minutes"] or 60)
        if target_date == today_str and body.hour == current_hour and (slot_sm + slot_dm) <= current_minute:
            logger.info(
                "invite_character_schedule rejected past sub-slot by slot_id: char=%s slot_id=%d %02d:%02d..%02d now_min=%d",
                char_id,
                int(body.slot_id),
                body.hour,
                slot_sm,
                slot_sm + slot_dm,
                current_minute,
            )
            raise AppError(
                "ERR_PAST_SCHEDULE_SLOT",
                "不能邀约当前小时内已结束的过去子时段",
                status_code=400,
                detail={
                    "slot_id": body.slot_id,
                    "date": target_date,
                    "hour": body.hour,
                    "start_minute": slot_sm,
                    "duration_minutes": slot_dm,
                    "current_minute": current_minute,
                },
            )

        old_room_id = str(target_slot_row["room_id"]).strip() if target_slot_row["room_id"] else None
        old_companions = _parse_companions_json(target_slot_row["companion_with_json"])
        old_start_minute = slot_sm
        old_duration_minutes = slot_dm
        target_room_id_resolved = requested_room_id if requested_room_id is not None else old_room_id
        if target_room_id_resolved != old_room_id:
            merged_companions = ["user"]
            if old_companions:
                logger.info(
                    "invite_character_schedule stripped stale companions on room change (slot_id): "
                    "char=%s slot_id=%d date=%s %02d:%02d..%02d room=%s->%s old_companions=%s",
                    char_id,
                    int(target_slot_row["id"]),
                    target_date,
                    body.hour,
                    old_start_minute,
                    old_start_minute + old_duration_minutes,
                    old_room_id,
                    target_room_id_resolved,
                    old_companions,
                )
        else:
            merged_companions = _normalize_companions(
                _normalize_companion_tokens(
                    [*old_companions, "user"],
                    identity_index,
                    self_char_id=char_id,
                )
            )
        patch_data: dict[str, Any] = {
            "companion_with": merged_companions,
            "locked_by_user": True,
            "reason": "用户日程邀约",
        }
        if requested_room_id is not None:
            patch_data["room_id"] = requested_room_id
        if body.activity is not None and body.activity.strip():
            patch_data["activity"] = body.activity.strip()
        if body.detail_note is not None:
            patch_data["detail_note"] = body.detail_note

        # patch_slot atomically syncs character_states (incl. sleep_state) when covering (now.hour, now.minute),
        # broadcasts rich schedule.updated + character.moved + character.woke_up, and cascades peer detach when needed.
        updated_slot = await svc.patch_slot(int(target_slot_row["id"]), patch_data, now=local_now)
    else:
        # Path 2: No slot_id -> resolve target [target_sm, target_sm + target_dm)
        is_current_hour_today = target_date == today_str and body.hour == current_hour
        if body.start_minute is not None:
            target_sm = int(body.start_minute)
            target_dm = int(body.duration_minutes) if body.duration_minutes is not None else (60 - target_sm)
        elif body.duration_minutes is not None:
            target_sm = floor_quarter_minute(current_minute) if is_current_hour_today else 0
            target_dm = int(body.duration_minutes)
        elif is_current_hour_today:
            target_sm = floor_quarter_minute(current_minute)
            target_dm = 60 - target_sm
            if target_sm > 0:
                logger.info(
                    "invite_character_schedule auto-aligned current hour sub-slot: char=%s %s %02d:%02d..%02d (now_min=%d)",
                    char_id,
                    target_date,
                    body.hour,
                    target_sm,
                    target_sm + target_dm,
                    current_minute,
                )
        else:
            target_sm = 0
            target_dm = 60

        _validate_subslot_grid(target_sm, target_dm)

        if is_current_hour_today and (target_sm + target_dm) <= current_minute:
            logger.info(
                "invite_character_schedule rejected past sub-slot: char=%s %s %02d:%02d..%02d now_min=%d",
                char_id,
                target_date,
                body.hour,
                target_sm,
                target_sm + target_dm,
                current_minute,
            )
            raise AppError(
                "ERR_PAST_SCHEDULE_SLOT",
                "不能邀约当前小时内已结束的过去子时段",
                status_code=400,
                detail={
                    "date": target_date,
                    "hour": body.hour,
                    "start_minute": target_sm,
                    "duration_minutes": target_dm,
                    "current_minute": current_minute,
                },
            )

        existing_rows = await db.fetchall(
            """
            SELECT * FROM schedule_slots
            WHERE character_id = ? AND local_date = ? AND hour = ?
            ORDER BY start_minute ASC, id ASC
            """,
            (char_id, target_date, body.hour),
        )
        exact_match = next(
            (
                r
                for r in existing_rows
                if int(r["start_minute"] or 0) == target_sm
                and int(r["duration_minutes"] or 60) == target_dm
            ),
            None,
        )

        if exact_match is not None:
            old_room_id = str(exact_match["room_id"]).strip() if exact_match["room_id"] else None
            old_companions = _parse_companions_json(exact_match["companion_with_json"])
            old_start_minute = int(exact_match["start_minute"] or 0)
            old_duration_minutes = int(exact_match["duration_minutes"] or 60)
            target_room_id_resolved = requested_room_id if requested_room_id is not None else old_room_id
            if target_room_id_resolved != old_room_id:
                merged_companions = ["user"]
                if old_companions:
                    logger.info(
                        "invite_character_schedule stripped stale companions on room change (exact_match): "
                        "char=%s slot_id=%d date=%s %02d:%02d..%02d room=%s->%s old_companions=%s",
                        char_id,
                        int(exact_match["id"]),
                        target_date,
                        body.hour,
                        old_start_minute,
                        old_start_minute + old_duration_minutes,
                        old_room_id,
                        target_room_id_resolved,
                        old_companions,
                    )
            else:
                merged_companions = _normalize_companions(
                    _normalize_companion_tokens(
                        [*old_companions, "user"],
                        identity_index,
                        self_char_id=char_id,
                    )
                )
            patch_data = {
                "companion_with": merged_companions,
                "locked_by_user": True,
                "reason": "用户日程邀约",
            }
            if requested_room_id is not None:
                patch_data["room_id"] = requested_room_id
            if body.activity is not None and body.activity.strip():
                patch_data["activity"] = body.activity.strip()
            if body.detail_note is not None:
                patch_data["detail_note"] = body.detail_note

            updated_slot = await svc.patch_slot(int(exact_match["id"]), patch_data, now=local_now)
        else:
            base_slot = next(
                (
                    r
                    for r in existing_rows
                    if int(r["start_minute"] or 0) <= target_sm < (int(r["start_minute"] or 0) + int(r["duration_minutes"] or 60))
                ),
                existing_rows[0] if existing_rows else None,
            )

            if base_slot is not None:
                old_room_id = str(base_slot["room_id"]).strip() if base_slot["room_id"] else None
                old_companions = _parse_companions_json(base_slot["companion_with_json"])
                old_start_minute = int(base_slot["start_minute"] or 0)
                old_duration_minutes = int(base_slot["duration_minutes"] or 60)
                resolved_room_id = requested_room_id if requested_room_id is not None else old_room_id
                if resolved_room_id is None:
                    resolved_room_id = await _resolve_fallback_room_id(db, char_id, None)
                if resolved_room_id != old_room_id:
                    companions = ["user"]
                    if old_companions:
                        logger.info(
                            "invite_character_schedule stripped stale companions on room change (split_upsert): "
                            "char=%s date=%s %02d:%02d..%02d (base %02d..%02d) room=%s->%s old_companions=%s",
                            char_id,
                            target_date,
                            body.hour,
                            target_sm,
                            target_sm + target_dm,
                            old_start_minute,
                            old_start_minute + old_duration_minutes,
                            old_room_id,
                            resolved_room_id,
                            old_companions,
                        )
                else:
                    companions = _normalize_companions(
                        _normalize_companion_tokens(
                            [*old_companions, "user"],
                            identity_index,
                            self_char_id=char_id,
                        )
                    )
                final_activity = (
                    body.activity.strip()
                    if (body.activity is not None and body.activity.strip())
                    else str(base_slot["activity"] or "一起相处")
                )
                base_detail = str(base_slot["detail_note"] or "")
                base_room_or_activity_changed = (
                    resolved_room_id != base_slot["room_id"]
                    or final_activity != str(base_slot["activity"] or "")
                )
                if body.detail_note is not None:
                    final_detail = body.detail_note
                elif base_room_or_activity_changed:
                    final_detail = ""
                    if base_detail.strip():
                        logger.info(
                            "invite_to_schedule cleared stale detail_note on room/activity change: "
                            "character_id=%s date=%s hour=%d range=%02d..%02d room=%s->%s activity=%r->%r old_detail=%r",
                            char_id,
                            target_date,
                            body.hour,
                            target_sm,
                            target_sm + target_dm,
                            base_slot["room_id"],
                            resolved_room_id,
                            str(base_slot["activity"] or ""),
                            final_activity,
                            base_detail.strip()[:40],
                        )
                else:
                    final_detail = base_detail
                fallback_fields: dict[str, Any] | None = None
            else:
                resolved_room_id = await _resolve_fallback_room_id(db, char_id, requested_room_id)
                room_info_pre = (
                    await db.fetchone("SELECT name AS room_name FROM rooms WHERE id = ?", (resolved_room_id,))
                    if resolved_room_id
                    else None
                )
                room_name_fallback = (
                    str(room_info_pre["room_name"]) if (room_info_pre and room_info_pre["room_name"]) else ""
                )
                companions = ["user"]
                final_activity = (
                    body.activity.strip()
                    if (body.activity is not None and body.activity.strip())
                    else (f"在{room_name_fallback}相聚" if room_name_fallback else "一起相处")
                )
                final_detail = body.detail_note or ""

                # If creating a sub-slot inside an ungenerated hour, fill untouched quarters with prior state (not the invite).
                fallback_fields = None
                if target_sm > 0 or (target_sm + target_dm) < 60:
                    prev_state = await db.fetchone(
                        "SELECT room_id, activity_text FROM character_states WHERE character_id = ?",
                        (char_id,),
                    )
                    prev_room_id = await _resolve_fallback_room_id(
                        db,
                        char_id,
                        str(prev_state["room_id"]) if (prev_state and prev_state["room_id"]) else None,
                    )
                    prev_activity = (
                        str(prev_state["activity_text"]).strip()
                        if (prev_state and prev_state["activity_text"] and str(prev_state["activity_text"]).strip())
                        else "自由活动"
                    )
                    fallback_fields = {
                        "room_id": prev_room_id or resolved_room_id,
                        "activity": prev_activity,
                        "detail_note": "",
                        "companion_with": [],
                        "status": "planned",
                        "execution_receipt": None,
                        "source": "daily_gen",
                        "locked_by_user": False,
                    }

            now_iso = utc_now_iso()
            seg_fields = {
                "room_id": resolved_room_id,
                "activity": final_activity,
                "detail_note": final_detail,
                "companion_with": companions,
                "status": "planned",
                "execution_receipt": None,
                "source": "manual",
                "locked_by_user": True,
            }

            sync_diff: dict[str, Any] | None = None
            moved_event: dict[str, Any] | None = None
            direct_arrived_at: float | None = None
            woke_up_sleep_state: str | None = None
            written_slot_id = 0
            invite_detach_specs: list[dict[str, Any]] = []

            async with db.write_transaction() as conn:
                upsert_res = await svc.upsert_hour_segment(
                    conn,
                    char_id,
                    target_date,
                    body.hour,
                    target_sm,
                    target_dm,
                    seg_fields,
                    respect_locked=False,
                    now_iso=now_iso,
                    fallback_fields=fallback_fields,
                )
                written_segs = upsert_res.get("written_segments") or []
                target_seg = next(
                    (s for s in written_segs if int(s["start_minute"]) == target_sm),
                    written_segs[0] if written_segs else None,
                )
                if target_seg is None or not target_seg.get("id"):
                    raise AppError("ERR_SCHEDULE_INVITE_FAILED", "邀约时段写入失败", status_code=500)
                written_slot_id = int(target_seg["id"])

                before_segs = upsert_res.get("before_segments") or []
                invite_detach_specs = _collect_overlapping_peer_detach_specs(
                    before_segs,
                    written_segs,
                    local_date=target_date,
                    hour=body.hour,
                    new_room_id=resolved_room_id,
                    new_companions=companions,
                    identity_index=identity_index,
                    self_char_id=char_id,
                )
                if len(before_segs) == 1:
                    before_obj: dict[str, Any] = _build_slot_snapshot(before_segs[0])
                elif before_segs:
                    snaps = [_build_slot_snapshot(s) for s in before_segs]
                    before_obj = {**snaps[0], "segments": snaps}
                else:
                    before_obj = {}
                after_obj = _build_slot_snapshot(target_seg)

                await conn.execute(
                    """
                    INSERT INTO schedule_revisions (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, '用户日程邀约', 'manual', NULL, NULL, ?)
                    """,
                    (
                        char_id,
                        target_date,
                        body.hour,
                        target_sm,
                        target_dm,
                        json.dumps(before_obj, ensure_ascii=False),
                        json.dumps(after_obj, ensure_ascii=False),
                        now_iso,
                    ),
                )

                if is_current_hour_today and target_sm <= current_minute < (target_sm + target_dm):
                    sync_diff = await sync_character_state_from_slot(
                        conn,
                        char_id,
                        target_seg,
                        now_iso=now_iso,
                        defer_room_move=walk_enabled,
                    )
                    if not sync_diff["deferred_walk"] and sync_diff["room_changed"] and sync_diff["new_room_id"]:
                        async with conn.execute(
                            """
                            SELECT r.id, r.name AS room_name, r.place_id, p.name AS place_name
                            FROM rooms r
                            LEFT JOIN town_places p ON p.id = r.place_id
                            WHERE r.id = ?
                            """,
                            (sync_diff["new_room_id"],),
                        ) as cur:
                            dest_room = await cur.fetchone()
                        moved_event = {
                            "character_id": char_id,
                            "character_name": char_name,
                            "from_room_id": sync_diff["old_room_id"],
                            "to_room_id": sync_diff["new_room_id"],
                            "to_place_id": str(dest_room["place_id"] or "") if dest_room else "",
                            "to_place_name": str(dest_room["place_name"] or "") if dest_room else "",
                            "to_room_name": str(dest_room["room_name"] or "") if dest_room else "",
                            "activity_text": final_activity,
                            "reason": "用户日程邀约",
                        }
                    if sync_diff["woke_up"]:
                        woke_up_sleep_state = str(sync_diff.get("new_sleep_state") or "awake")
                elif is_current_hour_today:
                    logger.info(
                        "invite_character_schedule deferred live state sync for future sub-slot in current hour: "
                        "char=%s %s %02d:%02d..%02d now_min=%d",
                        char_id,
                        target_date,
                        body.hour,
                        target_sm,
                        target_sm + target_dm,
                        current_minute,
                    )

            if moved_event is not None:
                direct_arrived_at = time.time()

            updated_row = await db.fetchone(
                """
                SELECT s.*, r.name AS room_name, r.place_id AS place_id, p.name AS place_name
                FROM schedule_slots s
                LEFT JOIN rooms r ON r.id = s.room_id
                LEFT JOIN town_places p ON p.id = r.place_id
                WHERE s.id = ?
                """,
                (written_slot_id,),
            )
            if updated_row is None:
                raise AppError("ERR_SCHEDULE_INVITE_FAILED", "无法读取已写入的邀约时段", status_code=500)
            updated_slot = serialize_slot_row(updated_row)

            changed_item = _build_changed_slot_item(updated_slot)
            await _broadcast_ws(
                container.ws_hub,
                "schedule.updated",
                {
                    "character_id": char_id,
                    "character_name": char_name,
                    "date": target_date,
                    "local_date": target_date,
                    "hour": body.hour,
                    "slot_id": updated_slot["id"],
                    "source": "manual",
                    "trigger_type": "manual",
                    "action": "schedule_invite",
                    "summary": _build_invite_summary(changed_item, home_place_name=home_place_name),
                    "changed_slots": [changed_item],
                },
            )
            if sync_diff is not None and sync_diff["deferred_walk"] and walk_enabled and transit_svc is not None:
                transit_payload = await transit_svc.start_walk(
                    char_id,
                    str(sync_diff["old_room_id"]),
                    str(sync_diff["new_room_id"]),
                    target_activity=str(sync_diff.get("new_activity_text") or final_activity),
                    target_sleep_state=str(sync_diff.get("new_sleep_state") or "awake"),
                    target_activity_basis=str(sync_diff.get("activity_basis") or "planned"),
                    source="invite",
                )
                if is_superseded_transit_payload(transit_payload):
                    logger.info(
                        "invite_character_schedule start_walk superseded/skipped (no immediate fallback): "
                        "char=%s %s->%s reason=%s",
                        char_id,
                        sync_diff["old_room_id"],
                        sync_diff["new_room_id"],
                        transit_payload.get("reason"),
                    )
                    transit_payload = None
                elif transit_payload is None and sync_diff["new_room_id"]:
                    logger.warning(
                        "invite_character_schedule start_walk returned None; falling back to immediate move: "
                        "char=%s %s->%s",
                        char_id,
                        sync_diff["old_room_id"],
                        sync_diff["new_room_id"],
                    )
                    fallback_ts = utc_now_iso()
                    async with db.write_transaction() as conn:
                        await conn.execute(
                            """
                            UPDATE character_states
                            SET room_id = ?, activity_text = ?, activity_basis = ?, sleep_state = ?, updated_at = ?
                            WHERE character_id = ?
                            """,
                            (
                                sync_diff["new_room_id"],
                                str(sync_diff.get("new_activity_text") or final_activity),
                                str(sync_diff.get("activity_basis") or "planned"),
                                str(sync_diff.get("new_sleep_state") or "awake"),
                                fallback_ts,
                                char_id,
                            ),
                        )
                    direct_arrived_at = time.time()
                    dest_room = await db.fetchone(
                        """
                        SELECT r.id, r.name AS room_name, r.place_id, p.name AS place_name
                        FROM rooms r
                        LEFT JOIN town_places p ON p.id = r.place_id
                        WHERE r.id = ?
                        """,
                        (sync_diff["new_room_id"],),
                    )
                    moved_event = {
                        "character_id": char_id,
                        "character_name": char_name,
                        "from_room_id": sync_diff["old_room_id"],
                        "to_room_id": sync_diff["new_room_id"],
                        "to_place_id": str(dest_room["place_id"] or "") if dest_room else "",
                        "to_place_name": str(dest_room["place_name"] or "") if dest_room else "",
                        "to_room_name": str(dest_room["room_name"] or "") if dest_room else "",
                        "activity_text": final_activity,
                        "reason": "用户日程邀约",
                    }
            elif sync_diff is not None and transit_svc is not None:
                existing_tr = transit_svc.get_transit(char_id)
                target_rid = sync_diff.get("new_room_id")
                if existing_tr is not None and existing_tr.get("to_room_id") != target_rid:
                    existing_walk_id = str(existing_tr.get("walk_id") or "").strip() or None
                    if walk_enabled and not sync_diff.get("room_changed") and target_rid:
                        reroute_action, reroute_origin = resolve_reroute_origin_for_active_transit(
                            existing_tr,
                            str(target_rid),
                            fallback_origin_room_id=str(sync_diff.get("old_room_id") or "").strip() or None,
                        )
                        if reroute_action == "cancel_origin":
                            logger.info(
                                "invite_character_schedule cancelling dressing walk returned to origin room: "
                                "char=%s origin=%s prev_to=%s walk_id=%s",
                                char_id,
                                existing_tr.get("from_room_id"),
                                existing_tr.get("to_room_id"),
                                existing_walk_id,
                            )
                            await cancel_walk_safe(
                                transit_svc,
                                char_id,
                                reason="returned_to_origin_while_dressing",
                                expected_walk_id=existing_walk_id,
                            )
                            invalidate_pending_walks_safe(
                                transit_svc,
                                char_id,
                                reason="returned_to_origin_while_dressing",
                            )
                        else:
                            reroute_payload = await transit_svc.start_walk(
                                char_id,
                                str(reroute_origin or ""),
                                str(target_rid),
                                target_activity=str(sync_diff.get("new_activity_text") or final_activity),
                                target_sleep_state=str(sync_diff.get("new_sleep_state") or "awake"),
                                target_activity_basis=str(sync_diff.get("activity_basis") or "planned"),
                                source="invite",
                            )
                            if is_superseded_transit_payload(reroute_payload):
                                logger.info(
                                    "invite_character_schedule reroute start_walk superseded/skipped: "
                                    "char=%s %s->%s reason=%s",
                                    char_id,
                                    reroute_origin,
                                    target_rid,
                                    reroute_payload.get("reason"),
                                )
                            elif reroute_payload is not None:
                                transit_payload = reroute_payload
                            else:
                                await cancel_walk_safe(
                                    transit_svc,
                                    char_id,
                                    expected_walk_id=existing_walk_id,
                                )
                    else:
                        await cancel_walk_safe(
                            transit_svc,
                            char_id,
                            expected_walk_id=existing_walk_id,
                        )
                        invalidate_pending_walks_safe(
                            transit_svc,
                            char_id,
                            reason="stay_in_room" if not sync_diff.get("room_changed") else "immediate_state_sync",
                        )
                elif existing_tr is None:
                    # T37: Invalidate unregistered lock-free departure evaluations on stay-in-room / immediate invite.
                    invalidate_pending_walks_safe(
                        transit_svc,
                        char_id,
                        reason="stay_in_room" if not sync_diff.get("room_changed") else "immediate_state_sync",
                    )
            if moved_event is not None:
                arrived_at = direct_arrived_at if direct_arrived_at is not None else time.time()
                await _broadcast_ws(container.ws_hub, "character.moved", moved_event)
                if transit_svc is not None:
                    emit_direct = getattr(transit_svc, "emit_direct_arrival", None)
                    from_rid = str(moved_event.get("from_room_id") or "").strip() or None
                    to_rid = str(moved_event.get("to_room_id") or "").strip()
                    if callable(emit_direct) and to_rid and from_rid != to_rid:
                        try:
                            await emit_direct(
                                RoomArrivalEvent(
                                    character_id=char_id,
                                    from_room_id=from_rid,
                                    to_room_id=to_rid,
                                    source="invite",
                                    walk_id=None,
                                    early_arrival=False,
                                    arrived_at=arrived_at,
                                )
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "invite_character_schedule emit_direct_arrival failed: char=%s %s->%s err=%s",
                                char_id,
                                from_rid,
                                to_rid,
                                exc,
                            )
            if woke_up_sleep_state is not None:
                bg_scheduler = getattr(container, "background_life", None)
                handle_ext = (
                    getattr(bg_scheduler, "handle_external_wakeup", None)
                    if bg_scheduler is not None
                    else None
                )
                if callable(handle_ext):
                    res = await handle_ext(
                        character_id=char_id,
                        character_name=char_name,
                        sleep_state=woke_up_sleep_state,
                        source="schedule_invite",
                    )
                    if getattr(bg_scheduler, "ws_hub", None) is not container.ws_hub and isinstance(res, dict):
                        await _broadcast_ws(container.ws_hub, "character.woke_up", res)
                else:
                    if getattr(svc, "rest_gate", None) is None and getattr(container, "rest_gate", None) is not None:
                        svc.rest_gate = container.rest_gate
                    payload = await svc._collect_real_wakeup_payload(
                        character_id=char_id,
                        character_name=char_name,
                        sleep_state=woke_up_sleep_state,
                    )
                    await _broadcast_ws(container.ws_hub, "character.woke_up", payload)
            for detach_spec in invite_detach_specs:
                await svc.detach_departed_companion_from_peers(
                    departed_char_id=char_id,
                    local_date=detach_spec["local_date"],
                    hour=detach_spec["hour"],
                    start_minute=detach_spec["start_minute"],
                    duration_minutes=detach_spec["duration_minutes"],
                    old_room_id=detach_spec["old_room_id"],
                    new_room_id=detach_spec["new_room_id"],
                    old_companions=detach_spec["old_companions"],
                    new_companions=detach_spec["new_companions"],
                    now=local_now,
                    trigger_source="schedule_invite",
                )

    # Build contextual suggested opener for seamless jump to in-person chat or phone DM.
    slot_sm = int(updated_slot.get("start_minute") or 0)
    slot_dm = int(updated_slot.get("duration_minutes") or 60)
    hm_label = f"{body.hour:02d}:00" if slot_sm == 0 else f"{body.hour:02d}:{slot_sm:02d}"
    target_d_obj = date.fromisoformat(target_date)
    if target_d_obj == today_date:
        time_label = f"今天 {hm_label}"
    elif target_d_obj == today_date + timedelta(days=1):
        time_label = f"明天 {hm_label}"
    else:
        time_label = f"{target_date} {hm_label}"

    place_name = str(updated_slot.get("place_name") or "").strip()
    room_name = str(updated_slot.get("room_name") or "").strip()
    location_label = f"{place_name}·{room_name}" if (place_name and room_name) else (room_name or place_name or world_name)
    slot_activity = str(updated_slot.get("activity") or "一起待会儿").strip()
    suggested_opener = f"{time_label}要不要一起去{location_label}「{slot_activity}」呀？我已经把这段时间留出来啦～"

    active_transit = (
        transit_payload
        if transit_payload is not None
        else (transit_svc.get_transit(char_id) if transit_svc is not None else None)
    )
    user_room_id = await db.get_config("user_room_id")
    cur_state_row = await db.fetchone(
        "SELECT room_id FROM character_states WHERE character_id = ?",
        (char_id,),
    )
    target_room_id = updated_slot.get("room_id")
    is_active_invite_now = bool(
        target_date == today_str
        and body.hour == current_hour
        and slot_sm <= current_minute < (slot_sm + slot_dm)
    )
    heading_to_user_room = bool(
        user_room_id
        and (
            (active_transit is not None and active_transit.get("to_room_id") == user_room_id)
            or (is_active_invite_now and target_room_id == user_room_id)
        )
    )
    same_room = bool(
        user_room_id
        and (
            (cur_state_row and cur_state_row["room_id"] == user_room_id)
            or heading_to_user_room
        )
    )
    recommended_channel = "in_person" if same_room else "phone"
    recommended_room_key = f"room:{user_room_id}" if same_room else f"phone:dm:{char_id}"

    return {
        "ok": True,
        "slot": updated_slot,
        "transit": active_transit,
        "suggested_opener": suggested_opener,
        "invite_context": {
            "character_id": char_id,
            "character_name": char_name,
            "local_date": target_date,
            "hour": body.hour,
            "slot_id": updated_slot.get("id"),
            "start_minute": slot_sm,
            "duration_minutes": slot_dm,
            "time_label": updated_slot.get("time_label") or format_slot_time_label(body.hour, slot_sm, slot_dm),
            "room_id": target_room_id,
            "room_name": room_name,
            "place_name": place_name,
            "activity": slot_activity,
            "suggested_opener": suggested_opener,
            "recommended_channel": recommended_channel,
            "recommended_room_key": recommended_room_key,
            "transit": active_transit,
        },
    }


@router.get("/schedules/revisions")
async def list_schedule_revisions(
    request: Request,
    character_id: str | None = Query(default=None),
    date: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    _session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    target_date = _validate_optional_date(date)
    svc = _get_schedule_service(request)
    items = await svc.list_revisions(character_id=character_id, local_date=target_date, limit=limit)
    return {"revisions": items}


@router.get("/schedules/{character_id}")
async def get_character_schedule(
    character_id: str,
    request: Request,
    date: str | None = Query(default=None),
    _session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    char_id = character_id.strip()
    if not char_id:
        raise AppError("ERR_INVALID_CHARACTER", "character_id 不能为空", status_code=400)
    target_date = _validate_optional_date(date)
    svc = _get_schedule_service(request)
    local_now = await _resolve_request_local_now(request)
    return await svc.get_schedule(char_id, local_date=target_date, now=local_now)


@router.post("/schedules/tick")
async def trigger_background_tick(
    request: Request,
    _session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    scheduler = _get_background_life(request)
    summary = await scheduler.run_tick()
    return {"tick": summary}
