"""Proactive messaging engine: anti-harassment/anti-silly gates, PersonaJudge, timeline reinjection."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo

from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.proactive.dispatcher import (
    PROACTIVE_CONFIG_KEY,
    PROACTIVE_RUNTIME_STATE_KEY,
    USER_REST_SILENCE_KEY,
    PushDispatcher,
    PushDispatchResult,
    _merge_proactive_defaults,
    load_proactive_config,
)
from app.proactive.persona_judge import (
    PersonaJudge,
    PersonaJudgeVerdict,
    detect_remote_location_mismatch,
    detect_unverified_self_claim,
)
from app.world import schedule_service as _schedule_service
from app.world.rest_gate import has_active_wake_or_hot_chat_hold
from app.world.schedule_service import (
    _extract_persona_profile,
    load_active_world_meta,
    load_character_core_card_brief,
    format_slot_time_label,
    get_active_slot_for_time,
)
from app.world.wardrobe_assets import format_outfit_one_line

logger = logging.getLogger(__name__)

# Statuses that occupy the rolling 24-hour quota and dedupe slot (including in-flight pending!).
QUOTA_OCCUPYING_STATUSES: tuple[str, ...] = ("pending", "dispatched", "acked", "fallback_sent")
DELIVERED_STATUSES: tuple[str, ...] = ("dispatched", "acked", "fallback_sent")

# SQL predicates: any record that already persisted a timeline message (message_id IS NOT NULL)
# MUST count toward dedupe, 24h quota, unanswered circuit breaker, and backoff pacing — even if
# external push later marked status='failed' (including legacy failed rows in existing databases).
_QUOTA_OCCUPYING_SQL: str = (
    "(status IN ('pending', 'dispatched', 'acked', 'fallback_sent') "
    "OR (status = 'failed' AND message_id IS NOT NULL))"
)
_DELIVERED_SQL: str = (
    "(status IN ('dispatched', 'acked', 'fallback_sent') "
    "OR (status = 'failed' AND message_id IS NOT NULL))"
)
_EXCLUDE_ABSENT_DIRECTED_SQL: str = (
    "NOT (metadata_json IS NOT NULL AND json_valid(metadata_json) "
    "AND json_extract(metadata_json, '$.directed_scene_id') IS NOT NULL "
    "AND COALESCE(json_extract(metadata_json, '$.directed_report'), 0) = 0 "
    "AND COALESCE(json_extract(metadata_json, '$.directed_user_present'), 0) = 0)"
)
_EXCLUDE_DIRECTED_REPORT_SQL: str = (
    "NOT (metadata_json IS NOT NULL AND json_valid(metadata_json) "
    "AND COALESCE(json_extract(metadata_json, '$.directed_report'), 0) = 1)"
)
# Intents excluded from normal proactive quota, unanswered circuit breaker, and judged_drop daily cap.
_NON_QUOTA_PROACTIVE_INTENTS_SQL: str = "('test_push', 'directed_scene_report', 'user_promise')"
NON_QUOTA_PROACTIVE_INTENTS_SQL: str = _NON_QUOTA_PROACTIVE_INTENTS_SQL

STALE_PENDING_PROACTIVE_SECONDS: int = 180

# Process-local set of active uncommitted reservation nonces so live sibling ProactiveEngine
# instances in the same process never reclaim each other's in-flight reservations.
_ACTIVE_RESERVATION_NONCES: set[str] = set()

_PROACTIVE_BLOCKED_SLEEP_STATES: frozenset[str] = frozenset({"asleep", "drowsy"})
_PROACTIVE_OUTFIT_MAX_CHARS: int = 24
_HOME_ROOM_ROLES: frozenset[str] = frozenset({"living", "kitchen", "bath", "user_bedroom", "char_bedroom"})
_GENERIC_ROLE_BEDROOM_RE = re.compile(r"角色\s*[A-Za-z0-9甲乙丙丁一二三四]\s*的?卧室")
_HOME_PLACE_PREFIX_RE = re.compile(r"主角的家\s*[·•]\s*")

PROACTIVE_DRAFT_SKIP_TOKEN: str = "[SKIP]"
_SKIP_CODE_FENCE_RE = re.compile(r"```(?:\w+)?\s*([\s\S]*?)\s*```")
_PROACTIVE_SKIP_RE = re.compile(
    r"^(?:\[SKIP\](?:$|\s|[：:，,。!！\-—])|SKIP$)",
    re.IGNORECASE,
)


def _infer_slot_sleep_state(hour: int, activity: str, detail_note: str = "") -> str:
    """Resolve slot sleep state ('asleep'|'drowsy'|'awake') via schedule_service.infer_sleep_state."""
    infer_fn = getattr(_schedule_service, "infer_sleep_state", None)
    if callable(infer_fn):
        return str(infer_fn(hour, activity, detail_note) or "awake").strip().lower()
    return "asleep" if _schedule_service.is_sleep_slot(hour, activity) else "awake"


def is_proactive_skip_draft(raw_text: str) -> bool:
    """Return True when a draft LLM explicitly declined to send via the [SKIP] directive."""
    text = (raw_text or "").strip()
    if not text:
        return False
    fence = _SKIP_CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    for left, right in (('"', '"'), ("'", "'"), ("“", "”"), ("「", "」"), ("『", "』")):
        if len(text) >= 2 and text.startswith(left) and text.endswith(right):
            text = text[1:-1].strip()
    return _PROACTIVE_SKIP_RE.match(text) is not None

# Cooldown & daily cap for judged_drop records (stops 30-min infinite PersonaJudge retry storms).
DEFAULT_JUDGED_DROP_COOLDOWN_HOURS: float = 6.0
DEFAULT_JUDGED_DROP_DAILY_LIMIT: int = 6

# Transient non-judge gates (e.g. quiet_hours, user_rest_silence, busy/cooldown) must NOT
# lock out a dedupe_key or consume the judge-drop daily budget once the transient state clears.
_TRANSIENT_NON_JUDGE_GATES: frozenset[str] = frozenset(
    {
        "global_switch",
        "character_switch",
        "quiet_hours",
        "user_rest_silence",
        "character_busy",
        "character_asleep",
        "character_drowsy",
        "character_in_transit",
        "same_room_as_user",
        "recent_chat_cooldown",
        "backoff_pacing",
        "dedupe",
        "daily_quota",
        "unanswered_circuit_breaker",
        "conflicting_greeting",
        "judged_drop_cooldown",
        "empty_precheck_draft",
        "task_cancelled",
        "stale_pending_reclaimed",
        "promise_inactive",
        "promise_recalled",
        "user_message_arrived",
        "pre_commit_check_failed",
        "pre_commit_check_invalid",
        "atomic_commit_unsupported",
    }
)

# Transient upstream/infra fail-closed judge errors (e.g. HTTP 429 cooldown, timeout, parse error)
# must NOT lock out a dedupe_key or consume the per-character daily judged_drop cap.
_UPSTREAM_FAIL_CLOSED_SOURCES: frozenset[str] = frozenset(
    {
        "decision_fail_closed",
        "decision_fail_closed_parse",
        "fail_closed_parse",
        "fail_closed_error",
        "fail_closed_timeout",
        "fail_closed_upstream",
    }
)

# Strictly narrower subset eligible for user_promise anti-flake degradation:
# parse failures (`fail_closed_parse` / `decision_fail_closed_parse`) NEVER degrade to send!
_USER_PROMISE_DEGRADABLE_SOURCES: frozenset[str] = frozenset(
    {
        "decision_fail_closed",
        "fail_closed_timeout",
        "fail_closed_upstream",
        "fail_closed_error",
    }
)

_EXPLICIT_DROP_JSON_RE = re.compile(r'"decision"\s*:\s*"\s*drop(?:\s*"|\s*$)', re.IGNORECASE)


def _has_explicit_drop_signal(verdict: PersonaJudgeVerdict) -> bool:
    """Return True if a verdict carries any explicit rejection or non-degradable parse signal."""
    if getattr(verdict, "is_parse_failure", False):
        return True
    if verdict.source not in _USER_PROMISE_DEGRADABLE_SOURCES:
        return True
    raw = str(verdict.raw_output or "")
    if raw and _EXPLICIT_DROP_JSON_RE.search(raw):
        return True
    reason_raw = str(verdict.reason or "")
    if reason_raw.startswith(("fail_closed: 决策模型缺少有效", "fail_closed: 决策模型返回空答案")):
        return True
    reason_l = reason_raw.lower()
    return any(
        tok in reason_l
        for tok in (
            "score_below_threshold",
            "unverified_self_claim",
            "remote_location_mismatch",
            "综合决策判定丢弃",
            "违反睡眠",
            "复读近期未回复",
            "人设质量分低于阈值",
            "err_decision_parse_error",
        )
    )


async def _conn_fetchone(conn: Any, sql: str, params: tuple[Any, ...] = ()) -> Any | None:
    async with conn.execute(sql, params) as cur:
        return await cur.fetchone()


async def _conn_get_config(conn: Any, key: str, default: Any = None) -> Any:
    row = await _conn_fetchone(conn, "SELECT value_json FROM system_config WHERE key = ?", (key,))
    if row is None or row["value_json"] is None:
        return default
    try:
        return json.loads(row["value_json"])
    except (TypeError, ValueError):
        return default


async def _conn_get_character_input_epoch(conn: Any, character_id: str) -> int:
    row = await _conn_fetchone(
        conn,
        "SELECT input_epoch FROM character_states WHERE character_id = ?",
        (character_id,),
    )
    if row is None or row["input_epoch"] is None:
        return 0
    try:
        return int(row["input_epoch"])
    except (TypeError, ValueError):
        return 0


async def _conn_get_latest_visible_user_seq(conn: Any, character_id: str) -> int:
    row = await _conn_fetchone(
        conn,
        """
        SELECT COALESCE(MAX(seq), 0) AS max_seq
        FROM timeline_messages
        WHERE recalled_at IS NULL
          AND room_key NOT LIKE 'phone:peer:%'
          AND sender_type = 'user'
          AND EXISTS (
            SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json) WHERE value = ?
          )
        """,
        (character_id,),
    )
    if row is None or row["max_seq"] is None:
        return 0
    return int(row["max_seq"])


class _PromiseCommitConflictError(Exception):
    """Internal rollback sentinel raised when atomic promise delivery CAS fails inside Stage 9."""

    def __init__(self, actual_status: str | None = None) -> None:
        super().__init__(f"promise_commit_conflict:{actual_status}")
        self.actual_status = actual_status


def _is_judged_drop_cooldown_trigger(row: Any) -> bool:
    """Return True if a `judged_drop` row represents an actual PersonaJudge/quality rejection."""
    err_text = str(row["error_text"] or "").strip() if row["error_text"] is not None else ""
    if err_text == "cancelled_by_user_message":
        return False

    raw_json = row["judge_result_json"]
    if not raw_json:
        # Bare/manual judged_drop fixture without gate metadata: treat conservatively as a judge drop.
        return True
    try:
        payload = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    except Exception:  # noqa: BLE001
        return True
    if not isinstance(payload, dict):
        return True

    source = str(payload.get("source") or "").strip()
    gate = str(payload.get("gate") or "").strip()
    if source == "user_message_arrived":
        return False
    if source in _UPSTREAM_FAIL_CLOSED_SOURCES:
        return False
    if gate in _TRANSIENT_NON_JUDGE_GATES:
        return False
    if source.startswith("gate:") and source[5:] in _TRANSIENT_NON_JUDGE_GATES:
        return False
    return True


def _local_day_utc_bounds(local_dt: datetime) -> tuple[datetime, datetime]:
    tz = local_dt.tzinfo or timezone.utc
    start_local = datetime(local_dt.year, local_dt.month, local_dt.day, 0, 0, 0, tzinfo=tz)
    end_local = start_local + timedelta(days=1)
    return start_local.astimezone(timezone.utc), end_local.astimezone(timezone.utc)

# 24-hour natural activity curve weights (higher weight -> shorter expected interval).
ACTIVITY_CURVE_24H: tuple[float, ...] = (
    0.25, 0.25, 0.25, 0.25, 0.25, 0.25,  # 00..05 deep night
    0.45, 0.85, 0.90, 1.00, 1.00, 1.05,  # 06..11 morning
    1.20, 1.15, 0.95, 0.95, 0.95, 1.05,  # 12..17 noon & afternoon
    1.20, 1.25, 1.25, 1.15, 0.85, 0.60,  # 18..23 evening & late night
)

# Three intensity presets adjusting expected interval (never overriding daily_limit_per_char).
INTENSITY_INTERVAL_MULTIPLIER: dict[str, float] = {
    "restrained": 1.6,
    "balanced": 1.0,
    "clingy": 0.6,
}

# --- 0ms User Rest-Silence Detection Patterns ---

_CLAUSE_SPLIT_RE = re.compile(r"[，,。！？!?；;\n]+")

_META_DISCUSSION_RE = re.compile(
    r"(?:这句话|这个词|这两个字|的意思|是什么意思|怎么说|什么叫|"
    r"静默模式|勿扰模式|免打扰模式|静默机制|触发静默|会静默吗|"
    r"如果我说|假如我说|要是说|测试一下)"
)

_THIRD_PARTY_REPORT_RE = re.compile(
    r"(?:朋友|同事|同学|室友|老板|领导|爸|妈|父母|哥|姐|弟|妹|对象|前任|客户|老师|别人|有人|大家|他|她|它|他们|她们|猫|狗)"
    r".{0,8}"
    r"(?:说|让|叫|发来|回了|留言|写着|去|先|已经|正在|要|喊)"
)

_THIRD_PARTY_DND_OBJECT_RE = re.compile(
    r"(?:别|不要|勿|先别)(?:打扰|吵|烦|找|联系)(?:他|她|它|他们|她们|别人|人家|朋友|同事|室友|老板)"
)

_NEGATED_REST_RE = re.compile(
    r"(?:还没睡|没睡|不想睡|睡不着|失眠|不午休|不睡午觉|不用勿扰|取消勿扰|解除静默|别睡太晚|睡醒了|刚醒|起床了)"
)

_DIRECTED_AT_OTHER_SLEEP_RE = re.compile(
    r"^(?:你|你们|快点|早点|赶紧|记得|别熬夜|去睡吧|早点睡|快去睡|你先睡|你们先睡)"
)

_NIGHT_SLEEP_RE = re.compile(
    r"(?:晚安(?:呀|啦|咯|安|哦)?|good\s*night|"
    r"(?<![你他她它别不没])(?:我先睡了|先睡了|我去睡了|去睡了|睡觉去|去睡觉了?|准备睡了|要睡了|困死了.{0,4}睡|先歇了|睡啦))"
)

_NAP_SLEEP_RE = re.compile(
    r"(?:午休(?:一会|一会儿|一下|会儿|了|去)?|先午休|去午休|"
    r"午睡(?:一会|一会儿|一下|了|去)?|去午睡|睡个午觉|"
    r"小睡(?:一会|一会儿|一下|会儿)?|眯(?:一会|一会儿|一下)|趴(?:一会|一会儿|一下)|补个觉)"
)

_DND_SELF_RE = re.compile(
    r"(?:(?:先)?(?:别|不要)(?:打扰|吵|烦)我|"
    r"(?:先|暂时)(?:别|不要)(?:找我|发消息给我|给我发消息|联系我)|"
    r"让我(?:静一静|静静|安静(?:一会|一会儿|一下)|一个人待(?:一会|一会儿|一下))|"
    r"(?:开|进入|切到)勿扰|请勿打扰|暂时勿扰)"
)

_DURATION_HOURS_RE = re.compile(r"(\d+(?:\.\d+)?|半|一|两|二|三|四|五|六)\s*(?:个)?(?:小时|钟头)")
_DURATION_MINS_RE = re.compile(r"(\d+|十|十五|二十|三十|四十五)\s*(?:分钟|分)")

_CN_NUM_MAP: dict[str, float] = {
    "半": 0.5,
    "一": 1.0,
    "二": 2.0,
    "两": 2.0,
    "三": 3.0,
    "四": 4.0,
    "五": 5.0,
    "六": 6.0,
    "十": 10.0,
    "十五": 15.0,
    "二十": 20.0,
    "三十": 30.0,
    "四十五": 45.0,
}


def _to_utc_datetime(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc_iso(dt: datetime) -> str:
    return _to_utc_datetime(dt).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        return _to_utc_datetime(dt)
    except ValueError:
        return None


def _resolve_timezone(tz_name: str | None) -> ZoneInfo:
    try:
        return ZoneInfo((tz_name or "Asia/Shanghai").strip() or "Asia/Shanghai")
    except Exception:  # noqa: BLE001
        return ZoneInfo("Asia/Shanghai")


def _parse_explicit_duration(text: str) -> timedelta | None:
    m_hr = _DURATION_HOURS_RE.search(text)
    if m_hr:
        raw_num = m_hr.group(1)
        val = _CN_NUM_MAP.get(raw_num)
        if val is None:
            try:
                val = float(raw_num)
            except ValueError:
                val = None
        if val is not None and val > 0:
            minutes = max(15.0, min(12 * 60.0, val * 60.0))
            return timedelta(minutes=minutes)

    m_min = _DURATION_MINS_RE.search(text)
    if m_min:
        raw_num = m_min.group(1)
        val = _CN_NUM_MAP.get(raw_num)
        if val is None:
            try:
                val = float(raw_num)
            except ValueError:
                val = None
        if val is not None and val > 0:
            minutes = max(15.0, min(12 * 60.0, val))
            return timedelta(minutes=minutes)
    return None


def detect_user_rest_silence(
    text: str,
    now_utc: datetime | None = None,
    *,
    timezone_name: str = "Asia/Shanghai",
) -> tuple[bool, datetime | None, str]:
    """0ms detector for explicit user rest/sleep/DND declarations.

    Strictly excludes local topic instructions (e.g. '别评价这张图', '别提那件事'),
    meta-discussions, questions, negations, and third-party reports ('朋友说别打扰他').
    """
    raw = (text or "").strip()
    if not raw:
        return False, None, "empty_text"

    # Whole-utterance exclusions: meta-discussion or quoted rhetorical questions
    if _META_DISCUSSION_RE.search(raw):
        return False, None, "excluded_meta_discussion"

    if raw.endswith(("?", "？")) and not _DND_SELF_RE.search(raw):
        return False, None, "excluded_question"

    utc_dt = _to_utc_datetime(now_utc)
    tz = _resolve_timezone(timezone_name)
    local_dt = utc_dt.astimezone(tz)

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(raw) if c.strip()]
    if not clauses:
        clauses = [raw]

    saw_excluded_reason: str | None = None

    for clause in clauses:
        # Exclude quotes/third-party reports inside the clause
        if _THIRD_PARTY_DND_OBJECT_RE.search(clause) or _THIRD_PARTY_REPORT_RE.search(clause):
            saw_excluded_reason = "excluded_third_party_or_report"
            continue
        if _NEGATED_REST_RE.search(clause):
            saw_excluded_reason = "excluded_negation"
            continue
        if _DIRECTED_AT_OTHER_SLEEP_RE.search(clause) and "我" not in clause:
            saw_excluded_reason = "excluded_directed_at_other"
            continue
        # Quoted phrase discussion like “别打扰我”...
        if re.search(r"[“\"「『].*(?:晚安|别打扰|午休|先睡).*[”\"」』]", clause):
            saw_excluded_reason = "excluded_quoted_reference"
            continue

        explicit_dur = _parse_explicit_duration(clause)

        if _DND_SELF_RE.search(clause):
            delta = explicit_dur or timedelta(hours=3)
            return True, utc_dt + delta, "user_rest_dnd"

        if _NAP_SLEEP_RE.search(clause):
            delta = explicit_dur or timedelta(hours=2)
            return True, utc_dt + delta, "user_rest_nap"

        if _NIGHT_SLEEP_RE.search(clause):
            if explicit_dur is not None:
                return True, utc_dt + explicit_dur, "user_rest_night_sleep"
            # Compute target wake-up time (08:00 local, minimum 6h silence)
            if local_dt.hour >= 19:
                next_day = (local_dt + timedelta(days=1)).date()
                target_local = datetime(next_day.year, next_day.month, next_day.day, 8, 0, tzinfo=tz)
            elif local_dt.hour < 7:
                target_local = datetime(local_dt.year, local_dt.month, local_dt.day, 8, 0, tzinfo=tz)
            else:
                target_local = local_dt + timedelta(hours=6)

            target_utc = target_local.astimezone(timezone.utc)
            min_until = utc_dt + timedelta(hours=6)
            if target_utc < min_until:
                target_utc = min_until
            return True, target_utc, "user_rest_night_sleep"

    return False, None, saw_excluded_reason or "not_rest_silence"


def is_in_quiet_hours(local_dt: datetime, quiet_start: str, quiet_end: str) -> bool:
    """Check whether ``local_dt`` falls inside ``[quiet_start, quiet_end)``, supporting overnight ranges."""
    try:
        sh, sm = (int(p) for p in quiet_start.split(":", 1))
        eh, em = (int(p) for p in quiet_end.split(":", 1))
    except Exception:  # noqa: BLE001
        return False

    start_min = sh * 60 + sm
    end_min = eh * 60 + em
    if start_min == end_min:
        return False

    cur_min = local_dt.hour * 60 + local_dt.minute
    if start_min < end_min:
        return start_min <= cur_min < end_min
    # Overnight span, e.g. 23:30 -> 08:00
    return cur_min >= start_min or cur_min < end_min


def infer_greeting_window(local_dt: datetime) -> str | None:
    """Infer morning / afternoon / evening greeting window from local time."""
    hour = local_dt.hour
    if 5 <= hour < 11:
        return "morning"
    if 11 <= hour < 17:
        return "afternoon"
    if 17 <= hour <= 23:
        return "evening"
    return None


def greeting_window_bounds_utc(
    local_dt: datetime,
    window: str,
) -> tuple[datetime, datetime] | None:
    """Return UTC (start, end) bounds for a greeting window on ``local_dt``'s local date."""
    tz = local_dt.tzinfo or timezone.utc
    y, m, d = local_dt.year, local_dt.month, local_dt.day
    if window == "morning":
        start_local = datetime(y, m, d, 5, 0, tzinfo=tz)
        end_local = datetime(y, m, d, 11, 0, tzinfo=tz)
    elif window == "afternoon":
        start_local = datetime(y, m, d, 11, 0, tzinfo=tz)
        end_local = datetime(y, m, d, 17, 0, tzinfo=tz)
    elif window == "evening":
        start_local = datetime(y, m, d, 17, 0, tzinfo=tz)
        end_local = datetime(y, m, d, 23, 59, 59, tzinfo=tz)
    else:
        return None
    return start_local.astimezone(timezone.utc), end_local.astimezone(timezone.utc)


def compute_backoff_multiplier(unanswered_steps: int) -> float:
    """Linear backoff multiplier: ``1.0 + steps * 0.35``."""
    steps = max(0, int(unanswered_steps))
    return round(1.0 + steps * 0.35, 4)


def compute_effective_interval_minutes(
    local_hour: int,
    intensity: str,
    unanswered_steps: int,
    *,
    base_interval_minutes: int = 120,
) -> float:
    """Combine 24h activity curve, intensity preset, and linear unanswered backoff."""
    hour_idx = max(0, min(23, int(local_hour)))
    curve_weight = ACTIVITY_CURVE_24H[hour_idx]
    intensity_mult = INTENSITY_INTERVAL_MULTIPLIER.get(intensity, 1.0)
    backoff_mult = compute_backoff_multiplier(unanswered_steps)
    return round(
        max(5.0, float(base_interval_minutes) * intensity_mult * (1.0 / curve_weight) * backoff_mult),
        2,
    )


def build_dedupe_key(strategy: str, character_id: str, **kwargs: Any) -> str:
    """Construct canonical multi-strategy dedupe keys to prevent repeated spam."""
    strat = strategy.strip().lower()
    if strat == "daily_slot":
        return f"daily_slot:{character_id}:{kwargs.get('local_date', '')}:{kwargs.get('hour', 0)}"
    if strat == "greeting":
        return f"greeting:{character_id}:{kwargs.get('local_date', '')}:{kwargs.get('window', 'morning')}"
    if strat == "anniversary":
        return f"anniversary:{character_id}:{kwargs.get('local_date', '')}:{kwargs.get('tag', 'event')}"
    if strat == "idle_care":
        return f"idle_care:{character_id}:{kwargs.get('local_date', '')}"
    if strat == "care_followup":
        anchor = str(kwargs.get("anchor") or kwargs.get("seed") or kwargs.get("ref_id") or "").strip()
        if anchor:
            digest = hashlib.sha256(anchor.encode("utf-8")).hexdigest()[:12]
            return f"care_followup:{character_id}:{kwargs.get('local_date', '')}:{digest}"
        return f"care_followup:{character_id}:{kwargs.get('local_date', '')}"
    if strat == "followup":
        return f"followup:{character_id}:{kwargs.get('ref_id', '')}"
    topic_seed = str(kwargs.get("topic") or kwargs.get("seed") or kwargs.get("text") or "")
    digest = hashlib.sha256(topic_seed.encode("utf-8")).hexdigest()[:12]
    return f"{strat}:{character_id}:{kwargs.get('local_date', '')}:{digest}"


def _compact_outfit_label(
    outfit: dict[str, Any] | str | None,
    max_chars: int = _PROACTIVE_OUTFIT_MAX_CHARS,
) -> str:
    """Return a short outfit label (name only when available) so outfit text never crowds out scene context."""
    if max_chars <= 0:
        return ""
    if isinstance(outfit, dict):
        name = " ".join(str(outfit.get("name") or outfit.get("outfit_name") or "").split()).strip()
        if name:
            if len(name) <= max_chars:
                return name
            return name[: max_chars - 1].rstrip("，、；：,. ") + "…"
        return format_outfit_one_line(outfit, max_chars=max_chars)
    if isinstance(outfit, str):
        cleaned = " ".join(outfit.split()).strip()
        if not cleaned:
            return ""
        # Strip verbose descriptions after "名称：详细描述..." so only the concise outfit name remains
        if "：" in cleaned:
            head = cleaned.split("：", 1)[0].strip()
            if 2 <= len(head) <= max_chars:
                return head
        if len(cleaned) <= max_chars:
            return cleaned
        return cleaned[: max_chars - 1].rstrip("，、；：,. ") + "…"
    return ""


def _extract_outfit_line_from_state(
    state_row: Any | None,
    current_outfit: dict[str, Any] | str | None = None,
) -> str:
    if isinstance(current_outfit, (str, dict)):
        return _compact_outfit_label(current_outfit, max_chars=_PROACTIVE_OUTFIT_MAX_CHARS)
    if state_row is not None and hasattr(state_row, "keys") and "current_outfit_json" in state_row.keys():
        raw_json = state_row["current_outfit_json"]
        if isinstance(raw_json, dict):
            return _compact_outfit_label(raw_json, max_chars=_PROACTIVE_OUTFIT_MAX_CHARS)
        if isinstance(raw_json, str):
            stripped = raw_json.strip()
            if stripped and stripped != "{}":
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict) and parsed:
                        return _compact_outfit_label(parsed, max_chars=_PROACTIVE_OUTFIT_MAX_CHARS)
                except json.JSONDecodeError:
                    logger.warning("Proactive context encountered malformed current_outfit_json")
    return ""


def _sanitize_proactive_place_name(place_name: str | None) -> str:
    """Strip internal home-place placeholder labels before injecting into prompts."""
    cleaned = " ".join(str(place_name or "").split()).strip()
    cleaned = _HOME_PLACE_PREFIX_RE.sub("", cleaned).strip()
    if cleaned == "主角的家":
        return ""
    return cleaned


def _sanitize_proactive_room_label(
    *,
    natural_room: str | None = None,
    room_id: str | None = None,
    room_name: str | None = None,
    room_role: str | None = None,
    place_name: str | None = None,
    is_home_place: bool = False,
) -> str:
    """Resolve a natural Chinese room label guaranteed free of raw map placeholders."""
    rid = str(room_id or "").strip()
    role = str(room_role or "").strip().lower()
    raw_room = " ".join(str(room_name or "").split()).strip()
    candidate = " ".join(str(natural_room or "").split()).strip()

    if not candidate:
        if role == "user_bedroom" or raw_room == "我的卧室" or rid == "home_my_bedroom":
            candidate = "你的房间"
        elif _GENERIC_ROLE_BEDROOM_RE.search(raw_room) or (role == "char_bedroom" and not raw_room):
            candidate = "自己房间"
        else:
            candidate = raw_room

    candidate = _HOME_PLACE_PREFIX_RE.sub("", candidate).strip()
    if _GENERIC_ROLE_BEDROOM_RE.search(candidate):
        candidate = _GENERIC_ROLE_BEDROOM_RE.sub("自己房间", candidate).strip()
    if candidate == "主角的家":
        candidate = "家里"
    elif candidate == "我的卧室":
        candidate = "你的房间"

    if candidate:
        return candidate
    if is_home_place:
        return "家里"
    clean_place = _sanitize_proactive_place_name(place_name)
    return clean_place or "屋里"


def classify_proactive_spatial_relation(
    *,
    char_room_id: str | None = None,
    user_room_id: str | None = None,
    valid_rooms: dict[str, dict[str, Any]] | None = None,
    char_place_id: str | None = None,
    char_place_name: str | None = None,
    char_room_name: str | None = None,
    char_room_role: str | None = None,
    user_place_id: str | None = None,
    user_place_name: str | None = None,
    home_place_id: str | None = None,
    world_name: str | None = None,
    natural_char_room: str | None = None,
) -> tuple[Literal["same_room", "same_home", "same_place", "different_place", "unknown_user"], str]:
    """Classify and format natural same-town/same-house spatial context for proactive prompts.

    Never emits internal map placeholders such as '主角的家·' or '角色A的卧室'.
    """
    c_rid = str(char_room_id or "").strip()
    u_rid = str(user_room_id or "").strip()
    rooms_map = valid_rooms if isinstance(valid_rooms, dict) else {}
    c_meta = rooms_map.get(c_rid) or {}
    u_meta = rooms_map.get(u_rid) or {}

    c_pid = str(char_place_id or c_meta.get("place_id") or "").strip()
    c_pname_raw = str(char_place_name or c_meta.get("place_name") or "").strip()
    c_rname_raw = str(char_room_name or c_meta.get("room_name") or c_meta.get("name") or "").strip()
    c_rrole = str(char_room_role or c_meta.get("room_role") or "").strip().lower()
    u_pid = str(user_place_id or u_meta.get("place_id") or "").strip()
    u_pname_raw = str(user_place_name or u_meta.get("place_name") or "").strip()
    u_rrole = str(u_meta.get("room_role") or "").strip().lower()

    h_pid = str(home_place_id or "").strip()
    w_name = " ".join(str(world_name or "").split()).strip() or "这个小镇"

    is_char_home = bool(
        c_pid
        and (
            (h_pid and c_pid == h_pid)
            or (
                not h_pid
                and (
                    c_pid == "home"
                    or c_pname_raw == "主角的家"
                    or c_rrole in _HOME_ROOM_ROLES
                    or (bool(u_pid) and c_pid == u_pid and u_rrole in _HOME_ROOM_ROLES)
                )
            )
        )
    )

    clean_char_room = _sanitize_proactive_room_label(
        natural_room=natural_char_room,
        room_id=c_rid,
        room_name=c_rname_raw,
        room_role=c_rrole,
        place_name=c_pname_raw,
        is_home_place=is_char_home,
    )
    clean_place_name = _sanitize_proactive_place_name(c_pname_raw or u_pname_raw)
    room_in_place = clean_char_room
    if clean_place_name and room_in_place.startswith(f"{clean_place_name}的"):
        trimmed = room_in_place[len(clean_place_name) + 1 :].strip()
        if trimmed:
            room_in_place = trimmed

    if c_rid and u_rid and c_rid == u_rid:
        if is_char_home:
            return (
                "same_room",
                f"你和对方同住在{w_name}，此刻都在家里的{clean_char_room}，共享同一片天空与天气",
            )
        if clean_place_name:
            return (
                "same_room",
                f"你和对方同在{w_name}，此刻都在{clean_place_name}的{room_in_place}，共享同一片天空与天气",
            )
        return (
            "same_room",
            f"你和对方同住在{w_name}，此刻就在同一处地方，共享同一片天空与天气",
        )

    if c_pid and u_pid and c_pid == u_pid and u_rid and c_rid != u_rid:
        if is_char_home:
            return (
                "same_home",
                f"你和对方同住在{w_name}，此刻你们都在同一栋家里（你在{clean_char_room}，对方在家里另一间房），共享同一片天空与天气",
            )
        if clean_place_name:
            return (
                "same_place",
                f"你和对方同在{w_name}，此刻都在{clean_place_name}（你在{room_in_place}，对方在附近另一处区域），共享同一片天空与天气",
            )
        return (
            "same_place",
            f"你和对方同在{w_name}，此刻在同一个地点（你在{room_in_place}，对方在附近另一处区域），共享同一片天空与天气",
        )

    kind: Literal["different_place", "unknown_user"] = (
        "different_place" if (u_rid and u_pid and c_pid and c_pid != u_pid) else "unknown_user"
    )
    return (
        kind,
        f"你和对方同住在{w_name}，共享同一片天空与天气（只是此刻不在同一个地方）",
    )


def build_proactive_spatial_relation(
    *,
    char_room_id: str | None = None,
    user_room_id: str | None = None,
    valid_rooms: dict[str, dict[str, Any]] | None = None,
    char_place_id: str | None = None,
    char_place_name: str | None = None,
    char_room_name: str | None = None,
    char_room_role: str | None = None,
    user_place_id: str | None = None,
    user_place_name: str | None = None,
    home_place_id: str | None = None,
    world_name: str | None = None,
    natural_char_room: str | None = None,
) -> str:
    """Return natural Chinese same-town/same-house spatial relation text for proactive prompts."""
    _, relation_text = classify_proactive_spatial_relation(
        char_room_id=char_room_id,
        user_room_id=user_room_id,
        valid_rooms=valid_rooms,
        char_place_id=char_place_id,
        char_place_name=char_place_name,
        char_room_name=char_room_name,
        char_room_role=char_room_role,
        user_place_id=user_place_id,
        user_place_name=user_place_name,
        home_place_id=home_place_id,
        world_name=world_name,
        natural_char_room=natural_char_room,
    )
    return relation_text


def build_proactive_draft_context(
    *,
    state_row: Any | None,
    intent: str,
    room_name: str | None = None,
    place_name: str | None = None,
    town_weather: str = "",
    current_outfit: dict[str, Any] | str | None = None,
    extra_context: str = "",
    spatial_relation: str = "",
) -> str:
    """Trim low-level physiological numbers and verbose outfits before drafting/judging proactive messages.

    For non-care intents, energy/hunger/health numbers are NEVER included.
    Even for care intents, only qualitative atmosphere hints are emitted (no raw numeric dumps).
    Core location, spatial relation, activity, and trigger context are placed first; outfit is kept short.
    """
    parts: list[str] = []
    raw_place = " ".join(str(place_name or "").split()).strip()
    raw_room = " ".join(str(room_name or "").split()).strip()
    clean_place = _sanitize_proactive_place_name(raw_place)
    is_home_label = raw_place == "主角的家"
    clean_room = (
        _sanitize_proactive_room_label(
            room_name=raw_room,
            place_name=raw_place,
            is_home_place=is_home_label,
        )
        if raw_room
        else ""
    )
    if clean_place and clean_room:
        parts.append(f"所在位置：{clean_place}·{clean_room}")
    elif is_home_label and clean_room:
        parts.append(f"所在房间：家里（{clean_room}）" if clean_room != "家里" else "所在房间：家里")
    elif clean_room:
        parts.append(f"所在房间：{clean_room}")

    clean_spatial = " ".join(str(spatial_relation or "").split()).strip()
    if clean_spatial:
        parts.append(f"空间关系：{clean_spatial}")

    mood_parts: list[str] = []
    if state_row is not None:
        activity = str(state_row["activity_text"] or "").strip()
        basis = str(state_row["activity_basis"] or "planned")
        if activity:
            basis_label = "已确认进行" if basis == "confirmed" else "计划中的活动"
            parts.append(f"当前状态（{basis_label}）：{activity}")

        # Qualitative mood atmosphere only (no raw numbers)
        try:
            joy = float(state_row["mood_joy"])
            sorrow = float(state_row["mood_sorrow"])
            anger = float(state_row["mood_anger"])
        except Exception:  # noqa: BLE001
            joy, sorrow, anger = 6.0, 6.0, 6.0

        if joy >= 7.5:
            mood_parts.append("心情基调：轻快愉悦")
        elif sorrow >= 7.5:
            mood_parts.append("心情基调：略带低落")
        elif anger >= 7.5:
            mood_parts.append("心情基调：有点闷气")
        else:
            mood_parts.append("心情基调：平和自然")

        # Only care intents receive a qualitative fatigue hint — NEVER numeric energy values
        if intent in ("care", "care_followup"):
            try:
                energy_val = int(state_row["energy"])
            except Exception:  # noqa: BLE001
                energy_val = 80
            if energy_val <= 30:
                mood_parts.append("体感氛围：有些疲惫，语气温和关心即可")

    if extra_context.strip():
        parts.append(extra_context.strip())

    clean_weather = " ".join(str(town_weather or "").split()).strip()
    if clean_weather:
        parts.append(f"小镇今日天气：{clean_weather}（同镇共享）")

    parts.extend(mood_parts)

    outfit_line = _extract_outfit_line_from_state(state_row, current_outfit)
    if outfit_line:
        parts.append(f"当前穿着：{outfit_line}")

    return "；".join(parts)


@dataclass(slots=True)
class ProactiveOpportunity:
    """Candidate proactive message opportunity to evaluate through all 8 gates."""

    character_id: str
    intent: str
    draft: str
    dedupe_key: str
    event_source: str = "schedule"
    greeting_window: str | None = None
    has_execution_receipt: bool = False
    context_summary: str = ""
    respect_interval_pacing: bool = False
    is_user_promise: bool = False
    promise_id: str | None = None
    promise_expected_updated_at: str | None = None
    promise_source_message_id: int | None = None
    expected_input_epoch: int | None = None
    pre_commit_check: Callable[[], str | None] | None = None
    pre_commit_lock: Callable[[], AbstractAsyncContextManager[Any]] | None = None


def _is_user_promise_opp(opp: ProactiveOpportunity) -> bool:
    """Return True when an opportunity represents an explicit user-requested promise/reminder."""
    return bool(opp.is_user_promise or str(opp.intent or "").strip() == "user_promise")


def _effective_proactive_intent(opp: ProactiveOpportunity) -> str:
    """Normalize explicit user_promise opportunities to canonical 'user_promise' for DB & quota isolation."""
    return "user_promise" if _is_user_promise_opp(opp) else opp.intent


@dataclass(slots=True)
class ProactiveEvaluationResult:
    """Full structured outcome of evaluating (and optionally dispatching) a proactive opportunity."""

    allowed: bool
    action: Literal["sent", "blocked", "defer", "failed"]
    reason: str
    gate: str
    record_id: int | None = None
    message_id: int | None = None
    message: dict[str, Any] | None = None
    verdict: PersonaJudgeVerdict | None = None
    push_result: PushDispatchResult | None = None
    defer_until: str | None = None
    detail: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "action": self.action,
            "reason": self.reason,
            "gate": self.gate,
            "record_id": self.record_id,
            "message_id": self.message_id,
            "verdict": self.verdict.to_dict() if self.verdict else None,
            "push_result": self.push_result.to_dict() if self.push_result else None,
            "defer_until": self.defer_until,
            "detail": self.detail,
        }


class ProactiveEngine:
    """Proactive message engine enforcing all 8 anti-harassment/anti-silly gates + timeline reinjection."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        secrets: SecretManager,
        *,
        timeline_service: TimelineService | None = None,
        persona_judge: PersonaJudge | None = None,
        dispatcher: PushDispatcher | None = None,
        llm_client: Any = None,
        decision_client: Any = None,
        ws_hub: Any = None,
        http_client: Any = None,
        tts_service: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.secrets = secrets
        self.llm_client = llm_client
        self.decision_client = decision_client
        self.ws_hub = ws_hub
        self.tts_service = tts_service
        self.timeline_service = timeline_service or TimelineService(db=db, settings=settings)
        self.persona_judge = persona_judge or PersonaJudge(
            llm_client=llm_client,
            settings=settings,
            decision_client=decision_client,
        )
        self.dispatcher = dispatcher or PushDispatcher(
            db=db,
            settings=settings,
            secrets=secrets,
            ws_hub=ws_hub,
            http_client=http_client,
        )
        self._instance_token: str = uuid.uuid4().hex[:12]
        self._bg_voice_tasks: set[asyncio.Task[Any]] = set()

    async def _get_timezone_name(self) -> str:
        tz_cfg = await self.db.get_config("system_timezone", self.settings.system_timezone)
        if isinstance(tz_cfg, str) and tz_cfg.strip():
            return tz_cfg.strip()
        return self.settings.system_timezone

    async def _resolve_user_room_id(self) -> str | None:
        raw = await self.db.get_config("user_room_id", None)
        if isinstance(raw, str):
            cleaned = raw.strip()
            return cleaned or None
        return None

    @staticmethod
    def _is_same_room_as_user(
        state_row: Any | None,
        user_room_id: str | None,
    ) -> tuple[bool, str | None]:
        clean_user_room = str(user_room_id or "").strip()
        if not clean_user_room or state_row is None:
            return False, None
        try:
            raw_char_room = state_row["room_id"]
        except (KeyError, IndexError, TypeError):
            raw_char_room = None
        clean_char_room = str(raw_char_room or "").strip()
        if not clean_char_room:
            return False, None
        return clean_char_room == clean_user_room, clean_char_room

    async def _load_weather_and_outfit(
        self,
        character_id: str,
        local_date: str,
        state_row: Any | None = None,
    ) -> tuple[str, str]:
        """Resolve today's town weather and character's concise current outfit summary."""
        town_weather = ""
        weather_map = await self.db.get_config("town_weather_by_date", {})
        if isinstance(weather_map, dict):
            raw_w = weather_map.get(local_date)
            if isinstance(raw_w, str) and raw_w.strip():
                town_weather = " ".join(raw_w.split()).strip()
        if not town_weather:
            legacy_w = await self.db.get_config("town_weather", "")
            if isinstance(legacy_w, dict):
                raw_lw = str(legacy_w.get("weather") or legacy_w.get("text") or "")
            else:
                raw_lw = str(legacy_w or "")
            town_weather = " ".join(raw_lw.split()).strip()

        outfit_line = _extract_outfit_line_from_state(state_row)
        if not outfit_line and state_row is None:
            row = await self.db.fetchone(
                "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
                (character_id,),
            )
            outfit_line = _extract_outfit_line_from_state(row)
        if not outfit_line:
            outfit_map = await self.db.get_config("daily_outfit_by_char_date", {})
            if isinstance(outfit_map, dict):
                legacy_o = outfit_map.get(f"{character_id}:{local_date}")
                if isinstance(legacy_o, str) and legacy_o.strip():
                    outfit_line = _compact_outfit_label(legacy_o, max_chars=_PROACTIVE_OUTFIT_MAX_CHARS)
        return town_weather, outfit_line

    async def _resolve_spatial_relation(
        self,
        *,
        state_row: Any | None,
        user_room_id: str | None = None,
    ) -> str:
        """Build real-time same-town/same-house spatial context between character and user."""

        def _get_field(row: Any | None, key: str) -> str:
            if row is None:
                return ""
            try:
                val = row[key]
            except (KeyError, IndexError, TypeError):
                return ""
            return str(val or "").strip()

        resolved_user_room_id = (
            str(user_room_id).strip()
            if user_room_id is not None
            else (await self._resolve_user_room_id() or "")
        )
        user_place_id = ""
        user_place_name = ""
        if resolved_user_room_id:
            user_room_row = await self.db.fetchone(
                """
                SELECT r.place_id AS place_id, tp.name AS place_name
                FROM rooms r
                LEFT JOIN town_places tp ON tp.id = r.place_id
                WHERE r.id = ?
                """,
                (resolved_user_room_id,),
            )
            if user_room_row is not None:
                user_place_id = _get_field(user_room_row, "place_id")
                user_place_name = _get_field(user_room_row, "place_name")

        world_meta = await load_active_world_meta(self.db)
        world_name = str(world_meta.get("name") or "").strip()
        raw_home_pid = world_meta.get("home_place_id")
        home_place_id = str(raw_home_pid).strip() if isinstance(raw_home_pid, str) and raw_home_pid.strip() else None

        return build_proactive_spatial_relation(
            char_room_id=_get_field(state_row, "room_id") or None,
            user_room_id=resolved_user_room_id or None,
            char_place_id=_get_field(state_row, "place_id") or None,
            char_place_name=_get_field(state_row, "place_name") or None,
            char_room_name=_get_field(state_row, "room_name") or None,
            char_room_role=_get_field(state_row, "room_role") or None,
            user_place_id=user_place_id or None,
            user_place_name=user_place_name or None,
            home_place_id=home_place_id,
            world_name=world_name or None,
        )

    async def build_greeting_context(
        self,
        character_id: str,
        *,
        intent: str = "greeting",
        now: datetime | None = None,
        extra_context: str = "",
    ) -> str:
        """Build weather-, spatial-, and outfit-aware proactive greeting/message context for a character."""
        now_utc = _to_utc_datetime(now)
        tz = _resolve_timezone(await self._get_timezone_name())
        local_date = now_utc.astimezone(tz).strftime("%Y-%m-%d")
        state_row = await self.db.fetchone(
            """
            SELECT cs.*, r.place_id AS place_id, r.room_role AS room_role,
                   r.name AS room_name, tp.name AS place_name
            FROM character_states cs
            LEFT JOIN rooms r ON r.id = cs.room_id
            LEFT JOIN town_places tp ON tp.id = r.place_id
            WHERE cs.character_id = ?
            """,
            (character_id,),
        )
        town_weather, outfit_line = await self._load_weather_and_outfit(
            character_id, local_date, state_row=state_row
        )
        spatial_relation = await self._resolve_spatial_relation(state_row=state_row)
        return build_proactive_draft_context(
            state_row=state_row,
            intent=intent,
            room_name=state_row["room_name"] if state_row is not None else None,
            place_name=state_row["place_name"] if state_row is not None else None,
            town_weather=town_weather,
            current_outfit=outfit_line or None,
            extra_context=extra_context,
            spatial_relation=spatial_relation,
        )

    async def _load_runtime_state(self) -> dict[str, Any]:
        raw = await self.db.get_config(PROACTIVE_RUNTIME_STATE_KEY, {})
        return dict(raw) if isinstance(raw, dict) else {}

    async def _save_runtime_state(self, state: dict[str, Any]) -> None:
        await self.db.set_config(PROACTIVE_RUNTIME_STATE_KEY, state)

    async def _record_gate_outcome(
        self,
        *,
        character_id: str,
        intent: str,
        dedupe_key: str,
        gate: str,
        action: Literal["drop", "defer"],
        reason: str,
        now_iso: str,
        detail: dict[str, Any] | None = None,
        defer_until: str | None = None,
    ) -> int:
        payload: dict[str, Any] = {
            "allow": False,
            "decision": "drop",
            "action": action,
            "gate": gate,
            "reason": reason,
            "source": f"gate:{gate}",
        }
        if defer_until is not None:
            payload["defer_until"] = defer_until
        if detail:
            payload["detail"] = detail

        record_id = await self.db.execute_write(
            """
            INSERT INTO proactive_records (
              character_id, intent, dedupe_key, status,
              judge_result_json, message_id, delivery_channel,
              fallback_used, error_text, created_at, updated_at
            )
            VALUES (?, ?, ?, 'judged_drop', ?, NULL, NULL, 0, ?, ?, ?)
            """,
            (
                character_id,
                intent,
                dedupe_key,
                json.dumps(payload, ensure_ascii=False),
                reason,
                now_iso,
                now_iso,
            ),
        )
        logger.info(
            "Proactive gate %s (%s): record_id=%d char=%s intent=%s dedupe=%s reason=%s",
            gate,
            action,
            record_id,
            character_id,
            intent,
            dedupe_key,
            reason,
        )
        return record_id

    async def _update_reserved_drop(
        self,
        record_id: int,
        *,
        verdict: PersonaJudgeVerdict,
        error_text: str,
        now_iso: str,
    ) -> bool:
        """Transition a reserved pending record to judged_drop iff it is still pending."""
        async with self.db.write_transaction() as conn:
            cur = await conn.execute(
                """
                UPDATE proactive_records
                SET status = 'judged_drop',
                    judge_result_json = ?,
                    error_text = ?,
                    updated_at = ?
                WHERE id = ?
                  AND status = 'pending'
                """,
                (
                    json.dumps(verdict.to_dict(), ensure_ascii=False),
                    error_text,
                    now_iso,
                    record_id,
                ),
            )
            return bool(cur.rowcount)

    async def _release_aborted_pending(
        self,
        record_id: int | None,
        *,
        reservation_nonce: str | None = None,
        character_id: str | None = None,
        dedupe_key: str | None = None,
        gate: str = "task_cancelled",
    ) -> None:
        """Release an uncommitted pending reservation when a coroutine is cancelled or crashes.

        Supports lookup by ``reservation_nonce`` when cancellation hit at COMMIT time before
        ``record_id`` could be returned to the caller.
        """
        if record_id is None and not (reservation_nonce and character_id and dedupe_key):
            return
        payload = {
            "allow": False,
            "decision": "drop",
            "action": "defer",
            "gate": gate,
            "reason": gate,
            "source": f"gate:{gate}",
        }
        now_iso = utc_now_iso()
        try:
            async with self.db.write_transaction() as conn:
                target_id = record_id
                if target_id is None and reservation_nonce and character_id and dedupe_key:
                    async with conn.execute(
                        """
                        SELECT id, judge_result_json
                        FROM proactive_records
                        WHERE character_id = ?
                          AND dedupe_key = ?
                          AND status = 'pending'
                          AND message_id IS NULL
                        ORDER BY id DESC
                        LIMIT 10
                        """,
                        (character_id, dedupe_key),
                    ) as cur:
                        for row in await cur.fetchall():
                            raw_j = row["judge_result_json"]
                            if not raw_j:
                                continue
                            try:
                                parsed = json.loads(raw_j) if isinstance(raw_j, str) else raw_j
                            except Exception:  # noqa: BLE001
                                continue
                            if (
                                isinstance(parsed, dict)
                                and str(parsed.get("reservation_nonce") or "").strip() == reservation_nonce
                            ):
                                target_id = int(row["id"])
                                break
                if target_id is None:
                    return
                cur = await conn.execute(
                    """
                    UPDATE proactive_records
                    SET status = 'judged_drop',
                        judge_result_json = ?,
                        error_text = ?,
                        updated_at = ?
                    WHERE id = ?
                      AND status = 'pending'
                      AND message_id IS NULL
                    """,
                    (json.dumps(payload, ensure_ascii=False), gate, now_iso, target_id),
                )
                if cur.rowcount:
                    logger.info(
                        "Released aborted in-flight pending proactive record: record_id=%d gate=%s",
                        target_id,
                        gate,
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to release aborted pending proactive record_id=%s (gate=%s): %s",
                record_id,
                gate,
                type(exc).__name__,
            )

    def _is_stale_pending_row(self, row: Any, now_utc: datetime) -> bool:
        """Return True when an uncommitted pending row is genuinely orphaned or timed out."""
        parsed: dict[str, Any] | None = None
        raw_json = row["judge_result_json"]
        if raw_json:
            try:
                obj = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:  # noqa: BLE001
                parsed = None

        owner_token = ""
        row_pid: int | None = None
        row_nonce = ""
        if parsed is not None:
            owner_token = str(parsed.get("owner_token") or "").strip()
            row_nonce = str(parsed.get("reservation_nonce") or "").strip()
            raw_pid = parsed.get("pid")
            if isinstance(raw_pid, int) and not isinstance(raw_pid, bool):
                row_pid = raw_pid

        # Never reclaim a reservation that is actively live in this process (sibling engine safety).
        if row_nonce and row_nonce in _ACTIVE_RESERVATION_NONCES:
            return False

        created_dt = _parse_iso_utc(row["created_at"])
        age_exceeded = (
            created_dt is not None
            and (now_utc - created_dt).total_seconds() > STALE_PENDING_PROACTIVE_SECONDS
        )
        if owner_token and owner_token != self._instance_token:
            if row_pid is None or row_pid == os.getpid():
                # Same PID (or legacy row without pid) whose nonce is no longer active: safe immediate reclaim.
                return True
            # Cross-PID worker: only reclaim after timeout.
            return age_exceeded
        return age_exceeded

    async def _reclaim_stale_pending_records(
        self,
        *,
        character_id: str,
        dedupe_key: str,
        now_utc: datetime,
        now_iso: str,
        conn: Any | None = None,
    ) -> list[int]:
        """Reclaim stale/orphaned pending rows (message_id IS NULL) for `(character_id, dedupe_key)`."""
        reclaim_payload = json.dumps(
            {
                "allow": False,
                "decision": "drop",
                "action": "defer",
                "gate": "stale_pending_reclaimed",
                "reason": "stale_pending_reclaimed",
                "source": "gate:stale_pending_reclaimed",
            },
            ensure_ascii=False,
        )

        async def _run_in_conn(tx_conn: Any) -> list[int]:
            async with tx_conn.execute(
                """
                SELECT id, judge_result_json, created_at
                FROM proactive_records
                WHERE character_id = ?
                  AND dedupe_key = ?
                  AND status = 'pending'
                  AND message_id IS NULL
                ORDER BY id DESC
                LIMIT 20
                """,
                (character_id, dedupe_key),
            ) as cur:
                rows = await cur.fetchall()
            stale_ids = [int(r["id"]) for r in rows if self._is_stale_pending_row(r, now_utc)]
            if not stale_ids:
                return []
            placeholders = ",".join("?" for _ in stale_ids)
            await tx_conn.execute(
                f"""
                UPDATE proactive_records
                SET status = 'judged_drop',
                    judge_result_json = ?,
                    error_text = 'stale_pending_reclaimed',
                    updated_at = ?
                WHERE id IN ({placeholders})
                  AND status = 'pending'
                  AND message_id IS NULL
                """,
                (reclaim_payload, now_iso, *stale_ids),
            )
            logger.info(
                "Reclaimed stale pending proactive records %s: char=%s dedupe=%s",
                stale_ids,
                character_id,
                dedupe_key,
            )
            return stale_ids

        if conn is not None:
            return await _run_in_conn(conn)

        # Fast read-only pre-scan avoids taking write_transaction on the common path with no stale pending.
        probe_rows = await self.db.fetchall(
            """
            SELECT id, judge_result_json, created_at
            FROM proactive_records
            WHERE character_id = ?
              AND dedupe_key = ?
              AND status = 'pending'
              AND message_id IS NULL
            ORDER BY id DESC
            LIMIT 20
            """,
            (character_id, dedupe_key),
        )
        if not any(self._is_stale_pending_row(r, now_utc) for r in probe_rows):
            return []
        async with self.db.write_transaction() as tx_conn:
            return await _run_in_conn(tx_conn)

    async def on_user_message_arrived(
        self,
        character_id: str | None,
        text: str,
        now: datetime | None = None,
        *,
        visible_char_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Handle user incoming message: unlock rest silence & circuit breaker, cancel stale pending, then re-detect rest silence."""
        now_utc = _to_utc_datetime(now)
        now_iso = _format_utc_iso(now_utc)
        tz_name = await self._get_timezone_name()

        target_chars: list[str] = []
        if character_id:
            target_chars.append(character_id)
        for cid in visible_char_ids or []:
            if cid and cid not in target_chars:
                target_chars.append(cid)

        # 1. Auto-clear previous user rest silence
        prev_silence = await self.db.get_config(USER_REST_SILENCE_KEY, None)
        cleared_rest_silence = prev_silence is not None
        if cleared_rest_silence:
            await self.db.set_config(USER_REST_SILENCE_KEY, None)
            logger.info("Cleared user_rest_silence_until upon new user message (chars=%s)", target_chars)

        # 2. Reset unanswered circuit breaker tracking & record last user interaction timestamp
        runtime_state = await self._load_runtime_state()
        chars_state = runtime_state.get("characters")
        if not isinstance(chars_state, dict):
            chars_state = {}
        for cid in target_chars:
            entry = dict(chars_state.get(cid) or {})
            entry["last_user_message_at"] = now_iso
            entry["unanswered_reset_at"] = now_iso
            chars_state[cid] = entry
        runtime_state["characters"] = chars_state
        await self._save_runtime_state(runtime_state)

        # 3. Cancel stale pending proactive records for affected character(s)
        cancelled_ids: list[int] = []
        if target_chars:
            placeholders = ",".join("?" for _ in target_chars)
            cancel_judge_json = json.dumps(
                {
                    "allow": False,
                    "decision": "drop",
                    "score": 0,
                    "reason": "cancelled_by_user_message",
                    "source": "user_message_arrived",
                },
                ensure_ascii=False,
            )
            async with self.db.write_transaction() as conn:
                # Cancel uncommitted in-flight pending proactive records (including user_promise) for the
                # active character(s) to prevent DM collision & DND races; NEVER clobber committed rows
                # that already have message_id IS NOT NULL.
                async with conn.execute(
                    f"""
                    SELECT id FROM proactive_records
                    WHERE character_id IN ({placeholders})
                      AND status = 'pending'
                      AND message_id IS NULL
                      AND intent NOT IN ('test_push', 'directed_scene_report')
                    """,
                    tuple(target_chars),
                ) as cur:
                    rows = await cur.fetchall()
                cancelled_ids = [int(r["id"]) for r in rows]
                if cancelled_ids:
                    id_placeholders = ",".join("?" for _ in cancelled_ids)
                    await conn.execute(
                        f"""
                        UPDATE proactive_records
                        SET status = 'judged_drop',
                            judge_result_json = ?,
                            error_text = 'cancelled_by_user_message',
                            updated_at = ?
                        WHERE id IN ({id_placeholders})
                          AND status = 'pending'
                          AND message_id IS NULL
                        """,
                        (cancel_judge_json, now_iso, *cancelled_ids),
                    )
            if cancelled_ids:
                logger.info(
                    "Cancelled stale pending proactive records %s upon user message (chars=%s)",
                    cancelled_ids,
                    target_chars,
                )

        # 4. Detect whether this new user message itself sets a new rest-silence window
        triggered, until_utc, silence_reason = detect_user_rest_silence(
            text, now_utc, timezone_name=tz_name
        )
        until_iso: str | None = None
        if triggered and until_utc is not None:
            until_iso = _format_utc_iso(until_utc)
            await self.db.set_config(
                USER_REST_SILENCE_KEY,
                {
                    "until": until_iso,
                    "reason": silence_reason,
                    "set_at": now_iso,
                },
            )
            logger.info(
                "Set user_rest_silence_until=%s (reason=%s chars=%s)",
                until_iso,
                silence_reason,
                target_chars,
            )

        return {
            "cleared_rest_silence": cleared_rest_silence,
            "reset_unanswered_characters": target_chars,
            "cancelled_pending_ids": cancelled_ids,
            "rest_silence_triggered": triggered,
            "rest_silence_until": until_iso,
            "rest_silence_reason": silence_reason,
        }

    async def _get_last_non_proactive_interaction(
        self,
        character_id: str,
        runtime_entry: dict[str, Any],
    ) -> datetime | None:
        row = await self.db.fetchone(
            f"""
            SELECT MAX(created_at) AS latest_at
            FROM timeline_messages
            WHERE recalled_at IS NULL
              AND channel != 'backstage'
              AND room_key NOT LIKE 'phone:peer:%'
              AND {_EXCLUDE_ABSENT_DIRECTED_SQL}
              AND is_proactive = 0
              AND EXISTS (
                SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json) WHERE value = ?
              )
            """,
            (character_id,),
        )
        candidates: list[datetime] = []
        if row is not None:
            dt = _parse_iso_utc(row["latest_at"])
            if dt is not None:
                candidates.append(dt)
        rt_user = _parse_iso_utc(runtime_entry.get("last_user_message_at"))
        if rt_user is not None:
            candidates.append(rt_user)
        return max(candidates) if candidates else None

    async def get_last_user_interaction_for_character(
        self,
        character_id: str,
    ) -> datetime | None:
        """Public API: return latest user interaction timestamp for `character_id` (DB timeline + runtime state)."""
        cid = str(character_id or "").strip()
        if not cid:
            return None
        runtime_state = await self._load_runtime_state()
        chars_state = runtime_state.get("characters")
        runtime_entry = (
            dict(chars_state.get(cid) or {})
            if isinstance(chars_state, dict) and isinstance(chars_state.get(cid), dict)
            else {}
        )
        return await self._get_last_user_message_time(cid, runtime_entry)

    async def get_unanswered_proactive_stats_for_character(
        self,
        character_id: str,
        *,
        now: datetime | None = None,
        last_user_at: datetime | None = None,
    ) -> tuple[int, datetime | None]:
        """Public API: count consecutive unanswered proactive records after user's latest interaction."""
        cid = str(character_id or "").strip()
        if not cid:
            return 0, None
        now_utc = _to_utc_datetime(now)
        resolved_last_user_at = (
            last_user_at
            if last_user_at is not None
            else await self.get_last_user_interaction_for_character(cid)
        )
        return await self._get_unanswered_proactive_stats(cid, resolved_last_user_at, now_utc)

    async def get_recent_proactive_summaries_for_character(
        self,
        character_id: str,
        *,
        tz: ZoneInfo | None = None,
        last_user_at: datetime | None = None,
        limit: int = 4,
    ) -> list[str]:
        """Public API: load recent delivered proactive message summaries with answered/unanswered markers."""
        cid = str(character_id or "").strip()
        if not cid:
            return []
        resolved_tz = tz if tz is not None else _resolve_timezone(await self._get_timezone_name())
        resolved_last_user_at = (
            last_user_at
            if last_user_at is not None
            else await self.get_last_user_interaction_for_character(cid)
        )
        return await self._load_recent_proactive_summaries(
            cid,
            tz=resolved_tz,
            last_user_at=resolved_last_user_at,
            limit=limit,
        )

    async def _get_last_user_message_time(
        self,
        character_id: str,
        runtime_entry: dict[str, Any],
    ) -> datetime | None:
        row = await self.db.fetchone(
            """
            SELECT MAX(created_at) AS latest_at
            FROM timeline_messages
            WHERE recalled_at IS NULL
              AND room_key NOT LIKE 'phone:peer:%'
              AND sender_type = 'user'
              AND EXISTS (
                SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json) WHERE value = ?
              )
            """,
            (character_id,),
        )
        candidates: list[datetime] = []
        if row is not None:
            dt = _parse_iso_utc(row["latest_at"])
            if dt is not None:
                candidates.append(dt)
        for key in ("last_user_message_at", "unanswered_reset_at"):
            dt = _parse_iso_utc(runtime_entry.get(key))
            if dt is not None:
                candidates.append(dt)
        return max(candidates) if candidates else None

    async def _has_user_spoken_in_window(
        self,
        character_id: str,
        window_start_utc: datetime,
        window_end_utc: datetime,
        runtime_entry: dict[str, Any],
    ) -> datetime | None:
        rt_user = _parse_iso_utc(runtime_entry.get("last_user_message_at"))
        if rt_user is not None and window_start_utc <= rt_user <= window_end_utc:
            return rt_user

        rows = await self.db.fetchall(
            """
            SELECT created_at
            FROM timeline_messages
            WHERE recalled_at IS NULL
              AND room_key NOT LIKE 'phone:peer:%'
              AND sender_type = 'user'
              AND EXISTS (
                SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json) WHERE value = ?
              )
            ORDER BY seq DESC
            LIMIT 30
            """,
            (character_id,),
        )
        for row in rows:
            dt = _parse_iso_utc(row["created_at"])
            if dt is not None and window_start_utc <= dt <= window_end_utc:
                return dt
        return None

    async def _get_unanswered_proactive_stats(
        self,
        character_id: str,
        last_user_at: datetime | None,
        now_utc: datetime,
    ) -> tuple[int, datetime | None]:
        """Count consecutive delivered proactive records after ``last_user_at`` and return latest sent time.

        Includes records with ``status = 'failed' AND message_id IS NOT NULL`` so external push failures
        can NEVER bypass unanswered circuit-breaker or backoff pacing once a message is persisted in-app.
        """
        rows = await self.db.fetchall(
            f"""
            SELECT created_at
            FROM proactive_records
            WHERE character_id = ?
              AND intent NOT IN {_NON_QUOTA_PROACTIVE_INTENTS_SQL}
              AND {_DELIVERED_SQL}
            ORDER BY id DESC
            LIMIT 50
            """,
            (character_id,),
        )
        unanswered = 0
        latest_proactive_at: datetime | None = None
        for row in rows:
            dt = _parse_iso_utc(row["created_at"])
            if dt is None or dt > now_utc + timedelta(seconds=5):
                continue
            if latest_proactive_at is None or dt > latest_proactive_at:
                latest_proactive_at = dt
            if last_user_at is None or dt > last_user_at:
                unanswered += 1
        return unanswered, latest_proactive_at

    async def _load_judged_drop_limits(self, cfg: dict[str, Any]) -> tuple[float, int]:
        """Resolve judged_drop cooldown window (hours) and per-character daily drop cap."""
        raw_hours = await self.db.get_config("proactive_judged_drop_cooldown_hours", None)
        if raw_hours is None:
            raw_hours = cfg.get("judged_drop_cooldown_hours", DEFAULT_JUDGED_DROP_COOLDOWN_HOURS)
        try:
            cooldown_hours = max(0.0, float(raw_hours))
        except (TypeError, ValueError):
            cooldown_hours = DEFAULT_JUDGED_DROP_COOLDOWN_HOURS

        raw_limit = await self.db.get_config("proactive_judged_drop_daily_limit", None)
        if raw_limit is None:
            raw_limit = cfg.get("judged_drop_daily_limit", DEFAULT_JUDGED_DROP_DAILY_LIMIT)
        try:
            daily_drop_limit = max(0, int(raw_limit))
        except (TypeError, ValueError):
            daily_drop_limit = DEFAULT_JUDGED_DROP_DAILY_LIMIT

        return cooldown_hours, daily_drop_limit

    async def _check_judged_drop_cooldown(
        self,
        *,
        character_id: str,
        dedupe_key: str,
        now_utc: datetime,
        local_dt: datetime,
        cfg: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Return cooldown detail if this dedupe_key or character recently hit judged_drop limits."""
        cooldown_hours, daily_drop_limit = await self._load_judged_drop_limits(cfg)

        if cooldown_hours > 0.0:
            cooldown_start = now_utc - timedelta(hours=cooldown_hours)
            # Filter in SQL by idx_proactive_dedupe(dedupe_key, created_at DESC) without a small LIMIT
            # so a prolonged 429 storm (>100 rows) can never evict a real quality drop inside the 6h window.
            sql_cooldown_floor = _format_utc_iso(cooldown_start - timedelta(seconds=1))
            drop_rows = await self.db.fetchall(
                """
                SELECT id, status, judge_result_json, error_text, created_at
                FROM proactive_records
                WHERE character_id = ?
                  AND dedupe_key = ?
                  AND status = 'judged_drop'
                  AND created_at >= ?
                ORDER BY id DESC
                """,
                (character_id, dedupe_key, sql_cooldown_floor),
            )
            for row in drop_rows:
                if not _is_judged_drop_cooldown_trigger(row):
                    continue
                dt = _parse_iso_utc(row["created_at"])
                if dt is not None and cooldown_start <= dt <= now_utc + timedelta(seconds=5):
                    cooldown_until = _format_utc_iso(dt + timedelta(hours=cooldown_hours))
                    return {
                        "scope": "dedupe_key",
                        "existing_record_id": int(row["id"]),
                        "dedupe_key": dedupe_key,
                        "cooldown_hours": cooldown_hours,
                        "cooldown_until": cooldown_until,
                    }

        if daily_drop_limit > 0:
            day_start_utc, day_end_utc = _local_day_utc_bounds(local_dt)
            daily_rows = await self.db.fetchall(
                f"""
                SELECT id, status, judge_result_json, error_text, created_at
                FROM proactive_records
                WHERE character_id = ?
                  AND intent NOT IN {_NON_QUOTA_PROACTIVE_INTENTS_SQL}
                  AND status = 'judged_drop'
                  AND created_at >= ?
                  AND created_at < ?
                ORDER BY id DESC
                """,
                (character_id, _format_utc_iso(day_start_utc), _format_utc_iso(day_end_utc)),
            )
            daily_drop_count = sum(1 for row in daily_rows if _is_judged_drop_cooldown_trigger(row))
            if daily_drop_count >= daily_drop_limit:
                return {
                    "scope": "character_daily_limit",
                    "daily_judged_drops": daily_drop_count,
                    "daily_drop_limit": daily_drop_limit,
                    "local_date": local_dt.strftime("%Y-%m-%d"),
                    "cooldown_until": _format_utc_iso(day_end_utc),
                }

        return None

    async def _check_character_sleep_gate(
        self,
        character_id: str,
        *,
        state_row: Any | None,
        local_dt: datetime,
        sync_stale_state: bool = False,
        conn: Any | None = None,
    ) -> tuple[str | None, dict[str, Any], Any | None]:
        """Double-layer hard sleep gate checking character_states.sleep_state and active schedule_slot.

        Returns ``(blocked_state, detail, active_slot)`` where ``blocked_state`` is ``'asleep'`` or
        ``'drowsy'`` when blocked, or ``None`` when awake.
        When ``conn`` is supplied, executes all reads and optional stale-state self-healing inside
        the caller's active transaction without opening a nested ``write_transaction()``.
        """
        db_or_conn: Any = conn if conn is not None else self.db
        state_sleep = (
            str(state_row["sleep_state"] or "awake").strip().lower()
            if state_row is not None
            else "awake"
        )
        current_room_id: str | None = None
        if state_row is not None:
            try:
                raw_room = state_row["room_id"]
            except (KeyError, IndexError, TypeError):
                raw_room = None
            if raw_room:
                current_room_id = str(raw_room).strip() or None

        local_date = local_dt.strftime("%Y-%m-%d")
        active_slot = await get_active_slot_for_time(
            db_or_conn,
            character_id,
            local_date,
            local_dt.hour,
            local_dt.minute,
        )

        slot_hour = local_dt.hour
        slot_activity = ""
        slot_note = ""
        slot_sleep: str | None = None
        if active_slot is not None:
            slot_hour = int(active_slot["hour"])
            slot_activity = str(active_slot["activity"] or "").strip()
            slot_note = str(active_slot["detail_note"] or "").strip()
            slot_sleep = _infer_slot_sleep_state(slot_hour, slot_activity, slot_note)

        state_blocked = state_sleep in _PROACTIVE_BLOCKED_SLEEP_STATES
        slot_blocked = slot_sleep in _PROACTIVE_BLOCKED_SLEEP_STATES
        if not (state_blocked or slot_blocked):
            return None, {}, active_slot

        if state_sleep != "asleep":
            ref_utc = (
                local_dt.astimezone(timezone.utc)
                if local_dt.tzinfo is not None
                else local_dt.replace(tzinfo=timezone.utc)
            )
            held, hold_reason = await has_active_wake_or_hot_chat_hold(
                db_or_conn,
                character_id,
                room_id=current_room_id,
                reference_utc=ref_utc,
            )
            if held:
                logger.info(
                    "Proactive sleep gate bypassed block & stale-state overwrite due to active %s: "
                    "char=%s state_sleep=%s slot_sleep=%s room=%s sync_stale_state=%s",
                    hold_reason,
                    character_id,
                    state_sleep,
                    slot_sleep,
                    current_room_id,
                    sync_stale_state,
                )
                return None, {}, active_slot

        effective_state = "asleep" if (state_sleep == "asleep" or slot_sleep == "asleep") else "drowsy"
        if state_blocked and slot_blocked:
            source = "character_states+active_schedule_slot"
        elif state_blocked:
            source = "character_states"
        else:
            source = "active_schedule_slot"

        detail: dict[str, Any] = {
            "sleep_state": effective_state,
            "state_sleep_state": state_sleep,
            "slot_sleep_state": slot_sleep,
            "source": source,
            "local_time": local_dt.strftime("%Y-%m-%d %H:%M"),
            "slot_hour": slot_hour,
            "slot_activity": slot_activity,
        }

        if sync_stale_state and slot_blocked and state_row is not None and state_sleep != slot_sleep:
            try:
                if conn is not None:
                    await conn.execute(
                        "UPDATE character_states SET sleep_state = ?, updated_at = ? WHERE character_id = ?",
                        (slot_sleep, utc_now_iso(), character_id),
                    )
                else:
                    await self.db.execute_write(
                        "UPDATE character_states SET sleep_state = ?, updated_at = ? WHERE character_id = ?",
                        (slot_sleep, utc_now_iso(), character_id),
                    )
                logger.info(
                    "Proactive sleep gate self-healed stale character_states.sleep_state: "
                    "char=%s %s->%s (slot=%02d:00 activity=%r)",
                    character_id,
                    state_sleep,
                    slot_sleep,
                    slot_hour,
                    slot_activity,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Proactive sleep gate failed to self-heal sleep_state for char=%s: %s",
                    character_id,
                    exc,
                )

        return effective_state, detail, active_slot

    async def _load_recent_proactive_summaries(
        self,
        character_id: str,
        *,
        tz: ZoneInfo,
        last_user_at: datetime | None,
        limit: int = 4,
    ) -> list[str]:
        """Load recent delivered proactive messages with explicit unanswered markers for PersonaJudge."""
        rows = await self.db.fetchall(
            f"""
            SELECT content, created_at
            FROM timeline_messages
            WHERE recalled_at IS NULL
              AND channel != 'backstage'
              AND room_key NOT LIKE 'phone:peer:%'
              AND sender_type = 'character'
              AND sender_id = ?
              AND is_proactive = 1
              AND {_EXCLUDE_DIRECTED_REPORT_SQL}
              AND NOT EXISTS (
                SELECT 1 FROM proactive_records pr
                WHERE pr.message_id = timeline_messages.id
                  -- Keep 'user_promise' visible here so subsequent small talk avoids repeating fulfilled reminders.
                  AND pr.intent IN ('test_push', 'directed_scene_report')
              )
            ORDER BY seq DESC
            LIMIT ?
            """,
            (character_id, max(1, int(limit))),
        )
        if not rows:
            return []

        summaries: list[str] = []
        for row in reversed(rows):
            content = " ".join(str(row["content"] or "").split()).strip()
            if not content:
                continue
            dt = _parse_iso_utc(row["created_at"])
            time_str = dt.astimezone(tz).strftime("%m-%d %H:%M") if dt is not None else "近期"
            unanswered = dt is None or last_user_at is None or dt > last_user_at
            reply_tag = "[对方尚未回复]" if unanswered else "[对方已回复]"
            summaries.append(f"[{time_str}] {reply_tag} {content[:90]}")
        return summaries

    async def _check_user_rest_silence(
        self,
        now_utc: datetime,
        *,
        conn: Any | None = None,
    ) -> tuple[str, dict[str, Any]] | None:
        """Return ``(defer_iso, detail)`` when user-side rest silence is active at ``now_utc``."""
        silence_raw = (
            await _conn_get_config(conn, USER_REST_SILENCE_KEY, None)
            if conn is not None
            else await self.db.get_config(USER_REST_SILENCE_KEY, None)
        )
        silence_until_str: str | None = None
        silence_src_reason = ""
        if isinstance(silence_raw, dict):
            silence_until_str = silence_raw.get("until")
            silence_src_reason = str(silence_raw.get("reason") or "")
        elif isinstance(silence_raw, str):
            silence_until_str = silence_raw

        silence_until_dt = _parse_iso_utc(silence_until_str)
        if silence_until_dt is not None and now_utc < silence_until_dt:
            defer_iso = _format_utc_iso(silence_until_dt)
            return defer_iso, {
                "user_rest_silence_until": defer_iso,
                "silence_reason": silence_src_reason,
            }
        return None

    async def _evaluate_pre_gates(
        self,
        opp: ProactiveOpportunity,
        *,
        char_row: Any,
        state_row: Any | None,
        cfg: dict[str, Any],
        runtime_entry: dict[str, Any],
        now_utc: datetime,
        local_dt: datetime,
        tz_name: str,
        now_iso: str,
        record_outcomes: bool,
    ) -> ProactiveEvaluationResult | None:
        """Evaluate all 0ms gates (1..7 + judged_drop cooldown). Returns None when all pass."""
        is_promise = _is_user_promise_opp(opp)
        effective_intent = _effective_proactive_intent(opp)

        async def _maybe_record(
            *,
            gate: str,
            action: Literal["drop", "defer"],
            reason: str,
            detail: dict[str, Any] | None = None,
            defer_until: str | None = None,
        ) -> int | None:
            if not record_outcomes:
                return None
            return await self._record_gate_outcome(
                character_id=opp.character_id,
                intent=effective_intent,
                dedupe_key=opp.dedupe_key,
                gate=gate,
                action=action,
                reason=reason,
                now_iso=now_iso,
                detail=detail,
                defer_until=defer_until,
            )

        # Gate 1: Global toggle, per-character toggle, and overnight quiet hours
        if not cfg["enabled"]:
            rec_id = await _maybe_record(gate="global_switch", action="drop", reason="global_disabled")
            return ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason="global_disabled",
                gate="global_switch",
                record_id=rec_id,
            )

        char_toggle = cfg["character_enabled"].get(opp.character_id, True)
        if not bool(char_row["enabled"]) or not bool(char_toggle):
            rec_id = await _maybe_record(gate="character_switch", action="drop", reason="character_disabled")
            return ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason="character_disabled",
                gate="character_switch",
                record_id=rec_id,
            )

        if not is_promise and is_in_quiet_hours(local_dt, cfg["quiet_start"], cfg["quiet_end"]):
            detail = {
                "local_time": local_dt.strftime("%H:%M"),
                "timezone": tz_name,
                "quiet_start": cfg["quiet_start"],
                "quiet_end": cfg["quiet_end"],
            }
            rec_id = await _maybe_record(gate="quiet_hours", action="drop", reason="quiet_hours", detail=detail)
            return ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason="quiet_hours",
                gate="quiet_hours",
                record_id=rec_id,
                detail=detail,
            )

        # Gate 2: User-side rest silence (now < user_rest_silence_until)
        silence_hit = await self._check_user_rest_silence(now_utc)
        if silence_hit is not None:
            defer_iso, detail = silence_hit
            rec_id = await _maybe_record(
                gate="user_rest_silence",
                action="drop",
                reason="user_rest_silence",
                detail=detail,
                defer_until=defer_iso,
            )
            return ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason="user_rest_silence",
                gate="user_rest_silence",
                record_id=rec_id,
                defer_until=defer_iso,
                detail=detail,
            )

        # Gate 4 (checked before soft cooldown): Character busy deferral & double-layer sleep gate
        if state_row is not None:
            busy_until_dt = _parse_iso_utc(state_row["busy_until"])
            if busy_until_dt is not None and busy_until_dt > now_utc:
                defer_iso = _format_utc_iso(busy_until_dt)
                detail = {"busy_until": defer_iso}
                rec_id = await _maybe_record(
                    gate="character_busy",
                    action="defer",
                    reason="character_busy",
                    detail=detail,
                    defer_until=defer_iso,
                )
                return ProactiveEvaluationResult(
                    allowed=False,
                    action="defer",
                    reason="character_busy",
                    gate="character_busy",
                    record_id=rec_id,
                    defer_until=defer_iso,
                    detail=detail,
                )

        blocked_sleep, sleep_detail, _ = await self._check_character_sleep_gate(
            opp.character_id,
            state_row=state_row,
            local_dt=local_dt,
            sync_stale_state=record_outcomes,
        )
        if blocked_sleep is not None:
            sleep_gate = "character_asleep" if blocked_sleep == "asleep" else "character_drowsy"
            if not record_outcomes:
                logger.info(
                    "Proactive precheck blocked by %s: char=%s intent=%s dedupe=%s detail=%s",
                    sleep_gate,
                    opp.character_id,
                    opp.intent,
                    opp.dedupe_key,
                    sleep_detail,
                )
            rec_id = await _maybe_record(
                gate=sleep_gate,
                action="defer",
                reason=sleep_gate,
                detail=sleep_detail,
            )
            return ProactiveEvaluationResult(
                allowed=False,
                action="defer",
                reason=sleep_gate,
                gate=sleep_gate,
                record_id=rec_id,
                detail=sleep_detail,
            )

        # Same-room collision guard: never send phone:dm while the character shares the user's room
        # (relying on phone DM reply would collide with 409 ERR_CHARACTER_IN_SAME_ROOM).
        user_room_id = await self._resolve_user_room_id()
        same_room, char_room_id = self._is_same_room_as_user(state_row, user_room_id)
        if same_room:
            detail = {
                "user_room_id": user_room_id,
                "character_room_id": char_room_id,
            }
            logger.info(
                "Proactive blocked by same_room_as_user guard: char=%s intent=%s dedupe=%s room=%s",
                opp.character_id,
                opp.intent,
                opp.dedupe_key,
                char_room_id,
            )
            rec_id = await _maybe_record(
                gate="same_room_as_user",
                action="defer",
                reason="character_in_same_room",
                detail=detail,
            )
            return ProactiveEvaluationResult(
                allowed=False,
                action="defer",
                reason="character_in_same_room",
                gate="same_room_as_user",
                record_id=rec_id,
                detail=detail,
            )

        # Gate 3: Recent-chat cooldown avoidance & conflicting greeting cancellation
        # (exempt for explicit user_promise reminders so newly scheduled reminders never miss due to recent chat)
        if not is_promise:
            cooldown_minutes = int(cfg["cooldown_minutes"])
            last_chat_dt = await self._get_last_non_proactive_interaction(opp.character_id, runtime_entry)
            if cooldown_minutes > 0 and last_chat_dt is not None:
                elapsed_seconds = (now_utc - last_chat_dt).total_seconds()
                if 0 <= elapsed_seconds < cooldown_minutes * 60:
                    defer_dt = last_chat_dt + timedelta(minutes=cooldown_minutes)
                    defer_iso = _format_utc_iso(defer_dt)
                    detail = {
                        "elapsed_seconds": round(elapsed_seconds, 1),
                        "cooldown_minutes": cooldown_minutes,
                    }
                    rec_id = await _maybe_record(
                        gate="recent_chat_cooldown",
                        action="defer",
                        reason="recent_chat_cooldown",
                        detail=detail,
                        defer_until=defer_iso,
                    )
                    return ProactiveEvaluationResult(
                        allowed=False,
                        action="defer",
                        reason="recent_chat_cooldown",
                        gate="recent_chat_cooldown",
                        record_id=rec_id,
                        defer_until=defer_iso,
                        detail=detail,
                    )

            if opp.intent == "greeting" or opp.greeting_window:
                window = opp.greeting_window or infer_greeting_window(local_dt)
                if window:
                    bounds = greeting_window_bounds_utc(local_dt, window)
                    if bounds is not None:
                        win_start_utc, win_end_utc = bounds
                        spoken_dt = await self._has_user_spoken_in_window(
                            opp.character_id, win_start_utc, win_end_utc, runtime_entry
                        )
                        if spoken_dt is not None:
                            detail = {
                                "greeting_window": window,
                                "user_spoken_at": _format_utc_iso(spoken_dt),
                            }
                            rec_id = await _maybe_record(
                                gate="conflicting_greeting",
                                action="drop",
                                reason="conflicting_greeting_cancelled",
                                detail=detail,
                            )
                            return ProactiveEvaluationResult(
                                allowed=False,
                                action="blocked",
                                reason="conflicting_greeting_cancelled",
                                gate="conflicting_greeting",
                                record_id=rec_id,
                                detail=detail,
                            )

        # Gate 7a: Hard dedupe check across active/delivered (and persisted-failed) statuses in rolling 24h window.
        # Reclaim stale/orphaned pending reservations (message_id IS NULL from dead process or >180s) first.
        await self._reclaim_stale_pending_records(
            character_id=opp.character_id,
            dedupe_key=opp.dedupe_key,
            now_utc=now_utc,
            now_iso=now_iso,
        )
        window_24h_start = now_utc - timedelta(hours=24)
        dedupe_rows = await self.db.fetchall(
            f"""
            SELECT id, status, message_id, created_at
            FROM proactive_records
            WHERE character_id = ?
              AND dedupe_key = ?
              AND {_QUOTA_OCCUPYING_SQL}
            ORDER BY id DESC
            LIMIT 10
            """,
            (opp.character_id, opp.dedupe_key),
        )
        for drow in dedupe_rows:
            dt = _parse_iso_utc(drow["created_at"])
            if dt is not None and dt >= window_24h_start:
                existing_status = str(drow["status"])
                existing_message_id = int(drow["message_id"]) if drow["message_id"] is not None else None
                detail = {
                    "existing_record_id": int(drow["id"]),
                    "existing_status": existing_status,
                    "existing_message_id": existing_message_id,
                    "has_delivery_receipt": bool(
                        existing_message_id is not None or existing_status in DELIVERED_STATUSES
                    ),
                    "dedupe_key": opp.dedupe_key,
                }
                rec_id = await _maybe_record(
                    gate="dedupe",
                    action="drop",
                    reason="duplicate_dedupe_key",
                    detail=detail,
                )
                return ProactiveEvaluationResult(
                    allowed=False,
                    action="blocked",
                    reason="duplicate_dedupe_key",
                    gate="dedupe",
                    record_id=rec_id,
                    detail=detail,
                )

        # Gate 7b, Gate 6, Gate 5 & 6b: Idle-chitchat anti-spam gates (exempt for explicit user_promise)
        if not is_promise:
            # Gate 7b: judged_drop cooldown & per-character daily drop cap (zero DB spam, zero LLM calls)
            drop_cooldown = await self._check_judged_drop_cooldown(
                character_id=opp.character_id,
                dedupe_key=opp.dedupe_key,
                now_utc=now_utc,
                local_dt=local_dt,
                cfg=cfg,
            )
            if drop_cooldown is not None:
                if record_outcomes:
                    logger.info(
                        "Proactive skipped (reason=\"judged_drop_cooldown\"): char=%s intent=%s dedupe=%s detail=%s",
                        opp.character_id,
                        opp.intent,
                        opp.dedupe_key,
                        drop_cooldown,
                    )
                return ProactiveEvaluationResult(
                    allowed=False,
                    action="blocked",
                    reason="judged_drop_cooldown",
                    gate="judged_drop_cooldown",
                    record_id=None,
                    defer_until=drop_cooldown.get("cooldown_until"),
                    detail=drop_cooldown,
                )

            # Gate 6: Hard 24h rolling quota (counts pending + delivered + failed-with-message_id, excludes non-quota intents)
            daily_limit = int(cfg["daily_limit_per_char"])
            quota_rows = await self.db.fetchall(
                f"""
                SELECT id, status, created_at
                FROM proactive_records
                WHERE character_id = ?
                  AND intent NOT IN {_NON_QUOTA_PROACTIVE_INTENTS_SQL}
                  AND {_QUOTA_OCCUPYING_SQL}
                ORDER BY id DESC
                LIMIT 100
                """,
                (opp.character_id,),
            )
            used_24h = 0
            pending_24h = 0
            for qrow in quota_rows:
                dt = _parse_iso_utc(qrow["created_at"])
                if dt is not None and dt >= window_24h_start:
                    used_24h += 1
                    if qrow["status"] == "pending":
                        pending_24h += 1

            if used_24h >= daily_limit:
                detail = {
                    "used_24h": used_24h,
                    "pending_24h": pending_24h,
                    "daily_limit_per_char": daily_limit,
                    "intensity": cfg["intensity"],
                }
                rec_id = await _maybe_record(
                    gate="daily_quota",
                    action="drop",
                    reason="daily_quota_exceeded",
                    detail=detail,
                )
                return ProactiveEvaluationResult(
                    allowed=False,
                    action="blocked",
                    reason="daily_quota_exceeded",
                    gate="daily_quota",
                    record_id=rec_id,
                    detail=detail,
                )

            # Gate 5 & 6b: Unanswered circuit breaker + linear backoff + 24h activity curve
            last_user_at = await self._get_last_user_message_time(opp.character_id, runtime_entry)
            unanswered_count, latest_proactive_at = await self._get_unanswered_proactive_stats(
                opp.character_id, last_user_at, now_utc
            )
            pause_after = int(cfg["unanswered_pause_after"])
            if unanswered_count >= pause_after:
                detail = {
                    "unanswered_count": unanswered_count,
                    "unanswered_pause_after": pause_after,
                }
                rec_id = await _maybe_record(
                    gate="unanswered_circuit_breaker",
                    action="drop",
                    reason="unanswered_circuit_breaker",
                    detail=detail,
                )
                return ProactiveEvaluationResult(
                    allowed=False,
                    action="blocked",
                    reason="unanswered_circuit_breaker",
                    gate="unanswered_circuit_breaker",
                    record_id=rec_id,
                    detail=detail,
                )

            if latest_proactive_at is not None and (unanswered_count > 0 or opp.respect_interval_pacing):
                required_interval_min = compute_effective_interval_minutes(
                    local_dt.hour,
                    cfg["intensity"],
                    unanswered_count,
                    base_interval_minutes=int(cfg["base_interval_minutes"]),
                )
                elapsed_min = (now_utc - latest_proactive_at).total_seconds() / 60.0
                if 0 <= elapsed_min < required_interval_min:
                    defer_dt = latest_proactive_at + timedelta(minutes=required_interval_min)
                    defer_iso = _format_utc_iso(defer_dt)
                    detail = {
                        "unanswered_count": unanswered_count,
                        "backoff_multiplier": compute_backoff_multiplier(unanswered_count),
                        "intensity": cfg["intensity"],
                        "activity_curve_weight": ACTIVITY_CURVE_24H[local_dt.hour],
                        "elapsed_minutes": round(elapsed_min, 2),
                        "required_interval_minutes": required_interval_min,
                    }
                    rec_id = await _maybe_record(
                        gate="backoff_pacing",
                        action="defer",
                        reason="backoff_interval_not_elapsed",
                        detail=detail,
                        defer_until=defer_iso,
                    )
                    return ProactiveEvaluationResult(
                        allowed=False,
                        action="defer",
                        reason="backoff_interval_not_elapsed",
                        gate="backoff_pacing",
                        record_id=rec_id,
                        defer_until=defer_iso,
                        detail=detail,
                    )

        return None

    async def precheck_opportunity(
        self,
        *,
        character_id: str,
        intent: str,
        dedupe_key: str,
        greeting_window: str | None = None,
        respect_interval_pacing: bool = False,
        is_user_promise: bool = False,
        now: datetime | None = None,
    ) -> ProactiveEvaluationResult | None:
        """Read-only 0ms pre-gate check so callers avoid spending LLM draft tokens when already blocked."""
        now_utc = _to_utc_datetime(now)
        now_iso = _format_utc_iso(now_utc)
        tz_name = await self._get_timezone_name()
        tz = _resolve_timezone(tz_name)
        local_dt = now_utc.astimezone(tz)

        char_row = await self.db.fetchone(
            "SELECT id, name, short_bio, persona_text, enabled FROM characters WHERE id = ?",
            (character_id,),
        )
        if char_row is None:
            return ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason="character_not_found",
                gate="character_switch",
            )

        cfg = await load_proactive_config(self.db, self.secrets, include_decrypted_token=False)
        runtime_state = await self._load_runtime_state()
        runtime_chars = runtime_state.get("characters") if isinstance(runtime_state.get("characters"), dict) else {}
        runtime_entry = dict(runtime_chars.get(character_id) or {})
        state_row = await self.db.fetchone(
            """
            SELECT cs.*, r.name AS room_name, tp.name AS place_name
            FROM character_states cs
            LEFT JOIN rooms r ON r.id = cs.room_id
            LEFT JOIN town_places tp ON tp.id = r.place_id
            WHERE cs.character_id = ?
            """,
            (character_id,),
        )
        probe_opp = ProactiveOpportunity(
            character_id=character_id,
            intent=intent,
            draft="",
            dedupe_key=dedupe_key,
            greeting_window=greeting_window,
            respect_interval_pacing=respect_interval_pacing,
            is_user_promise=is_user_promise,
        )
        return await self._evaluate_pre_gates(
            probe_opp,
            char_row=char_row,
            state_row=state_row,
            cfg=cfg,
            runtime_entry=runtime_entry,
            now_utc=now_utc,
            local_dt=local_dt,
            tz_name=tz_name,
            now_iso=now_iso,
            record_outcomes=False,
        )

    async def _run_autonomous_voice(
        self,
        *,
        character_id: str,
        message_id: int,
        room_key: str,
        content: str,
    ) -> None:
        """Synthesize autonomous TTS audio when enabled and broadcast `message.audio_ready`."""
        tts = self.tts_service
        if tts is None or not content.strip():
            return
        try:
            should_auto_fn = getattr(tts, "should_auto_voice", None)
            if not callable(should_auto_fn):
                return
            try:
                auto_res = should_auto_fn(channel="phone", autonomous=True)
            except TypeError:
                auto_res = should_auto_fn(autonomous=True)
            auto_allowed = bool(await auto_res if inspect.isawaitable(auto_res) else auto_res)
            if not auto_allowed:
                return

            synth_res = await tts.synthesize(
                message_id=message_id,
                character_id=character_id,
                text=content,
            )
            asset_id = synth_res.get("asset_id") if isinstance(synth_res, dict) else None
            if not asset_id:
                return

            ws_hub = self.ws_hub or getattr(self.dispatcher, "ws_hub", None)
            broadcast_fn = getattr(ws_hub, "broadcast", None) if ws_hub is not None else None
            if callable(broadcast_fn):
                payload = {
                    "message_id": message_id,
                    "character_id": character_id,
                    "room_key": room_key,
                    "audio_asset_id": asset_id,
                    "audio_url": synth_res.get("audio_url") or f"/api/audio/{asset_id}",
                    "duration_ms": synth_res.get("duration_ms"),
                    "used_default_voice": bool(synth_res.get("used_default_voice", False)),
                    "source": "auto_autonomous",
                    "cached": bool(synth_res.get("cached", False)),
                }
                res = broadcast_fn("message.audio_ready", payload)
                if inspect.isawaitable(res):
                    await res
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Proactive auto_voice_autonomous TTS failed (push unaffected): char=%s message_id=%s err=%s",
                character_id,
                message_id,
                exc,
            )

    def _schedule_autonomous_voice(
        self,
        *,
        character_id: str,
        message_id: int,
        room_key: str,
        content: str,
    ) -> None:
        if self.tts_service is None or not content.strip():
            return
        task = asyncio.create_task(
            self._run_autonomous_voice(
                character_id=character_id,
                message_id=message_id,
                room_key=room_key,
                content=content,
            ),
            name=f"proactive-tts-{message_id}",
        )
        self._bg_voice_tasks.add(task)
        task.add_done_callback(self._bg_voice_tasks.discard)

    async def flush_voice_tasks(self, timeout: float = 5.0) -> None:
        """Await any in-flight autonomous voice synthesis tasks (for graceful shutdown & tests)."""
        if not self._bg_voice_tasks:
            return
        pending = list(self._bg_voice_tasks)
        try:
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("ProactiveEngine.flush_voice_tasks timed out after %.1fs", timeout)

    async def evaluate_opportunity(
        self,
        opportunity: ProactiveOpportunity | None = None,
        *,
        character_id: str | None = None,
        intent: str = "life",
        draft: str = "",
        dedupe_key: str | None = None,
        event_source: str = "schedule",
        greeting_window: str | None = None,
        has_execution_receipt: bool = False,
        context_summary: str = "",
        now: datetime | None = None,
        respect_interval_pacing: bool | None = None,
        is_user_promise: bool = False,
        promise_id: str | None = None,
        promise_expected_updated_at: str | None = None,
        promise_source_message_id: int | None = None,
        expected_input_epoch: int | None = None,
        pre_commit_check: Callable[[], str | None] | None = None,
        pre_commit_lock: Callable[[], AbstractAsyncContextManager[Any]] | None = None,
        ack_timeout_seconds: float | None = None,
    ) -> ProactiveEvaluationResult:
        """Evaluate all 8 anti-harassment/anti-silly gates, run PersonaJudge, reinject timeline, and dispatch."""
        if opportunity is None:
            if not character_id:
                raise AppError("ERR_INVALID_PROACTIVE_OPPORTUNITY", "缺少 character_id", status_code=400)
            opp = ProactiveOpportunity(
                character_id=character_id,
                intent=intent,
                draft=draft,
                dedupe_key=dedupe_key
                or build_dedupe_key(event_source, character_id, text=draft[:60]),
                event_source=event_source,
                greeting_window=greeting_window,
                has_execution_receipt=has_execution_receipt,
                context_summary=context_summary,
                respect_interval_pacing=bool(respect_interval_pacing),
                is_user_promise=is_user_promise,
                promise_id=promise_id,
                promise_expected_updated_at=promise_expected_updated_at,
                promise_source_message_id=promise_source_message_id,
                expected_input_epoch=expected_input_epoch,
                pre_commit_check=pre_commit_check,
                pre_commit_lock=pre_commit_lock,
            )
        else:
            opp = opportunity
            merged_promise = bool(opp.is_user_promise or is_user_promise)
            merged_promise_id = opp.promise_id if opp.promise_id is not None else promise_id
            merged_expected_updated_at = (
                opp.promise_expected_updated_at
                if opp.promise_expected_updated_at is not None
                else promise_expected_updated_at
            )
            merged_source_msg_id = (
                opp.promise_source_message_id
                if opp.promise_source_message_id is not None
                else promise_source_message_id
            )
            merged_expected_epoch = (
                opp.expected_input_epoch
                if opp.expected_input_epoch is not None
                else expected_input_epoch
            )
            merged_pre_commit = opp.pre_commit_check if opp.pre_commit_check is not None else pre_commit_check
            merged_pre_commit_lock = (
                opp.pre_commit_lock if opp.pre_commit_lock is not None else pre_commit_lock
            )
            if (
                respect_interval_pacing is not None
                or merged_promise != opp.is_user_promise
                or merged_promise_id != opp.promise_id
                or merged_expected_updated_at != opp.promise_expected_updated_at
                or merged_source_msg_id != opp.promise_source_message_id
                or merged_expected_epoch != opp.expected_input_epoch
                or merged_pre_commit is not opp.pre_commit_check
                or merged_pre_commit_lock is not opp.pre_commit_lock
            ):
                opp = ProactiveOpportunity(
                    character_id=opp.character_id,
                    intent=opp.intent,
                    draft=opp.draft,
                    dedupe_key=opp.dedupe_key,
                    event_source=opp.event_source,
                    greeting_window=opp.greeting_window,
                    has_execution_receipt=opp.has_execution_receipt,
                    context_summary=opp.context_summary,
                    respect_interval_pacing=(
                        respect_interval_pacing
                        if respect_interval_pacing is not None
                        else opp.respect_interval_pacing
                    ),
                    is_user_promise=merged_promise,
                    promise_id=merged_promise_id,
                    promise_expected_updated_at=merged_expected_updated_at,
                    promise_source_message_id=merged_source_msg_id,
                    expected_input_epoch=merged_expected_epoch,
                    pre_commit_check=merged_pre_commit,
                    pre_commit_lock=merged_pre_commit_lock,
                )

        is_promise = _is_user_promise_opp(opp)
        effective_intent = _effective_proactive_intent(opp)

        eval_started_mono = time.monotonic()
        now_utc = _to_utc_datetime(now)
        now_iso = _format_utc_iso(now_utc)
        tz_name = await self._get_timezone_name()
        tz = _resolve_timezone(tz_name)
        local_dt = now_utc.astimezone(tz)

        # Ensure target character exists (FK requirement on proactive_records)
        char_row = await self.db.fetchone(
            "SELECT id, name, short_bio, persona_text, enabled FROM characters WHERE id = ?",
            (opp.character_id,),
        )
        if char_row is None:
            raise AppError(
                "ERR_CHARACTER_NOT_FOUND",
                f"角色不存在：{opp.character_id}",
                status_code=404,
                detail={"character_id": opp.character_id},
            )
        char_name = str(char_row["name"])

        cfg = await load_proactive_config(self.db, self.secrets, include_decrypted_token=False)
        runtime_state = await self._load_runtime_state()
        runtime_chars = runtime_state.get("characters") if isinstance(runtime_state.get("characters"), dict) else {}
        runtime_entry = dict(runtime_chars.get(opp.character_id) or {})

        state_row = await self.db.fetchone(
            """
            SELECT cs.*, r.place_id AS place_id, r.room_role AS room_role,
                   r.name AS room_name, tp.name AS place_name
            FROM character_states cs
            LEFT JOIN rooms r ON r.id = cs.room_id
            LEFT JOIN town_places tp ON tp.id = r.place_id
            WHERE cs.character_id = ?
            """,
            (opp.character_id,),
        )

        pre_gate_blocked = await self._evaluate_pre_gates(
            opp,
            char_row=char_row,
            state_row=state_row,
            cfg=cfg,
            runtime_entry=runtime_entry,
            now_utc=now_utc,
            local_dt=local_dt,
            tz_name=tz_name,
            now_iso=now_iso,
            record_outcomes=True,
        )
        if pre_gate_blocked is not None:
            return pre_gate_blocked

        # Defense guard: if an empty draft passed all 0ms pre-gates (e.g. a 1ms cooldown or
        # quiet-hours expiry race between precheck_opportunity and evaluate_opportunity(draft="")),
        # skip cleanly with zero DB writes and zero 6h judged_drop_cooldown penalty instead of
        # falling into PersonaJudge fail_closed_empty.
        if not (opp.draft or "").strip():
            logger.info(
                "Proactive opportunity skipped due to empty draft after pre-gates "
                "(preventing fail_closed_empty cooldown poison): char=%s intent=%s dedupe=%s",
                opp.character_id,
                effective_intent,
                opp.dedupe_key,
            )
            return ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason="empty_precheck_draft",
                gate="empty_precheck_draft",
                record_id=None,
            )

        window_24h_start = now_utc - timedelta(hours=24)
        daily_limit = int(cfg["daily_limit_per_char"])

        # ------------------------------------------------------------------
        # Gate 8a: Explicit [SKIP] opt-out & unverified self-claim guard (0ms, zero LLM cost)
        # ------------------------------------------------------------------
        if is_proactive_skip_draft(opp.draft):
            logger.info(
                "Proactive opportunity skipped via [SKIP] draft directive: char=%s intent=%s dedupe=%s",
                opp.character_id,
                effective_intent,
                opp.dedupe_key,
            )
            return ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason="draft_skipped_by_llm",
                gate="dynamic_draft",
                record_id=None,
            )

        claim_reason = detect_unverified_self_claim(opp.draft, opp.has_execution_receipt)
        if claim_reason is not None:
            verdict = PersonaJudgeVerdict(
                allow=False,
                decision="drop",
                score=0,
                reason=claim_reason,
                source="unverified_claim_rule",
            )
            rec_id = await self._record_gate_outcome(
                character_id=opp.character_id,
                intent=effective_intent,
                dedupe_key=opp.dedupe_key,
                gate="unverified_self_claim",
                action="drop",
                reason="unverified_self_claim",
                now_iso=now_iso,
                detail={"claim_reason": claim_reason, "has_execution_receipt": opp.has_execution_receipt},
            )
            return ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason="unverified_self_claim",
                gate="unverified_self_claim",
                record_id=rec_id,
                verdict=verdict,
                detail={"claim_reason": claim_reason},
            )

        remote_reason = detect_remote_location_mismatch(opp.draft)
        if remote_reason is not None:
            verdict = PersonaJudgeVerdict(
                allow=False,
                decision="drop",
                score=15,
                reason=remote_reason,
                source="remote_location_rule",
            )
            rec_id = await self._record_gate_outcome(
                character_id=opp.character_id,
                intent=effective_intent,
                dedupe_key=opp.dedupe_key,
                gate="remote_location_mismatch",
                action="drop",
                reason="remote_location_mismatch",
                now_iso=now_iso,
                detail={"remote_reason": remote_reason},
            )
            return ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason="remote_location_mismatch",
                gate="remote_location_mismatch",
                record_id=rec_id,
                verdict=verdict,
                detail={"remote_reason": remote_reason},
            )

        # ------------------------------------------------------------------
        # Atomic in-flight reservation (pending slot occupies quota & dedupe!)
        # Wrap BOTH reservation write_transaction AND post-reservation stages in
        # try/except/finally so COMMIT-time cancellations never leak a pending row.
        # ------------------------------------------------------------------
        reservation_nonce = uuid.uuid4().hex[:16]
        pending_owner_json = json.dumps(
            {
                "owner_token": self._instance_token,
                "pid": os.getpid(),
                "reservation_nonce": reservation_nonce,
            },
            ensure_ascii=False,
        )
        reserved_id: int | None = None
        reserved_input_epoch: int = 0
        reserved_user_seq: int = 0
        race_reason: str | None = None
        race_detail: dict[str, Any] | None = None
        _ACTIVE_RESERVATION_NONCES.add(reservation_nonce)
        try:
            async with self.db.write_transaction() as conn:
                # Capture user-message version fence (input_epoch + latest visible user seq) atomically
                reserved_input_epoch = await _conn_get_character_input_epoch(conn, opp.character_id)
                reserved_user_seq = await _conn_get_latest_visible_user_seq(conn, opp.character_id)
                if opp.expected_input_epoch is not None and reserved_input_epoch > int(opp.expected_input_epoch):
                    race_reason = "cancelled_by_user_message"
                    race_detail = {
                        "expected_input_epoch": int(opp.expected_input_epoch),
                        "current_input_epoch": reserved_input_epoch,
                        "stage": "reservation",
                    }

                # Reclaim stale/orphaned pending rows atomically before re-verifying dedupe
                if race_reason is None:
                    await self._reclaim_stale_pending_records(
                        character_id=opp.character_id,
                        dedupe_key=opp.dedupe_key,
                        now_utc=now_utc,
                        now_iso=now_iso,
                        conn=conn,
                    )

                # Re-verify dedupe inside write_transaction
                if race_reason is None:
                    async with conn.execute(
                        f"""
                        SELECT id, status, message_id, created_at FROM proactive_records
                        WHERE character_id = ?
                          AND dedupe_key = ?
                          AND {_QUOTA_OCCUPYING_SQL}
                        ORDER BY id DESC LIMIT 10
                        """,
                        (opp.character_id, opp.dedupe_key),
                    ) as cur:
                        for drow in await cur.fetchall():
                            dt = _parse_iso_utc(drow["created_at"])
                            if dt is not None and dt >= window_24h_start:
                                race_reason = "duplicate_dedupe_key"
                                existing_status = str(drow["status"])
                                existing_message_id = (
                                    int(drow["message_id"]) if drow["message_id"] is not None else None
                                )
                                race_detail = {
                                    "existing_record_id": int(drow["id"]),
                                    "existing_status": existing_status,
                                    "existing_message_id": existing_message_id,
                                    "has_delivery_receipt": bool(
                                        existing_message_id is not None or existing_status in DELIVERED_STATUSES
                                    ),
                                    "dedupe_key": opp.dedupe_key,
                                }
                                break

                # Re-verify 24h quota inside write_transaction (exempt for explicit user_promise)
                if race_reason is None and not is_promise:
                    async with conn.execute(
                        f"""
                        SELECT created_at FROM proactive_records
                        WHERE character_id = ?
                          AND intent NOT IN {_NON_QUOTA_PROACTIVE_INTENTS_SQL}
                          AND {_QUOTA_OCCUPYING_SQL}
                        ORDER BY id DESC LIMIT 100
                        """,
                        (opp.character_id,),
                    ) as cur:
                        cnt = 0
                        for qrow in await cur.fetchall():
                            dt = _parse_iso_utc(qrow["created_at"])
                            if dt is not None and dt >= window_24h_start:
                                cnt += 1
                        if cnt >= daily_limit:
                            race_reason = "daily_quota_exceeded"

                if race_reason is None:
                    cur = await conn.execute(
                        """
                        INSERT INTO proactive_records (
                          character_id, intent, dedupe_key, status,
                          judge_result_json, message_id, delivery_channel,
                          fallback_used, error_text, created_at, updated_at
                        )
                        VALUES (?, ?, ?, 'pending', ?, NULL, NULL, 0, NULL, ?, ?)
                        """,
                        (opp.character_id, effective_intent, opp.dedupe_key, pending_owner_json, now_iso, now_iso),
                    )
                    reserved_id = int(cur.lastrowid or 0)

            if race_reason is not None or reserved_id is None:
                reason_val = race_reason or "daily_quota_exceeded"
                if reason_val == "cancelled_by_user_message":
                    gate_val = "user_message_arrived"
                elif reason_val == "duplicate_dedupe_key":
                    gate_val = "dedupe"
                else:
                    gate_val = "daily_quota"
                rec_id = await self._record_gate_outcome(
                    character_id=opp.character_id,
                    intent=effective_intent,
                    dedupe_key=opp.dedupe_key,
                    gate=gate_val,
                    action="drop",
                    reason=reason_val,
                    now_iso=now_iso,
                    detail=race_detail,
                )
                return ProactiveEvaluationResult(
                    allowed=False,
                    action="blocked",
                    reason=reason_val,
                    gate=gate_val,
                    record_id=rec_id,
                    detail=race_detail,
                )

            return await self._continue_after_reservation(
                opp=opp,
                reserved_id=reserved_id,
                reserved_input_epoch=reserved_input_epoch,
                reserved_user_seq=reserved_user_seq,
                is_promise=is_promise,
                effective_intent=effective_intent,
                char_row=char_row,
                char_name=char_name,
                state_row=state_row,
                cfg=cfg,
                runtime_entry=runtime_entry,
                tz=tz,
                now=now,
                now_utc=now_utc,
                local_dt=local_dt,
                now_iso=now_iso,
                eval_started_mono=eval_started_mono,
                ack_timeout_seconds=ack_timeout_seconds,
            )
        except BaseException:
            release_task = asyncio.ensure_future(
                self._release_aborted_pending(
                    reserved_id,
                    reservation_nonce=reservation_nonce,
                    character_id=opp.character_id,
                    dedupe_key=opp.dedupe_key,
                    gate="task_cancelled",
                )
            )
            try:
                await asyncio.shield(release_task)
            except BaseException:
                pass
            raise
        finally:
            _ACTIVE_RESERVATION_NONCES.discard(reservation_nonce)

    async def _continue_after_reservation(
        self,
        *,
        opp: ProactiveOpportunity,
        reserved_id: int,
        reserved_input_epoch: int,
        reserved_user_seq: int,
        is_promise: bool,
        effective_intent: str,
        char_row: Any,
        char_name: str,
        state_row: Any | None,
        cfg: dict[str, Any],
        runtime_entry: dict[str, Any],
        tz: ZoneInfo,
        now: datetime | None,
        now_utc: datetime,
        local_dt: datetime,
        now_iso: str,
        eval_started_mono: float,
        ack_timeout_seconds: float | None,
    ) -> ProactiveEvaluationResult:
        # ------------------------------------------------------------------
        # Gate 8b: Read-only fail-closed PersonaJudge (trimmed context without physiological numbers)
        # ------------------------------------------------------------------
        today_str = local_dt.strftime("%Y-%m-%d")
        town_weather, outfit_line = await self._load_weather_and_outfit(
            opp.character_id,
            today_str,
            state_row=state_row,
        )
        spatial_relation = await self._resolve_spatial_relation(state_row=state_row)
        trimmed_context = build_proactive_draft_context(
            state_row=state_row,
            intent=effective_intent,
            room_name=state_row["room_name"] if state_row is not None else None,
            place_name=state_row["place_name"] if state_row is not None else None,
            town_weather=town_weather,
            current_outfit=outfit_line or None,
            extra_context=opp.context_summary,
            spatial_relation=spatial_relation,
        )

        raw_persona = str(char_row["persona_text"] or "")
        # Do not duplicate short_bio inside persona_excerpt (PersonaJudge receives short_bio separately);
        # prioritize character core card + full persona profile up to 900 chars.
        core_card_brief = (
            await load_character_core_card_brief(self.db, opp.character_id, max_chars=260)
        ).strip()
        persona_budget = 900 - (len(core_card_brief) + 1) if core_card_brief else 900
        persona_profile = _extract_persona_profile(
            raw_persona,
            max_chars=max(200, persona_budget),
        ).strip()
        persona_excerpt = "\n".join(
            part for part in (core_card_brief, persona_profile) if part
        )[:900].rstrip()

        last_user_at = await self._get_last_user_message_time(opp.character_id, runtime_entry)
        recent_proactive_summaries = await self._load_recent_proactive_summaries(
            opp.character_id,
            tz=tz,
            last_user_at=last_user_at,
            limit=4,
        )
        judge_slot = await get_active_slot_for_time(
            self.db,
            opp.character_id,
            today_str,
            local_dt.hour,
            local_dt.minute,
        )
        if judge_slot is not None:
            slot_label = format_slot_time_label(
                int(judge_slot["hour"]),
                int(judge_slot["start_minute"] or 0),
                int(judge_slot["duration_minutes"] or 60),
            )
            slot_act = str(judge_slot["activity"] or "").strip()
            slot_note = str(judge_slot["detail_note"] or "").strip()
            current_schedule_activity = f"{slot_label} {slot_act}".strip()
            if slot_note:
                current_schedule_activity = f"{current_schedule_activity}（{slot_note[:60]}）"
        else:
            current_schedule_activity = (
                str(state_row["activity_text"] or "").strip() if state_row is not None else ""
            )
        judge_sleep_state = (
            str(state_row["sleep_state"] or "awake").strip().lower()
            if state_row is not None
            else "awake"
        )

        verdict = await self.persona_judge.evaluate(
            character_id=opp.character_id,
            character_name=char_name,
            draft=opp.draft,
            intent=effective_intent,
            short_bio=str(char_row["short_bio"] or ""),
            persona_excerpt=persona_excerpt,
            context_summary=trimmed_context,
            has_execution_receipt=opp.has_execution_receipt,
            min_score=int(cfg["persona_judge_min_score"]),
            local_time_text=local_dt.strftime("%Y-%m-%d %H:%M"),
            sleep_state=judge_sleep_state,
            current_schedule_activity=current_schedule_activity,
            recent_proactive_messages=recent_proactive_summaries,
        )

        # Anti-flake protection for explicit user_promise:
        # 0ms hard rules (empty/skip/unverified_self_claim/remote_location) already passed above,
        # parse errors (`fail_closed_parse` / `decision_fail_closed_parse`) and any explicit drop
        # signal are NEVER degraded; ONLY pure upstream outage/429/timeout errors degrade gracefully.
        if (
            not verdict.allow
            and is_promise
            and verdict.source in _USER_PROMISE_DEGRADABLE_SOURCES
            and not getattr(verdict, "is_parse_failure", False)
            and not _has_explicit_drop_signal(verdict)
        ):
            degraded_score = min(100, max(int(cfg["persona_judge_min_score"]), 75))
            logger.warning(
                "PersonaJudge upstream fail-closed degraded to send for user_promise "
                "(0ms guards passed): record_id=%d char=%s intent=%s dedupe=%s "
                "orig_source=%s trace_id=%s degraded_score=%d",
                reserved_id,
                opp.character_id,
                effective_intent,
                opp.dedupe_key,
                verdict.source,
                verdict.trace_id,
                degraded_score,
            )
            verdict = PersonaJudgeVerdict(
                allow=True,
                decision="send",
                score=degraded_score,
                reason="user_promise 上游审核异常降级放行（已通过0ms硬规则）",
                source="user_promise_upstream_degraded",
                trace_id=verdict.trace_id,
            )

        if not verdict.allow:
            updated = await self._update_reserved_drop(
                reserved_id,
                verdict=verdict,
                error_text=verdict.reason,
                now_iso=now_iso,
            )
            if not updated:
                existing_row = await self.db.fetchone(
                    "SELECT status, error_text FROM proactive_records WHERE id = ?",
                    (reserved_id,),
                )
                existing_err = str(existing_row["error_text"] or "").strip() if existing_row is not None else ""
                if existing_err == "cancelled_by_user_message":
                    logger.info(
                        "Preserved concurrent cancelled_by_user_message instead of overwriting with %s: "
                        "record_id=%d char=%s intent=%s",
                        verdict.source,
                        reserved_id,
                        opp.character_id,
                        effective_intent,
                    )
                    return ProactiveEvaluationResult(
                        allowed=False,
                        action="blocked",
                        reason="cancelled_by_user_message",
                        gate="user_message_arrived",
                        record_id=reserved_id,
                        verdict=verdict,
                    )
                if existing_err in ("stale_pending_reclaimed", "task_cancelled"):
                    logger.info(
                        "Preserved transient %s instead of overwriting with %s: "
                        "record_id=%d char=%s intent=%s",
                        existing_err,
                        verdict.source,
                        reserved_id,
                        opp.character_id,
                        effective_intent,
                    )
                    return ProactiveEvaluationResult(
                        allowed=False,
                        action="defer",
                        reason=existing_err,
                        gate=existing_err,
                        record_id=reserved_id,
                        verdict=verdict,
                    )
            return ProactiveEvaluationResult(
                allowed=False,
                action="blocked",
                reason=verdict.source,
                gate="persona_judge",
                record_id=reserved_id,
                verdict=verdict,
                detail={"judge_reason": verdict.reason, "score": verdict.score},
            )

        # ------------------------------------------------------------------
        # Stage 9: Single-transaction atomic validation + timeline reinjection + promise delivery CAS
        # Lock order (when pre_commit_lock is provided): pre_commit_lock -> db.write_transaction.
        # Timestamps (stage9_utc / stage9_local_dt / stage9_iso) are sampled AFTER acquiring locks.
        # ------------------------------------------------------------------
        append_fn = self.timeline_service.append_message
        try:
            append_sig = inspect.signature(append_fn)
            append_accepts_conn = "conn" in append_sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in append_sig.parameters.values()
            )
        except (TypeError, ValueError):
            append_accepts_conn = False

        promise_helpers: tuple[Any, Any, Any] | None = None
        if is_promise and opp.promise_id:
            from app.world.promise_service import (
                cancel_user_promise_in_conn,
                get_user_promise_in_conn,
                mark_user_promise_delivered_in_conn,
            )

            promise_helpers = (
                get_user_promise_in_conn,
                mark_user_promise_delivered_in_conn,
                cancel_user_promise_in_conn,
            )

        def _sample_stage9_clock() -> tuple[datetime, datetime, str]:
            s_utc = (
                datetime.now(timezone.utc)
                if now is None
                else (now_utc + timedelta(seconds=max(0.0, time.monotonic() - eval_started_mono)))
            )
            return s_utc, s_utc.astimezone(tz), _format_utc_iso(s_utc)

        async def _abort_stage9_in_conn(
            tx_conn: Any,
            *,
            gate: str,
            reason: str,
            action: Literal["blocked", "defer"],
            abort_iso: str,
            detail: dict[str, Any] | None = None,
            defer_until: str | None = None,
            source_override: str | None = None,
        ) -> ProactiveEvaluationResult:
            payload: dict[str, Any] = {
                "allow": False,
                "decision": "drop",
                "action": "defer" if action == "defer" else "drop",
                "gate": gate,
                "reason": reason,
                "source": source_override or f"gate:{gate}",
            }
            if defer_until is not None:
                payload["defer_until"] = defer_until
            if detail is not None:
                payload["detail"] = detail
            await tx_conn.execute(
                """
                UPDATE proactive_records
                SET status = 'judged_drop',
                    judge_result_json = ?,
                    error_text = ?,
                    updated_at = ?
                WHERE id = ?
                  AND status = 'pending'
                  AND message_id IS NULL
                """,
                (
                    json.dumps(payload, ensure_ascii=False),
                    reason,
                    abort_iso,
                    reserved_id,
                ),
            )
            logger.info(
                "Aborted proactive reinjection before Stage 9 (%s): record_id=%d char=%s intent=%s reason=%s",
                gate,
                reserved_id,
                opp.character_id,
                effective_intent,
                reason,
            )
            return ProactiveEvaluationResult(
                allowed=False,
                action=action,
                reason=reason,
                gate=gate,
                record_id=reserved_id,
                verdict=verdict,
                defer_until=defer_until,
                detail=detail,
            )

        baseline_epoch = (
            int(opp.expected_input_epoch)
            if opp.expected_input_epoch is not None
            else reserved_input_epoch
        )
        stage9_abort_result: ProactiveEvaluationResult | None = None
        msg: dict[str, Any] | None = None
        message_id: int | None = None
        char_room_id: str | None = None
        stage9_iso: str = now_iso
        promise_marked_delivered = False

        try:
            async with AsyncExitStack() as stage9_stack:
                if opp.pre_commit_lock is not None:
                    await stage9_stack.enter_async_context(opp.pre_commit_lock())
                async with self.db.write_transaction() as conn:
                    # Sample commit clock AFTER acquiring pre_commit_lock + write_transaction
                    stage9_utc, stage9_local_dt, stage9_iso = _sample_stage9_clock()

                    # (1) Verify reservation is still pending (not cancelled by concurrent user message)
                    check_row = await _conn_fetchone(
                        conn,
                        "SELECT status, error_text FROM proactive_records WHERE id = ?",
                        (reserved_id,),
                    )
                    if check_row is None or str(check_row["status"]) != "pending":
                        existing_err = (
                            str(check_row["error_text"] or "").strip() if check_row is not None else ""
                        )
                        logger.info(
                            "Aborted proactive reinjection because record_id=%d status became %r while judging",
                            reserved_id,
                            check_row["status"] if check_row is not None else None,
                        )
                        if existing_err in ("stale_pending_reclaimed", "task_cancelled"):
                            stage9_abort_result = ProactiveEvaluationResult(
                                allowed=False,
                                action="defer",
                                reason=existing_err,
                                gate=existing_err,
                                record_id=reserved_id,
                                verdict=verdict,
                            )
                        else:
                            stage9_abort_result = ProactiveEvaluationResult(
                                allowed=False,
                                action="blocked",
                                reason="cancelled_by_user_message",
                                gate="user_message_arrived",
                                record_id=reserved_id,
                                verdict=verdict,
                            )
                    else:
                        # (1b) User-message version fence (input_epoch + visible user seq) inside write_transaction
                        fresh_epoch = await _conn_get_character_input_epoch(conn, opp.character_id)
                        fresh_user_seq = await _conn_get_latest_visible_user_seq(conn, opp.character_id)
                        if fresh_epoch > baseline_epoch or fresh_user_seq > reserved_user_seq:
                            stage9_abort_result = await _abort_stage9_in_conn(
                                conn,
                                gate="user_message_arrived",
                                reason="cancelled_by_user_message",
                                action="blocked",
                                abort_iso=stage9_iso,
                                source_override="user_message_arrived",
                                detail={
                                    "stage": "pre_stage9",
                                    "baseline_epoch": baseline_epoch,
                                    "fresh_epoch": fresh_epoch,
                                    "reserved_user_seq": reserved_user_seq,
                                    "fresh_user_seq": fresh_user_seq,
                                },
                            )

                        # (2) Re-check live global_switch via conn
                        raw_live_cfg = await _conn_get_config(conn, PROACTIVE_CONFIG_KEY, {})
                        live_cfg = _merge_proactive_defaults(raw_live_cfg)
                        if stage9_abort_result is None and not bool(live_cfg["enabled"]):
                            stage9_abort_result = await _abort_stage9_in_conn(
                                conn,
                                gate="global_switch",
                                reason="global_disabled",
                                action="blocked",
                                abort_iso=stage9_iso,
                                detail={"stage": "pre_stage9"},
                            )

                        # (3) Re-check live character_switch via conn
                        if stage9_abort_result is None:
                            live_char_row = await _conn_fetchone(
                                conn,
                                "SELECT enabled FROM characters WHERE id = ?",
                                (opp.character_id,),
                            )
                            live_char_toggle = live_cfg["character_enabled"].get(opp.character_id, True)
                            if (
                                live_char_row is None
                                or not bool(live_char_row["enabled"])
                                or not bool(live_char_toggle)
                            ):
                                stage9_abort_result = await _abort_stage9_in_conn(
                                    conn,
                                    gate="character_switch",
                                    reason="character_disabled",
                                    action="blocked",
                                    abort_iso=stage9_iso,
                                    detail={"stage": "pre_stage9"},
                                )

                        # (4) Re-check live user_rest_silence via conn
                        if stage9_abort_result is None:
                            stage9_silence = await self._check_user_rest_silence(stage9_utc, conn=conn)
                            if stage9_silence is not None:
                                silence_defer_iso, silence_detail = stage9_silence
                                stage9_abort_result = await _abort_stage9_in_conn(
                                    conn,
                                    gate="user_rest_silence",
                                    reason="user_rest_silence",
                                    action="defer",
                                    abort_iso=stage9_iso,
                                    defer_until=silence_defer_iso,
                                    detail={**silence_detail, "stage": "pre_stage9"},
                                )

                        # Load fresh character_states via conn for checks (5), (6), (7)
                        effective_state_row = state_row
                        if stage9_abort_result is None:
                            fresh_state_row = await _conn_fetchone(
                                conn,
                                """
                                SELECT cs.*, r.name AS room_name, tp.name AS place_name
                                FROM character_states cs
                                LEFT JOIN rooms r ON r.id = cs.room_id
                                LEFT JOIN town_places tp ON tp.id = r.place_id
                                WHERE cs.character_id = ?
                                """,
                                (opp.character_id,),
                            )
                            if fresh_state_row is not None:
                                effective_state_row = fresh_state_row

                        # (5) Re-check live character_busy via conn
                        if stage9_abort_result is None and effective_state_row is not None:
                            busy_until_dt = _parse_iso_utc(effective_state_row["busy_until"])
                            if busy_until_dt is not None and busy_until_dt > stage9_utc:
                                busy_defer_iso = _format_utc_iso(busy_until_dt)
                                stage9_abort_result = await _abort_stage9_in_conn(
                                    conn,
                                    gate="character_busy",
                                    reason="character_busy",
                                    action="defer",
                                    abort_iso=stage9_iso,
                                    defer_until=busy_defer_iso,
                                    detail={"busy_until": busy_defer_iso, "stage": "pre_stage9"},
                                )

                        # (6) Re-check live double-layer sleep gate via conn (zero nested write_transaction)
                        if stage9_abort_result is None:
                            stage9_sleep_block, stage9_sleep_detail, _ = await self._check_character_sleep_gate(
                                opp.character_id,
                                state_row=effective_state_row,
                                local_dt=stage9_local_dt,
                                sync_stale_state=True,
                                conn=conn,
                            )
                            if stage9_sleep_block is not None:
                                sleep_gate = (
                                    "character_asleep" if stage9_sleep_block == "asleep" else "character_drowsy"
                                )
                                stage9_abort_result = await _abort_stage9_in_conn(
                                    conn,
                                    gate=sleep_gate,
                                    reason=sleep_gate,
                                    action="defer",
                                    abort_iso=stage9_iso,
                                    detail={**stage9_sleep_detail, "stage": "pre_stage9"},
                                )

                        # (7) Re-check live same_room_as_user via conn
                        if stage9_abort_result is None:
                            raw_user_room = await _conn_get_config(conn, "user_room_id", None)
                            stage9_user_room_id = (
                                raw_user_room.strip()
                                if isinstance(raw_user_room, str) and raw_user_room.strip()
                                else None
                            )
                            stage9_same_room, stage9_char_room = self._is_same_room_as_user(
                                effective_state_row, stage9_user_room_id
                            )
                            if stage9_same_room:
                                stage9_abort_result = await _abort_stage9_in_conn(
                                    conn,
                                    gate="same_room_as_user",
                                    reason="character_in_same_room",
                                    action="defer",
                                    abort_iso=stage9_iso,
                                    detail={
                                        "user_room_id": stage9_user_room_id,
                                        "character_room_id": stage9_char_room,
                                        "stage": "pre_stage9",
                                    },
                                )

                        # (8) Strictly synchronous caller pre_commit_check (e.g. character_in_transit).
                        # Never await inside write_transaction (prevents write-lock re-entry deadlock).
                        if stage9_abort_result is None and callable(opp.pre_commit_check):
                            try:
                                raw_pre_commit = opp.pre_commit_check()
                            except Exception as exc:  # noqa: BLE001
                                logger.warning(
                                    "Proactive Stage 9 pre_commit_check raised %s; aborting fail-closed: "
                                    "record_id=%d char=%s",
                                    type(exc).__name__,
                                    reserved_id,
                                    opp.character_id,
                                )
                                stage9_abort_result = await _abort_stage9_in_conn(
                                    conn,
                                    gate="pre_commit_check_failed",
                                    reason="pre_commit_check_failed",
                                    action="defer",
                                    abort_iso=stage9_iso,
                                    detail={"stage": "pre_stage9", "err_type": type(exc).__name__},
                                )
                            else:
                                if inspect.isawaitable(raw_pre_commit):
                                    close_fn = getattr(raw_pre_commit, "close", None)
                                    if callable(close_fn):
                                        close_fn()
                                    logger.error(
                                        "Proactive Stage 9 pre_commit_check returned an awaitable "
                                        "(forbidden inside write_transaction): record_id=%d char=%s",
                                        reserved_id,
                                        opp.character_id,
                                    )
                                    stage9_abort_result = await _abort_stage9_in_conn(
                                        conn,
                                        gate="pre_commit_check_invalid",
                                        reason="pre_commit_check_async_forbidden",
                                        action="blocked",
                                        abort_iso=stage9_iso,
                                        detail={"stage": "pre_stage9"},
                                    )
                                else:
                                    pre_commit_gate = str(raw_pre_commit or "").strip()
                                    if pre_commit_gate:
                                        stage9_abort_result = await _abort_stage9_in_conn(
                                            conn,
                                            gate=pre_commit_gate,
                                            reason=pre_commit_gate,
                                            action="defer",
                                            abort_iso=stage9_iso,
                                            detail={"stage": "pre_stage9"},
                                        )

                        # (9) Live promise eligibility & source message recall check via conn
                        if stage9_abort_result is None and promise_helpers is not None and opp.promise_id:
                            get_promise_fn, mark_delivered_fn, cancel_promise_fn = promise_helpers
                            promise_row = await get_promise_fn(conn, opp.promise_id)
                            if promise_row is None:
                                stage9_abort_result = await _abort_stage9_in_conn(
                                    conn,
                                    gate="promise_inactive",
                                    reason="promise_inactive",
                                    action="blocked",
                                    abort_iso=stage9_iso,
                                    detail={
                                        "promise_id": opp.promise_id,
                                        "actual_status": None,
                                        "stage": "pre_stage9",
                                    },
                                )
                            else:
                                actual_status = str(promise_row.get("status") or "").strip()
                                actual_updated_at = promise_row.get("updated_at")
                                if actual_status != "pending":
                                    stage9_abort_result = await _abort_stage9_in_conn(
                                        conn,
                                        gate="promise_inactive",
                                        reason="promise_inactive",
                                        action="blocked",
                                        abort_iso=stage9_iso,
                                        detail={
                                            "promise_id": opp.promise_id,
                                            "actual_status": actual_status,
                                            "stage": "pre_stage9",
                                        },
                                    )
                                elif (
                                    opp.promise_expected_updated_at is not None
                                    and str(actual_updated_at or "") != str(opp.promise_expected_updated_at)
                                ):
                                    stage9_abort_result = await _abort_stage9_in_conn(
                                        conn,
                                        gate="promise_inactive",
                                        reason="promise_inactive",
                                        action="blocked",
                                        abort_iso=stage9_iso,
                                        detail={
                                            "promise_id": opp.promise_id,
                                            "actual_status": actual_status,
                                            "actual_updated_at": actual_updated_at,
                                            "expected_updated_at": opp.promise_expected_updated_at,
                                            "stage": "pre_stage9",
                                        },
                                    )

                            if stage9_abort_result is None and opp.promise_source_message_id is not None:
                                try:
                                    src_msg_id = int(opp.promise_source_message_id)
                                    src_row = await _conn_fetchone(
                                        conn,
                                        "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                                        (src_msg_id,),
                                    )
                                    src_recalled = src_row is None or src_row["recalled_at"] is not None
                                except (TypeError, ValueError):
                                    src_recalled = True
                                if src_recalled:
                                    await cancel_promise_fn(
                                        conn,
                                        opp.promise_id,
                                        status="cancelled_recalled",
                                        now_iso=stage9_iso,
                                        expected_status="pending",
                                    )
                                    stage9_abort_result = await _abort_stage9_in_conn(
                                        conn,
                                        gate="promise_recalled",
                                        reason="promise_recalled",
                                        action="blocked",
                                        abort_iso=stage9_iso,
                                        detail={
                                            "promise_id": opp.promise_id,
                                            "source_message_id": opp.promise_source_message_id,
                                            "stage": "pre_stage9",
                                        },
                                    )

                        # Fail-closed guard (5.2): explicit promise delivery MUST NOT enter a non-atomic
                        # append_message fallback when timeline_service lacks `conn` transaction support.
                        if (
                            stage9_abort_result is None
                            and is_promise
                            and opp.promise_id
                            and not append_accepts_conn
                        ):
                            logger.error(
                                "Proactive Stage 9 refused non-atomic commit for user_promise "
                                "(timeline_service.append_message lacks conn parameter): record_id=%d char=%s",
                                reserved_id,
                                opp.character_id,
                            )
                            stage9_abort_result = await _abort_stage9_in_conn(
                                conn,
                                gate="atomic_commit_unsupported",
                                reason="timeline_append_missing_conn",
                                action="blocked",
                                abort_iso=stage9_iso,
                                detail={"promise_id": opp.promise_id, "stage": "pre_stage9"},
                            )

                        # Atomic commit inside the exact same write_transaction when append_message supports conn
                        if stage9_abort_result is None:
                            char_room_id = (
                                str(effective_state_row["room_id"])
                                if (effective_state_row is not None and effective_state_row["room_id"])
                                else None
                            )
                            if append_accepts_conn:
                                msg = await self.timeline_service.append_message(
                                    channel="phone",
                                    room_key=f"phone:dm:{opp.character_id}",
                                    room_id=char_room_id,
                                    sender_type="character",
                                    sender_id=opp.character_id,
                                    visible_char_ids=[opp.character_id],
                                    content=opp.draft,
                                    is_proactive=True,
                                    trace_id=verdict.trace_id,
                                    conn=conn,
                                )
                                message_id = int(msg["id"])
                                await conn.execute(
                                    """
                                    UPDATE proactive_records
                                    SET judge_result_json = ?,
                                        message_id = ?,
                                        updated_at = ?
                                    WHERE id = ?
                                      AND status = 'pending'
                                    """,
                                    (
                                        json.dumps(verdict.to_dict(), ensure_ascii=False),
                                        message_id,
                                        stage9_iso,
                                        reserved_id,
                                    ),
                                )
                                if promise_helpers is not None and opp.promise_id:
                                    _, mark_delivered_fn, _ = promise_helpers
                                    marked_ok, marked_row = await mark_delivered_fn(
                                        conn,
                                        opp.promise_id,
                                        delivered_message_id=message_id,
                                        now_iso=stage9_iso,
                                        expected_status="pending",
                                        expected_updated_at=opp.promise_expected_updated_at,
                                    )
                                    if not marked_ok:
                                        raise _PromiseCommitConflictError(
                                            actual_status=(
                                                str(marked_row.get("status"))
                                                if isinstance(marked_row, dict)
                                                and marked_row.get("status") is not None
                                                else None
                                            )
                                        )
                                    promise_marked_delivered = True
        except _PromiseCommitConflictError as conflict_exc:
            # Transaction rolled back cleanly (0 timeline messages persisted); mark reservation inactive.
            async with self.db.write_transaction() as conn:
                _, _, conflict_iso = _sample_stage9_clock()
                return await _abort_stage9_in_conn(
                    conn,
                    gate="promise_inactive",
                    reason="promise_inactive",
                    action="blocked",
                    abort_iso=conflict_iso,
                    detail={
                        "promise_id": opp.promise_id,
                        "actual_status": conflict_exc.actual_status,
                        "stage": "pre_stage9",
                    },
                )

        if stage9_abort_result is not None:
            return stage9_abort_result

        # Compatibility fallback ONLY for non-promise custom test-double timeline_service lacking `conn`
        if not append_accepts_conn:
            msg = await self.timeline_service.append_message(
                channel="phone",
                room_key=f"phone:dm:{opp.character_id}",
                room_id=char_room_id,
                sender_type="character",
                sender_id=opp.character_id,
                visible_char_ids=[opp.character_id],
                content=opp.draft,
                is_proactive=True,
                trace_id=verdict.trace_id,
            )
            message_id = int(msg["id"])
            async with self.db.write_transaction() as conn:
                await conn.execute(
                    """
                    UPDATE proactive_records
                    SET judge_result_json = ?,
                        message_id = ?,
                        updated_at = ?
                    WHERE id = ?
                      AND status = 'pending'
                    """,
                    (
                        json.dumps(verdict.to_dict(), ensure_ascii=False),
                        message_id,
                        stage9_iso,
                        reserved_id,
                    ),
                )

        assert msg is not None and message_id is not None

        # Stage 9b: Optional autonomous voice synthesis (non-blocking; isolated from push delivery)
        self._schedule_autonomous_voice(
            character_id=opp.character_id,
            message_id=message_id,
            room_key=f"phone:dm:{opp.character_id}",
            content=opp.draft,
        )

        # ------------------------------------------------------------------
        # Stage 10: Dispatch cross-client push (Web WS -> APK WS ACK -> ntfy fallback)
        # ------------------------------------------------------------------
        push_res = await self.dispatcher.dispatch(
            record_id=reserved_id,
            character_id=opp.character_id,
            character_name=char_name,
            message_id=message_id,
            content=opp.draft,
            intent=effective_intent,
            ack_timeout_seconds=ack_timeout_seconds,
        )

        result_detail: dict[str, Any] | None = (
            {"promise_marked_delivered": True} if promise_marked_delivered else None
        )
        return ProactiveEvaluationResult(
            allowed=True,
            action="sent" if push_res.ok else "failed",
            reason="dispatched" if push_res.ok else (push_res.error or "push_failed"),
            gate="passed",
            record_id=reserved_id,
            message_id=message_id,
            message=msg,
            verdict=verdict,
            push_result=push_res,
            detail=result_detail,
        )
