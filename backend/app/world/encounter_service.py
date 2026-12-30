"""Room encounter & appointment arrival proactive opening scheduler.

When a character physically enters the room where the user is currently located, this
service performs 0ms filtering, 2.0s room-level debounced batch aggregation, 0ms
classification (``appointment`` vs ``casual``), anti-spam / sleep / quiet-hours / idle
circuit-breaker guards, and delegates to ``TurnOrchestrator.run_room_encounter_turn(...)``
so the character naturally speaks in-room.

Design invariants:
- Strictly in-room natural conversation bubbles only — NEVER sends mechanical arrival
  system banners and NEVER dispatches external mobile pushes (no PushDispatcher / ntfy /
  Android APK push).
- Zero circular dependency on ``transit_service``: accepts any ``RoomArrivalEvent``-like
  object (duck-typed via ``RoomArrivalEventLike`` Protocol).
- Every filter / skip / drop branch emits a structured INFO log; zero silent drops.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Protocol, runtime_checkable

from app.db.database import Database
from app.proactive.dispatcher import (
    DEFAULT_PROACTIVE_CONFIG,
    PROACTIVE_CONFIG_KEY,
    USER_REST_SILENCE_KEY,
)
from app.proactive.engine import is_in_quiet_hours
from app.world.calendar_context import get_local_now
from app.world.map_service import get_active_world_id
from app.world.rest_gate import has_active_wake_or_hot_chat_hold, parse_bool_config
from app.world.schedule_service import (
    get_active_slot_for_time,
    infer_sleep_state,
    load_active_world_meta,
)

logger = logging.getLogger(__name__)

EncounterKind = Literal["appointment", "casual"]

DEFAULT_DEBOUNCE_SECONDS: float = 2.0
DEFAULT_CASUAL_COOLDOWN_SECONDS: float = 1800.0
DEFAULT_RECENT_ROOM_CHAT_WINDOW_SECONDS: float = 900.0
DEFAULT_UNANSWERED_CASUAL_LIMIT: int = 2
DEFAULT_APPOINTMENT_WAIT_IF_BUSY_SECONDS: float = 8.0
RECENT_IN_ROOM_SPEECH_SUPPRESS_SECONDS: float = 90.0
MAX_APPOINTMENT_PER_BATCH: int = 2
MAX_CASUAL_PER_BATCH: int = 1
ENCOUNTER_DECISION_TIMEOUT_S: float = 3.5
ENCOUNTER_SHOULD_GREET_THRESHOLD: float = 0.50
_ENCOUNTER_MAX_CASUAL_DECISION_CANDIDATES: int = 8

_DEDUPE_RETENTION_SECONDS: float = 86400.0
_DEDUPE_MAX_ENTRIES: int = 1024
_MIN_VALID_EPOCH_TS: float = 1_000_000_000.0
_CLOCK_SKEW_TOLERANCE_SECONDS: float = 5.0
_EXCLUDE_ABSENT_DIRECTED_SQL: str = (
    "NOT (metadata_json IS NOT NULL AND json_valid(metadata_json) "
    "AND json_extract(metadata_json, '$.directed_scene_id') IS NOT NULL "
    "AND COALESCE(json_extract(metadata_json, '$.directed_report'), 0) = 0 "
    "AND COALESCE(json_extract(metadata_json, '$.directed_user_present'), 0) = 0)"
)
_EXCLUDE_ABSENT_DIRECTED_M_SQL: str = (
    "NOT (m.metadata_json IS NOT NULL AND json_valid(m.metadata_json) "
    "AND json_extract(m.metadata_json, '$.directed_scene_id') IS NOT NULL "
    "AND COALESCE(json_extract(m.metadata_json, '$.directed_report'), 0) = 0 "
    "AND COALESCE(json_extract(m.metadata_json, '$.directed_user_present'), 0) = 0)"
)

IGNORED_ARRIVAL_SOURCES: frozenset[str] = frozenset(
    {
        "admin",
        "world_switch",
        "character_create",
        "character_edit",
        "daily_regen",
        "joint_move",
    }
)

APPOINTMENT_ARRIVAL_SOURCES: frozenset[str] = frozenset(
    {
        "move_tag",
        "user_interaction",
        "invite",
        "follow_user",
    }
)

_APPOINTMENT_REVISION_TRIGGERS: frozenset[str] = frozenset({"manual", "user_interaction"})
_GENERIC_ROLE_BEDROOM_RE = re.compile(r"角色\s*[A-Za-z0-9甲乙丙丁一二三四]\s*的?卧室")
_GENERIC_USER_NAMES: frozenset[str] = frozenset({"你", "用户", "主角"})


@runtime_checkable
class RoomArrivalEventLike(Protocol):
    """Duck-typed protocol matching ``transit_service.RoomArrivalEvent``."""

    character_id: str
    from_room_id: str | None
    to_room_id: str
    source: str
    walk_id: str | None
    early_arrival: bool
    arrived_at: float


@dataclass(slots=True)
class EncounterTriggerContext:
    """Resolved context passed to ``TurnOrchestrator.run_room_encounter_turn``."""

    character_id: str
    character_name: str
    kind: EncounterKind
    from_room_id: str | None
    from_room_name: str
    to_room_id: str
    to_room_name: str
    slot_activity: str
    slot_detail_note: str
    revision_reason: str
    source: str
    walk_id: str | None
    slot_id: int | None
    arrived_at: float = 0.0
    batch_index: int = 0
    batch_total: int = 1
    prior_greetings_count: int | None = None

    @property
    def room_key(self) -> str:
        return f"room:{self.to_room_id}"


@dataclass(frozen=True, slots=True)
class _NormalizedArrivalEvent:
    character_id: str
    from_room_id: str | None
    to_room_id: str
    source: str
    walk_id: str | None
    early_arrival: bool
    arrived_at: float
    enqueue_seq: int


@dataclass(slots=True)
class _EvaluatedCandidate:
    event: _NormalizedArrivalEvent
    ctx: EncounterTriggerContext
    dedupe_key: tuple[str, str, str]
    last_casual_ts: float
    last_spoke_ts: float


# ---------------------------------------------------------------------------
# Pure Helpers
# ---------------------------------------------------------------------------


def _parse_iso_utc(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw.astimezone(timezone.utc) if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _parse_json_str_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(v).strip() for v in raw if str(v or "").strip()]
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(v).strip() for v in parsed if str(v or "").strip()]


def _accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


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


def _turn_result_spoke(result: Any) -> bool:
    """Interpret turn_orchestrator.run_room_encounter_turn return value."""
    if result is None:
        return True
    if isinstance(result, bool):
        return result
    if isinstance(result, dict):
        status = str(result.get("status") or "").strip().lower()
        if status in ("skipped", "silent", "all_silent", "cancelled", "aborted", "failed", "error"):
            return False
        if result.get("silent") or result.get("aborted"):
            return False
        if "spoken" in result:
            return bool(result["spoken"])
        if status in ("replied", "triggered", "sent", "ok", "completed"):
            return True
        if result.get("message_id") is not None or result.get("message_ids") or result.get("speakers"):
            return True
        return False
    return True


def _is_casual_encounter_metadata(raw_metadata: Any) -> bool:
    """Return True strictly when persisted message metadata marks `encounter.kind == 'casual'`."""
    if not raw_metadata:
        return False
    meta: Any = raw_metadata
    if isinstance(raw_metadata, str):
        text = raw_metadata.strip()
        if not text:
            return False
        try:
            meta = json.loads(text)
        except (TypeError, ValueError):
            return False
    if not isinstance(meta, dict):
        return False
    enc = meta.get("encounter")
    if not isinstance(enc, dict):
        return False
    return str(enc.get("kind") or "").strip().lower() == "casual"


def _clean_user_label(user_name: str | None) -> str:
    cleaned = " ".join(str(user_name or "").split()).strip()
    if not cleaned or cleaned in _GENERIC_USER_NAMES:
        return "对方"
    return cleaned[:32]


def _naturalize_prompt_room_label(room_id: str | None, room_name: str | None, *, fallback: str = "这里") -> str:
    rid = str(room_id or "").strip()
    rname = " ".join(str(room_name or "").split()).strip()
    if rid == "home_my_bedroom" or rname == "我的卧室":
        return "对方的房间"
    if rname and _GENERIC_ROLE_BEDROOM_RE.search(rname):
        return "自己房间"
    return rname or fallback


def _compact_clause(text: str | None, max_chars: int = 80) -> str:
    cleaned = " ".join(str(text or "").split()).strip()
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip("，、；：,. ") + "…"


def _extract_decision_unit_noul(answer: Any) -> float | None:
    if answer is None:
        return None
    raw = answer.get("noul") if isinstance(answer, Mapping) else getattr(answer, "noul", None)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < -1e-6 or val > 1.0 + 1e-6:
        return None
    return max(0.0, min(1.0, val))


def _extract_decision_choice(answer: Any, allowed: set[str]) -> str | None:
    if answer is None:
        return None
    fold_map = {k.lower(): k for k in allowed}
    raw_choice = answer.get("choice") if isinstance(answer, Mapping) else getattr(answer, "choice", None)
    if isinstance(raw_choice, str):
        cleaned = raw_choice.strip()
        if cleaned in allowed:
            return cleaned
        folded = fold_map.get(cleaned.lower())
        if folded is not None:
            return folded
    probs = answer.get("probabilities") if isinstance(answer, Mapping) else getattr(answer, "probabilities", None)
    if isinstance(probs, Mapping) and probs:
        best_key: str | None = None
        best_prob = -1.0
        for raw_k, raw_p in probs.items():
            if isinstance(raw_p, bool):
                continue
            cand_k = str(raw_k).strip()
            mapped = cand_k if cand_k in allowed else fold_map.get(cand_k.lower())
            if mapped is None:
                continue
            try:
                p = float(raw_p)
            except (TypeError, ValueError):
                continue
            if math.isfinite(p) and 0.0 <= p <= 1.0 and p > best_prob:
                best_prob = p
                best_key = mapped
        if best_key is not None:
            return best_key
    return None


def _extract_decision_answers_and_trace(raw_result: Any) -> tuple[Mapping[str, Any] | None, str | None]:
    if raw_result is None:
        return None, None
    if isinstance(raw_result, Mapping):
        raw_tid = raw_result.get("trace_id")
        answers = raw_result.get("answers")
    else:
        raw_tid = getattr(raw_result, "trace_id", None)
        answers = getattr(raw_result, "answers", None)
    trace_id = str(raw_tid).strip() if raw_tid else None
    return (answers if isinstance(answers, Mapping) else None), trace_id


async def _has_active_decision_route(decision_client: Any, purpose: str = "decision_default") -> bool:
    if decision_client is None or not callable(getattr(decision_client, "decide", None)):
        return False
    has_fn = getattr(decision_client, "has_active_decision_route", None)
    if callable(has_fn):
        try:
            res = has_fn(purpose)
            if inspect.isawaitable(res):
                res = await res
            return bool(res)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "RoomEncounterService has_active_decision_route(%s) failed (%s: %s); falling back",
                purpose,
                type(exc).__name__,
                exc,
            )
            return False
    resolve_fn = getattr(decision_client, "resolve_decision_route", None)
    if callable(resolve_fn):
        try:
            res = resolve_fn(purpose)
            if inspect.isawaitable(res):
                res = await res
            return res is not None
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "RoomEncounterService resolve_decision_route(%s) failed (%s: %s); falling back",
                purpose,
                type(exc).__name__,
                exc,
            )
            return False
    return True


# ---------------------------------------------------------------------------
# Prompt Helpers (consumed by TurnOrchestrator.run_room_encounter_turn)
# ---------------------------------------------------------------------------


def build_encounter_live_state_note(
    ctx: EncounterTriggerContext,
    user_name: str = "",
) -> str:
    """Build concise dynamic ``<live_state>`` context note for room encounter opening turns."""
    target = _clean_user_label(user_name)
    to_label = _naturalize_prompt_room_label(ctx.to_room_id, ctx.to_room_name, fallback="这个房间")
    from_label = (
        _naturalize_prompt_room_label(ctx.from_room_id, ctx.from_room_name, fallback="")
        if ctx.from_room_name
        else ""
    )
    move_phrase = f"从{from_label}来到{to_label}" if from_label and from_label != to_label else f"走进{to_label}"

    activity = _compact_clause(ctx.slot_activity, 60)
    detail = _compact_clause(ctx.slot_detail_note, 80)
    reason = _compact_clause(ctx.revision_reason, 80)

    parts: list[str] = []
    if ctx.kind == "appointment":
        parts.append(f"刚按约定{move_phrase}，见到了正在这里的{target}")
        if reason:
            parts.append(f"赴约缘由：{reason}")
        if activity:
            parts.append(f"当前安排：{activity}")
        if detail and detail not in activity and detail not in reason:
            parts.append(f"补充细节：{detail}")
        prior_greetings = (
            ctx.prior_greetings_count
            if ctx.prior_greetings_count is not None
            else ctx.batch_index
        )
        if prior_greetings > 0:
            parts.append(
                "刚才已有同伴先开口打招呼，你可以顺着自然简短补一句；若觉得此刻不必插话可回复 [SILENT]"
            )
        else:
            parts.append("请以你本人的自然口吻直接开口打招呼或接上约定，绝不要使用系统播报或机械报到腔")
    else:
        parts.append(f"按自己的日常安排刚{move_phrase}，恰好撞见{target}也在这里")
        if activity:
            parts.append(f"你本来打算：{activity}")
        if detail and detail not in activity:
            parts.append(f"补充细节：{detail}")
        parts.append(
            "像日常在屋里顺口碰见一样自然搭一两句话即可，绝不要写成系统通知；"
            "若觉得此刻更适合安静各忙各的、不必打扰，可直接回复 [SILENT]"
        )

    return "；".join(parts) + "。"


def build_encounter_cue(
    ctx: EncounterTriggerContext,
    user_name: str = "",
) -> str:
    """Build in-memory non-persisted opening cue for ``run_room_encounter_turn``."""
    target = _clean_user_label(user_name)
    to_label = _naturalize_prompt_room_label(ctx.to_room_id, ctx.to_room_name, fallback="屋里")
    reason = _compact_clause(ctx.revision_reason, 50)
    activity = _compact_clause(ctx.slot_activity, 50)

    if ctx.kind == "appointment":
        extra = f"（刚才约好的事：{reason}）" if reason else (f"（当前安排：{activity}）" if activity else "")
        prior_greetings = (
            ctx.prior_greetings_count
            if ctx.prior_greetings_count is not None
            else ctx.batch_index
        )
        if prior_greetings > 0:
            return (
                f"[赴约到场] 你也刚来到{to_label}见到{target}{extra}。"
                "刚才已有同伴先开口，你只需自然简短地打声招呼或附和一句，不要写成系统播报；"
                "如果觉得此刻不必插话，直接回复 [SILENT]。"
            )
        return (
            f"[赴约到场] 你刚走进{to_label}，看到{target}正在这里{extra}。"
            "请像真人推门进来那样，直接自然地开口打个招呼或接上刚才的话题（一两句即可），"
            "不要用机械报到或系统提示的口吻。"
        )

    plan_hint = f"（本来打算{activity}）" if activity else ""
    return (
        f"[房间偶遇] 你按自己的日常安排刚走进{to_label}{plan_hint}，刚好撞见{target}也在这里。"
        "顺口自然地打声招呼或随口聊一两句即可，轻松随意、别长篇大论，不要用系统播报腔；"
        "若此刻更适合安静待着不打扰，直接回复 [SILENT]。"
    )


# ---------------------------------------------------------------------------
# RoomEncounterService
# ---------------------------------------------------------------------------


class RoomEncounterService:
    """Debounced room-arrival encounter & appointment opening dispatcher."""

    def __init__(
        self,
        db: Database,
        schedule_service: Any = None,
        map_service: Any = None,
        turn_orchestrator: Any = None,
        *,
        decision_client: Any = None,
        debounce_seconds: float = DEFAULT_DEBOUNCE_SECONDS,
        casual_cooldown_seconds: float = DEFAULT_CASUAL_COOLDOWN_SECONDS,
        recent_room_chat_window_seconds: float = DEFAULT_RECENT_ROOM_CHAT_WINDOW_SECONDS,
        unanswered_casual_limit: int = DEFAULT_UNANSWERED_CASUAL_LIMIT,
        appointment_wait_if_busy_seconds: float = DEFAULT_APPOINTMENT_WAIT_IF_BUSY_SECONDS,
        recent_in_room_speech_suppress_seconds: float = RECENT_IN_ROOM_SPEECH_SUPPRESS_SECONDS,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.db = db
        self.schedule_service = schedule_service
        self.map_service = map_service
        self.turn_orchestrator = turn_orchestrator
        self.decision_client = decision_client

        self.debounce_seconds = self._sanitize_nonneg_float(debounce_seconds, DEFAULT_DEBOUNCE_SECONDS)
        self.casual_cooldown_seconds = self._sanitize_nonneg_float(
            casual_cooldown_seconds, DEFAULT_CASUAL_COOLDOWN_SECONDS
        )
        self.recent_room_chat_window_seconds = self._sanitize_nonneg_float(
            recent_room_chat_window_seconds, DEFAULT_RECENT_ROOM_CHAT_WINDOW_SECONDS
        )
        self.unanswered_casual_limit = max(1, int(unanswered_casual_limit))
        self.appointment_wait_if_busy_seconds = self._sanitize_nonneg_float(
            appointment_wait_if_busy_seconds, DEFAULT_APPOINTMENT_WAIT_IF_BUSY_SECONDS
        )
        self.recent_in_room_speech_suppress_seconds = self._sanitize_nonneg_float(
            recent_in_room_speech_suppress_seconds, RECENT_IN_ROOM_SPEECH_SUPPRESS_SECONDS
        )
        self._now_fn = now_fn

        self._stopping: bool = False
        self._enqueue_seq: int = 0
        self._pending_by_room: dict[str, list[_NormalizedArrivalEvent]] = {}
        self._timer_tasks: dict[str, asyncio.Task[None]] = {}
        self._active_flush_tasks: set[asyncio.Task[None]] = set()
        self._active_flush_tasks_by_room: dict[str, set[asyncio.Task[None]]] = {}
        self._room_flush_locks: dict[str, asyncio.Lock] = {}
        self._room_decision_cancel_events: dict[str, set[asyncio.Event]] = {}

        # Per-room & per-character anti-spam runtime memory
        self._seen_arrival_keys: dict[tuple[str, str, str], float] = {}
        self._last_user_msg_at_by_room: dict[str, float] = {}
        self._unanswered_reset_at_by_room: dict[str, float] = {}
        self._unanswered_casual_count_by_room: dict[str, int] = {}
        self._last_casual_triggered_at_by_room: dict[str, float] = {}
        self._last_casual_triggered_at_by_char: dict[str, float] = {}

    @staticmethod
    def _sanitize_nonneg_float(raw: Any, default: float) -> float:
        if isinstance(raw, bool):
            return default
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(val) or val < 0.0:
            return default
        return val

    def set_turn_orchestrator(self, turn_orchestrator: Any) -> None:
        self.turn_orchestrator = turn_orchestrator

    def set_schedule_service(self, schedule_service: Any) -> None:
        self.schedule_service = schedule_service

    def set_map_service(self, map_service: Any) -> None:
        self.map_service = map_service

    def set_decision_client(self, decision_client: Any) -> None:
        self.decision_client = decision_client

    def _cancel_room_decision_events(self, room_id: str, *, reason: str) -> int:
        clean_room = str(room_id or "").strip()
        if not clean_room:
            return 0
        events = list(self._room_decision_cancel_events.pop(clean_room, ()))
        cancelled = 0
        for ev in events:
            if not ev.is_set():
                ev.set()
                cancelled += 1
        if cancelled:
            logger.info(
                "Cancelled %d in-flight encounter decision(s) for room=%s (reason=%s)",
                cancelled,
                clean_room,
                reason,
            )
        return cancelled

    def cancel_pending_room_decision(
        self,
        room_id: str,
        *,
        reason: str = "user_room_message",
    ) -> None:
        """Immediately cancel and clear in-flight encounter decision(s) for ``room_id``.

        Intentionally decoupled from ``notify_user_room_message`` so user speech can abort
        in-flight encounter decisions immediately before async sleep-wake checks or DB persist,
        without prematurely mutating persisted unanswered/cooldown counters.
        """
        clean_room = str(room_id or "").strip()
        if not clean_room:
            return
        self._cancel_room_decision_events(clean_room, reason=reason)

    def _now_utc(self) -> datetime:
        if self._now_fn is not None:
            dt = self._now_fn()
            return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc)

    def _now_ts(self) -> float:
        return self._now_utc().timestamp()

    def _is_db_open(self) -> bool:
        if hasattr(self.db, "_conn"):
            return getattr(self.db, "_conn", None) is not None
        return True

    def _get_room_flush_lock(self, room_id: str) -> asyncio.Lock:
        lock = self._room_flush_locks.get(room_id)
        if lock is None:
            lock = asyncio.Lock()
            self._room_flush_locks[room_id] = lock
        return lock

    # ------------------------------------------------------------------
    # Public Hooks & Lifecycle
    # ------------------------------------------------------------------

    def notify_user_room_message(
        self,
        room_id: str,
        *,
        at: float | datetime | None = None,
    ) -> None:
        """Record user speech in ``room_id`` and reset room idle-unanswered breaker."""
        clean_room = str(room_id or "").strip()
        if not clean_room:
            return
        ts = self._coerce_epoch_ts(at)
        prev_msg = self._last_user_msg_at_by_room.get(clean_room)
        if prev_msg is None or ts >= prev_msg:
            self._last_user_msg_at_by_room[clean_room] = ts
        prev_reset = self._unanswered_reset_at_by_room.get(clean_room)
        if prev_reset is None or ts >= prev_reset:
            self._unanswered_reset_at_by_room[clean_room] = ts
        prev_count = self._unanswered_casual_count_by_room.get(clean_room, 0)
        self._unanswered_casual_count_by_room[clean_room] = 0
        self.cancel_pending_room_decision(clean_room, reason="user_room_message")
        logger.info(
            "Room encounter state reset by user message: room=%s prev_unanswered=%d",
            clean_room,
            prev_count,
        )

    def notify_user_moved(
        self,
        old_room_id: str | None,
        new_room_id: str,
        *,
        at: float | datetime | None = None,
    ) -> None:
        """Reset unanswered circuit breakers for both old and new rooms upon user room switch."""
        ts = self._coerce_epoch_ts(at)
        clean_old = str(old_room_id or "").strip() or None
        clean_new = str(new_room_id or "").strip() or None

        for rid in (clean_old, clean_new):
            if not rid:
                continue
            self._unanswered_casual_count_by_room[rid] = 0
            prev_reset = self._unanswered_reset_at_by_room.get(rid)
            if prev_reset is None or ts >= prev_reset:
                self._unanswered_reset_at_by_room[rid] = ts

        # Cancel pending debounced batch AND any in-flight flush/orchestrator turns for the vacated room immediately.
        if clean_old and clean_old != clean_new:
            self._cancel_room_decision_events(clean_old, reason="user_left_room")
            dropped = self._pending_by_room.pop(clean_old, [])
            old_timer = self._timer_tasks.pop(clean_old, None)
            if old_timer is not None and not old_timer.done():
                old_timer.cancel()

            orch_cancelled = self._cancel_orchestrator_room_encounters(
                clean_old,
                reason="user_left_room",
            )

            cur_task = asyncio.current_task()
            active_flushes = list(self._active_flush_tasks_by_room.pop(clean_old, set()))
            cancelled_flushes = 0
            for task in active_flushes:
                if task is not None and task is not cur_task and not task.done():
                    task.cancel()
                    cancelled_flushes += 1

            if dropped or old_timer is not None or orch_cancelled or cancelled_flushes:
                logger.info(
                    "Cancelled pending/active room encounters on user departure: "
                    "old_room=%s new_room=%s dropped=%d cancelled_flushes=%d orch_cancelled=%d",
                    clean_old,
                    clean_new,
                    len(dropped),
                    cancelled_flushes,
                    orch_cancelled,
                )
        logger.info(
            "Room encounter idle breaker reset on user move: old_room=%s new_room=%s",
            clean_old,
            clean_new,
        )

    def cancel_for_character(
        self,
        character_id: str,
        *,
        reason: str = "character_disabled",
    ) -> int:
        """Remove pending debounced encounter arrivals and cancel active orchestrator encounters for ``character_id``."""
        cid = str(character_id or "").strip()
        if not cid:
            return 0

        dropped_pending = 0
        cancelled_timers = 0
        for room_id in list(self._pending_by_room.keys()):
            events = self._pending_by_room.get(room_id) or []
            kept = [ev for ev in events if ev.character_id != cid]
            removed = len(events) - len(kept)
            if removed <= 0:
                continue
            dropped_pending += removed
            if kept:
                self._pending_by_room[room_id] = kept
            else:
                self._pending_by_room.pop(room_id, None)
                timer = self._timer_tasks.pop(room_id, None)
                if timer is not None and not timer.done():
                    timer.cancel()
                    cancelled_timers += 1

        self._last_casual_triggered_at_by_char.pop(cid, None)
        for key in [k for k in self._seen_arrival_keys if k[0] == cid]:
            self._seen_arrival_keys.pop(key, None)

        orch_cancelled = 0
        orch = self.turn_orchestrator
        if orch is not None:
            cancel_char_fn = getattr(orch, "cancel_character_encounters", None)
            if callable(cancel_char_fn):
                try:
                    orch_cancelled = int(cancel_char_fn(cid, reason=reason) or 0)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed cancelling orchestrator encounters for character_id=%s (reason=%s): %r",
                        cid,
                        reason,
                        exc,
                    )

        total = dropped_pending + orch_cancelled
        if total > 0 or cancelled_timers > 0:
            logger.info(
                "Cancelled room encounters for character_id=%s (reason=%s): "
                "dropped_pending=%d cancelled_timers=%d orch_cancelled=%d",
                cid,
                reason,
                dropped_pending,
                cancelled_timers,
                orch_cancelled,
            )
        return total

    async def on_room_arrival(self, event: Any) -> None:
        """0ms pre-filter and room-level 2.0s debounce queueing entry for any RoomArrivalEvent."""
        if self._stopping:
            logger.info("Room encounter ignored (service_stopping)")
            return

        norm = self._normalize_arrival_event(event)
        if norm is None:
            logger.info("Room encounter ignored (malformed_arrival_event): event=%r", event)
            return

        if norm.early_arrival:
            logger.info(
                "Room encounter ignored (early_arrival=True): char=%s from=%s to=%s source=%s walk_id=%s",
                norm.character_id,
                norm.from_room_id,
                norm.to_room_id,
                norm.source,
                norm.walk_id,
            )
            return

        if not norm.to_room_id or norm.from_room_id == norm.to_room_id:
            logger.info(
                "Room encounter ignored (same_room_or_empty): char=%s from=%s to=%s source=%s",
                norm.character_id,
                norm.from_room_id,
                norm.to_room_id,
                norm.source,
            )
            return

        if norm.source in IGNORED_ARRIVAL_SOURCES:
            logger.info(
                "Room encounter ignored (ignored_source=%s): char=%s from=%s to=%s",
                norm.source,
                norm.character_id,
                norm.from_room_id,
                norm.to_room_id,
            )
            return

        user_room_id = await self._load_user_room_id()
        if not user_room_id or norm.to_room_id != user_room_id:
            logger.info(
                "Room encounter ignored (user_not_in_target_room): char=%s to=%s user_room=%s source=%s",
                norm.character_id,
                norm.to_room_id,
                user_room_id,
                norm.source,
            )
            return

        room_id = norm.to_room_id
        self._pending_by_room.setdefault(room_id, []).append(norm)
        self._schedule_room_debounce(room_id)
        logger.info(
            "Room encounter queued for debounce: char=%s from=%s to=%s source=%s walk_id=%s "
            "pending_count=%d debounce_s=%.2f",
            norm.character_id,
            norm.from_room_id,
            room_id,
            norm.source,
            norm.walk_id,
            len(self._pending_by_room[room_id]),
            self.debounce_seconds,
        )

    async def should_abort_encounter_after_wait(
        self,
        ctx: EncounterTriggerContext,
    ) -> tuple[bool, str]:
        """In-lock secondary verification helper for B4 after waiting on a busy room lock."""
        if self._stopping:
            return True, "service_stopping"
        if not self._is_db_open():
            return True, "database_closed"
        user_room_id = await self._load_user_room_id()
        if user_room_id != ctx.to_room_id:
            return True, "user_left_room"
        if ctx.arrived_at > 0.0 and await self._has_user_spoken_after(ctx.to_room_id, ctx.arrived_at):
            return True, "user_spoke_after_arrival"
        state_row = await self.db.fetchone(
            """
            SELECT c.enabled, cs.room_id, cs.sleep_state
            FROM characters c
            LEFT JOIN character_states cs ON cs.character_id = c.id
            WHERE c.id = ?
            """,
            (ctx.character_id,),
        )
        if state_row is None or not bool(state_row["enabled"]):
            return True, "character_disabled_or_missing"
        if str(state_row["room_id"] or "").strip() != ctx.to_room_id:
            return True, "character_left_room"
        if str(state_row["sleep_state"] or "awake").strip().lower() == "asleep":
            return True, "character_asleep"
        return False, ""

    async def shutdown(self) -> None:
        """Gracefully cancel all pending debounce timers and active flush tasks."""
        self._stopping = True
        for rid in list(self._room_decision_cancel_events.keys()):
            self._cancel_room_decision_events(rid, reason="service_shutdown")
        cur_task = asyncio.current_task()
        to_cancel: list[asyncio.Task[None]] = []
        seen_ids: set[int] = set()

        for task in (*self._timer_tasks.values(), *self._active_flush_tasks):
            if task is None or task is cur_task or task.done():
                continue
            tid = id(task)
            if tid not in seen_ids:
                seen_ids.add(tid)
                task.cancel()
                to_cancel.append(task)

        self._timer_tasks.clear()
        self._pending_by_room.clear()
        if to_cancel:
            await asyncio.gather(*to_cancel, return_exceptions=True)
        self._active_flush_tasks.clear()
        self._active_flush_tasks_by_room.clear()
        logger.info("RoomEncounterService shutdown complete (cancelled=%d)", len(to_cancel))

    async def stop(self) -> None:
        """Lifecycle compatibility alias for ``shutdown()``."""
        await self.shutdown()

    # ------------------------------------------------------------------
    # Debounce Scheduling
    # ------------------------------------------------------------------

    def _schedule_room_debounce(self, room_id: str) -> None:
        prev_timer = self._timer_tasks.pop(room_id, None)
        if prev_timer is not None and not prev_timer.done():
            prev_timer.cancel()

        task = asyncio.create_task(
            self._debounce_worker(room_id),
            name=f"room-encounter-debounce-{room_id}",
        )
        self._timer_tasks[room_id] = task

    async def _debounce_worker(self, room_id: str) -> None:
        cur_task = asyncio.current_task()
        try:
            if self.debounce_seconds > 0.0:
                await asyncio.sleep(self.debounce_seconds)
            if self._stopping:
                return
            if self._timer_tasks.get(room_id) is cur_task:
                self._timer_tasks.pop(room_id, None)
            if cur_task is not None:
                self._active_flush_tasks.add(cur_task)
                self._active_flush_tasks_by_room.setdefault(room_id, set()).add(cur_task)
            await self._flush_room_encounters(room_id)
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001
            if _is_db_closed_error(exc):
                logger.debug("Room encounter flush skipped (database closed): room=%s err=%r", room_id, exc)
                return
            logger.exception("Room encounter flush failed unexpectedly: room=%s err=%r", room_id, exc)
        finally:
            if self._timer_tasks.get(room_id) is cur_task:
                self._timer_tasks.pop(room_id, None)
            if cur_task is not None:
                self._active_flush_tasks.discard(cur_task)
                room_bucket = self._active_flush_tasks_by_room.get(room_id)
                if room_bucket is not None:
                    room_bucket.discard(cur_task)
                    if not room_bucket:
                        self._active_flush_tasks_by_room.pop(room_id, None)

    # ------------------------------------------------------------------
    # Flush & Evaluation Pipeline
    # ------------------------------------------------------------------

    async def _flush_room_encounters(self, room_id: str) -> dict[str, Any]:
        """Evaluate and dispatch the debounced arrival batch for ``room_id``."""
        cur_task = asyncio.current_task()
        added_global = False
        added_room = False
        if cur_task is not None:
            if cur_task not in self._active_flush_tasks:
                self._active_flush_tasks.add(cur_task)
                added_global = True
            room_bucket = self._active_flush_tasks_by_room.setdefault(room_id, set())
            if cur_task not in room_bucket:
                room_bucket.add(cur_task)
                added_room = True
        try:
            async with self._get_room_flush_lock(room_id):
                return await self._flush_room_encounters_locked(room_id)
        finally:
            if cur_task is not None:
                if added_global:
                    self._active_flush_tasks.discard(cur_task)
                if added_room:
                    room_bucket = self._active_flush_tasks_by_room.get(room_id)
                    if room_bucket is not None:
                        room_bucket.discard(cur_task)
                        if not room_bucket:
                            self._active_flush_tasks_by_room.pop(room_id, None)

    async def _flush_room_encounters_locked(self, room_id: str) -> dict[str, Any]:
        raw_events = self._pending_by_room.pop(room_id, [])
        if not raw_events:
            return {"room_id": room_id, "status": "empty", "triggered": []}

        if self._stopping or not self._is_db_open():
            logger.info(
                "Room encounter batch skipped (stopping=%s, db_open=%s): room=%s count=%d",
                self._stopping,
                self._is_db_open(),
                room_id,
                len(raw_events),
            )
            return {"room_id": room_id, "status": "stopped", "triggered": []}

        deduped_events = self._dedupe_batch_by_character(raw_events)

        user_room_id = await self._load_user_room_id()
        if user_room_id != room_id:
            logger.info(
                "Room encounter batch skipped (user_left_room): target=%s current_user_room=%s chars=%s",
                room_id,
                user_room_id,
                [e.character_id for e in deduped_events],
            )
            return {"room_id": room_id, "status": "user_left_room", "triggered": []}

        active_world_id = await get_active_world_id(self.db)
        world_meta = await load_active_world_meta(self.db)
        home_place_id = str(world_meta.get("home_place_id") or "").strip() or None

        to_room_info = await self._load_room_info(room_id)
        if (
            to_room_info is None
            or to_room_info["world_id"] != active_world_id
            or not to_room_info["room_enabled"]
            or not to_room_info["place_enabled"]
        ):
            logger.info(
                "Room encounter batch skipped (room_disabled_or_inactive_world): room=%s active_world=%s",
                room_id,
                active_world_id,
            )
            return {"room_id": room_id, "status": "room_unavailable", "triggered": []}

        to_room_name = self._format_room_display_name(to_room_info, home_place_id=home_place_id)
        now_utc = self._now_utc()
        now_ts = now_utc.timestamp()
        tz_name = await self._resolve_timezone_name()
        local_dt = get_local_now(tz_name, now_utc=now_utc)
        local_date = local_dt.strftime("%Y-%m-%d")
        local_hour = local_dt.hour
        local_minute = local_dt.minute

        self._prune_seen_arrival_keys(now_ts)

        proactive_cfg = await self._load_proactive_switches()
        in_quiet_hours = is_in_quiet_hours(
            local_dt,
            proactive_cfg["quiet_start"],
            proactive_cfg["quiet_end"],
        )
        user_rest_silenced, silence_until_str = await self._is_user_rest_silenced(now_utc)
        unanswered_room_count = await self._count_unanswered_room_proactive(room_id, now_ts)

        from_room_cache: dict[str, str] = {}
        appointments: list[_EvaluatedCandidate] = []
        casuals: list[_EvaluatedCandidate] = []

        for evt in deduped_events:
            cand = await self._evaluate_candidate(
                evt=evt,
                room_id=room_id,
                to_room_name=to_room_name,
                home_place_id=home_place_id,
                from_room_cache=from_room_cache,
                now_utc=now_utc,
                now_ts=now_ts,
                local_date=local_date,
                local_hour=local_hour,
                local_minute=local_minute,
                proactive_cfg=proactive_cfg,
                in_quiet_hours=in_quiet_hours,
                user_rest_silenced=user_rest_silenced,
                silence_until_str=silence_until_str,
                unanswered_room_count=unanswered_room_count,
            )
            if cand is None:
                continue
            if cand.ctx.kind == "appointment":
                appointments.append(cand)
            else:
                casuals.append(cand)

        local_time_text = local_dt.strftime("%H:%M")

        if appointments:
            selected = self._select_batch_winners(room_id, appointments, casuals)
        elif casuals:
            selected = await self._select_casual_batch_with_decision(
                room_id=room_id,
                casuals=casuals,
                local_time_text=local_time_text,
            )
        else:
            selected = []

        if not selected:
            return {"room_id": room_id, "status": "filtered_out", "triggered": []}

        triggered_ids = await self._dispatch_selected_candidates(
            room_id,
            selected,
            local_time_text=local_time_text,
        )
        return {
            "room_id": room_id,
            "status": "triggered" if triggered_ids else "skipped",
            "triggered": triggered_ids,
        }

    async def _evaluate_candidate(
        self,
        *,
        evt: _NormalizedArrivalEvent,
        room_id: str,
        to_room_name: str,
        home_place_id: str | None,
        from_room_cache: dict[str, str],
        now_utc: datetime,
        now_ts: float,
        local_date: str,
        local_hour: int,
        local_minute: int,
        proactive_cfg: dict[str, Any],
        in_quiet_hours: bool,
        user_rest_silenced: bool,
        silence_until_str: str | None,
        unanswered_room_count: int,
    ) -> _EvaluatedCandidate | None:
        char_id = evt.character_id

        # 1. Character enabled & live room presence
        char_row = await self.db.fetchone(
            "SELECT id, name, enabled FROM characters WHERE id = ?",
            (char_id,),
        )
        if char_row is None or not bool(char_row["enabled"]):
            logger.info(
                "Room encounter skipped (character_disabled_or_missing): char=%s room=%s",
                char_id,
                room_id,
            )
            return None
        char_name = str(char_row["name"] or char_id).strip() or char_id

        state_row = await self.db.fetchone(
            "SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id = ?",
            (char_id,),
        )
        live_room_id = str(state_row["room_id"] or "").strip() if state_row is not None else ""
        if live_room_id != room_id:
            logger.info(
                "Room encounter skipped (character_no_longer_in_room): char=%s expected_room=%s live_room=%s",
                char_id,
                room_id,
                live_room_id or None,
            )
            return None

        # 2. Active schedule slot & latest same-hour revision
        active_slot = await get_active_slot_for_time(
            self.db,
            char_id,
            local_date,
            local_hour,
            local_minute,
        )
        slot_id: int | None = None
        slot_hour = local_hour
        slot_start_minute = 0
        slot_room_id: str | None = None
        state_activity = str(state_row["activity_text"] or "").strip() if state_row is not None else ""
        slot_activity = state_activity
        slot_detail_note = ""
        slot_source = ""
        slot_locked_by_user = False
        slot_companions: list[str] = []
        slot_matches_room = False
        if active_slot is not None:
            slot_hour = int(active_slot["hour"])
            slot_start_minute = int(active_slot["start_minute"] or 0)
            slot_room_id = str(active_slot["room_id"]).strip() if active_slot["room_id"] else None
            slot_matches_room = slot_room_id in (None, "", room_id)
            if slot_matches_room:
                slot_id = int(active_slot["id"]) if active_slot["id"] is not None else None
                act = str(active_slot["activity"] or "").strip()
                if act:
                    slot_activity = act
                slot_detail_note = str(active_slot["detail_note"] or "").strip()
                slot_source = str(active_slot["source"] or "").strip().lower()
                slot_locked_by_user = bool(active_slot["locked_by_user"])
                slot_companions = _parse_json_str_list(active_slot["companion_with_json"])
            else:
                logger.info(
                    "Room encounter ignored stale other-room slot metadata: char=%s arrived_room=%s "
                    "slot_room=%s source=%s",
                    char_id,
                    room_id,
                    slot_room_id,
                    evt.source,
                )

        revision_reason, revision_trigger = await self._load_latest_hour_revision(
            char_id,
            local_date,
            slot_hour,
            local_minute,
            require_room_id=None if (active_slot is None or slot_matches_room) else room_id,
        )

        # 3. 0ms classification: appointment vs casual
        kind, classify_reason = self._classify_encounter(
            source=evt.source,
            room_id=room_id,
            slot_room_id=slot_room_id,
            slot_source=slot_source,
            slot_companions=slot_companions,
            slot_locked_by_user=slot_locked_by_user,
            revision_trigger=revision_trigger,
        )

        # 4. Idempotent deduplication key
        dedupe_token = evt.walk_id or f"{local_date}:{slot_hour}:{slot_start_minute}"
        dedupe_key = (char_id, room_id, dedupe_token)
        if dedupe_key in self._seen_arrival_keys:
            logger.info(
                "Room encounter skipped (duplicate_arrival): char=%s room=%s kind=%s dedupe=%s",
                char_id,
                room_id,
                kind,
                dedupe_token,
            )
            return None

        # 5. User already spoke in this room after arrival
        if await self._has_user_spoken_after(room_id, evt.arrived_at):
            logger.info(
                "Room encounter skipped (user_spoke_after_arrival): char=%s room=%s kind=%s",
                char_id,
                room_id,
                kind,
            )
            return None

        # 6. Sleep state guard (shared with schedule_service.infer_sleep_state)
        effective_sleep = await self._resolve_effective_sleep_state(
            char_id=char_id,
            room_id=room_id,
            state_row=state_row,
            active_slot=active_slot if slot_matches_room else None,
            slot_hour=slot_hour,
            slot_activity=slot_activity,
            slot_detail_note=slot_detail_note,
            now_utc=now_utc,
        )
        if effective_sleep == "asleep":
            logger.info(
                "Room encounter skipped (character_asleep): char=%s room=%s kind=%s",
                char_id,
                room_id,
                kind,
            )
            return None
        if effective_sleep == "drowsy" and kind == "casual":
            logger.info(
                "Room encounter skipped (character_drowsy_casual): char=%s room=%s",
                char_id,
                room_id,
            )
            return None

        # 6b. Anti-flash-rebound guard for user_interaction appointments:
        # Suppress redundant "just arrived" greetings when the character spoke face-to-face
        # in this exact target room moments ago (e.g. top-of-hour flash departure followed by
        # schedule_revisor pulling them right back).
        if (
            kind == "appointment"
            and evt.source == "user_interaction"
            and self.recent_in_room_speech_suppress_seconds > 0.0
        ):
            recent_speech_ts = await self._load_last_character_room_in_person_speech_ts(
                room_id, char_id
            )
            if recent_speech_ts is not None:
                elapsed_speech_s = now_ts - recent_speech_ts
                if (
                    -_CLOCK_SKEW_TOLERANCE_SECONDS
                    <= elapsed_speech_s
                    < self.recent_in_room_speech_suppress_seconds
                ):
                    logger.info(
                        "Room encounter skipped (recent_in_room_speech_user_interaction): "
                        "char=%s room=%s source=%s elapsed_s=%.1f window_s=%.1f",
                        char_id,
                        room_id,
                        evt.source,
                        elapsed_speech_s,
                        self.recent_in_room_speech_suppress_seconds,
                    )
                    return None

        # 7. Casual-only anti-spam / preference guards (never block appointments)
        last_casual_ts = 0.0
        last_spoke_ts = 0.0
        if kind == "casual":
            if not proactive_cfg["enabled"]:
                logger.info(
                    "Room encounter skipped (proactive_global_disabled): char=%s room=%s",
                    char_id,
                    room_id,
                )
                return None

            if not bool(proactive_cfg["character_enabled"].get(char_id, True)):
                logger.info(
                    "Room encounter skipped (proactive_character_disabled): char=%s room=%s",
                    char_id,
                    room_id,
                )
                return None

            if in_quiet_hours:
                logger.info(
                    "Room encounter skipped (quiet_hours %s-%s): char=%s room=%s",
                    proactive_cfg["quiet_start"],
                    proactive_cfg["quiet_end"],
                    char_id,
                    room_id,
                )
                return None

            if user_rest_silenced:
                logger.info(
                    "Room encounter skipped (user_rest_silence until=%s): char=%s room=%s",
                    silence_until_str,
                    char_id,
                    room_id,
                )
                return None

            # Single-character 30-min casual cooldown (memory + recent DB is_proactive=1 room msg)
            recent_casual_ts = await self._load_last_casual_room_ts(char_id)
            if recent_casual_ts is not None:
                last_casual_ts = recent_casual_ts
                if self.casual_cooldown_seconds > 0.0:
                    elapsed_s = now_ts - recent_casual_ts
                    if -_CLOCK_SKEW_TOLERANCE_SECONDS <= elapsed_s < self.casual_cooldown_seconds:
                        logger.info(
                            "Room encounter skipped (casual_character_cooldown): char=%s room=%s "
                            "elapsed_s=%.1f cooldown_s=%.1f",
                            char_id,
                            room_id,
                            elapsed_s,
                            self.casual_cooldown_seconds,
                        )
                        return None

            # Recent regular chat in THIS room within 15 min (is_proactive=0, visible to char)
            if self.recent_room_chat_window_seconds > 0.0:
                recent_chat_ts = await self._load_last_regular_room_chat_ts(room_id, char_id)
                if recent_chat_ts is not None:
                    elapsed_chat_s = now_ts - recent_chat_ts
                    if -_CLOCK_SKEW_TOLERANCE_SECONDS <= elapsed_chat_s < self.recent_room_chat_window_seconds:
                        logger.info(
                            "Room encounter skipped (recent_room_chat): char=%s room=%s "
                            "elapsed_s=%.1f window_s=%.1f",
                            char_id,
                            room_id,
                            elapsed_chat_s,
                            self.recent_room_chat_window_seconds,
                        )
                        return None

            # Room idle unanswered circuit breaker
            if unanswered_room_count >= self.unanswered_casual_limit:
                logger.info(
                    "Room encounter skipped (unanswered_casual_circuit_breaker): char=%s room=%s "
                    "unanswered=%d limit=%d",
                    char_id,
                    room_id,
                    unanswered_room_count,
                    self.unanswered_casual_limit,
                )
                return None

            db_spoke_ts = await self._load_last_character_in_room_spoke_ts(char_id)
            last_spoke_ts = db_spoke_ts if db_spoke_ts is not None else 0.0

        # Resolve from_room_name cleanly
        from_room_name = ""
        if evt.from_room_id:
            if evt.from_room_id in from_room_cache:
                from_room_name = from_room_cache[evt.from_room_id]
            else:
                from_info = await self._load_room_info(evt.from_room_id)
                from_room_name = (
                    self._format_room_display_name(from_info, home_place_id=home_place_id)
                    if from_info is not None
                    else ""
                )
                from_room_cache[evt.from_room_id] = from_room_name

        logger.info(
            "Room encounter candidate ready: char=%s (%s) room=%s kind=%s reason=%s source=%s",
            char_id,
            char_name,
            room_id,
            kind,
            classify_reason,
            evt.source,
        )

        ctx = EncounterTriggerContext(
            character_id=char_id,
            character_name=char_name,
            kind=kind,
            from_room_id=evt.from_room_id,
            from_room_name=from_room_name,
            to_room_id=room_id,
            to_room_name=to_room_name,
            slot_activity=slot_activity,
            slot_detail_note=slot_detail_note,
            revision_reason=revision_reason,
            source=evt.source,
            walk_id=evt.walk_id,
            slot_id=slot_id,
            arrived_at=evt.arrived_at,
        )
        return _EvaluatedCandidate(
            event=evt,
            ctx=ctx,
            dedupe_key=dedupe_key,
            last_casual_ts=last_casual_ts,
            last_spoke_ts=last_spoke_ts,
        )

    def _select_batch_winners(
        self,
        room_id: str,
        appointments: list[_EvaluatedCandidate],
        casuals: list[_EvaluatedCandidate],
    ) -> list[_EvaluatedCandidate]:
        """Select speakers for this room batch (appointments first, anti-spam caps)."""
        if appointments:
            appointments.sort(
                key=lambda c: (
                    0 if c.event.source in APPOINTMENT_ARRIVAL_SOURCES else 1,
                    c.event.arrived_at,
                    c.event.enqueue_seq,
                    c.ctx.character_id,
                )
            )
            chosen = appointments[:MAX_APPOINTMENT_PER_BATCH]
            dropped_appt = appointments[MAX_APPOINTMENT_PER_BATCH:]
            if dropped_appt:
                logger.info(
                    "Room encounter batch capped appointments to %d in room=%s; dropped=%s",
                    MAX_APPOINTMENT_PER_BATCH,
                    room_id,
                    [c.ctx.character_id for c in dropped_appt],
                )
            if casuals:
                logger.info(
                    "Room encounter batch suppressed %d casual candidate(s) because appointment(s) are present "
                    "in room=%s: casuals=%s appointments=%s",
                    len(casuals),
                    room_id,
                    [c.ctx.character_id for c in casuals],
                    [c.ctx.character_id for c in chosen],
                )
            return chosen

        if casuals:
            casuals.sort(
                key=lambda c: (
                    c.last_casual_ts,
                    c.last_spoke_ts,
                    c.event.arrived_at,
                    c.event.enqueue_seq,
                    c.ctx.character_id,
                )
            )
            chosen = casuals[:MAX_CASUAL_PER_BATCH]
            dropped_casual = casuals[MAX_CASUAL_PER_BATCH:]
            if dropped_casual:
                logger.info(
                    "Room encounter batch capped casuals to %d in room=%s; chosen=%s dropped=%s",
                    MAX_CASUAL_PER_BATCH,
                    room_id,
                    chosen[0].ctx.character_id,
                    [c.ctx.character_id for c in dropped_casual],
                )
            return chosen

        return []

    async def _load_char_briefs_for_decision(self, char_ids: list[str]) -> dict[str, str]:
        clean_ids = [cid for cid in dict.fromkeys(str(c).strip() for c in char_ids) if cid]
        if not clean_ids or not self._is_db_open():
            return {}
        placeholders = ",".join("?" for _ in clean_ids)
        try:
            rows = await self.db.fetchall(
                f"SELECT id, short_bio, persona_text FROM characters WHERE id IN ({placeholders})",
                tuple(clean_ids),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("RoomEncounterService failed loading character briefs: %s", exc)
            return {}
        out: dict[str, str] = {}
        for row in rows:
            cid = str(row["id"])
            bio = _compact_clause(row["short_bio"], 90)
            persona = _compact_clause(row["persona_text"], 110)
            if bio and persona and bio not in persona:
                out[cid] = _compact_clause(f"{bio}；{persona}", 140)
            else:
                out[cid] = bio or persona
        return out

    async def _load_recent_room_messages_for_decision(
        self,
        room_id: str,
        char_ids: list[str],
        *,
        limit: int = 4,
    ) -> list[str]:
        """Load latest non-recalled in-person messages in ``room_id`` commonly visible to ``char_ids``."""
        clean_ids = [cid for cid in dict.fromkeys(str(c).strip() for c in char_ids) if cid]
        if not clean_ids or not self._is_db_open():
            return []
        room_key = f"room:{room_id}"
        try:
            rows = await self.db.fetchall(
                f"""
                SELECT m.sender_type, m.sender_id, c.name AS sender_name,
                       m.content, m.visible_char_ids_json
                FROM timeline_messages m
                LEFT JOIN characters c ON c.id = m.sender_id
                WHERE m.room_key = ?
                  AND m.recalled_at IS NULL
                  AND m.sender_type IN ('user', 'character')
                  AND {_EXCLUDE_ABSENT_DIRECTED_M_SQL}
                ORDER BY m.seq DESC
                LIMIT 12
                """,
                (room_key,),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("RoomEncounterService failed loading recent room messages: %s", exc)
            return []

        selected_rows: list[Any] = []
        target_set = set(clean_ids)
        for row in rows:
            vis = set(_parse_json_str_list(row["visible_char_ids_json"]))
            sender_type = str(row["sender_type"] or "")
            sender_id = str(row["sender_id"] or "")
            if sender_type == "character" and sender_id:
                vis.add(sender_id)
            if not target_set.issubset(vis):
                continue
            selected_rows.append(row)
            if len(selected_rows) >= max(1, int(limit)):
                break

        lines: list[str] = []
        for row in reversed(selected_rows):
            content = _compact_clause(row["content"], 100)
            if not content:
                continue
            sender_type = str(row["sender_type"] or "")
            speaker = "对方" if sender_type == "user" else (_compact_clause(row["sender_name"] or row["sender_id"], 24) or "同伴")
            lines.append(f"- {speaker}：{content}")
        return lines

    async def _run_room_encounter_decision(
        self,
        *,
        room_id: str,
        earliest_arrived_at: float,
        state_text: str,
        questions: dict[str, dict[str, Any]],
        character_id: str | None = None,
        manifest_extra: dict[str, Any] | None = None,
    ) -> tuple[str, Mapping[str, Any] | None, str | None]:
        """Execute a cancellable decision call for room encounters with strict user-activity/leave guards.

        Returns ``(status, answers, trace_id)`` where ``status`` is ``"ok"``, ``"cancelled"``, or ``"fallback"``.
        """
        dc = self.decision_client
        if not await _has_active_decision_route(dc, "decision_default"):
            return "fallback", None, None

        if self._stopping or not self._is_db_open():
            return "cancelled", None, None
        if await self._load_user_room_id() != room_id:
            logger.info("Room encounter decision skipped before call (user_left_room): room=%s", room_id)
            return "cancelled", None, None
        if earliest_arrived_at > 0.0 and await self._has_user_spoken_after(room_id, earliest_arrived_at):
            logger.info("Room encounter decision skipped before call (user_spoke_after_arrival): room=%s", room_id)
            return "cancelled", None, None

        decide_fn = getattr(dc, "decide", None)
        if not callable(decide_fn):
            return "fallback", None, None

        cancel_event = asyncio.Event()
        bucket = self._room_decision_cancel_events.setdefault(room_id, set())
        bucket.add(cancel_event)

        manifest = {
            "source": "room_encounter_gate",
            "room_id": room_id,
            **(manifest_extra or {}),
        }
        call_kwargs: dict[str, Any] = {
            "purpose": "decision_default",
            "state": state_text,
            "questions": questions,
            "timeout_s": ENCOUNTER_DECISION_TIMEOUT_S,
            "cancel_event": cancel_event,
            "character_id": character_id,
            "task": "room_encounter_gate",
            "manifest": manifest,
        }
        filtered_kwargs = {k: v for k, v in call_kwargs.items() if _accepts_kwarg(decide_fn, k)}

        try:
            raw_res = await decide_fn(**filtered_kwargs)
        except asyncio.CancelledError:
            if self._stopping:
                raise
            if cancel_event.is_set():
                logger.info(
                    "Room encounter decision aborted by cancel_event: room=%s char=%s",
                    room_id,
                    character_id,
                )
                return "cancelled", None, None
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Room encounter decision failed (%s: %s); falling back seamlessly: room=%s char=%s",
                type(exc).__name__,
                exc,
                room_id,
                character_id,
            )
            return "fallback", None, None
        finally:
            room_bucket = self._room_decision_cancel_events.get(room_id)
            if room_bucket is not None:
                room_bucket.discard(cancel_event)
                if not room_bucket:
                    self._room_decision_cancel_events.pop(room_id, None)

        if self._stopping or cancel_event.is_set():
            logger.info(
                "Room encounter decision discarded post-call (cancelled/stopping): room=%s char=%s",
                room_id,
                character_id,
            )
            return "cancelled", None, None

        # Strictly follow latest room state & latest room messages after decision completes
        if not self._is_db_open() or await self._load_user_room_id() != room_id:
            logger.info("Room encounter decision discarded post-call (user_left_room): room=%s", room_id)
            return "cancelled", None, None
        if earliest_arrived_at > 0.0 and await self._has_user_spoken_after(room_id, earliest_arrived_at):
            logger.info("Room encounter decision discarded post-call (user_spoke_after_arrival): room=%s", room_id)
            return "cancelled", None, None

        answers, trace_id = _extract_decision_answers_and_trace(raw_res)
        if not answers:
            logger.warning(
                "Room encounter decision returned empty answers (trace_id=%s); falling back: room=%s",
                trace_id,
                room_id,
            )
            return "fallback", None, trace_id
        return "ok", answers, trace_id

    async def _evaluate_single_greet_decision(
        self,
        *,
        room_id: str,
        cand: _EvaluatedCandidate,
        local_time_text: str,
        prior_greetings: int,
    ) -> str:
        """Ask ``should_greet`` (noul >= 0.50) for a single casual or 2nd+ appointment candidate.

        Returns one of ``"allow"``, ``"skip"``, ``"cancelled"``, or ``"fallback"``.
        """
        ctx = cand.ctx
        briefs = await self._load_char_briefs_for_decision([ctx.character_id])
        recent_msgs = await self._load_recent_room_messages_for_decision(
            room_id,
            [ctx.character_id],
            limit=4,
        )
        to_label = _naturalize_prompt_room_label(ctx.to_room_id, ctx.to_room_name, fallback="当前房间")
        from_label = (
            _naturalize_prompt_room_label(ctx.from_room_id, ctx.from_room_name, fallback="")
            if ctx.from_room_name
            else ""
        )
        scene_label = "同批第2位起赴约到场" if ctx.kind == "appointment" else "日常安排路过偶遇"
        state_lines = [
            f"【房间偶遇开口门控 · {scene_label}】",
            f"本地时间：{local_time_text}",
            f"当前房间：{to_label}",
            f"进房角色：{ctx.character_name}" + (f"（从{from_label}过来）" if from_label else ""),
            f"角色人设简介：{briefs.get(ctx.character_id) or '（无）'}",
            f"角色当前安排：{_compact_clause(ctx.slot_activity, 60) or '自由活动'}",
        ]
        if ctx.slot_detail_note:
            state_lines.append(f"安排细节：{_compact_clause(ctx.slot_detail_note, 80)}")
        if ctx.kind == "appointment":
            if ctx.revision_reason:
                state_lines.append(f"赴约缘由：{_compact_clause(ctx.revision_reason, 80)}")
            state_lines.append(f"同批已先行开口打招呼的同伴数：{prior_greetings}")
        if recent_msgs:
            state_lines.append("房间最新可见对话：")
            state_lines.extend(recent_msgs)
        else:
            state_lines.append("房间最新可见对话：（近期安静，暂无对话）")

        if ctx.kind == "appointment":
            instruction = (
                "同批赴约到场中已有同伴先开口打招呼。结合房间最新对话、角色性格与赴约情境，"
                "判断这位随后到场的同伴此刻是否需要自然补一句打招呼/接话，而不是安静站在一旁避免多人同时刷屏。"
            )
        else:
            instruction = (
                "角色按日常安排刚走进房间偶然撞见用户。结合角色性格、当前手头打算、房间最新对话氛围与时间，"
                "判断此刻是否适合自然顺口打声招呼，而不是安静各忙各的、不必打扰。"
            )

        status, answers, trace_id = await self._run_room_encounter_decision(
            room_id=room_id,
            earliest_arrived_at=cand.event.arrived_at,
            state_text="\n".join(state_lines),
            questions={"should_greet": {"type": "noul", "instructions": instruction}},
            character_id=ctx.character_id,
            manifest_extra={"encounter_kind": ctx.kind, "prior_greetings": prior_greetings},
        )
        if status in ("cancelled", "fallback"):
            return status

        assert answers is not None
        greet_p = _extract_decision_unit_noul(answers.get("should_greet"))
        if greet_p is None:
            logger.warning(
                "Room encounter should_greet missing valid noul (trace_id=%s); falling back: room=%s char=%s",
                trace_id,
                room_id,
                ctx.character_id,
            )
            return "fallback"

        if greet_p < ENCOUNTER_SHOULD_GREET_THRESHOLD:
            logger.info(
                "Room encounter skipped by decision gate (should_greet=%.3f < %.2f): "
                "char=%s room=%s kind=%s prior_greetings=%d trace_id=%s",
                greet_p,
                ENCOUNTER_SHOULD_GREET_THRESHOLD,
                ctx.character_id,
                room_id,
                ctx.kind,
                prior_greetings,
                trace_id,
            )
            return "skip"

        logger.info(
            "Room encounter decision gate passed (should_greet=%.3f >= %.2f): "
            "char=%s room=%s kind=%s prior_greetings=%d trace_id=%s",
            greet_p,
            ENCOUNTER_SHOULD_GREET_THRESHOLD,
            ctx.character_id,
            room_id,
            ctx.kind,
            prior_greetings,
            trace_id,
        )
        return "allow"

    async def _select_casual_batch_with_decision(
        self,
        *,
        room_id: str,
        casuals: list[_EvaluatedCandidate],
        local_time_text: str,
    ) -> list[_EvaluatedCandidate]:
        """Select 0 or 1 casual encounter speaker using DecisionClient when active, else fallback."""
        orchestrator = self.turn_orchestrator
        if orchestrator is None or not callable(getattr(orchestrator, "run_room_encounter_turn", None)):
            return self._select_batch_winners(room_id, [], casuals)

        room_key = f"room:{room_id}"
        if self._is_room_busy(room_key):
            return self._select_batch_winners(room_id, [], casuals)

        ordered = sorted(
            casuals,
            key=lambda c: (
                c.last_casual_ts,
                c.last_spoke_ts,
                c.event.arrived_at,
                c.event.enqueue_seq,
                c.ctx.character_id,
            ),
        )

        # Single casual candidate: should_greet (noul >= 0.50)
        if len(ordered) == 1:
            cand = ordered[0]
            verdict = await self._evaluate_single_greet_decision(
                room_id=room_id,
                cand=cand,
                local_time_text=local_time_text,
                prior_greetings=0,
            )
            if verdict in ("skip", "cancelled"):
                return []
            if verdict == "allow":
                abort, abort_reason = await self.should_abort_encounter_after_wait(cand.ctx)
                if abort:
                    logger.info(
                        "Room encounter single casual aborted after decision (%s): char=%s room=%s",
                        abort_reason,
                        cand.ctx.character_id,
                        room_id,
                    )
                    return []
                return [cand]
            return self._select_batch_winners(room_id, [], ordered)

        # Multi-casual batch: single best_greeter choice (c0..c{N-1} + none)
        pool = ordered[:_ENCOUNTER_MAX_CASUAL_DECISION_CANDIDATES]
        char_ids = [c.ctx.character_id for c in pool]
        briefs = await self._load_char_briefs_for_decision(char_ids)
        recent_msgs = await self._load_recent_room_messages_for_decision(
            room_id,
            char_ids,
            limit=4,
        )
        to_label = _naturalize_prompt_room_label(
            pool[0].ctx.to_room_id,
            pool[0].ctx.to_room_name,
            fallback="当前房间",
        )
        criteria: dict[str, str] = {}
        cand_lines: list[str] = []
        for idx, cand in enumerate(pool):
            key = f"c{idx}"
            act = _compact_clause(cand.ctx.slot_activity, 48) or "自由活动"
            bio = briefs.get(cand.ctx.character_id) or ""
            criteria[key] = f"由 {cand.ctx.character_name} 自然顺口打一声招呼（当前打算：{act}）"
            line = f"[{key}] {cand.ctx.character_name} | 打算：{act}"
            if cand.ctx.slot_detail_note:
                line += f"（{_compact_clause(cand.ctx.slot_detail_note, 50)}）"
            if bio:
                line += f" | 人设：{bio}"
            cand_lines.append(line)
        criteria["none"] = "此刻大家各自安静忙自己的，都不必开口打招呼"

        state_lines = [
            "【房间多人偶遇选人门控】",
            f"本地时间：{local_time_text}",
            f"当前房间：{to_label}",
            f"同批刚走进房间的居民共 {len(pool)} 位：",
            *cand_lines,
        ]
        if recent_msgs:
            state_lines.append("房间最新共同可见对话：")
            state_lines.extend(recent_msgs)
        else:
            state_lines.append("房间最新共同可见对话：（近期安静，暂无对话）")

        earliest_arrived = min((c.event.arrived_at for c in pool if c.event.arrived_at > 0.0), default=0.0)
        status, answers, trace_id = await self._run_room_encounter_decision(
            room_id=room_id,
            earliest_arrived_at=earliest_arrived,
            state_text="\n".join(state_lines),
            questions={
                "best_greeter": {
                    "type": "choice",
                    "instructions": (
                        "多位居民几乎同时按日常安排走进同一房间撞见用户。"
                        "选出唯一一位最自然、最适合顺口打一声招呼的居民（c0..cN-1）；"
                        "若此刻氛围更适合安静各忙各的、不必打扰，请选择 none。"
                    ),
                    "criteria": criteria,
                }
            },
            character_id=None,
            manifest_extra={"encounter_kind": "casual_batch", "candidate_count": len(pool)},
        )
        if status == "cancelled":
            return []
        if status == "fallback":
            return self._select_batch_winners(room_id, [], ordered)

        assert answers is not None
        picked_key = _extract_decision_choice(answers.get("best_greeter"), set(criteria.keys()))
        if picked_key is None:
            logger.warning(
                "Room encounter best_greeter missing valid choice (trace_id=%s); falling back: room=%s",
                trace_id,
                room_id,
            )
            return self._select_batch_winners(room_id, [], ordered)

        if picked_key == "none":
            logger.info(
                "Room encounter multi-casual batch skipped by decision gate (best_greeter=none): "
                "room=%s candidates=%s trace_id=%s",
                room_id,
                char_ids,
                trace_id,
            )
            return []

        if not picked_key.startswith("c") or not picked_key[1:].isdigit():
            return self._select_batch_winners(room_id, [], ordered)

        winner_idx = int(picked_key[1:])
        if not (0 <= winner_idx < len(pool)):
            return self._select_batch_winners(room_id, [], ordered)

        winner = pool[winner_idx]
        abort, abort_reason = await self.should_abort_encounter_after_wait(winner.ctx)
        if abort:
            logger.info(
                "Room encounter multi-casual winner aborted after decision (%s): char=%s room=%s",
                abort_reason,
                winner.ctx.character_id,
                room_id,
            )
            return []

        logger.info(
            "Room encounter multi-casual decision selected %s (%s) in room=%s (trace_id=%s)",
            picked_key,
            winner.ctx.character_id,
            room_id,
            trace_id,
        )
        return [winner]

    async def _dispatch_selected_candidates(
        self,
        room_id: str,
        selected: list[_EvaluatedCandidate],
        *,
        local_time_text: str = "",
    ) -> list[str]:
        orchestrator = self.turn_orchestrator
        run_fn = getattr(orchestrator, "run_room_encounter_turn", None) if orchestrator is not None else None
        if not callable(run_fn):
            logger.warning(
                "Room encounter skipped (turn_orchestrator_unavailable): room=%s candidates=%s",
                room_id,
                [c.ctx.character_id for c in selected],
            )
            return []

        accepts_wait = _accepts_kwarg(run_fn, "wait_if_busy_sec")
        accepts_pre_check = _accepts_kwarg(run_fn, "pre_run_check")
        room_key = f"room:{room_id}"
        triggered_ids: list[str] = []
        spoken_in_batch = 0
        total = len(selected)

        for idx, cand in enumerate(selected):
            ctx = cand.ctx
            ctx.batch_index = idx
            ctx.batch_total = total
            ctx.prior_greetings_count = spoken_in_batch

            # Re-verify volatile state before launching subsequent serial speakers
            if idx > 0:
                abort, abort_reason = await self.should_abort_encounter_after_wait(ctx)
                if abort:
                    logger.info(
                        "Room encounter serial speaker skipped (%s): char=%s room=%s batch_idx=%d spoken_in_batch=%d",
                        abort_reason,
                        ctx.character_id,
                        room_id,
                        idx,
                        spoken_in_batch,
                    )
                    continue

            if ctx.kind == "casual" and self._is_room_busy(room_key):
                logger.info(
                    "Room encounter skipped (room_busy for casual): char=%s room=%s",
                    ctx.character_id,
                    room_id,
                )
                continue

            # First appointment speaker (spoken_in_batch == 0) stays strictly 0ms pass-through.
            # 2nd+ appointment companion (spoken_in_batch > 0) checks should_greet before invoking chat_main.
            if ctx.kind == "appointment" and spoken_in_batch > 0:
                greet_verdict = await self._evaluate_single_greet_decision(
                    room_id=room_id,
                    cand=cand,
                    local_time_text=local_time_text,
                    prior_greetings=spoken_in_batch,
                )
                if greet_verdict == "cancelled":
                    break
                if greet_verdict == "skip":
                    continue
                if greet_verdict == "allow":
                    abort_post, abort_post_reason = await self.should_abort_encounter_after_wait(ctx)
                    if abort_post:
                        logger.info(
                            "Room encounter 2nd+ appointment aborted after decision (%s): char=%s room=%s",
                            abort_post_reason,
                            ctx.character_id,
                            room_id,
                        )
                        continue

            call_kwargs: dict[str, Any] = {}
            if accepts_wait:
                call_kwargs["wait_if_busy_sec"] = (
                    self.appointment_wait_if_busy_seconds if ctx.kind == "appointment" else 0.0
                )
            if accepts_pre_check:
                async def _pre_check(_ctx: EncounterTriggerContext = ctx) -> tuple[bool, str]:
                    return await self.should_abort_encounter_after_wait(_ctx)

                call_kwargs["pre_run_check"] = _pre_check

            try:
                raw_res = run_fn(ctx, **call_kwargs)
                result = await raw_res if inspect.isawaitable(raw_res) else raw_res
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "Room encounter turn execution failed: char=%s room=%s kind=%s err=%r",
                    ctx.character_id,
                    room_id,
                    ctx.kind,
                    exc,
                )
                continue

            if not _turn_result_spoke(result):
                logger.info(
                    "Room encounter completed without speaking: char=%s room=%s kind=%s result=%r",
                    ctx.character_id,
                    room_id,
                    ctx.kind,
                    result,
                )
                continue

            spoken_in_batch += 1
            done_ts = self._now_ts()
            self._mark_arrival_seen(cand.dedupe_key, done_ts)
            if ctx.kind == "casual":
                self._last_casual_triggered_at_by_char[ctx.character_id] = done_ts
                self._last_casual_triggered_at_by_room[room_id] = done_ts
                self._unanswered_casual_count_by_room[room_id] = (
                    self._unanswered_casual_count_by_room.get(room_id, 0) + 1
                )
            triggered_ids.append(ctx.character_id)
            logger.info(
                "Room encounter triggered successfully: char=%s room=%s kind=%s source=%s spoken_in_batch=%d",
                ctx.character_id,
                room_id,
                ctx.kind,
                ctx.source,
                spoken_in_batch,
            )

        return triggered_ids

    # ------------------------------------------------------------------
    # Classification, Deduplication & DB Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_encounter(
        *,
        source: str,
        room_id: str,
        slot_room_id: str | None,
        slot_source: str,
        slot_companions: list[str],
        slot_locked_by_user: bool,
        revision_trigger: str,
    ) -> tuple[EncounterKind, str]:
        if source in APPOINTMENT_ARRIVAL_SOURCES:
            return "appointment", f"source:{source}"

        slot_matches_room = slot_room_id in (None, "", room_id)
        if slot_matches_room:
            if any(str(c).strip().lower() == "user" for c in slot_companions):
                return "appointment", "slot_companion_user"
            if slot_source == "user_interaction":
                return "appointment", "slot_source_user_interaction"
            if slot_locked_by_user and revision_trigger in _APPOINTMENT_REVISION_TRIGGERS:
                return "appointment", f"slot_locked_revision:{revision_trigger}"

        return "casual", f"routine:{source or 'schedule'}"

    @staticmethod
    def _dedupe_batch_by_character(
        events: list[_NormalizedArrivalEvent],
    ) -> list[_NormalizedArrivalEvent]:
        best_by_char: dict[str, _NormalizedArrivalEvent] = {}
        order: list[str] = []

        def _rank(evt: _NormalizedArrivalEvent) -> tuple[int, float, int]:
            return (
                1 if evt.source in APPOINTMENT_ARRIVAL_SOURCES else 0,
                evt.arrived_at,
                evt.enqueue_seq,
            )

        for evt in events:
            prev = best_by_char.get(evt.character_id)
            if prev is None:
                best_by_char[evt.character_id] = evt
                order.append(evt.character_id)
            elif _rank(evt) >= _rank(prev):
                best_by_char[evt.character_id] = evt

        return [best_by_char[cid] for cid in order]

    def _normalize_arrival_event(self, event: Any) -> _NormalizedArrivalEvent | None:
        if event is None:
            return None

        def _get(name: str, default: Any = None) -> Any:
            if isinstance(event, dict):
                return event.get(name, default)
            return getattr(event, name, default)

        char_id = str(_get("character_id", "") or "").strip()
        to_room_id = str(_get("to_room_id", "") or "").strip()
        raw_from = _get("from_room_id", None)
        from_room_id = str(raw_from).strip() if raw_from is not None and str(raw_from).strip() else None
        source = str(_get("source", "") or "").strip().lower()
        raw_walk = _get("walk_id", None)
        walk_id = str(raw_walk).strip() if raw_walk is not None and str(raw_walk).strip() else None
        early_arrival = bool(_get("early_arrival", False))
        arrived_at = self._coerce_epoch_ts(_get("arrived_at", None))

        if not char_id:
            return None

        self._enqueue_seq += 1
        return _NormalizedArrivalEvent(
            character_id=char_id,
            from_room_id=from_room_id,
            to_room_id=to_room_id,
            source=source,
            walk_id=walk_id,
            early_arrival=early_arrival,
            arrived_at=arrived_at,
            enqueue_seq=self._enqueue_seq,
        )

    def _coerce_epoch_ts(self, raw: Any) -> float:
        if isinstance(raw, datetime):
            dt = raw.astimezone(timezone.utc) if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            val = float(raw)
            if math.isfinite(val) and val >= _MIN_VALID_EPOCH_TS:
                return val
            if math.isfinite(val) and val > 0.0:
                logger.warning(
                    "RoomEncounterService received non-epoch timestamp=%r; normalizing to current UTC epoch",
                    raw,
                )
        return self._now_ts()

    def _cancel_orchestrator_room_encounters(self, room_id: str, *, reason: str = "user_left_room") -> int:
        orch = self.turn_orchestrator
        if orch is None:
            return 0
        room_key = f"room:{room_id}"
        cancel_fn = getattr(orch, "cancel_room_encounters", None)
        if not callable(cancel_fn):
            cancel_fn = getattr(orch, "_cancel_room_encounters", None)
        if not callable(cancel_fn):
            return 0
        try:
            if _accepts_kwarg(cancel_fn, "reason"):
                return int(cancel_fn(room_key, reason=reason) or 0)
            return int(cancel_fn(room_key) or 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "turn_orchestrator.cancel_room_encounters(%s) failed: %r",
                room_key,
                exc,
            )
            return 0

    def _is_room_busy(self, room_key: str) -> bool:
        orch = self.turn_orchestrator
        if orch is None:
            return False
        is_busy_fn = getattr(orch, "is_room_busy", None)
        if callable(is_busy_fn):
            try:
                return bool(is_busy_fn(room_key))
            except Exception as exc:  # noqa: BLE001
                logger.warning("turn_orchestrator.is_room_busy(%s) failed: %r", room_key, exc)
        get_lock_fn = getattr(orch, "_get_room_lock", None)
        if callable(get_lock_fn):
            try:
                lock = get_lock_fn(room_key)
                if lock is not None and callable(getattr(lock, "locked", None)):
                    return bool(lock.locked())
            except Exception as exc:  # noqa: BLE001
                logger.warning("turn_orchestrator._get_room_lock(%s) failed: %r", room_key, exc)
        room_locks = getattr(orch, "_room_locks", None)
        if isinstance(room_locks, dict):
            lock = room_locks.get(room_key)
            if lock is not None and callable(getattr(lock, "locked", None)):
                return bool(lock.locked())
        return False

    def _mark_arrival_seen(self, key: tuple[str, str, str], now_ts: float) -> None:
        self._seen_arrival_keys[key] = now_ts
        self._prune_seen_arrival_keys(now_ts)

    def _prune_seen_arrival_keys(self, now_ts: float) -> None:
        cutoff = now_ts - _DEDUPE_RETENTION_SECONDS
        expired = [k for k, ts in self._seen_arrival_keys.items() if ts < cutoff]
        for k in expired:
            self._seen_arrival_keys.pop(k, None)
        if len(self._seen_arrival_keys) > _DEDUPE_MAX_ENTRIES:
            overflow = len(self._seen_arrival_keys) - _DEDUPE_MAX_ENTRIES
            oldest = sorted(self._seen_arrival_keys.items(), key=lambda kv: kv[1])[:overflow]
            for k, _ in oldest:
                self._seen_arrival_keys.pop(k, None)

    async def _load_user_room_id(self) -> str | None:
        raw = await self.db.get_config("user_room_id", None)
        if isinstance(raw, str):
            cleaned = raw.strip()
            return cleaned or None
        return None

    async def _resolve_timezone_name(self) -> str:
        raw_tz = await self.db.get_config("system_timezone", None)
        if isinstance(raw_tz, str) and raw_tz.strip():
            return raw_tz.strip()
        if self.schedule_service is not None:
            get_tz = getattr(self.schedule_service, "_get_timezone", None)
            if callable(get_tz):
                try:
                    tz = get_tz()
                    if inspect.isawaitable(tz):
                        tz = await tz
                    key = getattr(tz, "key", None)
                    if isinstance(key, str) and key.strip():
                        return key.strip()
                except Exception:  # noqa: BLE001
                    pass
        return "Asia/Shanghai"

    async def _load_room_info(self, room_id: str) -> dict[str, Any] | None:
        row = await self.db.fetchone(
            """
            SELECT r.id AS room_id, r.name AS room_name, r.place_id, r.room_role,
                   r.enabled AS room_enabled,
                   tp.name AS place_name, tp.enabled AS place_enabled, tp.world_id
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE r.id = ?
            """,
            (room_id,),
        )
        if row is None:
            return None
        return {
            "room_id": str(row["room_id"]),
            "room_name": str(row["room_name"] or "").strip(),
            "place_id": str(row["place_id"] or "").strip(),
            "room_role": str(row["room_role"] or "general").strip().lower(),
            "room_enabled": bool(row["room_enabled"]),
            "place_name": str(row["place_name"] or "").strip(),
            "place_enabled": bool(row["place_enabled"]),
            "world_id": str(row["world_id"] or "").strip(),
        }

    @staticmethod
    def _format_room_display_name(
        room_info: dict[str, Any],
        *,
        home_place_id: str | None = None,
    ) -> str:
        place_id = room_info.get("place_id") or ""
        place_name = room_info.get("place_name") or ""
        room_name = room_info.get("room_name") or ""
        is_home = bool(
            (home_place_id and place_id == home_place_id)
            or (home_place_id is None and (place_id == "home" or place_name == "主角的家"))
        )
        if is_home:
            return room_name or place_name or str(room_info.get("room_id") or "")
        if place_name and room_name:
            if place_name in room_name:
                return room_name
            return f"{place_name}·{room_name}"
        return room_name or place_name or str(room_info.get("room_id") or "")

    @staticmethod
    def _after_json_targets_room(raw_after: Any, target_room_id: str) -> bool:
        if not target_room_id or not raw_after:
            return False
        parsed = raw_after
        if isinstance(raw_after, str):
            try:
                parsed = json.loads(raw_after)
            except (TypeError, ValueError):
                return False
        if isinstance(parsed, dict):
            if str(parsed.get("room_id") or "").strip() == target_room_id:
                return True
            segs = parsed.get("segments")
            if isinstance(segs, list):
                return any(
                    isinstance(seg, dict) and str(seg.get("room_id") or "").strip() == target_room_id
                    for seg in segs
                )
        if isinstance(parsed, list):
            return any(
                isinstance(item, dict) and str(item.get("room_id") or "").strip() == target_room_id
                for item in parsed
            )
        return False

    async def _load_latest_hour_revision(
        self,
        character_id: str,
        local_date: str,
        hour: int,
        minute: int,
        *,
        require_room_id: str | None = None,
    ) -> tuple[str, str]:
        rows = await self.db.fetchall(
            """
            SELECT reason, trigger_type, start_minute, duration_minutes, after_json
            FROM schedule_revisions
            WHERE character_id = ? AND local_date = ? AND hour = ?
            ORDER BY id DESC
            LIMIT 8
            """,
            (character_id, local_date, int(hour)),
        )
        if not rows:
            return "", ""
        filtered = rows
        if require_room_id:
            filtered = [r for r in rows if self._after_json_targets_room(r["after_json"], require_room_id)]
            if not filtered:
                return "", ""
        clamped_min = max(0, min(59, int(minute)))
        chosen = filtered[0]
        for row in filtered:
            sm = int(row["start_minute"] or 0)
            dm = int(row["duration_minutes"] or 60)
            if sm <= clamped_min < sm + dm:
                chosen = row
                break
        return (
            str(chosen["reason"] or "").strip(),
            str(chosen["trigger_type"] or "").strip().lower(),
        )

    async def _load_proactive_switches(self) -> dict[str, Any]:
        raw = await self.db.get_config(PROACTIVE_CONFIG_KEY, {})
        cfg = raw if isinstance(raw, dict) else {}
        raw_char_map = cfg.get("character_enabled")
        char_enabled: dict[str, bool] = {}
        if isinstance(raw_char_map, dict):
            char_enabled = {str(k): parse_bool_config(v, default=True) for k, v in raw_char_map.items()}
        return {
            "enabled": parse_bool_config(cfg.get("enabled"), default=bool(DEFAULT_PROACTIVE_CONFIG["enabled"])),
            "quiet_start": str(cfg.get("quiet_start") or DEFAULT_PROACTIVE_CONFIG["quiet_start"]),
            "quiet_end": str(cfg.get("quiet_end") or DEFAULT_PROACTIVE_CONFIG["quiet_end"]),
            "character_enabled": char_enabled,
        }

    async def _is_user_rest_silenced(self, now_utc: datetime) -> tuple[bool, str | None]:
        raw = await self.db.get_config(USER_REST_SILENCE_KEY, None)
        until_str: str | None = None
        if isinstance(raw, dict):
            val = raw.get("until")
            if isinstance(val, str) and val.strip():
                until_str = val.strip()
        elif isinstance(raw, str) and raw.strip():
            until_str = raw.strip()
        until_dt = _parse_iso_utc(until_str)
        if until_dt is not None and now_utc < until_dt:
            return True, until_str
        return False, None

    async def _resolve_effective_sleep_state(
        self,
        *,
        char_id: str,
        room_id: str,
        state_row: Any | None,
        active_slot: Any | None,
        slot_hour: int,
        slot_activity: str,
        slot_detail_note: str,
        now_utc: datetime,
    ) -> str:
        state_sleep = (
            str(state_row["sleep_state"] or "awake").strip().lower()
            if state_row is not None
            else "awake"
        )
        slot_sleep = (
            infer_sleep_state(slot_hour, slot_activity, slot_detail_note)
            if active_slot is not None
            else "awake"
        )
        if state_sleep == "asleep":
            return "asleep"

        if slot_sleep in ("asleep", "drowsy"):
            held, hold_reason = await has_active_wake_or_hot_chat_hold(
                self.db,
                char_id,
                room_id=room_id,
                reference_utc=now_utc,
            )
            if held:
                logger.info(
                    "Room encounter bypassed slot sleep (%s) due to active %s: char=%s room=%s state_sleep=%s",
                    slot_sleep,
                    hold_reason,
                    char_id,
                    room_id,
                    state_sleep,
                )
                return state_sleep if state_sleep in ("awake", "drowsy", "asleep") else "awake"

        if slot_sleep == "asleep":
            return "asleep"
        if state_sleep == "drowsy" or slot_sleep == "drowsy":
            return "drowsy"
        return "awake"

    async def _has_user_spoken_after(self, room_id: str, arrived_at: float) -> bool:
        mem_ts = self._last_user_msg_at_by_room.get(room_id)
        if mem_ts is not None and mem_ts >= arrived_at:
            return True

        room_key = f"room:{room_id}"
        row = await self.db.fetchone(
            """
            SELECT created_at
            FROM timeline_messages
            WHERE room_key = ?
              AND sender_type = 'user'
              AND recalled_at IS NULL
            ORDER BY seq DESC
            LIMIT 1
            """,
            (room_key,),
        )
        if row is None:
            return False
        msg_dt = _parse_iso_utc(row["created_at"])
        return bool(msg_dt is not None and msg_dt.timestamp() >= arrived_at)

    async def _load_last_casual_room_ts(self, character_id: str) -> float | None:
        candidates: list[float] = []
        mem_ts = self._last_casual_triggered_at_by_char.get(character_id)
        if mem_ts is not None:
            candidates.append(mem_ts)

        row = await self.db.fetchone(
            """
            SELECT created_at, metadata_json
            FROM timeline_messages
            WHERE channel = 'in_person'
              AND sender_type = 'character'
              AND sender_id = ?
              AND is_proactive = 1
              AND recalled_at IS NULL
              AND metadata_json IS NOT NULL
              AND json_valid(metadata_json)
              AND json_extract(metadata_json, '$.encounter.kind') = 'casual'
            ORDER BY seq DESC
            LIMIT 1
            """,
            (character_id,),
        )
        if row is not None and _is_casual_encounter_metadata(row["metadata_json"]):
            dt = _parse_iso_utc(row["created_at"])
            if dt is not None:
                candidates.append(dt.timestamp())

        return max(candidates) if candidates else None

    async def _load_last_regular_room_chat_ts(self, room_id: str, character_id: str) -> float | None:
        room_key = f"room:{room_id}"
        row = await self.db.fetchone(
            f"""
            SELECT MAX(created_at) AS latest_at
            FROM timeline_messages
            WHERE room_key = ?
              AND recalled_at IS NULL
              AND is_proactive = 0
              AND sender_type IN ('user', 'character')
              AND {_EXCLUDE_ABSENT_DIRECTED_SQL}
              AND (
                (sender_type = 'character' AND sender_id = ?)
                OR EXISTS (
                  SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json)
                  WHERE value = ?
                )
              )
            """,
            (room_key, character_id, character_id),
        )
        if row is None or not row["latest_at"]:
            return None
        dt = _parse_iso_utc(row["latest_at"])
        return dt.timestamp() if dt is not None else None

    async def _load_last_character_room_in_person_speech_ts(
        self,
        room_id: str,
        character_id: str,
    ) -> float | None:
        room_key = f"room:{room_id}"
        row = await self.db.fetchone(
            f"""
            SELECT created_at
            FROM timeline_messages
            WHERE channel = 'in_person'
              AND room_key = ?
              AND sender_type = 'character'
              AND sender_id = ?
              AND recalled_at IS NULL
              AND {_EXCLUDE_ABSENT_DIRECTED_SQL}
            ORDER BY seq DESC
            LIMIT 1
            """,
            (room_key, character_id),
        )
        if row is None:
            return None
        dt = _parse_iso_utc(row["created_at"])
        return dt.timestamp() if dt is not None else None

    async def _load_last_character_in_room_spoke_ts(self, character_id: str) -> float | None:
        row = await self.db.fetchone(
            f"""
            SELECT created_at
            FROM timeline_messages
            WHERE channel = 'in_person'
              AND sender_type = 'character'
              AND sender_id = ?
              AND recalled_at IS NULL
              AND {_EXCLUDE_ABSENT_DIRECTED_SQL}
            ORDER BY seq DESC
            LIMIT 1
            """,
            (character_id,),
        )
        if row is None:
            return None
        dt = _parse_iso_utc(row["created_at"])
        return dt.timestamp() if dt is not None else None

    async def _count_unanswered_room_proactive(self, room_id: str, now_ts: float) -> int:
        room_key = f"room:{room_id}"
        floor_candidates: list[float] = []

        mem_reset = self._unanswered_reset_at_by_room.get(room_id)
        if mem_reset is not None:
            floor_candidates.append(mem_reset)

        mem_user = self._last_user_msg_at_by_room.get(room_id)
        if mem_user is not None:
            floor_candidates.append(mem_user)

        user_row = await self.db.fetchone(
            """
            SELECT created_at
            FROM timeline_messages
            WHERE room_key = ?
              AND sender_type = 'user'
              AND recalled_at IS NULL
            ORDER BY seq DESC
            LIMIT 1
            """,
            (room_key,),
        )
        db_user_ts: float | None = None
        if user_row is not None:
            user_dt = _parse_iso_utc(user_row["created_at"])
            if user_dt is not None:
                db_user_ts = user_dt.timestamp()
                floor_candidates.append(db_user_ts)

        floor_ts = max(floor_candidates) if floor_candidates else None

        proactive_rows = await self.db.fetchall(
            """
            SELECT created_at, metadata_json
            FROM timeline_messages
            WHERE room_key = ?
              AND sender_type = 'character'
              AND is_proactive = 1
              AND recalled_at IS NULL
              AND metadata_json IS NOT NULL
              AND json_valid(metadata_json)
              AND json_extract(metadata_json, '$.encounter.kind') = 'casual'
            ORDER BY seq DESC
            LIMIT 50
            """,
            (room_key,),
        )
        db_unanswered = 0
        for row in proactive_rows:
            if not _is_casual_encounter_metadata(row["metadata_json"]):
                continue
            dt = _parse_iso_utc(row["created_at"])
            if dt is None:
                continue
            msg_ts = dt.timestamp()
            if msg_ts > now_ts + _CLOCK_SKEW_TOLERANCE_SECONDS:
                continue
            if floor_ts is None or msg_ts > floor_ts:
                db_unanswered += 1

        mem_unanswered = self._unanswered_casual_count_by_room.get(room_id, 0)
        last_room_casual_ts = self._last_casual_triggered_at_by_room.get(room_id)
        if db_user_ts is not None and last_room_casual_ts is not None and db_user_ts > last_room_casual_ts:
            self._unanswered_casual_count_by_room[room_id] = 0
            mem_unanswered = 0
        return max(db_unanswered, mem_unanswered)
