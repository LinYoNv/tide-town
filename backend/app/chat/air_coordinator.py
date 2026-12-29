"""Multi-character 'air reading' (读空气) coordinator: room lock, shared blackboard,
5-level wake-up funnel, dual-route concurrent decision-model race, sequential handoff,
and controlled bot-to-bot followup chain with [SILENT] anti-loop protection.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Iterable, Sequence
from zoneinfo import ZoneInfo

from app.chat.timeline_service import TimelineService
from app.chat.window_summary import (
    check_message_world_ownership,
    extract_directed_scene_ids,
    extract_room_ids_from_message,
    is_ordinary_shared_phone_message,
    load_directed_scene_world_map,
    load_room_world_map,
    load_world_created_at,
)
from app.config import AppError, Settings
from app.db.database import Database
from app.db.migrations import BUILTIN_TIDE_TOWN_WORLD_ID
from app.llm.decision_client import (
    DECISION_PROTOCOLS,
    _redact_diagnostic_text,
    infer_decision_protocol_for_model,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configurable defaults & hard safety bounds
# ---------------------------------------------------------------------------

DEFAULT_GROUP_WAKE_WORDS: tuple[str, ...] = (
    "你们俩",
    "你俩",
    "姐妹俩",
    "大家伙",
    "大家",
    "她俩",
    "都在吗",
    "两个人",
    "你们两个",
    # 3+ 人通用集合表达（避免过宽泛词误触日常独白）
    "人齐",
    "全员",
    "各位",
    "大伙",
    "你们仨",
    "你们几个",
    "咱们仨",
    "咱们几个",
    "咱们四个",
    "我们四个",
    "所有人",
)

DEFAULT_JUDGE_TIMEOUT_S: float = 6.0
DEFAULT_ACTIVE_WINDOW_S: float = 240.0
DEFAULT_BLACKBOARD_LIMIT: int = 8
DEFAULT_MAX_BOT_CHAIN: int = 2
MAX_BOT_CHAIN_HARD_LIMIT: int = 4
DEFAULT_ALLOW_BANTER: bool = True
DEFAULT_FOLLOWUP_MODE: str = "judge"
VALID_FOLLOWUP_MODES: frozenset[str] = frozenset({"judge", "rule"})
DEFAULT_FOLLOWUP_JUDGE_TIMEOUT_S: float = 6.0
DEFAULT_FOLLOWUP_BLACKBOARD_LIMIT: int = 6
FOLLOWUP_TRAIT_MAX_CHARS: int = 36
VALID_FOLLOWUP_STYLES: frozenset[str] = frozenset({"banter", "add_on", "answer", "stop"})
SHORT_BIO_MAX_CHARS: int = 120
SILENT_TOKEN: str = "[SILENT]"

DEFAULT_INITIAL_SECONDARY_NOUL_THRESHOLD: float = 0.62
DEFAULT_INITIAL_SECONDARY_CHOICE_PROB_THRESHOLD: float = 0.20
DEFAULT_INITIAL_FOLLOWUP_NOUL_THRESHOLD: float = 0.55
DEFAULT_INITIAL_FOLLOWUP_SKIP_THRESHOLD: float = 0.25
DEFAULT_ADDRESS_ALL_NOUL_THRESHOLD: float = 0.72
DEFAULT_INITIAL_MAX_TARGETS: int = 2
DEFAULT_JUDGE_HEDGE_DELAY_S: float = 0.9
DEFAULT_FOLLOWUP_SHOULD_THRESHOLD: float = 0.52
DEFAULT_FOLLOWUP_CHOICE_OVERRIDE_THRESHOLD: float = 0.68
INITIAL_SILENT_OPTION_KEY: str = "SILENT"
DEFAULT_SILENT_PROB_THRESHOLD_AMBIENT: float = 0.50
DEFAULT_SILENT_PROB_THRESHOLD_NORMAL: float = 0.80
FOLLOWUP_STOP_OPTION_KEY: str = "STOP"
FOLLOWUP_ACTION_QUESTION_KEY: str = "followup_action"
_DECISION_DEFAULT_PURPOSE: str = "decision_default"
_TV_COMPANION_TRIGGER_MARKER: str = "[电视伴看]"
_QUESTION_MARK_CHARS: tuple[str, str] = ("?", "？")

_JUDGE_PURPOSES: tuple[str, str] = ("air_judge_a", "air_judge_b")
_FOLLOWUP_JUDGE_PURPOSES: tuple[str, str] = ("air_judge_b", "air_judge_a")
_AT_PREFIX_CHARS: frozenset[str] = frozenset({"@", "＠"})
_DECISION_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_ERROR_CODE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_error_code(raw_code: Any, fallback: str = "UNKNOWN") -> str:
    """Normalize an error code or exception class name to a safe ASCII identifier."""
    cleaned = _SAFE_ERROR_CODE_RE.sub("_", str(raw_code or "").strip()).strip("_")
    return cleaned[:64] if cleaned else fallback


def _format_judge_error_reason(code: str, trace_id: str | None = None) -> str:
    """Build a stable, user-safe failure reason containing only error code and optional trace ID."""
    safe_code = _safe_error_code(code)
    if trace_id:
        safe_tid = _SAFE_ERROR_CODE_RE.sub("_", str(trace_id).strip()).strip("_")[:64]
        if safe_tid:
            return f"judge_error(code={safe_code},trace={safe_tid})"
    return f"judge_error(code={safe_code})"


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CharacterProfile:
    """Normalized character metadata used by the wake-up funnel and judge."""

    id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    short_bio: str = ""
    sort_order: int = 0
    last_spoke_at: str | None = None
    presence_status: str = "旁听"  # "在场" (spoke within 240s) or "旁听"

    def trigger_terms(self) -> list[str]:
        """Return deduplicated non-empty trigger terms (name + aliases)."""
        seen: set[str] = set()
        terms: list[str] = []
        for raw in (self.name, *self.aliases):
            cleaned = str(raw).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                terms.append(cleaned)
        return terms

    def to_participant_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "short_bio": truncate_short_bio(self.short_bio),
            "sort_order": self.sort_order,
            "last_spoke_at": self.last_spoke_at,
            "presence_status": self.presence_status,
        }


@dataclass(slots=True)
class AirDecision:
    """Result of the 5-level speaker selection funnel."""

    targets: list[str]
    followup: bool = False
    level: str = ""
    reason: str = ""
    judge_trace_ids: list[str] = field(default_factory=list)
    fallback_used: bool = False
    followup_noul: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "targets": list(self.targets),
            "followup": self.followup,
            "level": self.level,
            "reason": self.reason,
            "judge_trace_ids": list(self.judge_trace_ids),
            "fallback_used": self.fallback_used,
            "followup_noul": self.followup_noul,
        }


@dataclass(slots=True)
class FollowupDecision:
    """Structured followup speaker decision (extensible for future decision engines)."""

    next_char_id: str | None
    style: str = "stop"  # "banter" | "add_on" | "answer" | "stop"
    reason: str = ""
    path: str = ""
    latency_ms: int = 0
    trace_id: str | None = None
    purpose: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_char_id": self.next_char_id,
            "style": self.style,
            "reason": self.reason,
            "path": self.path,
            "latency_ms": self.latency_ms,
            "trace_id": self.trace_id,
            "purpose": self.purpose,
        }


@dataclass(slots=True)
class SharedBlackboard:
    """Co-visible recent messages & participant presence snapshot for a room."""

    room_key: str
    visible_char_ids: list[str]
    entries: list[dict[str, Any]] = field(default_factory=list)
    participants: list[dict[str, Any]] = field(default_factory=list)
    formatted_text: str = ""
    latest_seq: int = 0
    world_id: str = ""
    world_created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "room_key": self.room_key,
            "visible_char_ids": list(self.visible_char_ids),
            "entries": list(self.entries),
            "participants": list(self.participants),
            "formatted_text": self.formatted_text,
            "latest_seq": self.latest_seq,
            "world_id": self.world_id,
            "world_created_at": self.world_created_at,
        }


@dataclass(slots=True)
class SpeakerTurnOutcome:
    """Outcome of a single character speaking turn inside a multi-character round."""

    character_id: str
    is_followup: bool
    content: str
    silent: bool = False
    message: dict[str, Any] | None = None
    raw_result: Any = None


@dataclass(slots=True)
class MultiTurnResult:
    """Complete result of a serialized multi-character turn."""

    room_key: str
    decision: AirDecision
    outcomes: list[SpeakerTurnOutcome] = field(default_factory=list)
    bot_chain_count: int = 0
    blackboard_latest_seq: int = 0

    @property
    def spoken_character_ids(self) -> list[str]:
        return [item.character_id for item in self.outcomes if not item.silent]

    @property
    def visible_replies(self) -> list[SpeakerTurnOutcome]:
        return [item for item in self.outcomes if not item.silent]


# ---------------------------------------------------------------------------
# Pure helper functions (0ms, deterministic, unit-testable)
# ---------------------------------------------------------------------------


def is_silent_reply(text: str | None) -> bool:
    """Accurately detect the [SILENT] token (ignoring leading/trailing whitespace)."""
    return isinstance(text, str) and text.strip() == SILENT_TOKEN


def clamp_max_bot_chain(max_bot_chain: int | None) -> int:
    """Clamp max_bot_chain strictly into [0, MAX_BOT_CHAIN_HARD_LIMIT (4)]."""
    if max_bot_chain is None or isinstance(max_bot_chain, bool):
        return DEFAULT_MAX_BOT_CHAIN
    try:
        value = int(max_bot_chain)
    except (TypeError, ValueError):
        return DEFAULT_MAX_BOT_CHAIN
    return max(0, min(value, MAX_BOT_CHAIN_HARD_LIMIT))


def normalize_allow_banter(raw: Any, default: bool = DEFAULT_ALLOW_BANTER) -> bool:
    """Normalize air_allow_banter config value defensively."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes", "y", "on"):
            return True
        if low in ("false", "0", "no", "n", "off"):
            return False
    return default


def normalize_followup_mode(raw: Any, default: str = DEFAULT_FOLLOWUP_MODE) -> str:
    """Normalize air_followup_mode into {'judge', 'rule'}, falling back cleanly."""
    if raw is None:
        return default
    cleaned = str(raw).strip().lower()
    if cleaned in VALID_FOLLOWUP_MODES:
        return cleaned
    if cleaned:
        logger.warning(
            "Invalid air_followup_mode=%r; falling back to %r",
            raw,
            default,
        )
    return default


def _compact_one_line_trait(bio: str | None, max_chars: int = FOLLOWUP_TRAIT_MAX_CHARS) -> str:
    """Extract a concise single-clause character trait for the compact followup judge prompt."""
    if not bio:
        return "普通室友"
    compact = re.sub(r"\s+", " ", str(bio)).strip()
    if not compact:
        return "普通室友"
    for sep in ("。", "！", "!", "；", ";", "\n"):
        idx = compact.find(sep)
        if 6 <= idx <= max_chars:
            return compact[:idx]
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"


def truncate_short_bio(bio: str | None, max_chars: int = SHORT_BIO_MAX_CHARS) -> str:
    """Normalize and bound character short_bio to <= 120 chars for air_judge."""
    if not bio:
        return ""
    compact = re.sub(r"\s+", " ", str(bio)).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[:max_chars]


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def _parse_iso_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _format_local_time(iso_utc: str | None, tz: ZoneInfo) -> str:
    dt = _parse_iso_utc(iso_utc)
    if dt is None:
        return "--:--:--"
    return dt.astimezone(tz).strftime("%H:%M:%S")


def _parse_aliases(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = [raw] if raw.strip() else []
    elif isinstance(raw, (list, tuple, set)):
        parsed = list(raw)
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _compute_presence_status(
    last_spoke_at: str | None,
    *,
    now_utc: datetime,
    active_window_s: float = DEFAULT_ACTIVE_WINDOW_S,
) -> str:
    dt = _parse_iso_utc(last_spoke_at)
    if dt is None:
        return "旁听"
    delta_s = (now_utc - dt).total_seconds()
    return "在场" if delta_s <= active_window_s else "旁听"


def _find_term_matches(
    text: str,
    profiles: Sequence[CharacterProfile],
    *,
    require_at_prefix: bool,
) -> list[tuple[int, str, str]]:
    """Find longest-first non-overlapping character term hits, ordered by appearance index.

    Returns list of `(earliest_char_index, char_id, matched_term)` sorted by
    `(earliest_char_index ASC, profile_sort_order ASC, profile_index ASC)`.
    """
    if not text or not profiles:
        return []

    sort_rank: dict[str, tuple[int, int]] = {
        p.id: (p.sort_order, idx) for idx, p in enumerate(profiles)
    }

    # Build term table sorted longest-first so e.g. '小雪球' beats '小雪'.
    term_entries: list[tuple[str, str, bool]] = []
    for profile in profiles:
        for term in profile.trigger_terms():
            is_ascii = term.isascii()
            term_entries.append((term, profile.id, is_ascii))
    term_entries.sort(key=lambda item: (-len(item[0]), sort_rank[item[1]]))

    if not term_entries:
        return []

    lowered_text = text.lower()
    occupied = [False] * len(text)
    first_hit: dict[str, tuple[int, str]] = {}

    for term, char_id, is_ascii in term_entries:
        needle = term.lower() if is_ascii else term
        haystack = lowered_text if is_ascii else text
        tlen = len(term)
        starts_ascii = _is_ascii_word_char(term[0])
        ends_ascii = _is_ascii_word_char(term[-1])

        search_pos = 0
        while True:
            idx = haystack.find(needle, search_pos)
            if idx == -1:
                break
            search_pos = idx + 1

            span_start = idx
            span_end = idx + tlen

            if require_at_prefix:
                if idx == 0 or text[idx - 1] not in _AT_PREFIX_CHARS:
                    continue
                span_start = idx - 1
            else:
                if starts_ascii and idx > 0 and _is_ascii_word_char(text[idx - 1]):
                    continue

            if ends_ascii and span_end < len(text) and _is_ascii_word_char(text[span_end]):
                continue

            if any(occupied[pos] for pos in range(span_start, span_end)):
                continue

            for pos in range(span_start, span_end):
                occupied[pos] = True

            prev = first_hit.get(char_id)
            if prev is None or span_start < prev[0]:
                first_hit[char_id] = (span_start, text[span_start:span_end])

    ordered = [
        (pos, char_id, matched)
        for char_id, (pos, matched) in first_hit.items()
    ]
    ordered.sort(key=lambda item: (item[0], sort_rank[item[1]]))
    return ordered


def match_explicit_mentions(
    text: str,
    profiles: Sequence[CharacterProfile],
) -> list[tuple[int, str, str]]:
    """Level 1 (0ms): match explicit '@角色名' / '@别名' sorted by appearance index."""
    return _find_term_matches(text, profiles, require_at_prefix=True)


def match_group_wake_words(
    text: str,
    wake_words: Sequence[str] = DEFAULT_GROUP_WAKE_WORDS,
) -> str | None:
    """Level 2 (0ms): detect configurable group wake words (returns first matched word)."""
    if not text or not wake_words:
        return None
    lowered = text.lower()
    for raw_word in wake_words:
        word = str(raw_word).strip()
        if not word:
            continue
        if word.isascii():
            # Respect ASCII word boundaries for custom ASCII wake words like 'everyone'/'both'.
            pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(word.lower())}(?![A-Za-z0-9_])")
            if pattern.search(lowered):
                return word
        else:
            if word in text:
                return word
    return None


def match_alias_mentions(
    text: str,
    profiles: Sequence[CharacterProfile],
) -> list[tuple[int, str, str]]:
    """Level 3 (0ms): data-driven name/alias match strictly ordered by first char index."""
    return _find_term_matches(text, profiles, require_at_prefix=False)


def extract_mentioned_peers(
    reply_text: str,
    profiles: Sequence[CharacterProfile],
    *,
    exclude_ids: Iterable[str] | None = None,
    explicit_only: bool = False,
) -> list[str]:
    """Extract mentioned peer character IDs ordered by appearance (longest-match safe).

    Matches against ALL present profiles first so a speaker's longer self-name cannot be
    misattributed to another character whose name is a substring, then filters out
    `exclude_ids` while preserving order and deduplicating.
    """
    if not reply_text or is_silent_reply(reply_text) or not profiles:
        return []
    excluded = {str(cid) for cid in (exclude_ids or ())}
    ordered: list[str] = []
    seen: set[str] = set()
    tiers = (
        (match_explicit_mentions(reply_text, profiles),)
        if explicit_only
        else (
            match_explicit_mentions(reply_text, profiles),
            match_alias_mentions(reply_text, profiles),
        )
    )
    for hits in tiers:
        for _, char_id, _ in hits:
            if char_id in excluded or char_id in seen:
                continue
            seen.add(char_id)
            ordered.append(char_id)
    return ordered


def extract_mentioned_unspoken_peers(
    reply_text: str,
    profiles: Sequence[CharacterProfile],
    spoken_ids: Iterable[str] | None = None,
) -> list[str]:
    """Extract all mentioned, not-yet-spoken peer character IDs ordered by appearance.

    Matches against ALL present profiles first (longest-term-first) so a speaker's
    longer self-name cannot be misattributed to another character whose name is a
    substring, then filters out `spoken_ids` while preserving order and deduplicating.
    Explicit `@mention` targets are prioritized ahead of plain name/alias mentions,
    with each tier ordered strictly by earliest appearance index.
    """
    return extract_mentioned_peers(
        reply_text,
        profiles,
        exclude_ids=spoken_ids,
        explicit_only=False,
    )


def _pick_least_recently_spoken(
    unspoken_profiles: Sequence[CharacterProfile],
    recent_messages: Sequence[dict[str, Any]] | None = None,
) -> CharacterProfile | None:
    """Select the unspoken peer who has gone the longest without speaking recently.

    Ranking priority (ascending — smallest key wins):
    1. Absent from `recent_messages` (0) before present (1), then earliest last index.
    2. No known speak timestamp (0) before having spoken (1), then earliest UTC timestamp.
    3. Canonical tie-breaker: `(sort_order, id)`.
    """
    if not unspoken_profiles:
        return None

    candidate_ids = {p.id for p in unspoken_profiles}
    recent_pos: dict[str, int] = {}
    recent_dt: dict[str, datetime] = {}

    if recent_messages:
        for idx, msg in enumerate(recent_messages):
            if not isinstance(msg, dict):
                continue
            sender_type = msg.get("sender_type")
            if sender_type is not None and sender_type != "character":
                continue
            sid = str(msg.get("sender_id") or msg.get("character_id") or "").strip()
            if sid not in candidate_ids:
                continue
            recent_pos[sid] = idx
            msg_dt = _parse_iso_utc(msg.get("created_at"))
            if msg_dt is not None:
                prev_dt = recent_dt.get(sid)
                if prev_dt is None or msg_dt > prev_dt:
                    recent_dt[sid] = msg_dt

    min_dt = datetime.min.replace(tzinfo=timezone.utc)

    def _rank_key(profile: CharacterProfile) -> tuple[int, int, int, datetime, int, str]:
        pos = recent_pos.get(profile.id, -1)
        in_recent = 1 if pos >= 0 else 0
        prof_dt = _parse_iso_utc(profile.last_spoke_at)
        msg_dt = recent_dt.get(profile.id)
        if prof_dt is not None and msg_dt is not None:
            effective_dt: datetime | None = max(prof_dt, msg_dt)
        else:
            effective_dt = prof_dt or msg_dt
        has_dt = 1 if effective_dt is not None else 0
        return (in_recent, pos, has_dt, effective_dt or min_dt, profile.sort_order, profile.id)

    return min(unspoken_profiles, key=_rank_key)


# ---------------------------------------------------------------------------
# Dedicated decision-model request builders & pure interpreters
# ---------------------------------------------------------------------------


def candidate_option_key(index: int) -> str:
    """Return a guaranteed ASCII `[A-Za-z0-9_-]{1,64}` option key for candidate index."""
    return f"c{index}"


def candidate_speak_question_key(index: int) -> str:
    """Return a guaranteed ASCII `[A-Za-z0-9_-]{1,64}` noul question key for candidate index."""
    return f"speak_{index}"


def _coerce_probability(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return max(0.0, min(1.0, val))


def _get_answer_field(answer: Any, field_name: str) -> Any:
    if answer is None:
        return None
    if isinstance(answer, Mapping):
        return answer.get(field_name)
    return getattr(answer, field_name, None)


def _extract_noul(answer: Any) -> float | None:
    """Extract a normalized `[0.0, 1.0]` noul probability from a DecisionAnswer or dict."""
    val = _coerce_probability(_get_answer_field(answer, "noul"))
    if val is not None:
        return val
    # Fallback: some providers may expose a numeric score for binary questions.
    return _coerce_probability(_get_answer_field(answer, "score"))


def _extract_choice(answer: Any) -> str | None:
    """Extract the selected choice key from a DecisionAnswer or dict."""
    raw_choice = _get_answer_field(answer, "choice")
    if isinstance(raw_choice, str) and raw_choice.strip():
        return raw_choice.strip()
    probs = _get_answer_field(answer, "probabilities")
    if isinstance(probs, Mapping) and probs:
        best_key: str | None = None
        best_prob = -1.0
        for key, raw_p in probs.items():
            p = _coerce_probability(raw_p)
            if p is not None and p > best_prob:
                best_prob = p
                best_key = str(key).strip()
        if best_key:
            return best_key
    return None


def _extract_choice_probability(
    answer: Any,
    *lookup_keys: str,
    option_index: int | None = None,
) -> float | None:
    """Extract the probability for a selected choice key from dict or positional list."""
    probs = _get_answer_field(answer, "probabilities")
    if isinstance(probs, Mapping):
        for key in lookup_keys:
            if not key:
                continue
            if key in probs:
                p = _coerce_probability(probs[key])
                if p is not None:
                    return p
    elif isinstance(probs, (list, tuple)) and option_index is not None:
        if 0 <= option_index < len(probs):
            return _coerce_probability(probs[option_index])
    return None


def _validate_decision_questions(questions: Mapping[str, dict[str, Any]]) -> None:
    """Enforce ASCII `[A-Za-z0-9_-]{1,64}` constraint on all question & criteria keys."""
    for q_key, q_spec in questions.items():
        if not isinstance(q_key, str) or not _DECISION_KEY_RE.match(q_key):
            raise ValueError(f"invalid decision question key: {q_key!r}")
        criteria = q_spec.get("criteria")
        if isinstance(criteria, Mapping):
            for opt_key in criteria.keys():
                if not isinstance(opt_key, str) or not _DECISION_KEY_RE.match(opt_key):
                    raise ValueError(
                        f"invalid decision option key {opt_key!r} in question {q_key!r}"
                    )


def _format_prob(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "n/a"


def _resolve_quoted_profile(
    reply_to: dict[str, Any] | None,
    profiles: Sequence[CharacterProfile],
) -> CharacterProfile | None:
    """Return the present CharacterProfile directly quoted by ``reply_to``, if valid and not recalled."""
    if not isinstance(reply_to, dict) or reply_to.get("recalled"):
        return None
    if reply_to.get("sender_type") != "character":
        return None
    quoted_cid = str(reply_to.get("sender_id") or "").strip()
    if not quoted_cid:
        return None
    for profile in profiles:
        if profile.id == quoted_cid:
            return profile
    return None


def _format_reply_signal_for_judge(
    reply_to: dict[str, Any] | None,
    quoted_profile: CharacterProfile | None = None,
) -> str:
    """Format an explicit priority/context note when the user's message quotes a prior message."""
    if not isinstance(reply_to, dict) or reply_to.get("recalled"):
        return ""
    raw_excerpt = " ".join(str(reply_to.get("excerpt") or "").split())
    excerpt = raw_excerpt[:79].rstrip() + "…" if len(raw_excerpt) > 80 else raw_excerpt
    excerpt_suffix = f"「{excerpt}」" if excerpt else ""
    if quoted_profile is not None:
        return (
            "【引用优先级信号】\n"
            f"用户本轮直接引用了 {quoted_profile.name} 的消息"
            f"（ID={quoted_profile.id}）{excerpt_suffix}，请优先让 {quoted_profile.name} 回复。"
        )
    if excerpt:
        sender_name = str(reply_to.get("sender_name") or reply_to.get("sender_id") or "历史消息").strip()
        return f"【引用上下文】\n用户本轮引用了 {sender_name} 的历史消息「{excerpt}」。"
    return ""


def build_initial_air_decision_request(
    blackboard: SharedBlackboard,
    profiles: Sequence[CharacterProfile],
    user_text: str,
    *,
    reply_to: dict[str, Any] | None = None,
    quoted_profile: CharacterProfile | None = None,
    trigger_context: str | None = None,
    allow_silent: bool = False,
    matched_wake_word: str | None = None,
    matched_alias_names: Sequence[str] | None = None,
    allow_address_all: bool | None = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Build a single-forward structured decision request `(state, questions)` for Level 4 initial air reading.

    All question keys and option keys strictly conform to ASCII `[A-Za-z0-9_-]{1,64}`:
    - `primary_speaker` (`choice`): `c0`, `c1`, ... -> `"角色名（状态）：简介"` (plus optional `"SILENT"` when allowed)
    - `speak_{i}` (`noul`): per-candidate direct-response probability
    - `allow_followup` (`noul`): whether another roommate is likely to naturally chime in afterwards
    - `address_all` (`noul`, optional): when `allow_address_all` is enabled (default for normal multi-char chat
      without system `trigger_context`), whether the user is addressing everyone present together
    """
    ordered_profiles: list[CharacterProfile] = []
    seen_ids: set[str] = set()
    for p in profiles:
        if p.id and p.id not in seen_ids:
            seen_ids.add(p.id)
            ordered_profiles.append(p)

    char_lines: list[str] = []
    primary_criteria: dict[str, str] = {}
    questions: dict[str, dict[str, Any]] = {}

    for idx, p in enumerate(ordered_profiles):
        opt_key = candidate_option_key(idx)
        bio = truncate_short_bio(p.short_bio, SHORT_BIO_MAX_CHARS) or "无简介"
        char_lines.append(f"- [{opt_key}] {p.name}（状态：{p.presence_status}）｜{bio}")
        primary_criteria[opt_key] = f"{p.name}（{p.presence_status}）：{bio}"

    board_text = blackboard.formatted_text or "(暂无同场历史发言)"
    clean_user = str(user_text or "")
    latest_text = clean_user if clean_user.strip() else "(用户发送了图片或空文本)"
    clean_trigger = str(trigger_context or "").strip()
    effective_allow_silent = bool(allow_silent) or (_TV_COMPANION_TRIGGER_MARKER in clean_trigger)
    effective_allow_address_all = (
        bool(allow_address_all)
        if allow_address_all is not None
        else (not clean_trigger)
    ) and len(ordered_profiles) >= 2
    reply_signal = _format_reply_signal_for_judge(reply_to, quoted_profile)

    sections: list[str] = []
    if blackboard.room_key:
        sections.append(f"【当前房间】\n{blackboard.room_key}")
    sections.append("【在场角色】\n" + ("\n".join(char_lines) if char_lines else "(暂无在场角色)"))
    sections.append("【最近共享黑板】\n" + board_text)
    if reply_signal:
        sections.append(reply_signal)
    if clean_trigger:
        sections.append("【本轮触发语境】\n" + clean_trigger)
        if clean_user.strip() and clean_user.strip() not in clean_trigger:
            sections.append("【附带用户备注】\n" + clean_user.strip())
    else:
        sections.append("【最新用户发言】\n" + latest_text)

    clean_wake_word = str(matched_wake_word or "").strip()
    clean_alias_names = _dedupe_preserve_order(
        str(name).strip() for name in (matched_alias_names or ()) if str(name).strip()
    )
    lexical_hints: list[str] = []
    if clean_wake_word:
        lexical_hints.append(
            f"句中出现词面唤醒词「{clean_wake_word}」，请结合语境判断用户是在对在场全员喊话，"
            "还是闲聊提及公司同事/外人/往事（切勿仅凭字面误判全员）。"
        )
    if clean_alias_names:
        names_str = "、".join(clean_alias_names)
        lexical_hints.append(
            f"句中出现角色名/别名：{names_str}，请结合最近共享黑板分辨用户是在直接呼唤对方回应，"
            "还是在与当前聊天的角色第三人称聊起对方。"
        )
    if lexical_hints:
        sections.append("【词法参考线索】\n" + "\n".join(lexical_hints))

    state = "\n\n".join(sections)

    if not ordered_profiles:
        return state, {}

    if effective_allow_silent:
        primary_criteria[INITIAL_SILENT_OPTION_KEY] = (
            "当前画面或语境平淡，不需要任何角色开口，保持安静旁观即可"
        )
        primary_instructions = (
            "结合当前场景、近期对话与触发语境，判断哪一位在场角色最适合第一个开口；"
            "若当前不需要任何人搭腔，请选择 SILENT。"
        )
    else:
        primary_instructions = (
            "结合当前场景、近期对话与最新用户发言，判断哪一位在场角色最适合第一个开口接住用户这句话。"
        )

    questions["primary_speaker"] = {
        "type": "choice",
        "instructions": primary_instructions,
        "criteria": primary_criteria,
    }

    for idx, p in enumerate(ordered_profiles):
        opt_key = candidate_option_key(idx)
        q_key = candidate_speak_question_key(idx)
        trait = _compact_one_line_trait(p.short_bio)
        questions[q_key] = {
            "type": "noul",
            "instructions": (
                f"判断在当前语境下，{p.name}（[{opt_key}]，{p.presence_status}，{trait}）"
                "是否应该在本轮直接开口回应用户，而不是先安静旁听。"
            ),
        }

    questions["allow_followup"] = {
        "type": "noul",
        "instructions": (
            "判断首位角色回复用户之后，同房间的其他同伴是否大概率会有话自然接梗、回嘴或顺势搭腔。"
        ),
    }

    if effective_allow_address_all:
        questions["address_all"] = {
            "type": "noul",
            "instructions": (
                "判断用户这句话是否在向房间里在场的所有人/全员一同打招呼、提问或喊话"
                "（例如「我回来了」「开饭啦」「猜猜我带了什么」「今晚想吃什么」→ 高分；"
                "若是在跟某一位继续闲聊、或仅在句中顺口提到「公司大家/朋友两个人」等外人 → 低分）。"
            ),
        }

    _validate_decision_questions(questions)
    return state, questions


def interpret_initial_air_decision(
    answers: Mapping[str, Any],
    candidate_ids: Sequence[str],
    *,
    secondary_noul_threshold: float = DEFAULT_INITIAL_SECONDARY_NOUL_THRESHOLD,
    followup_noul_threshold: float = DEFAULT_INITIAL_FOLLOWUP_NOUL_THRESHOLD,
    secondary_choice_prob_threshold: float = DEFAULT_INITIAL_SECONDARY_CHOICE_PROB_THRESHOLD,
    allow_silent: bool = False,
    silent_prob_threshold: float | None = None,
    allow_address_all: bool = True,
    address_all_noul_threshold: float = DEFAULT_ADDRESS_ALL_NOUL_THRESHOLD,
) -> tuple[list[str], bool, str]:
    """Deterministically synthesize `(targets, followup, reason)` from Level 4 decision answers.

    Rules:
    - When `allow_silent=True` and `primary_speaker.choice == "SILENT"` meets the configured silent
      threshold (ambient TV default 0.50; strict normal-chat threshold 0.80 to avoid swallowing user
      input), returns `([], False, "decision:silent(...)")` so Level 5 silent is reachable.
    - Otherwise first speaker is `primary_speaker.choice` (falling back to highest `speak_{i}.noul`
      if missing/invalid or if a borderline SILENT did not clear the threshold).
    - When `allow_address_all=True`, `len(ordered_ids) >= 2`, and `address_all.noul >= address_all_noul_threshold`,
      wakes ALL present candidates (`primary_id` first, remaining ordered by `(-speak_noul, index)`)
      with `followup=False` to avoid redundant relay spam.
    - Otherwise anti-spam bound & calibration: at most 1 additional candidate is appended when >= 2
      candidates are present, requiring BOTH `speak_{i}.noul >= secondary_noul_threshold` AND (when
      `primary_speaker.probabilities` contains that candidate) `prob_{i} >= secondary_choice_prob_threshold`.
    - `followup = (allow_followup.noul >= followup_noul_threshold)`.
    """
    ordered_ids = _dedupe_preserve_order(str(cid).strip() for cid in candidate_ids if str(cid).strip())
    if not ordered_ids:
        return [], False, "no_candidates"
    if not isinstance(answers, Mapping) or not answers:
        raise ValueError("initial decision answers empty or invalid")

    option_key_to_id: dict[str, str] = {
        candidate_option_key(idx): cid for idx, cid in enumerate(ordered_ids)
    }
    id_to_index: dict[str, int] = {cid: idx for idx, cid in enumerate(ordered_ids)}

    speak_nouls: dict[str, float] = {}
    for idx, cid in enumerate(ordered_ids):
        q_ans = answers.get(candidate_speak_question_key(idx))
        if q_ans is None:
            q_ans = answers.get(f"speak__{cid}")
        score = _extract_noul(q_ans)
        if score is not None:
            speak_nouls[cid] = score

    primary_ans = answers.get("primary_speaker")
    raw_primary = _extract_choice(primary_ans)
    primary_id: str | None = None
    primary_opt_key: str = ""
    primary_source = "choice"

    if raw_primary is not None:
        if allow_silent and raw_primary.upper() == INITIAL_SILENT_OPTION_KEY:
            eff_silent_threshold = (
                float(silent_prob_threshold)
                if silent_prob_threshold is not None
                else DEFAULT_SILENT_PROB_THRESHOLD_AMBIENT
            )
            silent_prob = _extract_choice_probability(
                primary_ans,
                raw_primary,
                INITIAL_SILENT_OPTION_KEY,
                option_index=len(ordered_ids),
            )
            max_speak_noul = max(speak_nouls.values()) if speak_nouls else None
            strict_normal_guard = eff_silent_threshold >= DEFAULT_SILENT_PROB_THRESHOLD_NORMAL
            if silent_prob is not None:
                silent_accepted = silent_prob >= eff_silent_threshold and (
                    not strict_normal_guard or max_speak_noul is None or max_speak_noul < 0.40
                )
            else:
                silent_accepted = (
                    (max_speak_noul is not None and max_speak_noul <= 0.25)
                    if strict_normal_guard
                    else (max_speak_noul is None or max_speak_noul < 0.55)
                )

            if silent_accepted:
                return (
                    [],
                    False,
                    f"decision:silent(p={_format_prob(silent_prob)},max_speak={_format_prob(max_speak_noul)})",
                )

            logger.info(
                "Initial decision SILENT rejected by guard threshold=%.2f "
                "(silent_p=%s, max_speak=%s); selecting best active candidate",
                eff_silent_threshold,
                _format_prob(silent_prob),
                _format_prob(max_speak_noul),
            )
        elif raw_primary in option_key_to_id:
            primary_id = option_key_to_id[raw_primary]
            primary_opt_key = raw_primary
        elif raw_primary in id_to_index:
            primary_id = raw_primary
            primary_opt_key = candidate_option_key(id_to_index[raw_primary])
        else:
            logger.warning(
                "Initial decision primary_speaker returned unknown option %r (candidates=%r); "
                "falling back to highest speak_* noul",
                raw_primary,
                ordered_ids,
            )

    if primary_id is None:
        if speak_nouls:
            primary_id = max(
                speak_nouls.keys(),
                key=lambda cid: (speak_nouls[cid], -id_to_index[cid]),
            )
            primary_opt_key = candidate_option_key(id_to_index[primary_id])
            primary_source = "speak_noul"
        else:
            # If SILENT was rejected by a high normal-chat threshold and speak_* wasn't provided,
            # fall back to highest non-SILENT candidate probability when present.
            cand_probs: list[tuple[float, int, str]] = []
            if allow_silent and raw_primary is not None and raw_primary.upper() == INITIAL_SILENT_OPTION_KEY:
                for idx, cid in enumerate(ordered_ids):
                    p_val = _extract_choice_probability(
                        primary_ans,
                        candidate_option_key(idx),
                        cid,
                        option_index=idx,
                    )
                    if p_val is not None:
                        cand_probs.append((p_val, idx, cid))
            if not cand_probs:
                raise ValueError(
                    f"initial decision missing valid primary_speaker ({raw_primary!r}) and speak_* scores"
                )
            cand_probs.sort(key=lambda item: (-item[0], item[1]))
            _, best_idx, primary_id = cand_probs[0]
            primary_opt_key = candidate_option_key(best_idx)
            primary_source = "choice_prob"

    primary_prob = (
        _extract_choice_probability(
            primary_ans,
            raw_primary or "",
            primary_opt_key,
            primary_id,
            option_index=id_to_index[primary_id],
        )
        if primary_source in ("choice", "choice_prob")
        else None
    )

    primary_speak = speak_nouls.get(primary_id)
    if primary_source == "choice":
        primary_detail = f"{primary_id}(p={_format_prob(primary_prob)},speak={_format_prob(primary_speak)})"
    elif primary_source == "choice_prob":
        primary_detail = f"{primary_id}(from_prob={_format_prob(primary_prob)})"
    else:
        primary_detail = f"{primary_id}(from_speak={_format_prob(primary_speak)})"

    address_all_noul = _extract_noul(answers.get("address_all"))
    if (
        allow_address_all
        and address_all_noul is not None
        and address_all_noul >= address_all_noul_threshold
        and len(ordered_ids) >= 2
    ):
        rest_ids = sorted(
            (cid for cid in ordered_ids if cid != primary_id),
            key=lambda cid: (-speak_nouls.get(cid, -1.0), id_to_index[cid]),
        )
        targets = [primary_id, *rest_ids]
        reason = f"decision:address_all={address_all_noul:.2f},primary={primary_detail}"
        return targets, False, reason

    targets = [primary_id]
    secondary_note = ""

    # Anti-spam & calibration rule: include at most 1 extra high-confidence speaker (total targets <= 2),
    # requiring BOTH speak_i.noul >= secondary_noul_threshold AND (when primary_speaker.probabilities
    # includes that candidate) prob_i >= secondary_choice_prob_threshold (0.20).
    if len(ordered_ids) >= 2 and DEFAULT_INITIAL_MAX_TARGETS >= 2:
        secondary_candidates: list[tuple[float, int, str, float | None]] = []
        for cid in ordered_ids:
            if cid == primary_id or cid not in speak_nouls:
                continue
            speak_score = speak_nouls[cid]
            if speak_score < secondary_noul_threshold:
                continue
            cand_idx = id_to_index[cid]
            cand_prob = _extract_choice_probability(
                primary_ans,
                candidate_option_key(cand_idx),
                cid,
                option_index=cand_idx,
            )
            if cand_prob is not None and cand_prob < secondary_choice_prob_threshold:
                continue
            secondary_candidates.append((speak_score, cand_idx, cid, cand_prob))

        if secondary_candidates:
            secondary_candidates.sort(key=lambda item: (-item[0], item[1]))
            sec_score, _, sec_id, sec_prob = secondary_candidates[0]
            targets.append(sec_id)
            if sec_prob is not None:
                secondary_note = f",secondary={sec_id}(speak={sec_score:.2f},p={sec_prob:.2f})"
            else:
                secondary_note = f",secondary={sec_id}(speak={sec_score:.2f})"

    followup_noul = _extract_noul(answers.get("allow_followup"))
    followup = followup_noul is not None and followup_noul >= followup_noul_threshold

    address_all_note = (
        f",address_all={address_all_noul:.2f}" if address_all_noul is not None else ""
    )
    reason = (
        f"decision:primary={primary_detail}{secondary_note},"
        f"followup={_format_prob(followup_noul)}{address_all_note}"
    )
    return targets, followup, reason


def build_followup_decision_request(
    room_key: str,
    recent_entries: Sequence[dict[str, Any]] | None,
    last_speaker_id: str,
    last_reply_text: str,
    eligible_profiles: Sequence[CharacterProfile],
    bot_chain_count: int,
    max_bot_chain: int,
    *,
    last_speaker_name: str = "",
    speak_counts: Mapping[str, int] | None = None,
    hop_initial_followup: bool = False,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Build a single-forward structured decision request `(state, questions)` for post-reply followup.

    Strictly excludes `last_speaker_id` from candidate options and guarantees ASCII `[A-Za-z0-9_-]{1,64}` keys:
    - Single eligible peer (`len(filtered_eligible) == 1`): merges into a single 4-way choice
      `followup_action` (`"STOP"` / `"banter"` / `"add_on"` / `"answer"`), eliminating
      contradictions between `should_followup` and `next_speaker`.
    - Multiple eligible peers (`len(filtered_eligible) != 1`):
      - `should_followup` (`noul`): whether another eligible roommate should chime in immediately
      - `next_speaker` (`choice`): `c0`, `c1`, ... + `"STOP"`
      - `followup_style` (`choice`): `"banter"`, `"add_on"`, `"answer"`
    """
    last_sid = str(last_speaker_id or "").strip()
    filtered_eligible: list[CharacterProfile] = []
    seen_ids: set[str] = set()
    for p in eligible_profiles:
        cid = str(p.id or "").strip()
        if not cid or cid in seen_ids:
            continue
        if cid == last_sid:
            logger.warning(
                "build_followup_decision_request filtered out last_speaker_id=%s from eligible_profiles",
                last_sid,
            )
            continue
        seen_ids.add(cid)
        filtered_eligible.append(p)

    msg_lines: list[str] = []
    trimmed_recent = (
        list(recent_entries[-DEFAULT_FOLLOWUP_BLACKBOARD_LIMIT:]) if recent_entries else []
    )
    for entry in trimmed_recent:
        if not isinstance(entry, dict):
            continue
        sender = str(entry.get("sender_name") or entry.get("sender_id") or "成员").strip()
        raw_txt = re.sub(r"\s+", " ", str(entry.get("content") or "")).strip()
        if not raw_txt:
            continue
        if len(raw_txt) > 160:
            raw_txt = raw_txt[:159].rstrip() + "…"
        msg_lines.append(f"{sender}: {raw_txt}")

    speaker_label = str(last_speaker_name or "").strip() or last_sid or "上一位发言者"
    compact_latest = re.sub(r"\s+", " ", str(last_reply_text or "")).strip()
    if compact_latest and not is_silent_reply(compact_latest):
        if len(compact_latest) > 180:
            compact_latest = compact_latest[:179].rstrip() + "…"
        already_last = bool(msg_lines) and (compact_latest[:40] in msg_lines[-1])
        if not already_last:
            msg_lines.append(f"{speaker_label}: {compact_latest}")
            if len(msg_lines) > DEFAULT_FOLLOWUP_BLACKBOARD_LIMIT:
                msg_lines = msg_lines[-DEFAULT_FOLLOWUP_BLACKBOARD_LIMIT:]

    cand_lines: list[str] = []
    next_criteria: dict[str, str] = {}
    for idx, p in enumerate(filtered_eligible):
        opt_key = candidate_option_key(idx)
        trait = _compact_one_line_trait(p.short_bio)
        cnt = int((speak_counts or {}).get(p.id, 0))
        cand_lines.append(f"- [{opt_key}] {p.name}｜{trait}｜本轮已说{cnt}次")
        next_criteria[opt_key] = f"{p.name}：{trait}"

    next_criteria[FOLLOWUP_STOP_OPTION_KEY] = (
        "对话已经自然收束或应该等用户回应，不需要同伴继续接话"
    )

    remaining_hops = max(0, int(max_bot_chain) - int(bot_chain_count))
    progress_line = (
        f"当前第{bot_chain_count}跳 / 上限{max_bot_chain}跳（剩余{remaining_hops}跳）"
    )
    if hop_initial_followup:
        progress_line += "；首轮判断提示可能有同伴顺势接一句"

    sections = [
        f"【当前房间】\n{room_key}",
        "【近期对话】\n" + ("\n".join(msg_lines) if msg_lines else "(暂无近期对话)"),
        f"【最后发言】\n{speaker_label}: {compact_latest or '(无)'}",
        "【合格候选同伴】\n" + ("\n".join(cand_lines) if cand_lines else "(无合格候选同伴)"),
        f"【接力深度】\n{progress_line}",
    ]
    state = "\n\n".join(sections)

    if len(filtered_eligible) == 1:
        sole_peer = filtered_eligible[0]
        sole_trait = _compact_one_line_trait(sole_peer.short_bio)
        questions: dict[str, dict[str, Any]] = {
            FOLLOWUP_ACTION_QUESTION_KEY: {
                "type": "choice",
                "instructions": (
                    f"当前唯一合格候选同伴为 {sole_peer.name}（{sole_trait}）。"
                    f"判断在 {speaker_label} 说完后，{sole_peer.name} 是否应该立刻自然接话并决定接话风格；"
                    "如果对话已自然收束或应把话筒交还给用户，请选择 STOP。"
                ),
                "criteria": {
                    FOLLOWUP_STOP_OPTION_KEY: (
                        "对话已经自然收束或应该等用户回应，不需要同伴继续接话"
                    ),
                    "banter": f"由 {sole_peer.name} 立刻吐槽、调侃或拌嘴回嘴",
                    "add_on": f"由 {sole_peer.name} 顺着话题自然补充、附和或搭腔",
                    "answer": f"由 {sole_peer.name} 回应刚被问到的问题或话题",
                },
            }
        }
    else:
        questions = {
            "should_followup": {
                "type": "noul",
                "instructions": (
                    "判断在最后发言者说完后，另一位合格候选同伴是否应该立刻自然接话、回嘴或吐槽，"
                    "而不是把话筒交还给用户。"
                ),
            },
            "next_speaker": {
                "type": "choice",
                "instructions": (
                    "如果有同伴适合紧接着自然接话，请选择最合适的一位候选同伴；"
                    "如果对话已自然收束或应等用户回应，请选择 STOP。"
                ),
                "criteria": next_criteria,
            },
            "followup_style": {
                "type": "choice",
                "instructions": "如果同伴接话，选择最贴合当前氛围的接话风格。",
                "criteria": {
                    "banter": "吐槽/调侃/拌嘴回嘴",
                    "add_on": "顺着补充/附和/搭腔",
                    "answer": "回应刚被问到的问题或话题",
                },
            },
        }
    _validate_decision_questions(questions)
    return state, questions


def interpret_followup_decision(
    answers: Mapping[str, Any],
    eligible_ids: Sequence[str],
    last_speaker_id: str,
    *,
    should_threshold: float = DEFAULT_FOLLOWUP_SHOULD_THRESHOLD,
    choice_override_threshold: float = DEFAULT_FOLLOWUP_CHOICE_OVERRIDE_THRESHOLD,
) -> tuple[str | None, str, str]:
    """Deterministically interpret followup decision answers into `(next_char_id, style, reason)`.

    Supports both:
    - Merged single-candidate 4-way choice (`followup_action`: `STOP` | `banter` | `add_on` | `answer`), and
    - Multi-candidate / legacy 3-question schema (`should_followup`, `next_speaker`, `followup_style`).

    Hard invariants:
    - NEVER returns `last_speaker_id`.
    - NEVER returns any character not in `eligible_ids`.
    - Returned `style` is always validated into `{"banter", "add_on", "answer"}` (default `"add_on"`), or `"stop"`.
    """
    last_sid = str(last_speaker_id or "").strip()
    ordered_input_ids = _dedupe_preserve_order(
        str(cid).strip() for cid in eligible_ids if str(cid).strip()
    )
    valid_eligible_ids = [cid for cid in ordered_input_ids if cid != last_sid]
    valid_eligible_set = set(valid_eligible_ids)
    if not valid_eligible_set:
        return None, "stop", "no_eligible_candidates"
    if not isinstance(answers, Mapping) or not answers:
        return None, "stop", "empty_decision_answers"

    # Merged single-candidate 4-way choice (`followup_action`) path.
    if FOLLOWUP_ACTION_QUESTION_KEY in answers:
        action_ans = answers.get(FOLLOWUP_ACTION_QUESTION_KEY)
        raw_action = _extract_choice(action_ans)
        if raw_action is None:
            logger.warning("Followup decision missing valid followup_action choice; stopping chain")
            return None, "stop", "missing_followup_action"
        if raw_action.upper() == FOLLOWUP_STOP_OPTION_KEY:
            stop_prob = _extract_choice_probability(
                action_ans,
                raw_action,
                FOLLOWUP_STOP_OPTION_KEY,
                option_index=0,
            )
            return (
                None,
                "stop",
                f"judge_stop(action=STOP,stop_p={_format_prob(stop_prob)})",
            )
        action_style = raw_action.strip().lower()
        if action_style not in ("banter", "add_on", "answer"):
            safe_action = _redact_diagnostic_text(raw_action, limit=48)
            logger.warning(
                "Blocked unknown followup_action=%r (allowed=STOP/banter/add_on/answer)",
                safe_action,
            )
            return None, "stop", f"ineligible_action({safe_action})"
        if len(valid_eligible_ids) != 1:
            logger.warning(
                "Blocked ambiguous followup_action=%r with %d eligible candidates",
                action_style,
                len(valid_eligible_ids),
            )
            return None, "stop", "ambiguous_followup_action"
        sole_target = valid_eligible_ids[0]
        if sole_target == last_sid or sole_target not in valid_eligible_set:
            return None, "stop", "blocked_invalid_target"
        action_index_map = {"banter": 1, "add_on": 2, "answer": 3}
        action_prob = _extract_choice_probability(
            action_ans,
            raw_action,
            action_style,
            option_index=action_index_map.get(action_style),
        )
        return (
            sole_target,
            action_style,
            f"judge_{action_style}(action_p={_format_prob(action_prob)})",
        )

    # Multi-candidate & backward-compatible 3-question parser.
    # Preserve positional mapping from `eligible_ids` so an accidental `last_speaker_id` entry
    # is never silently remapped to another character; it is explicitly rejected below.
    option_key_to_id: dict[str, str] = {
        candidate_option_key(idx): cid for idx, cid in enumerate(ordered_input_ids)
    }
    id_to_index: dict[str, int] = {cid: idx for idx, cid in enumerate(ordered_input_ids)}

    should_noul = _extract_noul(answers.get("should_followup"))
    next_ans = answers.get("next_speaker")
    raw_choice = _extract_choice(next_ans)

    if raw_choice is None:
        logger.warning(
            "Followup decision missing valid next_speaker choice (should=%s); stopping chain",
            _format_prob(should_noul),
        )
        return None, "stop", f"missing_next_speaker(should={_format_prob(should_noul)})"

    if raw_choice.upper() == FOLLOWUP_STOP_OPTION_KEY:
        stop_prob = _extract_choice_probability(
            next_ans,
            raw_choice,
            FOLLOWUP_STOP_OPTION_KEY,
            option_index=len(ordered_input_ids),
        )
        return (
            None,
            "stop",
            f"judge_stop(should={_format_prob(should_noul)},stop_p={_format_prob(stop_prob)})",
        )

    chosen_id: str | None = None
    opt_key: str = ""
    if raw_choice in option_key_to_id:
        chosen_id = option_key_to_id[raw_choice]
        opt_key = raw_choice
    elif raw_choice == last_sid:
        logger.warning(
            "Blocked self-consecutive followup choice matching last_speaker_id=%s",
            last_sid,
        )
        return None, "stop", f"blocked_last_speaker({last_sid})"
    elif raw_choice in id_to_index:
        chosen_id = raw_choice
        opt_key = candidate_option_key(id_to_index[raw_choice])
    else:
        safe_choice = _redact_diagnostic_text(raw_choice, limit=48)
        logger.warning(
            "Blocked ineligible/unknown followup choice=%r (eligible=%r)",
            safe_choice,
            sorted(valid_eligible_set),
        )
        return None, "stop", f"ineligible_choice({safe_choice})"

    if chosen_id == last_sid:
        logger.warning(
            "Blocked self-consecutive followup choice=%r resolving to last_speaker_id=%s",
            raw_choice,
            last_sid,
        )
        return None, "stop", f"blocked_last_speaker({last_sid})"

    if chosen_id not in valid_eligible_set:
        logger.warning(
            "Blocked invalid followup target=%s (eligible=%r)",
            chosen_id,
            sorted(valid_eligible_set),
        )
        return None, "stop", "blocked_invalid_target"

    choice_prob = _extract_choice_probability(
        next_ans,
        raw_choice,
        opt_key,
        chosen_id,
        option_index=id_to_index[chosen_id],
    )
    eff_should = should_noul if should_noul is not None else 0.0
    eff_choice_p = choice_prob if choice_prob is not None else 0.0

    if eff_should < should_threshold and eff_choice_p < choice_override_threshold:
        return (
            None,
            "stop",
            (
                f"low_confidence_stop(should={eff_should:.2f}<{should_threshold:.2f},"
                f"choice_p={eff_choice_p:.2f}<{choice_override_threshold:.2f})"
            ),
        )

    raw_style_choice = _extract_choice(answers.get("followup_style"))
    cleaned_style = raw_style_choice.lower() if raw_style_choice else ""
    style = cleaned_style if cleaned_style in ("banter", "add_on", "answer") else "add_on"

    return (
        chosen_id,
        style,
        f"judge_{style}(should={eff_should:.2f},choice_p={eff_choice_p:.2f})",
    )


# ---------------------------------------------------------------------------
# Main coordinator service
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _JudgeAttemptResult:
    purpose: str
    ok: bool
    trace_id: str | None = None
    targets: list[str] = field(default_factory=list)
    followup: bool = False
    followup_noul: float | None = None
    reason: str = ""
    error_code: str = ""
    error: str = ""


class AirCoordinator:
    """Coordinates multi-character speaker selection, shared blackboard, and turn handoff."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        llm_client: Any = None,
        timeline_service: TimelineService | None = None,
        decision_client: Any = None,
        *,
        group_wake_words: Sequence[str] = DEFAULT_GROUP_WAKE_WORDS,
        judge_timeout_s: float = DEFAULT_JUDGE_TIMEOUT_S,
        active_window_s: float = DEFAULT_ACTIVE_WINDOW_S,
        hedge_delay_s: float = DEFAULT_JUDGE_HEDGE_DELAY_S,
    ) -> None:
        self.db = db
        self.settings = settings
        # Retained solely for constructor backwards compatibility; AirCoordinator
        # never calls llm_client.complete() for text-JSON speaker arbitration.
        self.llm_client = llm_client
        self.decision_client = decision_client
        self.timeline_service = timeline_service or TimelineService(db, settings)
        self.default_group_wake_words: tuple[str, ...] = tuple(group_wake_words)
        self.judge_timeout_s: float = float(judge_timeout_s)
        self.active_window_s: float = float(active_window_s)
        self.hedge_delay_s: float = max(0.0, float(hedge_delay_s))

        self._room_locks: dict[str, asyncio.Lock] = {}
        self._bot_chain_count: dict[str, int] = {}
        self._last_followup_reason: dict[str, str] = {}
        # Keyed strictly by (active_world_id, active_world_created_at, room_key) so
        # cross-world switches or same-ID world delete+recreate never hit stale caches.
        self._latest_blackboards: dict[tuple[str, str, str], SharedBlackboard] = {}
        self._last_initial_followup_noul: dict[tuple[str, str, str], float | None] = {}
        self._last_world_context: tuple[str, str] = ("", "")

    @staticmethod
    def _blackboard_cache_key(
        room_key: str,
        active_world_id: str,
        active_world_created_at: str,
    ) -> tuple[str, str, str]:
        return (
            str(active_world_id or "").strip(),
            str(active_world_created_at or "").strip(),
            str(room_key or "").strip(),
        )

    async def _resolve_active_world_context(self) -> tuple[str, str]:
        """Resolve `(active_world_id, active_world_created_at)` from DB and refresh local world context."""
        if self.db is None:
            return "", ""
        try:
            raw_wid = await self.db.get_config("active_world_id", BUILTIN_TIDE_TOWN_WORLD_ID)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed resolving active_world_id in AirCoordinator: err_type=%s",
                type(exc).__name__,
            )
            return "", ""
        active_world_id = (
            str(raw_wid).strip()
            if isinstance(raw_wid, str) and raw_wid.strip()
            else BUILTIN_TIDE_TOWN_WORLD_ID
        )
        active_world_created_at = await load_world_created_at(self.db, active_world_id)
        self._last_world_context = (active_world_id, active_world_created_at)
        return active_world_id, active_world_created_at

    async def _load_world_maps_for_rows(
        self,
        rows: Sequence[Any],
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Batch-resolve authoritative `room_id -> world_id` and `scene_id -> world_id` maps for DB rows."""
        room_ids: set[str] = set()
        scene_ids: set[str] = set()
        for row in rows:
            channel = row["channel"]
            room_key = row["room_key"]
            metadata_json = row["metadata_json"]
            if not is_ordinary_shared_phone_message(
                channel=channel,
                room_key=room_key,
                metadata=metadata_json,
            ):
                room_ids.update(
                    extract_room_ids_from_message(
                        {},
                        db_room_id=row["room_id"],
                        db_room_key=room_key,
                        authoritative_db=True,
                    )
                )
            scene_ids.update(
                extract_directed_scene_ids(
                    {},
                    db_metadata_json=metadata_json,
                    db_room_key=room_key,
                    authoritative_db=True,
                )
            )
        room_world_map = await load_room_world_map(self.db, room_ids) if room_ids else {}
        scene_world_map = (
            await load_directed_scene_world_map(self.db, scene_ids) if scene_ids else {}
        )
        return room_world_map, scene_world_map

    async def _filter_db_rows_by_active_world(
        self,
        rows: Sequence[Any],
        *,
        active_world_id: str,
        active_world_created_at: str,
        room_key: str,
        context: str,
    ) -> list[Any]:
        """Filter raw DB `timeline_messages` rows strictly to `(active_world_id, active_world_created_at)`."""
        if not rows or not active_world_id:
            return list(rows)
        room_world_map, scene_world_map = await self._load_world_maps_for_rows(rows)
        kept: list[Any] = []
        for row in rows:
            ok_world, world_reason = check_message_world_ownership(
                {},
                target_world_id=active_world_id,
                target_world_created_at=active_world_created_at,
                room_world_map=room_world_map,
                scene_world_map=scene_world_map,
                db_room_id=row["room_id"],
                db_room_key=row["room_key"],
                db_metadata_json=row["metadata_json"],
                db_channel=row["channel"],
                authoritative_db=True,
            )
            if not ok_world:
                logger.info(
                    "Filtered cross-world/orphan message (%s) id=%s seq=%s room_key=%s "
                    "active_world_id=%s reason=%s",
                    context,
                    row["id"] if "id" in row.keys() else None,
                    row["seq"],
                    room_key,
                    active_world_id,
                    world_reason,
                )
                continue
            kept.append(row)
        return kept

    async def _sanitize_reply_to_for_world(
        self,
        reply_to: dict[str, Any] | None,
        *,
        room_key: str,
        required_char_ids: Sequence[str],
        active_world_id: str,
        active_world_created_at: str,
    ) -> dict[str, Any] | None:
        """Verify that `reply_to` does not quote a recalled, hidden, or cross-world/orphan message."""
        if not isinstance(reply_to, dict) or reply_to.get("recalled"):
            return None
        if not active_world_id:
            return reply_to

        raw_id = reply_to.get("id") if reply_to.get("id") is not None else reply_to.get("message_id")
        reply_id: int | None = None
        if raw_id is not None and not isinstance(raw_id, bool):
            try:
                reply_id = int(raw_id)
            except (TypeError, ValueError):
                reply_id = None

        if reply_id is not None and self.db is not None:
            row = await self.db.fetchone(
                """
                SELECT id, seq, channel, room_id, room_key,
                       visible_char_ids_json, metadata_json, recalled_at
                FROM timeline_messages
                WHERE id = ?
                """,
                (reply_id,),
            )
            if row is not None:
                if row["recalled_at"] is not None:
                    logger.info(
                        "Filtered recalled reply_to id=%s in AirCoordinator (room_key=%s)",
                        reply_id,
                        room_key,
                    )
                    return None
                target_rk = str(room_key or "").strip()
                actual_rk = str(row["room_key"] or "").strip()
                if target_rk and actual_rk != target_rk:
                    logger.info(
                        "Filtered cross-room reply_to id=%s in AirCoordinator "
                        "(expected_room_key=%s actual_room_key=%s)",
                        reply_id,
                        target_rk,
                        actual_rk,
                    )
                    return None
                req_set = set(_dedupe_preserve_order(required_char_ids))
                if req_set:
                    msg_vis = set(json.loads(row["visible_char_ids_json"] or "[]"))
                    if not req_set.issubset(msg_vis):
                        logger.info(
                            "Filtered non-co-visible reply_to id=%s in AirCoordinator (room_key=%s)",
                            reply_id,
                            room_key,
                        )
                        return None
                kept = await self._filter_db_rows_by_active_world(
                    [row],
                    active_world_id=active_world_id,
                    active_world_created_at=active_world_created_at,
                    room_key=room_key,
                    context="reply_to",
                )
                if not kept:
                    return None
                return reply_to

        has_inline_provenance = any(
            reply_to.get(k) is not None
            for k in (
                "metadata",
                "metadata_json",
                "world_id",
                "world_created_at",
                "directed_scene_id",
                "room_id",
                "room_key",
            )
        )
        if has_inline_provenance:
            inline_meta: dict[str, Any] = {}
            if isinstance(reply_to.get("metadata"), dict):
                inline_meta.update(reply_to["metadata"])
            for mk in ("world_id", "world_created_at", "directed_scene_id"):
                if reply_to.get(mk) is not None and mk not in inline_meta:
                    inline_meta[mk] = reply_to.get(mk)
            probe: dict[str, Any] = {
                "channel": reply_to.get("channel"),
                "room_id": reply_to.get("room_id"),
                "room_key": reply_to.get("room_key"),
                "metadata": inline_meta or None,
                "metadata_json": reply_to.get("metadata_json"),
            }
            rids = extract_room_ids_from_message(probe)
            sids = extract_directed_scene_ids(probe)
            rmap = await load_room_world_map(self.db, rids) if (rids and self.db is not None) else {}
            smap = (
                await load_directed_scene_world_map(self.db, sids)
                if (sids and self.db is not None)
                else {}
            )
            ok_world, world_reason = check_message_world_ownership(
                probe,
                target_world_id=active_world_id,
                target_world_created_at=active_world_created_at,
                room_world_map=rmap,
                scene_world_map=smap,
                authoritative_db=False,
            )
            if not ok_world:
                logger.info(
                    "Filtered cross-world/orphan inline reply_to id=%r in AirCoordinator "
                    "(room_key=%s active_world_id=%s reason=%s)",
                    reply_id,
                    room_key,
                    active_world_id,
                    world_reason,
                )
                return None

        return reply_to

    # ------------------------------------------------------------------
    # Room lock & bot chain state
    # ------------------------------------------------------------------

    def get_room_lock(self, room_key: str) -> asyncio.Lock:
        """Return the per-room asyncio.Lock serializing multi-character turns."""
        lock = self._room_locks.get(room_key)
        if lock is None:
            lock = asyncio.Lock()
            self._room_locks[room_key] = lock
        return lock

    def reset_bot_chain(self, room_key: str) -> None:
        """Reset bot-to-bot followup counter when a human speaks in room_key."""
        self._bot_chain_count[room_key] = 0
        self._last_followup_reason.pop(room_key, None)
        clean_rk = str(room_key or "").strip()
        stale_keys = [k for k in self._last_initial_followup_noul if k[2] == clean_rk]
        for k in stale_keys:
            self._last_initial_followup_noul.pop(k, None)

    def get_bot_chain_count(self, room_key: str) -> int:
        """Return current bot-to-bot followup count for room_key."""
        return self._bot_chain_count.get(room_key, 0)

    def record_followup_hop(self, room_key: str, count: int | None = None) -> int:
        """Advance or set the bot-to-bot followup counter for room_key."""
        new_count = (
            max(0, int(count))
            if count is not None
            else self._bot_chain_count.get(room_key, 0) + 1
        )
        self._bot_chain_count[room_key] = new_count
        return new_count

    def get_last_followup_reason(self, room_key: str) -> str:
        """Return the reason recorded by the most recent followup decision."""
        return self._last_followup_reason.get(room_key, "")

    def get_cached_blackboard(
        self,
        room_key: str,
        *,
        world_id: str | None = None,
        world_created_at: str | None = None,
    ) -> SharedBlackboard | None:
        """Return the most recently refreshed shared blackboard snapshot for room_key
        strictly scoped to `(world_id, world_created_at)` (defaulting to the latest
        resolved active-world incarnation)."""
        if world_id is not None and world_created_at is not None:
            key = self._blackboard_cache_key(room_key, world_id, world_created_at)
            return self._latest_blackboards.get(key)
        if world_id is not None:
            clean_wid = str(world_id).strip()
            if clean_wid != self._last_world_context[0]:
                return None
            key = self._blackboard_cache_key(room_key, clean_wid, self._last_world_context[1])
            return self._latest_blackboards.get(key)
        if world_created_at is not None:
            key = self._blackboard_cache_key(
                room_key,
                self._last_world_context[0],
                world_created_at,
            )
            return self._latest_blackboards.get(key)
        key = self._blackboard_cache_key(
            room_key,
            self._last_world_context[0],
            self._last_world_context[1],
        )
        return self._latest_blackboards.get(key)

    async def get_cached_blackboard_for_active_world(
        self,
        room_key: str,
    ) -> SharedBlackboard | None:
        """Resolve live `(active_world_id, active_world_created_at)` from DB and return the cached board."""
        active_world_id, active_world_created_at = await self._resolve_active_world_context()
        return self._latest_blackboards.get(
            self._blackboard_cache_key(room_key, active_world_id, active_world_created_at)
        )

    async def _load_max_bot_chain(self, override: int | None = None) -> int:
        if override is not None:
            return clamp_max_bot_chain(override)
        configured = await self.db.get_config("air_max_bot_chain", DEFAULT_MAX_BOT_CHAIN)
        return clamp_max_bot_chain(configured)

    async def _load_allow_banter(self, override: bool | None = None) -> bool:
        if override is not None:
            return bool(override)
        configured = await self.db.get_config("air_allow_banter", DEFAULT_ALLOW_BANTER)
        return normalize_allow_banter(configured, default=DEFAULT_ALLOW_BANTER)

    async def _load_followup_mode(self, override: str | None = None) -> str:
        if override is not None:
            return normalize_followup_mode(override, default=DEFAULT_FOLLOWUP_MODE)
        configured = await self.db.get_config("air_followup_mode", DEFAULT_FOLLOWUP_MODE)
        return normalize_followup_mode(configured, default=DEFAULT_FOLLOWUP_MODE)

    async def load_relay_config(
        self,
        *,
        max_bot_chain: int | None = None,
        allow_banter: bool | None = None,
        followup_mode: str | None = None,
    ) -> dict[str, Any]:
        """Load normalized multi-character relay settings with old-DB safe defaults."""
        eff_max = await self._load_max_bot_chain(max_bot_chain)
        eff_banter = await self._load_allow_banter(allow_banter)
        eff_mode = await self._load_followup_mode(followup_mode)
        return {
            "max_bot_chain": eff_max,
            "allow_banter": eff_banter,
            "per_char_cap": 2 if eff_banter else 1,
            "followup_mode": eff_mode,
        }

    # ------------------------------------------------------------------
    # Internal metadata resolution
    # ------------------------------------------------------------------

    async def _load_timezone(self) -> ZoneInfo:
        tz_name = str(await self.db.get_config("system_timezone", self.settings.system_timezone))
        try:
            return ZoneInfo(tz_name)
        except Exception:
            logger.warning("Invalid system_timezone=%r in AirCoordinator; falling back to UTC", tz_name)
            return ZoneInfo("UTC")

    async def _load_user_display_name(self) -> str:
        user_persona = await self.db.get_config("user_persona", {"name": "你"})
        if isinstance(user_persona, dict):
            name = str(user_persona.get("name") or "").strip()
            return name or "你"
        return "你"

    async def _load_group_wake_words(
        self,
        override: Sequence[str] | None = None,
    ) -> tuple[str, ...]:
        if override is not None:
            return tuple(str(w).strip() for w in override if str(w).strip())
        configured = await self.db.get_config("air_group_wake_words", None)
        if isinstance(configured, list) and configured:
            cleaned = tuple(str(w).strip() for w in configured if str(w).strip())
            if cleaned:
                return cleaned
        return self.default_group_wake_words

    @staticmethod
    def _extract_char_id(item: str | dict[str, Any] | CharacterProfile) -> str:
        if isinstance(item, CharacterProfile):
            return item.id
        if isinstance(item, dict):
            return str(item.get("id") or item.get("character_id") or "").strip()
        return str(item).strip()

    async def _load_last_spoke_map(
        self,
        room_key: str,
        visible_char_ids: Sequence[str],
        *,
        active_world_id: str | None = None,
        active_world_created_at: str | None = None,
    ) -> dict[str, str]:
        """Determine each character's latest active-world speak timestamp in this co-visible room."""
        char_ids = _dedupe_preserve_order(visible_char_ids)
        if not char_ids:
            return {}

        if active_world_id is None or active_world_created_at is None:
            eff_world_id, eff_world_created_at = await self._resolve_active_world_context()
        else:
            eff_world_id = str(active_world_id).strip()
            eff_world_created_at = str(active_world_created_at).strip()

        last_spoke: dict[str, str] = {}

        def _consider(cid: str, ts: str | None) -> None:
            if not ts:
                return
            cand_dt = _parse_iso_utc(ts)
            if cand_dt is None:
                return
            prev_ts = last_spoke.get(cid)
            prev_dt = _parse_iso_utc(prev_ts) if prev_ts else None
            if prev_dt is None or cand_dt > prev_dt:
                last_spoke[cid] = ts

        placeholders = ",".join("?" for _ in char_ids)
        vis_clauses = " AND ".join(
            "EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)"
            for _ in char_ids
        )
        required_set = set(char_ids)

        # 1. Scan non-recalled co-visible character messages in timeline_messages using
        #    cursor pagination (tm.seq < cursor_seq) + authoritative active-world filtering.
        page_size = max(16, len(char_ids) * 8)
        cursor_seq: int | None = None
        found_chars: set[str] = set()

        while len(found_chars) < len(char_ids):
            params: list[Any] = [room_key, *char_ids, *char_ids]
            cursor_clause = ""
            if cursor_seq is not None:
                cursor_clause = "AND tm.seq < ?"
                params.append(cursor_seq)
            params.append(page_size)

            msg_rows = await self.db.fetchall(
                f"""
                SELECT tm.id, tm.seq, tm.channel, tm.room_id, tm.room_key,
                       tm.sender_id, tm.visible_char_ids_json, tm.metadata_json, tm.created_at
                FROM timeline_messages tm
                WHERE tm.room_key = ?
                  AND tm.recalled_at IS NULL
                  AND tm.sender_type = 'character'
                  AND tm.sender_id IN ({placeholders})
                  AND {vis_clauses}
                  {cursor_clause}
                ORDER BY tm.seq DESC
                LIMIT ?
                """,
                params,
            )
            if not msg_rows:
                break

            world_rows = await self._filter_db_rows_by_active_world(
                msg_rows,
                active_world_id=eff_world_id,
                active_world_created_at=eff_world_created_at,
                room_key=room_key,
                context="last_spoke_map",
            )
            for row in world_rows:
                msg_visible = json.loads(row["visible_char_ids_json"] or "[]")
                if not required_set.issubset(set(msg_visible)):
                    continue
                sid = str(row["sender_id"])
                _consider(sid, row["created_at"])
                found_chars.add(sid)

            if len(msg_rows) < page_size:
                break
            oldest_seq = int(msg_rows[-1]["seq"])
            if cursor_seq is not None and oldest_seq >= cursor_seq:
                break
            cursor_seq = oldest_seq

        # 2. Enrich from character_read_cursors ONLY for characters that have a verified
        #    active-world speak in this room_key (prevents stale cross-world cursors from
        #    inventing presence after slug reuse) and whose cursor seq belongs to active world.
        cursor_candidates = list(found_chars) if eff_world_id else list(char_ids)
        if cursor_candidates:
            cand_ph = ",".join("?" for _ in cursor_candidates)
            cursor_rows = await self.db.fetchall(
                f"""
                SELECT character_id, last_seen_seq, last_spoke_at
                FROM character_read_cursors
                WHERE scope_key = ? AND character_id IN ({cand_ph}) AND last_spoke_at IS NOT NULL
                """,
                [room_key, *cursor_candidates],
            )
            valid_seqs: set[int] | None = None
            if eff_world_id and cursor_rows:
                seq_list = sorted(
                    {
                        int(r["last_seen_seq"])
                        for r in cursor_rows
                        if r["last_seen_seq"] is not None and int(r["last_seen_seq"]) > 0
                    }
                )
                if seq_list:
                    seq_ph = ",".join("?" for _ in seq_list)
                    seq_rows = await self.db.fetchall(
                        f"""
                        SELECT id, seq, channel, room_id, room_key, metadata_json
                        FROM timeline_messages
                        WHERE seq IN ({seq_ph}) AND recalled_at IS NULL
                        """,
                        seq_list,
                    )
                    kept_seq_rows = await self._filter_db_rows_by_active_world(
                        seq_rows,
                        active_world_id=eff_world_id,
                        active_world_created_at=eff_world_created_at,
                        room_key=room_key,
                        context="last_spoke_cursor",
                    )
                    valid_seqs = {int(r["seq"]) for r in kept_seq_rows}
                else:
                    valid_seqs = set()

            for row in cursor_rows:
                if eff_world_id and valid_seqs is not None:
                    c_seq = int(row["last_seen_seq"] or 0)
                    if c_seq > 0 and c_seq not in valid_seqs:
                        continue
                _consider(str(row["character_id"]), row["last_spoke_at"])

        return last_spoke

    async def resolve_profiles(
        self,
        present_characters: Sequence[str | dict[str, Any] | CharacterProfile],
        *,
        room_key: str | None = None,
        now_utc: datetime | None = None,
        active_world_id: str | None = None,
        active_world_created_at: str | None = None,
    ) -> list[CharacterProfile]:
        """Normalize character specs (IDs, dicts, or profiles) and enrich from DB."""
        if active_world_id is None or active_world_created_at is None:
            eff_world_id, eff_world_created_at = await self._resolve_active_world_context()
        else:
            eff_world_id = str(active_world_id).strip()
            eff_world_created_at = str(active_world_created_at).strip()

        ordered_items: list[tuple[str, str | dict[str, Any] | CharacterProfile]] = []
        seen: set[str] = set()
        for item in present_characters:
            cid = self._extract_char_id(item)
            if cid and cid not in seen:
                seen.add(cid)
                ordered_items.append((cid, item))

        if not ordered_items:
            return []

        ids = [cid for cid, _ in ordered_items]
        placeholders = ",".join("?" for _ in ids)
        db_rows = await self.db.fetchall(
            f"""
            SELECT id, name, aliases_json, short_bio, sort_order
            FROM characters
            WHERE id IN ({placeholders})
            """,
            ids,
        )
        by_id = {str(r["id"]): r for r in db_rows}

        last_spoke_map: dict[str, str] = {}
        if room_key:
            last_spoke_map = await self._load_last_spoke_map(
                room_key,
                ids,
                active_world_id=eff_world_id,
                active_world_created_at=eff_world_created_at,
            )

        now_dt = _ensure_utc(now_utc)
        profiles: list[CharacterProfile] = []

        for idx, (cid, raw) in enumerate(ordered_items):
            db_row = by_id.get(cid)
            if isinstance(raw, CharacterProfile):
                name = raw.name or (str(db_row["name"]) if db_row is not None else cid)
                aliases = list(raw.aliases) if raw.aliases else (
                    _parse_aliases(db_row["aliases_json"]) if db_row is not None else []
                )
                short_bio = raw.short_bio or (str(db_row["short_bio"] or "") if db_row is not None else "")
                sort_order = raw.sort_order
                last_spoke_at = raw.last_spoke_at or last_spoke_map.get(cid)
                presence = (
                    _compute_presence_status(last_spoke_at, now_utc=now_dt, active_window_s=self.active_window_s)
                    if last_spoke_at
                    else raw.presence_status
                )
            elif isinstance(raw, dict):
                name = str(raw.get("name") or (db_row["name"] if db_row is not None else cid))
                if "aliases" in raw:
                    aliases = _parse_aliases(raw.get("aliases"))
                elif "aliases_json" in raw:
                    aliases = _parse_aliases(raw.get("aliases_json"))
                elif db_row is not None:
                    aliases = _parse_aliases(db_row["aliases_json"])
                else:
                    aliases = []
                short_bio = str(
                    raw.get("short_bio")
                    if raw.get("short_bio") is not None
                    else (db_row["short_bio"] if db_row is not None else "")
                )
                if "sort_order" in raw and raw["sort_order"] is not None:
                    sort_order = int(raw["sort_order"])
                elif db_row is not None:
                    sort_order = int(db_row["sort_order"])
                else:
                    sort_order = idx
                last_spoke_at = raw.get("last_spoke_at") or last_spoke_map.get(cid)
                presence = (
                    str(raw["presence_status"])
                    if raw.get("presence_status") and not last_spoke_at
                    else _compute_presence_status(
                        last_spoke_at,
                        now_utc=now_dt,
                        active_window_s=self.active_window_s,
                    )
                )
            else:
                if db_row is not None:
                    name = str(db_row["name"])
                    aliases = _parse_aliases(db_row["aliases_json"])
                    short_bio = str(db_row["short_bio"] or "")
                    sort_order = int(db_row["sort_order"])
                else:
                    name = cid
                    aliases = []
                    short_bio = ""
                    sort_order = idx
                last_spoke_at = last_spoke_map.get(cid)
                presence = _compute_presence_status(
                    last_spoke_at,
                    now_utc=now_dt,
                    active_window_s=self.active_window_s,
                )

            profiles.append(
                CharacterProfile(
                    id=cid,
                    name=name,
                    aliases=aliases,
                    short_bio=truncate_short_bio(short_bio),
                    sort_order=sort_order,
                    last_spoke_at=last_spoke_at,
                    presence_status=presence,
                )
            )

        # Canonical stable sort by sort_order ASC, id ASC.
        profiles.sort(key=lambda p: (p.sort_order, p.id))
        return profiles

    async def _resolve_profiles(
        self,
        present_characters: Sequence[str | dict[str, Any] | CharacterProfile],
        *,
        room_key: str | None = None,
        now_utc: datetime | None = None,
    ) -> list[CharacterProfile]:
        """Backwards-compatible internal alias for :meth:`resolve_profiles`."""
        return await self.resolve_profiles(
            present_characters,
            room_key=room_key,
            now_utc=now_utc,
        )

    # ------------------------------------------------------------------
    # Shared blackboard (strict co-visibility isolation)
    # ------------------------------------------------------------------

    async def build_shared_blackboard(
        self,
        room_key: str,
        visible_char_ids: Sequence[str],
        limit: int = DEFAULT_BLACKBOARD_LIMIT,
        *,
        now_utc: datetime | None = None,
    ) -> SharedBlackboard:
        """Build the co-visible, active-world-isolated shared blackboard from non-recalled timeline_messages.

        STRICT ISOLATION:
        - Only messages in `room_key` whose `visible_char_ids_json` contains EVERY character
          in `visible_char_ids` are included, preventing private 1v1 leaks.
        - Uses `tm.seq < cursor_seq` pagination and authoritative world provenance filtering
          (`(active_world_id, active_world_created_at)`) so cross-world rooms, cross-world
          directed reports, deleted `room_id IS NULL` orphan rooms, and prior world incarnations
          are filtered out while ordinary shared `phone:dm:*` / `phone:group` messages remain.
        """
        clean_visible = _dedupe_preserve_order(visible_char_ids)
        now_dt = _ensure_utc(now_utc)
        active_world_id, active_world_created_at = await self._resolve_active_world_context()
        cache_key = self._blackboard_cache_key(room_key, active_world_id, active_world_created_at)
        profiles = await self.resolve_profiles(
            clean_visible,
            room_key=room_key,
            now_utc=now_dt,
            active_world_id=active_world_id,
            active_world_created_at=active_world_created_at,
        )

        if not clean_visible:
            board = SharedBlackboard(
                room_key=room_key,
                visible_char_ids=[],
                entries=[],
                participants=[],
                formatted_text="",
                latest_seq=0,
                world_id=active_world_id,
                world_created_at=active_world_created_at,
            )
            self._latest_blackboards[cache_key] = board
            return board

        local_tz = await self._load_timezone()
        user_display_name = await self._load_user_display_name()
        presence_by_char = {p.id: p.presence_status for p in profiles}
        name_by_char = {p.id: p.name for p in profiles}

        safe_limit = max(1, min(int(limit), 50))
        vis_clauses = " AND ".join(
            "EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)"
            for _ in clean_visible
        )
        required_set = set(clean_visible)
        page_size = max(16, safe_limit * 4)
        cursor_seq: int | None = None
        accepted_desc: list[tuple[Any, list[str]]] = []

        while len(accepted_desc) < safe_limit:
            params: list[Any] = [room_key, *clean_visible]
            cursor_clause = ""
            if cursor_seq is not None:
                cursor_clause = "AND tm.seq < ?"
                params.append(cursor_seq)
            params.append(page_size)

            rows = await self.db.fetchall(
                f"""
                SELECT tm.id, tm.seq, tm.channel, tm.room_id, tm.room_key,
                       tm.sender_type, tm.sender_id,
                       tm.visible_char_ids_json, tm.content, tm.metadata_json,
                       tm.created_at,
                       c.name AS sender_name
                FROM timeline_messages tm
                LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
                WHERE tm.room_key = ?
                  AND tm.recalled_at IS NULL
                  AND {vis_clauses}
                  {cursor_clause}
                ORDER BY tm.seq DESC
                LIMIT ?
                """,
                params,
            )
            if not rows:
                break

            world_rows = await self._filter_db_rows_by_active_world(
                rows,
                active_world_id=active_world_id,
                active_world_created_at=active_world_created_at,
                room_key=room_key,
                context="shared_blackboard",
            )
            for row in world_rows:
                msg_visible = json.loads(row["visible_char_ids_json"] or "[]")
                if not required_set.issubset(set(msg_visible)):
                    logger.critical(
                        "Blackboard isolation safeguard blocked message_id=%s in room_key=%s",
                        row["id"],
                        room_key,
                    )
                    continue
                accepted_desc.append((row, msg_visible))
                if len(accepted_desc) >= safe_limit:
                    break

            if len(rows) < page_size:
                break
            oldest_seq = int(rows[-1]["seq"])
            if cursor_seq is not None and oldest_seq >= cursor_seq:
                break
            cursor_seq = oldest_seq

        entries: list[dict[str, Any]] = []
        lines: list[str] = []
        latest_seq = 0

        for row, msg_visible in reversed(accepted_desc):
            seq = int(row["seq"])
            if seq > latest_seq:
                latest_seq = seq

            sender_type = str(row["sender_type"])
            sender_id = str(row["sender_id"])
            if sender_type == "user":
                sender_name = user_display_name
                presence_status = "在场"
            elif sender_type == "character":
                sender_name = str(row["sender_name"] or name_by_char.get(sender_id) or sender_id)
                presence_status = presence_by_char.get(sender_id, "旁听")
            else:
                sender_name = "系统"
                presence_status = "旁听"

            local_time = _format_local_time(row["created_at"], local_tz)
            content = str(row["content"] or "")
            entry: dict[str, Any] = {
                "id": int(row["id"]),
                "seq": seq,
                "channel": str(row["channel"]),
                "sender_type": sender_type,
                "sender_id": sender_id,
                "sender_name": sender_name,
                "presence_status": presence_status,
                "created_at": str(row["created_at"]),
                "local_time": local_time,
                "content": content,
                "visible_char_ids": msg_visible,
            }
            entries.append(entry)
            compact_content = re.sub(r"\s+", " ", content).strip() or "(空消息)"
            lines.append(f"[{local_time}] {sender_name}({presence_status}): {compact_content}")

        board = SharedBlackboard(
            room_key=room_key,
            visible_char_ids=[p.id for p in profiles],
            entries=entries,
            participants=[p.to_participant_dict() for p in profiles],
            formatted_text="\n".join(lines),
            latest_seq=latest_seq,
            world_id=active_world_id,
            world_created_at=active_world_created_at,
        )
        self._latest_blackboards[cache_key] = board
        return board

    # ------------------------------------------------------------------
    # Level 4 dual-route dedicated decision-model concurrent race
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_route_signature(resolved: Any) -> tuple[str, str | None, str] | None:
        """Extract canonical `(provider_id, provider_key_id, model_id)` from a resolved decision route."""
        if resolved is None:
            return None

        provider_obj: Any = None
        provider_id = ""
        model_id_raw: Any = None
        key_id_raw: Any = None

        if isinstance(resolved, Mapping):
            provider_obj = resolved.get("provider")
            provider_id = str(resolved.get("provider_id") or "").strip()
            model_id_raw = resolved.get("model_id")
            key_id_raw = resolved.get("provider_key_id")
        else:
            provider_obj = getattr(resolved, "provider", None)
            provider_id = str(getattr(resolved, "provider_id", "") or "").strip()
            model_id_raw = getattr(resolved, "model_id", None)
            key_id_raw = getattr(resolved, "provider_key_id", None)

            if provider_obj is None and not provider_id and isinstance(resolved, (tuple, list)) and len(resolved) >= 2:
                provider_obj = resolved[0]
                model_id_raw = resolved[1]

        if provider_obj is not None:
            if isinstance(provider_obj, Mapping):
                if not provider_id:
                    provider_id = str(provider_obj.get("id") or provider_obj.get("provider_id") or "").strip()
                if key_id_raw is None:
                    key_id_raw = provider_obj.get("provider_key_id")
            else:
                if not provider_id:
                    provider_id = str(
                        getattr(provider_obj, "id", "") or getattr(provider_obj, "provider_id", "") or ""
                    ).strip()
                if key_id_raw is None:
                    key_id_raw = getattr(provider_obj, "provider_key_id", None)

        model_id = str(model_id_raw or "").strip()
        if not provider_id or not model_id:
            return None

        provider_key_id = str(key_id_raw).strip() if key_id_raw is not None else None
        if provider_key_id == "":
            provider_key_id = None
        return (provider_id, provider_key_id, model_id)

    @staticmethod
    def _extract_route_protocol_and_enabled(resolved: Any) -> tuple[str | None, bool | None]:
        """Extract `(protocol, enabled)` metadata from a resolved decision route dict or object."""
        if resolved is None:
            return None, None

        protocol_raw: Any = None
        enabled_raw: Any = None
        provider_obj: Any = None

        if isinstance(resolved, Mapping):
            protocol_raw = resolved.get("protocol")
            enabled_raw = resolved.get("enabled")
            provider_obj = resolved.get("provider")
        else:
            protocol_raw = getattr(resolved, "protocol", None)
            enabled_raw = getattr(resolved, "enabled", None)
            provider_obj = getattr(resolved, "provider", None)

        if provider_obj is not None:
            if isinstance(provider_obj, Mapping):
                if protocol_raw is None:
                    protocol_raw = provider_obj.get("protocol")
                if enabled_raw is None:
                    enabled_raw = provider_obj.get("enabled")
            else:
                if protocol_raw is None:
                    protocol_raw = getattr(provider_obj, "protocol", None)
                if enabled_raw is None:
                    enabled_raw = getattr(provider_obj, "enabled", None)

        protocol = str(protocol_raw).strip() if protocol_raw is not None and str(protocol_raw).strip() else None
        enabled = bool(enabled_raw) if enabled_raw is not None else None
        return protocol, enabled

    @staticmethod
    def _extract_decision_response(raw_result: Any) -> tuple[Mapping[str, Any] | None, str | None]:
        """Extract `(answers_mapping, trace_id)` from a DecisionResult object or dict."""
        if raw_result is None:
            return None, None
        if isinstance(raw_result, Mapping):
            raw_tid = raw_result.get("trace_id")
            answers = raw_result.get("answers")
            if answers is None and any(
                k in raw_result
                for k in (
                    "primary_speaker",
                    "should_followup",
                    "next_speaker",
                    "allow_followup",
                    FOLLOWUP_ACTION_QUESTION_KEY,
                )
            ):
                answers = raw_result
        else:
            raw_tid = getattr(raw_result, "trace_id", None)
            answers = getattr(raw_result, "answers", None)

        trace_id = str(raw_tid).strip() if raw_tid else None
        return (answers if isinstance(answers, Mapping) else None), trace_id

    async def _is_valid_decision_route(self, purpose: str, resolved: Any) -> bool:
        """Strictly verify a resolved route uses an enabled decision-compatible provider/model."""
        if resolved is None:
            return False

        protocol, enabled = self._extract_route_protocol_and_enabled(resolved)
        if enabled is False:
            logger.info("Air decision route '%s' is disabled; skipping", purpose)
            return False

        sig = self._extract_route_signature(resolved)
        model_id = sig[2] if sig is not None else None

        if protocol is not None:
            if infer_decision_protocol_for_model(protocol, model_id) is None:
                logger.info(
                    "Air decision route '%s' uses non-decision protocol=%r model_id=%r (allowed=%s); ignoring",
                    purpose,
                    protocol,
                    model_id,
                    sorted(DECISION_PROTOCOLS),
                )
                return False
            return True

        # Defense in depth when a duck-typed route omits `protocol`: cross-check DB if provider exists.
        if sig is not None and self.db is not None:
            try:
                row = await self.db.fetchone(
                    "SELECT protocol, enabled FROM providers WHERE id = ?",
                    (sig[0],),
                )
            except Exception as exc:
                logger.debug("Skipped DB protocol check for provider_id=%s: %s", sig[0], exc)
                row = None
            if row is not None:
                db_proto = str(row["protocol"] or "").strip()
                if not bool(row["enabled"]):
                    logger.info(
                        "Air decision route '%s' provider_id=%s is disabled in DB; skipping",
                        purpose,
                        sig[0],
                    )
                    return False
                if infer_decision_protocol_for_model(db_proto, sig[2]) is None:
                    logger.info(
                        "Air decision route '%s' provider_id=%s uses non-decision protocol=%r model_id=%r (allowed=%s); ignoring",
                        purpose,
                        sig[0],
                        db_proto,
                        sig[2],
                        sorted(DECISION_PROTOCOLS),
                    )
                    return False
        return True

    async def _resolve_route_safe(self, resolve_fn: Callable[..., Any], purpose: str, *, log_label: str) -> Any:
        try:
            res = resolve_fn(purpose)
            if inspect.isawaitable(res):
                res = await res
            return res
        except AppError as exc:
            if exc.code in ("ERR_DECISION_ROUTE_UNCONFIGURED", "ERR_PROTOCOL_PURPOSE_MISMATCH"):
                logger.debug(
                    "%s route '%s' unavailable (code=%s): %s",
                    log_label,
                    purpose,
                    _safe_error_code(exc.code, fallback="APP_ERROR"),
                    _redact_diagnostic_text(exc.message, limit=120),
                )
            else:
                logger.warning(
                    "%s route '%s' unavailable (code=%s): %s",
                    log_label,
                    purpose,
                    _safe_error_code(exc.code, fallback="APP_ERROR"),
                    _redact_diagnostic_text(exc.message, limit=120),
                )
            return None
        except Exception as exc:
            logger.warning(
                "%s route '%s' resolution error (%s): %s",
                log_label,
                purpose,
                type(exc).__name__,
                _redact_diagnostic_text(exc, limit=120),
            )
            return None

    async def _select_judge_purposes(self) -> list[str]:
        """Select active initial Level 4 decision route purpose(s):
        - Inspects `air_judge_a` and `air_judge_b` (with transparent `decision_default` inheritance
          and direct `decision_default` fallback when both are unconfigured; NEVER falls back to `utility_default`).
        - Strictly requires decision-compatible protocol/model via `infer_decision_protocol_for_model`.
        - When both routes resolve to distinct `(provider_id, provider_key_id, model_id)`,
          enables staggered dual-route race; identical targets are deduplicated to one call.
        """
        if self.decision_client is None:
            logger.info("Air initial decision judge disabled: decision_client is not configured")
            return []

        decide_fn = getattr(self.decision_client, "decide", None)
        if not callable(decide_fn):
            logger.warning("Air initial decision judge disabled: decision_client lacks decide() method")
            return []

        resolve_fn = getattr(self.decision_client, "resolve_decision_route", None)
        if not callable(resolve_fn):
            # Minimal duck-typed test stub implementing decide(purpose=...) without route resolution.
            return list(_JUDGE_PURPOSES)

        available: list[str] = []
        seen_signatures: dict[tuple[str, str | None, str], str] = {}

        for purpose in _JUDGE_PURPOSES:
            res = await self._resolve_route_safe(resolve_fn, purpose, log_label="Air decision judge")
            if res is None:
                logger.info(
                    "Air decision judge route '%s' unconfigured or not bound to decision protocols; skipping",
                    purpose,
                )
                continue

            if not await self._is_valid_decision_route(purpose, res):
                continue

            sig = self._extract_route_signature(res)
            if sig is not None and sig in seen_signatures:
                logger.info(
                    "Air decision judge route '%s' resolved to identical target %s as '%s'; "
                    "deduplicating to single call",
                    purpose,
                    sig,
                    seen_signatures[sig],
                )
                continue
            if sig is not None:
                seen_signatures[sig] = purpose
            available.append(purpose)

        # Compatibility fallback: when neither air_judge_a nor air_judge_b resolved (e.g., stub or
        # route map exposing only `decision_default`), check `decision_default` directly.
        if not available:
            default_res = await self._resolve_route_safe(
                resolve_fn,
                _DECISION_DEFAULT_PURPOSE,
                log_label="Air decision judge",
            )
            if default_res is not None and await self._is_valid_decision_route(
                _DECISION_DEFAULT_PURPOSE, default_res
            ):
                available.append(_DECISION_DEFAULT_PURPOSE)

        if not available:
            logger.info(
                "Air initial decision judge disabled/unconfigured for decision protocols; "
                "falling back to local safe policy"
            )
        return available

    async def _select_followup_judge_purpose(self) -> str | None:
        """Resolve followup decision route in order: `air_judge_b` -> `air_judge_a` -> `decision_default`.

        NEVER falls back to `utility_default` or ordinary chat protocols. Returns `None` with
        a clear INFO log when no route is bound to decision-compatible protocol/model, allowing
        `decide_followup_speaker` to degrade smoothly to `_decide_followup_by_rule`.
        """
        if self.decision_client is None:
            logger.info(
                "Air followup judge disabled/unconfigured for decision protocols "
                "(decision_client is None); falling back to rule mode"
            )
            return None

        decide_fn = getattr(self.decision_client, "decide", None)
        if not callable(decide_fn):
            logger.warning(
                "Air followup judge disabled: decision_client lacks decide() method; "
                "falling back to rule mode"
            )
            return None

        resolve_fn = getattr(self.decision_client, "resolve_decision_route", None)
        if not callable(resolve_fn):
            # Minimal duck-typed test stub implementing decide(purpose=...) without route resolution.
            return "air_judge_b"

        for purpose in (*_FOLLOWUP_JUDGE_PURPOSES, _DECISION_DEFAULT_PURPOSE):
            res = await self._resolve_route_safe(resolve_fn, purpose, log_label="Air followup decision")
            if res is None:
                continue
            if await self._is_valid_decision_route(purpose, res):
                return purpose

        logger.info(
            "Air followup judge disabled/unconfigured for decision protocols; "
            "falling back to rule mode"
        )
        return None

    async def _find_alternate_followup_purpose(
        self,
        primary_purpose: str,
        *,
        quiet: bool = False,
    ) -> str | None:
        """Return an alternate followup route (e.g. `air_judge_a` when `air_judge_b` fails)
        ONLY if it resolves to a valid decision route with a DISTINCT `(provider_id, provider_key_id, model_id)`.
        """
        if primary_purpose != "air_judge_b":
            return None
        if self.decision_client is None:
            return None
        resolve_fn = getattr(self.decision_client, "resolve_decision_route", None)
        if not callable(resolve_fn):
            return None

        primary_res = await self._resolve_route_safe(
            resolve_fn, primary_purpose, log_label="Air followup primary"
        )
        primary_sig = self._extract_route_signature(primary_res)
        if primary_sig is None:
            return None

        alt_purpose = "air_judge_a"
        alt_res = await self._resolve_route_safe(
            resolve_fn, alt_purpose, log_label="Air followup alternate"
        )
        if alt_res is None:
            return None
        if not await self._is_valid_decision_route(alt_purpose, alt_res):
            return None
        alt_sig = self._extract_route_signature(alt_res)
        if alt_sig is None or alt_sig == primary_sig:
            log_fn = logger.debug if quiet else logger.info
            log_fn(
                "Air followup alternate route '%s' matches primary target %s; skipping cross-route retry",
                alt_purpose,
                primary_sig,
            )
            return None
        return alt_purpose

    async def has_followup_judge_route(self) -> bool:
        """Return True if a dedicated decision followup route (`air_judge_b` / `air_judge_a` / `decision_default`) is usable."""
        return (await self._select_followup_judge_purpose()) is not None

    async def _invoke_single_judge(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, dict[str, Any]],
        manifest: dict[str, Any],
        timeout_s: float,
        valid_char_ids: Sequence[str],
        cancel_event: asyncio.Event,
        allow_silent: bool = False,
        silent_prob_threshold: float | None = None,
        allow_address_all: bool = True,
        allow_fallback: bool = True,
    ) -> _JudgeAttemptResult:
        """Invoke one dedicated decision route and interpret its structured answers."""
        decide_fn = getattr(self.decision_client, "decide", None)
        if not callable(decide_fn):
            return _JudgeAttemptResult(
                purpose=purpose,
                ok=False,
                error_code="ERR_DECISION_CLIENT_UNAVAILABLE",
                error="ERR_DECISION_CLIENT_UNAVAILABLE: decision_client lacks decide() method",
            )

        candidate_kwargs: dict[str, Any] = {
            "purpose": purpose,
            "state": state,
            "questions": questions,
            "timeout_s": timeout_s,
            "cancel_event": cancel_event,
            "manifest": manifest,
            "allow_fallback": allow_fallback,
            "task": "air_initial",
        }

        sig = inspect.signature(decide_fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        call_kwargs = (
            candidate_kwargs
            if has_var_kw
            else {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        )

        trace_id: str | None = None
        try:
            decision_res = await decide_fn(**call_kwargs)
            answers, trace_id = self._extract_decision_response(decision_res)
            if answers is None:
                raise ValueError("decision response missing answers mapping")
            targets, followup, reason = interpret_initial_air_decision(
                answers,
                valid_char_ids,
                allow_silent=allow_silent,
                silent_prob_threshold=silent_prob_threshold,
                allow_address_all=allow_address_all,
            )
            followup_noul = _extract_noul(answers.get("allow_followup"))
            return _JudgeAttemptResult(
                purpose=purpose,
                ok=True,
                trace_id=trace_id,
                targets=targets,
                followup=followup,
                followup_noul=followup_noul,
                reason=reason,
            )
        except asyncio.CancelledError:
            raise
        except AppError as exc:
            if trace_id is None and isinstance(exc.detail, dict) and exc.detail.get("trace_id"):
                trace_id = str(exc.detail["trace_id"])
            safe_code = _safe_error_code(exc.code, fallback="APP_ERROR")
            safe_summary = _redact_diagnostic_text(exc.message, limit=120)
            return _JudgeAttemptResult(
                purpose=purpose,
                ok=False,
                trace_id=trace_id,
                error_code=safe_code,
                error=f"{safe_code}: {safe_summary}" if safe_summary else safe_code,
            )
        except Exception as exc:
            safe_code = _safe_error_code(type(exc).__name__, fallback="ERROR")
            safe_summary = _redact_diagnostic_text(exc, limit=120)
            return _JudgeAttemptResult(
                purpose=purpose,
                ok=False,
                trace_id=trace_id,
                error_code=safe_code,
                error=f"{safe_code}: {safe_summary}" if safe_summary else safe_code,
            )

    @staticmethod
    def _pick_fallback_recent(
        profiles: Sequence[CharacterProfile],
        blackboard: SharedBlackboard,
    ) -> str:
        """Select the most recently spoken present character, or first by sort_order."""
        valid_ids = {p.id for p in profiles}

        latest_seq_by_char: dict[str, int] = {}
        for entry in reversed(blackboard.entries):
            if entry.get("sender_type") == "character":
                sid = str(entry.get("sender_id") or "")
                if sid in valid_ids and sid not in latest_seq_by_char:
                    latest_seq_by_char[sid] = int(entry.get("seq") or 0)

        best_id: str | None = None
        best_key: tuple[datetime, int] | None = None
        min_dt = datetime.min.replace(tzinfo=timezone.utc)

        for p in profiles:
            dt = _parse_iso_utc(p.last_spoke_at)
            seq = latest_seq_by_char.get(p.id, -1)
            if dt is None and seq < 0:
                continue
            key = (dt or min_dt, seq)
            if best_key is None or key > best_key:
                best_key = key
                best_id = p.id

        # No speaking history in this room -> first present character by sort_order.
        return best_id if best_id is not None else profiles[0].id

    async def _run_level4_judge_race(
        self,
        *,
        room_key: str,
        user_message: str,
        profiles: Sequence[CharacterProfile],
        blackboard: SharedBlackboard,
        timeout_s: float,
        reply_to: dict[str, Any] | None = None,
        quoted_profile: CharacterProfile | None = None,
        cancel_event: asyncio.Event | None = None,
        trigger_context: str | None = None,
        allow_silent: bool = False,
        hedge_delay_s: float | None = None,
        judge_purposes: Sequence[str] | None = None,
        matched_wake_word: str | None = None,
        alias_hits: Sequence[tuple[int, str, str]] | None = None,
    ) -> AirDecision:
        """Run staggered dual-route decision race across active routes with FIRST_COMPLETED & safe fallback."""
        start_mono = time.monotonic()
        if cancel_event is not None and cancel_event.is_set():
            logger.info(
                "air_interrupted room_key=%s stage=level4_judge_before_dispatch latency_ms=0",
                room_key,
            )
            return AirDecision(
                targets=[],
                followup=False,
                level="cancelled",
                reason="cancelled",
                judge_trace_ids=[],
                fallback_used=False,
            )

        valid_char_ids = [p.id for p in profiles]
        purposes = (
            list(judge_purposes)
            if judge_purposes is not None
            else await self._select_judge_purposes()
        )

        if not purposes:
            fallback_id = (
                quoted_profile.id
                if quoted_profile is not None
                else self._pick_fallback_recent(profiles, blackboard)
            )
            logger.warning(
                "Air decision judge unavailable (no configured decision routes) for room_key=%s; "
                "falling back to fallback_recent=%s",
                room_key,
                fallback_id,
            )
            return AirDecision(
                targets=[fallback_id],
                followup=False,
                level="fallback_recent",
                reason="no_decision_routes_configured",
                judge_trace_ids=[],
                fallback_used=True,
            )

        clean_trigger = str(trigger_context or "").strip()
        is_tv_companion = _TV_COMPANION_TRIGGER_MARKER in clean_trigger
        effective_allow_silent = bool(allow_silent) or is_tv_companion
        effective_allow_address_all = (not clean_trigger) and len(profiles) >= 2
        silent_prob_threshold = (
            DEFAULT_SILENT_PROB_THRESHOLD_AMBIENT
            if is_tv_companion
            else DEFAULT_SILENT_PROB_THRESHOLD_NORMAL
        )
        profile_by_id = {p.id: p for p in profiles}
        matched_alias_names: list[str] = []
        for _, cid, term in (alias_hits or ()):
            prof = profile_by_id.get(cid)
            if prof is not None and prof.name and term != prof.name:
                matched_alias_names.append(f"{term}（{prof.name}）")
            else:
                matched_alias_names.append(term)

        safe_reply_to = reply_to
        effective_quoted_profile = quoted_profile
        if reply_to is not None:
            if blackboard.world_id:
                eff_wid = blackboard.world_id
                eff_wca = blackboard.world_created_at
            else:
                eff_wid, eff_wca = await self._resolve_active_world_context()
            safe_reply_to = await self._sanitize_reply_to_for_world(
                reply_to,
                room_key=room_key,
                required_char_ids=valid_char_ids,
                active_world_id=eff_wid,
                active_world_created_at=eff_wca,
            )
            if safe_reply_to is None:
                effective_quoted_profile = None

        state, questions = build_initial_air_decision_request(
            blackboard,
            profiles,
            user_message,
            reply_to=safe_reply_to,
            quoted_profile=effective_quoted_profile,
            trigger_context=clean_trigger or None,
            allow_silent=effective_allow_silent,
            matched_wake_word=matched_wake_word,
            matched_alias_names=matched_alias_names or None,
            allow_address_all=effective_allow_address_all,
        )

        base_manifest: dict[str, Any] = {
            "component": "air_coordinator",
            "mode": "decision",
            "task": "air_initial",
            "room_key": room_key,
            "present_character_ids": valid_char_ids,
            "blackboard_count": len(blackboard.entries),
            "blackboard_latest_seq": blackboard.latest_seq,
            "judge_purposes": list(purposes),
            "question_keys": list(questions.keys()),
            "allow_silent": effective_allow_silent,
            "allow_address_all": effective_allow_address_all,
            "slots": [
                {
                    "slot_key": "air_decision_state",
                    "chars": len(state),
                    "rendered_text": state,
                },
            ],
        }
        if clean_trigger:
            base_manifest["trigger_context"] = clean_trigger

        loop = asyncio.get_running_loop()
        effective_timeout = max(0.05, float(timeout_s))
        effective_hedge_delay = max(
            0.0,
            float(self.hedge_delay_s if hedge_delay_s is None else hedge_delay_s),
        )
        deadline = loop.time() + effective_timeout

        tasks: dict[asyncio.Task[Any], tuple[str, asyncio.Event]] = {}
        pending: set[asyncio.Task[Any]] = set()

        # When racing multiple distinct routes (A/B hedging), AirCoordinator orchestrates failover
        # itself -> disable client-side fallback to avoid blocking early failover or duplicate calls.
        branch_allow_fallback = len(purposes) <= 1

        def _launch_purpose(purpose: str) -> None:
            rem_budget = max(0.05, deadline - loop.time())
            cancel_ev = asyncio.Event()
            manifest_copy = dict(base_manifest)
            manifest_copy["purpose"] = purpose
            task = asyncio.create_task(
                self._invoke_single_judge(
                    purpose=purpose,
                    state=state,
                    questions=questions,
                    manifest=manifest_copy,
                    timeout_s=min(effective_timeout, rem_budget),
                    valid_char_ids=valid_char_ids,
                    cancel_event=cancel_ev,
                    allow_silent=effective_allow_silent,
                    silent_prob_threshold=silent_prob_threshold,
                    allow_address_all=effective_allow_address_all,
                    allow_fallback=branch_allow_fallback,
                ),
                name=f"air-judge-{purpose}",
            )
            tasks[task] = (purpose, cancel_ev)
            pending.add(task)

        # Launch primary route immediately; stage backup route(s) for staggered hedging.
        _launch_purpose(purposes[0])
        unlaunched_purposes: list[str] = list(purposes[1:])
        hedge_at: float | None = None
        if unlaunched_purposes:
            if effective_hedge_delay <= 0.0:
                while unlaunched_purposes:
                    _launch_purpose(unlaunched_purposes.pop(0))
            else:
                hedge_at = loop.time() + effective_hedge_delay

        cancel_waiter: asyncio.Task[Any] | None = (
            asyncio.create_task(cancel_event.wait(), name="air-judge-cancel-waiter")
            if cancel_event is not None
            else None
        )
        trace_ids: list[str] = []
        failure_reasons: list[str] = []
        log_failure_summaries: list[str] = []

        def _consume_late_race_exception(task: asyncio.Task[Any]) -> None:
            if task.cancelled():
                return
            try:
                exc = task.exception()
            except asyncio.CancelledError:
                return
            if exc is not None:
                logger.debug(
                    "Swallowed late exception from cancelled air judge task (room_key=%s): %s: %s",
                    room_key,
                    type(exc).__name__,
                    _redact_diagnostic_text(exc, limit=120),
                )

        async def _cancel_remaining(remaining_tasks: set[asyncio.Task[Any]]) -> None:
            if not remaining_tasks:
                return
            for t in remaining_tasks:
                p_name, c_ev = tasks[t]
                c_ev.set()
                if not t.done():
                    t.cancel()
                    logger.debug("Cancelled slower/timed-out air decision task: %s", p_name)
            # Reap cancelled tasks cleanly without letting a misbehaving task stall shutdown.
            done_reap, still_running = await asyncio.wait(remaining_tasks, timeout=0.25)
            for t in done_reap:
                if not t.cancelled():
                    _ = t.exception()
            if still_running:
                for t in still_running:
                    t.add_done_callback(_consume_late_race_exception)
                logger.warning(
                    "Some cancelled air decision tasks did not exit within 250ms: %s",
                    [tasks[t][0] for t in still_running],
                )

        try:
            while pending or unlaunched_purposes:
                if cancel_event is not None and cancel_event.is_set():
                    await _cancel_remaining(pending)
                    pending = set()
                    logger.info(
                        "air_interrupted room_key=%s stage=level4_judge latency_ms=%d",
                        room_key,
                        int((time.monotonic() - start_mono) * 1000),
                    )
                    return AirDecision(
                        targets=[],
                        followup=False,
                        level="cancelled",
                        reason="cancelled",
                        judge_trace_ids=trace_ids,
                        fallback_used=False,
                    )

                now_loop = loop.time()
                remaining_s = deadline - now_loop
                if remaining_s <= 0:
                    failure_reasons.append("judge_timeout")
                    log_failure_summaries.append(f"timeout({effective_timeout:.2f}s)")
                    break

                # If primary failed early before hedge delay, immediately launch next backup route.
                if not pending and unlaunched_purposes:
                    next_backup = unlaunched_purposes.pop(0)
                    logger.debug(
                        "Primary air decision route failed early in room_key=%s; launching backup '%s' immediately",
                        room_key,
                        next_backup,
                    )
                    _launch_purpose(next_backup)
                    hedge_at = (
                        loop.time() + effective_hedge_delay
                        if (unlaunched_purposes and effective_hedge_delay > 0.0)
                        else None
                    )
                    continue

                wait_timeout = remaining_s
                if unlaunched_purposes and hedge_at is not None:
                    until_hedge = hedge_at - now_loop
                    if until_hedge <= 0:
                        next_backup = unlaunched_purposes.pop(0)
                        logger.debug(
                            "Air decision hedge delay %.2fs elapsed in room_key=%s; launching backup '%s'",
                            effective_hedge_delay,
                            room_key,
                            next_backup,
                        )
                        _launch_purpose(next_backup)
                        hedge_at = (
                            loop.time() + effective_hedge_delay
                            if (unlaunched_purposes and effective_hedge_delay > 0.0)
                            else None
                        )
                        continue
                    wait_timeout = min(remaining_s, until_hedge)

                wait_set: set[asyncio.Task[Any]] = set(pending)
                if cancel_waiter is not None:
                    wait_set.add(cancel_waiter)

                done, _still_waiting = await asyncio.wait(
                    wait_set,
                    timeout=wait_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    if loop.time() >= deadline:
                        failure_reasons.append("judge_timeout")
                        log_failure_summaries.append(f"timeout({effective_timeout:.2f}s)")
                        break
                    # Hedge window elapsed without primary returning -> launch backup on next iteration.
                    continue

                if cancel_waiter is not None and cancel_waiter in done and cancel_event is not None and cancel_event.is_set():
                    pending.difference_update(done - {cancel_waiter})
                    await _cancel_remaining(pending)
                    pending = set()
                    logger.info(
                        "air_interrupted room_key=%s stage=level4_judge latency_ms=%d",
                        room_key,
                        int((time.monotonic() - start_mono) * 1000),
                    )
                    return AirDecision(
                        targets=[],
                        followup=False,
                        level="cancelled",
                        reason="cancelled",
                        judge_trace_ids=trace_ids,
                        fallback_used=False,
                    )

                judge_done = {t for t in done if t is not cancel_waiter}
                pending.difference_update(judge_done)

                for finished in judge_done:
                    purpose_name, _ = tasks[finished]
                    if finished.cancelled():
                        failure_reasons.append("judge_cancelled")
                        log_failure_summaries.append(f"{purpose_name}:cancelled")
                        continue
                    exc = finished.exception()
                    if exc is not None:
                        exc_code = _safe_error_code(type(exc).__name__, fallback="ERROR")
                        logger.warning(
                            "Air decision judge '%s' raised unexpected error in room_key=%s (%s): %s",
                            purpose_name,
                            room_key,
                            exc_code,
                            _redact_diagnostic_text(exc, limit=120),
                        )
                        failure_reasons.append(_format_judge_error_reason(exc_code))
                        log_failure_summaries.append(f"{purpose_name}:{exc_code}")
                        continue

                    attempt: _JudgeAttemptResult = finished.result()
                    if attempt.trace_id:
                        trace_ids.append(attempt.trace_id)

                    if not attempt.ok:
                        safe_code = _safe_error_code(attempt.error_code, fallback="UNKNOWN")
                        logger.warning(
                            "Air decision judge '%s' failed/invalid in room_key=%s (trace_id=%s, code=%s): %s",
                            attempt.purpose,
                            room_key,
                            attempt.trace_id,
                            safe_code,
                            attempt.error,
                        )
                        failure_reasons.append(
                            _format_judge_error_reason(safe_code, attempt.trace_id)
                        )
                        log_failure_summaries.append(
                            f"{attempt.purpose}:{safe_code}"
                            + (f"(trace={attempt.trace_id})" if attempt.trace_id else "")
                        )
                        continue

                    # Winner found: immediately cancel any slower decision task(s)!
                    await _cancel_remaining(pending)
                    pending = set()

                    if not attempt.targets:
                        logger.info(
                            "Air decision judge '%s' returned Level 5 silent decision for room_key=%s: %s",
                            attempt.purpose,
                            room_key,
                            attempt.reason,
                        )
                        return AirDecision(
                            targets=[],
                            followup=False,
                            level="level5_silent",
                            reason=attempt.reason or f"{attempt.purpose}:silent",
                            judge_trace_ids=trace_ids,
                            fallback_used=False,
                            followup_noul=attempt.followup_noul,
                        )

                    return AirDecision(
                        targets=attempt.targets,
                        followup=attempt.followup,
                        level="level4_judge",
                        reason=attempt.reason or f"{attempt.purpose}:selected",
                        judge_trace_ids=trace_ids,
                        fallback_used=False,
                        followup_noul=attempt.followup_noul,
                    )
        finally:
            if cancel_waiter is not None and not cancel_waiter.done():
                cancel_waiter.cancel()
                try:
                    await cancel_waiter
                except asyncio.CancelledError:
                    pass
            if pending:
                await _cancel_remaining(pending)

        deduped_reasons = _dedupe_preserve_order(failure_reasons)
        safe_reason = ";".join(deduped_reasons) if deduped_reasons else "judge_error"
        log_summary = "; ".join(log_failure_summaries) if log_failure_summaries else "all_judges_failed"

        valid_id_set = set(valid_char_ids)
        alias_targets = _dedupe_preserve_order(
            cid for _, cid, _ in (alias_hits or ()) if cid in valid_id_set
        )
        if quoted_profile is not None:
            fallback_level = "fallback_recent"
            fallback_targets = [quoted_profile.id]
            fallback_desc = f"fallback_recent={quoted_profile.id}"
        elif matched_wake_word is not None:
            fallback_level = "fallback_group_wake"
            fallback_targets = [p.id for p in profiles]
            fallback_desc = f"fallback_group_wake({matched_wake_word})"
        elif alias_targets:
            fallback_level = "fallback_alias_mention"
            fallback_targets = alias_targets
            fallback_desc = f"fallback_alias_mention={alias_targets}"
        else:
            fallback_id = self._pick_fallback_recent(profiles, blackboard)
            fallback_level = "fallback_recent"
            fallback_targets = [fallback_id]
            fallback_desc = f"fallback_recent={fallback_id}"

        logger.warning(
            "All air decision judges failed/timed out in room_key=%s (%s); "
            "falling back to %s",
            room_key,
            log_summary,
            fallback_desc,
        )
        return AirDecision(
            targets=fallback_targets,
            followup=False,
            level=fallback_level,
            reason=safe_reason,
            judge_trace_ids=trace_ids,
            fallback_used=True,
        )

    # ------------------------------------------------------------------
    # Five-level wake-up funnel
    # ------------------------------------------------------------------

    @staticmethod
    def _log_decision(
        *,
        room_key: str,
        present_count: int,
        decision: AirDecision,
    ) -> AirDecision:
        logger.info(
            "air_decision room_key=%s present_count=%d level=%s targets=%s followup=%s reason=%s",
            room_key,
            present_count,
            decision.level,
            decision.targets,
            decision.followup,
            decision.reason,
        )
        return decision

    async def decide_speakers(
        self,
        room_key: str,
        user_message: str,
        present_characters: Sequence[str | dict[str, Any] | CharacterProfile],
        *,
        group_wake_words: Sequence[str] | None = None,
        judge_timeout_s: float | None = None,
        blackboard_limit: int = DEFAULT_BLACKBOARD_LIMIT,
        now_utc: datetime | None = None,
        reply_to: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        trigger_context: str | None = None,
        allow_silent: bool = False,
        hedge_delay_s: float | None = None,
    ) -> AirDecision:
        """Execute the 5-level speaker selection funnel (with single-character 0-cost bypass)."""
        active_world_id, active_world_created_at = await self._resolve_active_world_context()
        world_room_key = self._blackboard_cache_key(
            room_key,
            active_world_id,
            active_world_created_at,
        )
        self._last_initial_followup_noul.pop(world_room_key, None)
        deduped_ids = _dedupe_preserve_order(
            self._extract_char_id(item) for item in present_characters
        )

        # Level 0: Single-character 0-overhead bypass (0 LLM calls, 0 judge overhead).
        if len(deduped_ids) == 0:
            return self._log_decision(
                room_key=room_key,
                present_count=0,
                decision=AirDecision(
                    targets=[],
                    followup=False,
                    level="single_bypass",
                    reason="no_present_characters",
                    judge_trace_ids=[],
                    fallback_used=False,
                ),
            )
        if len(deduped_ids) == 1:
            return self._log_decision(
                room_key=room_key,
                present_count=1,
                decision=AirDecision(
                    targets=[deduped_ids[0]],
                    followup=False,
                    level="single_bypass",
                    reason="single_character_bypass",
                    judge_trace_ids=[],
                    fallback_used=False,
                ),
            )

        now_dt = _ensure_utc(now_utc)
        profiles = await self.resolve_profiles(
            present_characters,
            room_key=room_key,
            now_utc=now_dt,
            active_world_id=active_world_id,
            active_world_created_at=active_world_created_at,
        )
        present_count = len(profiles)
        if present_count <= 1:
            return self._log_decision(
                room_key=room_key,
                present_count=present_count,
                decision=AirDecision(
                    targets=[profiles[0].id] if profiles else [],
                    followup=False,
                    level="single_bypass",
                    reason="single_character_bypass",
                    judge_trace_ids=[],
                    fallback_used=False,
                ),
            )

        clean_trigger = str(trigger_context or "").strip()
        effective_message = clean_trigger if clean_trigger else user_message

        # Level 1 (0ms): Explicit @name / @alias ordered by '@' appearance index.
        at_hits = match_explicit_mentions(effective_message, profiles)
        if at_hits:
            targets = [cid for _, cid, _ in at_hits]
            matched_terms = [term for _, _, term in at_hits]
            return self._log_decision(
                room_key=room_key,
                present_count=present_count,
                decision=AirDecision(
                    targets=targets,
                    followup=False,
                    level="level1_at_mention",
                    reason=f"explicit_at_mention:{','.join(matched_terms)}",
                    judge_trace_ids=[],
                    fallback_used=False,
                ),
            )

        safe_reply_to = await self._sanitize_reply_to_for_world(
            reply_to,
            room_key=room_key,
            required_char_ids=[p.id for p in profiles],
            active_world_id=active_world_id,
            active_world_created_at=active_world_created_at,
        )
        quoted_profile = _resolve_quoted_profile(safe_reply_to, profiles)

        # Probe active decision routes ONCE and reuse in Level 4 to avoid duplicate DB lookups.
        judge_purposes = await self._select_judge_purposes()

        if not judge_purposes:
            # No active decision model configured: preserve 100% of original 0ms rule funnel
            # (Level 2 group wake -> Level 3 alias mention -> Level 3.5 reply quote -> fallback_recent).
            wake_words = await self._load_group_wake_words(group_wake_words)
            group_word = match_group_wake_words(effective_message, wake_words)
            if group_word is not None:
                return self._log_decision(
                    room_key=room_key,
                    present_count=present_count,
                    decision=AirDecision(
                        targets=[p.id for p in profiles],
                        followup=False,
                        level="level2_group_wake",
                        reason=f"group_wake_word:{group_word}",
                        judge_trace_ids=[],
                        fallback_used=False,
                    ),
                )

            alias_hits_rule = match_alias_mentions(effective_message, profiles)
            if alias_hits_rule:
                targets = [cid for _, cid, _ in alias_hits_rule]
                matched_terms = [term for _, _, term in alias_hits_rule]
                return self._log_decision(
                    room_key=room_key,
                    present_count=present_count,
                    decision=AirDecision(
                        targets=targets,
                        followup=False,
                        level="level3_alias_mention",
                        reason=f"alias_mention:{','.join(matched_terms)}",
                        judge_trace_ids=[],
                        fallback_used=False,
                    ),
                )

        # Level 3.5 (0ms): Direct quote of an in-room character's message prioritizes that character
        # (ahead of Level 4 when decision routes are configured; after Level 2/3 when unconfigured).
        if quoted_profile is not None:
            logger.info(
                "AirCoordinator prioritized quoted speaker %s (%s) in room_key=%s",
                quoted_profile.id,
                quoted_profile.name,
                room_key,
            )
            return self._log_decision(
                room_key=room_key,
                present_count=present_count,
                decision=AirDecision(
                    targets=[quoted_profile.id],
                    followup=False,
                    level="level3_reply_quote",
                    reason=f"用户本轮直接引用了 {quoted_profile.name} 的消息",
                    judge_trace_ids=[],
                    fallback_used=False,
                ),
            )

        # Active decision model configured: collect 0ms lexical hints for Level 4 semantic
        # disambiguation (and graceful fallback if all decision routes fail/timeout).
        matched_wake_word: str | None = None
        alias_hits: list[tuple[int, str, str]] = []
        if judge_purposes:
            if not clean_trigger:
                wake_words = await self._load_group_wake_words(group_wake_words)
                matched_wake_word = match_group_wake_words(effective_message, wake_words)
            alias_hits = match_alias_mentions(effective_message, profiles)

        # Level 4: Dedicated decision-model concurrent race judge (with graceful fallback).
        blackboard = await self.build_shared_blackboard(
            room_key,
            [p.id for p in profiles],
            limit=blackboard_limit,
            now_utc=now_dt,
        )
        effective_timeout = self.judge_timeout_s if judge_timeout_s is None else float(judge_timeout_s)
        decision = await self._run_level4_judge_race(
            room_key=room_key,
            user_message=user_message,
            profiles=profiles,
            blackboard=blackboard,
            timeout_s=effective_timeout,
            reply_to=safe_reply_to,
            quoted_profile=quoted_profile,
            cancel_event=cancel_event,
            trigger_context=clean_trigger or None,
            allow_silent=allow_silent,
            hedge_delay_s=hedge_delay_s,
            judge_purposes=judge_purposes,
            matched_wake_word=matched_wake_word,
            alias_hits=alias_hits,
        )
        self._last_initial_followup_noul[world_room_key] = decision.followup_noul
        return self._log_decision(
            room_key=room_key,
            present_count=present_count,
            decision=decision,
        )

    # ------------------------------------------------------------------
    # Controlled bot-to-bot followup evaluation & director judge
    # ------------------------------------------------------------------

    async def collect_initial_followup_queue(
        self,
        *,
        room_key: str,
        initial_replies: Sequence[str],
        present_characters: Sequence[str | dict[str, Any] | CharacterProfile],
        spoken_ids: Iterable[str],
        explicit_only: bool = False,
    ) -> list[str]:
        """Scan all non-silent initial replies and collect mentioned unspoken peers in order."""
        if not initial_replies:
            return []
        profiles = await self.resolve_profiles(present_characters, room_key=room_key)
        spoken_set = {str(cid) for cid in spoken_ids}
        queue: list[str] = []
        seen: set[str] = set()
        for text in initial_replies:
            for peer_id in extract_mentioned_peers(
                text,
                profiles,
                exclude_ids=spoken_set,
                explicit_only=explicit_only,
            ):
                if peer_id not in seen:
                    seen.add(peer_id)
                    queue.append(peer_id)
        return queue

    def _decide_followup_by_rule(
        self,
        *,
        room_key: str,
        speak_counts: dict[str, int],
        last_speaker_id: str,
        safe_eligible: Sequence[CharacterProfile],
        match_profiles: Sequence[CharacterProfile],
        latest_reply_text: str,
        hop_initial_followup: bool,
        pending_queue: list[str],
        recent_messages: Sequence[dict[str, Any]] | None,
        allow_banter: bool,
        path: str = "rule",
    ) -> FollowupDecision:
        """0ms deterministic followup rule engine:
        1. Unspoken peer mentioned (queued or in `latest_reply_text`) -> `style="answer"`
        2. Spoken-once peer (`!= last_speaker_id`, `allow_banter=True`) mentioned -> `style="banter"`
        3. `hop_initial_followup=True` -> least-recently-spoken unspoken peer (`style="add_on"`)
        4. Otherwise stop (`None`).
        """
        eligible_ids = {p.id for p in safe_eligible}
        unspoken_profiles = [p for p in safe_eligible if speak_counts.get(p.id, 0) == 0]
        unspoken_ids = {p.id for p in unspoken_profiles}

        # 1. Check already-queued unspoken peers first.
        for idx, cid in enumerate(pending_queue):
            if cid in unspoken_ids:
                picked_id = pending_queue.pop(idx)
                return FollowupDecision(
                    next_char_id=picked_id,
                    style="answer",
                    reason="peer_mentioned",
                    path=path,
                    latency_ms=0,
                )

        # 2. Extract newly mentioned peers from latest_reply_text (longest-match safe).
        newly_mentioned = (
            extract_mentioned_peers(
                latest_reply_text,
                match_profiles,
                exclude_ids={last_speaker_id},
                explicit_only=False,
            )
            if (latest_reply_text and not is_silent_reply(latest_reply_text))
            else []
        )
        newly_unspoken = [cid for cid in newly_mentioned if cid in unspoken_ids]
        if newly_unspoken:
            existing = set(pending_queue)
            for cid in newly_unspoken:
                if cid not in existing:
                    existing.add(cid)
                    pending_queue.append(cid)
            for idx, cid in enumerate(pending_queue):
                if cid in unspoken_ids:
                    picked_id = pending_queue.pop(idx)
                    return FollowupDecision(
                        next_char_id=picked_id,
                        style="answer",
                        reason="peer_mentioned",
                        path=path,
                        latency_ms=0,
                    )

        # 3. Spoken-once peer banter mention (ONLY when allow_banter=True and != last_speaker_id).
        if allow_banter:
            spoken_once_ids = {p.id for p in safe_eligible if speak_counts.get(p.id, 0) == 1}
            for idx, cid in enumerate(pending_queue):
                if cid in spoken_once_ids:
                    picked_id = pending_queue.pop(idx)
                    return FollowupDecision(
                        next_char_id=picked_id,
                        style="banter",
                        reason="peer_mentioned_banter",
                        path=path,
                        latency_ms=0,
                    )
            for cid in newly_mentioned:
                if cid in spoken_once_ids:
                    return FollowupDecision(
                        next_char_id=cid,
                        style="banter",
                        reason="peer_mentioned_banter",
                        path=path,
                        latency_ms=0,
                    )

        # 4. Initial judge suggested a followup -> pick least-recently-spoken unspoken peer.
        if hop_initial_followup and unspoken_profiles:
            effective_recent = recent_messages
            if effective_recent is None:
                cached_board = self.get_cached_blackboard(room_key)
                if cached_board is not None:
                    effective_recent = cached_board.entries
            picked = _pick_least_recently_spoken(unspoken_profiles, effective_recent)
            if picked is not None and picked.id in eligible_ids:
                return FollowupDecision(
                    next_char_id=picked.id,
                    style="add_on",
                    reason="initial_followup",
                    path=path,
                    latency_ms=0,
                )

        return FollowupDecision(
            next_char_id=None,
            style="stop",
            reason="no_trigger",
            path=path,
            latency_ms=0,
        )

    async def _invoke_single_followup_judge_once(
        self,
        *,
        room_key: str,
        purpose: str,
        state: str,
        questions: dict[str, dict[str, Any]],
        eligible_ids: list[str],
        eligible_id_set: set[str],
        last_speaker_id: str,
        bot_chain_count: int,
        max_bot_chain: int,
        timeout_s: float,
        cancel_event: asyncio.Event | None,
        allow_fallback: bool = True,
    ) -> FollowupDecision:
        """Invoke a single dedicated followup decision route with strict timeout and instant cancellation."""
        start_mono = time.monotonic()
        decide_fn = getattr(self.decision_client, "decide", None)
        if not callable(decide_fn):
            return FollowupDecision(
                next_char_id=None,
                style="stop",
                reason="decision_client_unavailable",
                path="judge_fallback_stop",
                latency_ms=0,
                purpose=purpose,
            )

        effective_timeout = max(0.05, float(timeout_s))
        manifest: dict[str, Any] = {
            "component": "air_followup_judge",
            "mode": "decision",
            "task": "air_followup",
            "purpose": purpose,
            "room_key": room_key,
            "last_speaker_id": last_speaker_id,
            "eligible_character_ids": eligible_ids,
            "bot_chain_count": bot_chain_count,
            "max_bot_chain": max_bot_chain,
            "question_keys": list(questions.keys()),
            "slots": [
                {
                    "slot_key": "air_followup_decision_state",
                    "chars": len(state),
                    "rendered_text": state,
                },
            ],
        }

        # Use an internal cancel_event so judge timeouts NEVER mutate the caller's turn cancel_event.
        internal_cancel = asyncio.Event()
        candidate_kwargs: dict[str, Any] = {
            "purpose": purpose,
            "state": state,
            "questions": questions,
            "timeout_s": effective_timeout,
            "cancel_event": internal_cancel,
            "manifest": manifest,
            "allow_fallback": allow_fallback,
            "task": "air_followup",
        }
        sig = inspect.signature(decide_fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        call_kwargs = (
            candidate_kwargs
            if has_var_kw
            else {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        )

        # Secondary cancel guard immediately before dispatching the judge task
        # (covers cancellation arriving while awaiting route selection or config).
        if cancel_event is not None and cancel_event.is_set():
            elapsed_ms = max(0, int((time.monotonic() - start_mono) * 1000))
            logger.info(
                "air_interrupted room_key=%s stage=followup_judge_before_dispatch purpose=%s latency_ms=%d",
                room_key,
                purpose,
                elapsed_ms,
            )
            return FollowupDecision(
                next_char_id=None,
                style="stop",
                reason="cancelled",
                path="cancelled",
                latency_ms=elapsed_ms,
                purpose=purpose,
            )

        judge_task = asyncio.create_task(
            decide_fn(**call_kwargs),
            name=f"air-followup-judge-{purpose}",
        )
        cancel_waiter: asyncio.Task[Any] | None = (
            asyncio.create_task(cancel_event.wait(), name="air-followup-cancel-waiter")
            if cancel_event is not None
            else None
        )

        abort_attempted = False
        late_callback_attached = False

        def _consume_late_task_exception(task: asyncio.Task[Any]) -> None:
            if task.cancelled():
                return
            try:
                exc = task.exception()
            except asyncio.CancelledError:
                return
            if exc is not None:
                logger.debug(
                    "Swallowed late exception from aborted followup decision task "
                    "(room_key=%s, purpose=%s): %s: %s",
                    room_key,
                    purpose,
                    type(exc).__name__,
                    _redact_diagnostic_text(exc, limit=120),
                )

        def _attach_late_reaper(task: asyncio.Task[Any]) -> None:
            nonlocal late_callback_attached
            if not late_callback_attached:
                late_callback_attached = True
                task.add_done_callback(_consume_late_task_exception)

        async def _abort_judge_task() -> None:
            nonlocal abort_attempted
            abort_attempted = True
            internal_cancel.set()
            if not judge_task.done():
                judge_task.cancel()
            try:
                done_reap, pending_reap = await asyncio.wait({judge_task}, timeout=0.15)
            except BaseException:
                _attach_late_reaper(judge_task)
                raise
            for t in done_reap:
                if not t.cancelled():
                    _ = t.exception()
            for t in pending_reap:
                _attach_late_reaper(t)

        trace_id: str | None = None
        try:
            wait_tasks: set[asyncio.Task[Any]] = {judge_task}
            if cancel_waiter is not None:
                wait_tasks.add(cancel_waiter)

            done, _ = await asyncio.wait(
                wait_tasks,
                timeout=effective_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            elapsed_ms = max(0, int((time.monotonic() - start_mono) * 1000))

            if cancel_waiter is not None and cancel_waiter in done and cancel_event is not None and cancel_event.is_set():
                await _abort_judge_task()
                logger.info(
                    "air_interrupted room_key=%s stage=followup_judge purpose=%s latency_ms=%d",
                    room_key,
                    purpose,
                    elapsed_ms,
                )
                return FollowupDecision(
                    next_char_id=None,
                    style="stop",
                    reason="cancelled",
                    path="cancelled",
                    latency_ms=elapsed_ms,
                    purpose=purpose,
                )

            if judge_task not in done:
                await _abort_judge_task()
                logger.warning(
                    "Air followup decision '%s' timed out after %.2fs in room_key=%s; stopping chain safely",
                    purpose,
                    effective_timeout,
                    room_key,
                )
                logger.info(
                    "air_followup_judge room_key=%s purpose=%s status=timeout next_char_id=None "
                    "style=stop latency_ms=%d trace_id=None eligible=%s bot_chain=%d/%d detail=timeout(%.2fs)",
                    room_key,
                    purpose,
                    elapsed_ms,
                    eligible_ids,
                    bot_chain_count,
                    max_bot_chain,
                    effective_timeout,
                )
                return FollowupDecision(
                    next_char_id=None,
                    style="stop",
                    reason="judge_timeout",
                    path="judge_fallback_stop",
                    latency_ms=elapsed_ms,
                    purpose=purpose,
                )

            if judge_task.cancelled():
                return FollowupDecision(
                    next_char_id=None,
                    style="stop",
                    reason="cancelled",
                    path="cancelled",
                    latency_ms=elapsed_ms,
                    purpose=purpose,
                )

            exc = judge_task.exception()
            if exc is not None:
                if isinstance(exc, AppError):
                    if isinstance(exc.detail, dict) and exc.detail.get("trace_id"):
                        trace_id = str(exc.detail["trace_id"])
                    err_code = _safe_error_code(exc.code, fallback="APP_ERROR")
                    safe_summary = _redact_diagnostic_text(exc.message, limit=120)
                else:
                    err_code = _safe_error_code(type(exc).__name__, fallback="ERROR")
                    safe_summary = _redact_diagnostic_text(exc, limit=120)
                err_desc = f"{err_code}: {safe_summary}" if safe_summary else err_code
                logger.warning(
                    "Air followup decision '%s' failed in room_key=%s (trace_id=%s, code=%s): %s",
                    purpose,
                    room_key,
                    trace_id,
                    err_code,
                    err_desc,
                )
                logger.info(
                    "air_followup_judge room_key=%s purpose=%s status=error next_char_id=None "
                    "style=stop latency_ms=%d trace_id=%s eligible=%s bot_chain=%d/%d detail=%s",
                    room_key,
                    purpose,
                    elapsed_ms,
                    trace_id,
                    eligible_ids,
                    bot_chain_count,
                    max_bot_chain,
                    err_code,
                )
                return FollowupDecision(
                    next_char_id=None,
                    style="stop",
                    reason="judge_error",
                    path="judge_fallback_stop",
                    latency_ms=elapsed_ms,
                    trace_id=trace_id,
                    purpose=purpose,
                )

            decision_res = judge_task.result()
            answers, trace_id = self._extract_decision_response(decision_res)

            if answers is None or not answers:
                err_msg = "decision response missing non-empty answers"
                logger.warning(
                    "Air followup decision '%s' returned invalid/empty answers in room_key=%s (trace_id=%s)",
                    purpose,
                    room_key,
                    trace_id,
                )
                logger.info(
                    "air_followup_judge room_key=%s purpose=%s status=invalid next_char_id=None "
                    "style=stop latency_ms=%d trace_id=%s eligible=%s bot_chain=%d/%d detail=%s",
                    room_key,
                    purpose,
                    elapsed_ms,
                    trace_id,
                    eligible_ids,
                    bot_chain_count,
                    max_bot_chain,
                    err_msg,
                )
                return FollowupDecision(
                    next_char_id=None,
                    style="stop",
                    reason="judge_invalid_output",
                    path="judge_fallback_stop",
                    latency_ms=elapsed_ms,
                    trace_id=trace_id,
                    purpose=purpose,
                )

            next_char_id, style, reason = interpret_followup_decision(
                answers,
                eligible_ids,
                last_speaker_id,
            )

            # Final iron-rule guard: NEVER allow next_char_id == last_speaker_id or ineligible ID.
            if next_char_id is not None and (
                next_char_id == last_speaker_id or next_char_id not in eligible_id_set
            ):
                logger.warning(
                    "Blocked invalid/self-consecutive followup %s (last_speaker=%s, eligible=%s) in room_key=%s",
                    next_char_id,
                    last_speaker_id,
                    eligible_ids,
                    room_key,
                )
                next_char_id = None
                style = "stop"
                reason = "blocked_invalid_target"

            logger.info(
                "air_followup_judge room_key=%s purpose=%s status=ok next_char_id=%s "
                "style=%s latency_ms=%d trace_id=%s eligible=%s bot_chain=%d/%d detail=%s",
                room_key,
                purpose,
                next_char_id,
                style,
                elapsed_ms,
                trace_id,
                eligible_ids,
                bot_chain_count,
                max_bot_chain,
                reason,
            )
            return FollowupDecision(
                next_char_id=next_char_id,
                style=style,
                reason=reason,
                path="judge",
                latency_ms=elapsed_ms,
                trace_id=trace_id,
                purpose=purpose,
            )
        finally:
            if cancel_waiter is not None and not cancel_waiter.done():
                cancel_waiter.cancel()
                try:
                    await cancel_waiter
                except asyncio.CancelledError:
                    pass
            if not judge_task.done() and not abort_attempted:
                await _abort_judge_task()

    async def _invoke_followup_judge(
        self,
        *,
        room_key: str,
        purpose: str,
        safe_eligible: Sequence[CharacterProfile],
        speak_counts: dict[str, int],
        last_speaker_id: str,
        last_speaker_name: str,
        latest_reply_text: str,
        recent_messages: Sequence[dict[str, Any]] | None,
        bot_chain_count: int,
        max_bot_chain: int,
        hop_initial_followup: bool,
        timeout_s: float,
        cancel_event: asyncio.Event | None,
    ) -> FollowupDecision:
        """Invoke the dedicated followup decision model with cross-route failover (`air_judge_b` -> `air_judge_a`)."""
        start_mono = time.monotonic()
        effective_timeout = max(0.05, float(timeout_s))
        deadline = start_mono + effective_timeout

        filtered_eligible = [p for p in safe_eligible if p.id and p.id != last_speaker_id]
        eligible_ids = [p.id for p in filtered_eligible]
        eligible_id_set = set(eligible_ids)

        state, questions = build_followup_decision_request(
            room_key,
            recent_messages,
            last_speaker_id,
            latest_reply_text,
            filtered_eligible,
            bot_chain_count,
            max_bot_chain,
            last_speaker_name=last_speaker_name,
            speak_counts=speak_counts,
            hop_initial_followup=hop_initial_followup,
        )

        # Pre-check whether a distinct cross-route backup exists (`air_judge_b` -> `air_judge_a`).
        # When AirCoordinator orchestrates cross-route failover, disable client-side fallback so
        # primary failure hands off cleanly without duplicate attempts on overlapping targets;
        # single-route mode preserves `allow_fallback=True`.
        alt_purpose = await self._find_alternate_followup_purpose(purpose, quiet=True)
        allow_client_fallback = alt_purpose is None

        primary_dec = await self._invoke_single_followup_judge_once(
            room_key=room_key,
            purpose=purpose,
            state=state,
            questions=questions,
            eligible_ids=eligible_ids,
            eligible_id_set=eligible_id_set,
            last_speaker_id=last_speaker_id,
            bot_chain_count=bot_chain_count,
            max_bot_chain=max_bot_chain,
            timeout_s=effective_timeout,
            cancel_event=cancel_event,
            allow_fallback=allow_client_fallback,
        )

        # Cross-route failover: if primary route (`air_judge_b`) failed and backup (`air_judge_a`)
        # resolves to a distinct `(provider_id, provider_key_id, model_id)` with remaining budget, retry once.
        if (
            primary_dec.path == "judge_fallback_stop"
            and primary_dec.reason != "decision_client_unavailable"
            and (cancel_event is None or not cancel_event.is_set())
        ):
            remaining_s = deadline - time.monotonic()
            if remaining_s >= 0.05 and alt_purpose is not None:
                logger.info(
                    "Air followup primary route '%s' failed (%s) in room_key=%s; "
                    "retrying distinct alternate route '%s' (remaining=%.2fs)",
                    purpose,
                    primary_dec.reason,
                    room_key,
                    alt_purpose,
                    remaining_s,
                )
                backup_dec = await self._invoke_single_followup_judge_once(
                    room_key=room_key,
                    purpose=alt_purpose,
                    state=state,
                    questions=questions,
                    eligible_ids=eligible_ids,
                    eligible_id_set=eligible_id_set,
                    last_speaker_id=last_speaker_id,
                    bot_chain_count=bot_chain_count,
                    max_bot_chain=max_bot_chain,
                    timeout_s=remaining_s,
                    cancel_event=cancel_event,
                    allow_fallback=False,
                )
                backup_dec.latency_ms = max(0, int((time.monotonic() - start_mono) * 1000))
                return backup_dec

        return primary_dec

    async def decide_followup_speaker(
        self,
        *,
        room_key: str,
        speak_counts: dict[str, int],
        last_speaker_id: str,
        eligible_profiles: Sequence[CharacterProfile],
        bot_chain_count: int,
        max_bot_chain: int,
        recent_messages: Sequence[dict[str, Any]] | None = None,
        latest_reply_text: str = "",
        hop_initial_followup: bool = False,
        pending_mentioned_queue: list[str] | None = None,
        cancel_event: asyncio.Event | None = None,
        all_profiles: Sequence[CharacterProfile] | None = None,
        allow_banter: bool | None = None,
        followup_mode: str | None = None,
        judge_timeout_s: float | None = None,
        followup_noul: float | None = None,
        hop: int | None = None,
    ) -> FollowupDecision:
        """Unified extensible followup speaker decision engine (0ms fast-paths + rule / `air_judge_b`).

        Invariants enforced unconditionally:
        - NEVER returns `last_speaker_id` (no same-speaker consecutive bubbles).
        - NEVER returns a character whose `speak_counts[cid] >= per_char_cap` (2 when banter on, 1 off).
        - NEVER invokes the LLM judge when `max_bot_chain <= 0`, `bot_chain_count >= max_bot_chain`,
          or `eligible_profiles` is empty (0ms immediate stop).
        """
        effective_allow_banter = (
            bool(allow_banter) if allow_banter is not None else await self._load_allow_banter()
        )
        per_char_cap = 2 if effective_allow_banter else 1
        effective_mode = (
            normalize_followup_mode(followup_mode)
            if followup_mode is not None
            else await self._load_followup_mode()
        )
        effective_max = clamp_max_bot_chain(max_bot_chain)
        last_sid = str(last_speaker_id or "")
        effective_hop = int(bot_chain_count) if hop is None else int(hop)
        active_world_id, active_world_created_at = await self._resolve_active_world_context()
        world_room_key = self._blackboard_cache_key(
            room_key,
            active_world_id,
            active_world_created_at,
        )
        cached_followup_noul = (
            self._last_initial_followup_noul.pop(world_room_key, None) if effective_hop == 0 else None
        )
        effective_followup_noul = (
            followup_noul if followup_noul is not None else cached_followup_noul
        )
        effective_recent = recent_messages
        if effective_recent is None:
            cached_board = self.get_cached_blackboard(
                room_key,
                world_id=active_world_id,
                world_created_at=active_world_created_at,
            )
            if cached_board is not None:
                effective_recent = cached_board.entries

        def _finalize(dec: FollowupDecision) -> FollowupDecision:
            self._last_followup_reason[room_key] = dec.reason
            logger.info(
                "air_followup_result room_key=%s prev_speaker=%s next_char_id=%s style=%s "
                "path=%s reason=%s latency_ms=%d bot_chain=%d/%d",
                room_key,
                last_sid,
                dec.next_char_id,
                dec.style,
                dec.path,
                dec.reason,
                dec.latency_ms,
                bot_chain_count,
                effective_max,
            )
            return dec

        # 0. Instant cancel guard (0ms).
        if cancel_event is not None and cancel_event.is_set():
            logger.info(
                "air_interrupted room_key=%s stage=decide_followup_before_dispatch latency_ms=0",
                room_key,
            )
            return _finalize(
                FollowupDecision(
                    next_char_id=None,
                    style="stop",
                    reason="cancelled",
                    path="cancelled",
                    latency_ms=0,
                )
            )

        # Defense-in-depth filtering of eligible_profiles (enforce per_char_cap & != last_speaker_id).
        safe_eligible: list[CharacterProfile] = []
        seen_elig: set[str] = set()
        for prof in eligible_profiles:
            if not prof.id or prof.id in seen_elig:
                continue
            if prof.id == last_sid:
                continue
            if int(speak_counts.get(prof.id, 0)) >= per_char_cap:
                continue
            seen_elig.add(prof.id)
            safe_eligible.append(prof)

        eligible_ids = {p.id for p in safe_eligible}
        unspoken_ids = {p.id for p in safe_eligible if int(speak_counts.get(p.id, 0)) == 0}

        # 1. Zero-latency cap & eligibility short-circuit (NEVER invoke judge when capped/empty!).
        if effective_max <= 0 or bot_chain_count >= effective_max:
            return _finalize(
                FollowupDecision(
                    next_char_id=None,
                    style="stop",
                    reason="capped",
                    path="capped",
                    latency_ms=0,
                )
            )
        if not safe_eligible:
            return _finalize(
                FollowupDecision(
                    next_char_id=None,
                    style="stop",
                    reason="no_eligible_peers",
                    path="no_eligible_peers",
                    latency_ms=0,
                )
            )

        # Clean caller queue in place against current eligible set.
        queue = pending_mentioned_queue if pending_mentioned_queue is not None else []
        if queue:
            cleaned_q: list[str] = []
            seen_q: set[str] = set()
            for cid in queue:
                if cid in eligible_ids and cid not in seen_q:
                    seen_q.add(cid)
                    cleaned_q.append(cid)
            queue[:] = cleaned_q

        match_profiles = list(all_profiles) if all_profiles is not None else list(safe_eligible)

        # 2. Zero-latency fast_mention short-circuit:
        #    (a) queued unspoken eligible peer in pending_mentioned_queue, OR
        #    (b) explicit `@mention` of an unspoken eligible peer in latest_reply_text.
        if latest_reply_text and not is_silent_reply(latest_reply_text):
            explicit_unspoken = [
                cid
                for cid in extract_mentioned_peers(
                    latest_reply_text,
                    match_profiles,
                    exclude_ids={last_sid},
                    explicit_only=True,
                )
                if cid in unspoken_ids
            ]
            if explicit_unspoken:
                existing_q = set(queue)
                for cid in explicit_unspoken:
                    if cid not in existing_q:
                        existing_q.add(cid)
                        queue.append(cid)

        for idx, cid in enumerate(queue):
            if cid in unspoken_ids:
                picked_id = queue.pop(idx)
                return _finalize(
                    FollowupDecision(
                        next_char_id=picked_id,
                        style="answer",
                        reason="peer_mentioned",
                        path="fast_mention",
                        latency_ms=0,
                    )
                )

        # If latest reply was [SILENT] and no queued unspoken peers remain, stop immediately (0ms).
        if is_silent_reply(latest_reply_text):
            return _finalize(
                FollowupDecision(
                    next_char_id=None,
                    style="stop",
                    reason="silent",
                    path="silent",
                    latency_ms=0,
                )
            )

        # 3. Pure rule mode (0ms, 0 LLM calls).
        if effective_mode == "rule":
            return _finalize(
                self._decide_followup_by_rule(
                    room_key=room_key,
                    speak_counts=speak_counts,
                    last_speaker_id=last_sid,
                    safe_eligible=safe_eligible,
                    match_profiles=match_profiles,
                    latest_reply_text=latest_reply_text,
                    hop_initial_followup=hop_initial_followup,
                    pending_queue=queue,
                    recent_messages=effective_recent,
                    allow_banter=effective_allow_banter,
                    path="rule",
                )
            )

        # 3.5. 0ms early skip when initial allow_followup probability is very low (< 0.25),
        #      at hop == 0, and first reply neither mentions any eligible peer nor asks a question.
        if (
            effective_hop == 0
            and effective_followup_noul is not None
            and effective_followup_noul < DEFAULT_INITIAL_FOLLOWUP_SKIP_THRESHOLD
        ):
            reply_str = str(latest_reply_text or "")
            has_question_mark = any(ch in reply_str for ch in _QUESTION_MARK_CHARS)
            mentioned_eligible = [
                cid
                for cid in extract_mentioned_peers(
                    reply_str,
                    match_profiles,
                    exclude_ids={last_sid},
                    explicit_only=False,
                )
                if cid in eligible_ids
            ]
            if not has_question_mark and not mentioned_eligible:
                logger.info(
                    "air_followup_early_skip room_key=%s hop=0 followup_noul=%.2f "
                    "threshold=%.2f last_speaker=%s",
                    room_key,
                    effective_followup_noul,
                    DEFAULT_INITIAL_FOLLOWUP_SKIP_THRESHOLD,
                    last_sid,
                )
                return _finalize(
                    FollowupDecision(
                        next_char_id=None,
                        style="stop",
                        reason="initial_low_followup_skip",
                        path="initial_low_followup_skip",
                        latency_ms=0,
                    )
                )

        # 4. Dedicated decision-model followup director (`air_judge_b` -> `air_judge_a` -> `decision_default`).
        judge_purpose = await self._select_followup_judge_purpose()
        if judge_purpose is None:
            fallback_dec = self._decide_followup_by_rule(
                room_key=room_key,
                speak_counts=speak_counts,
                last_speaker_id=last_sid,
                safe_eligible=safe_eligible,
                match_profiles=match_profiles,
                latest_reply_text=latest_reply_text,
                hop_initial_followup=hop_initial_followup,
                pending_queue=queue,
                recent_messages=effective_recent,
                allow_banter=effective_allow_banter,
                path="rule_fallback",
            )
            logger.info(
                "air_followup_judge room_key=%s purpose=none status=fallback_rule next_char_id=%s "
                "style=%s latency_ms=0 trace_id=None eligible=%s bot_chain=%d/%d detail=no_decision_route_configured",
                room_key,
                fallback_dec.next_char_id,
                fallback_dec.style,
                [p.id for p in safe_eligible],
                bot_chain_count,
                effective_max,
            )
            return _finalize(fallback_dec)

        last_speaker_name = last_sid
        for prof in match_profiles:
            if prof.id == last_sid:
                last_speaker_name = prof.name or last_sid
                break

        effective_timeout = (
            DEFAULT_FOLLOWUP_JUDGE_TIMEOUT_S
            if judge_timeout_s is None
            else float(judge_timeout_s)
        )
        judge_decision = await self._invoke_followup_judge(
            room_key=room_key,
            purpose=judge_purpose,
            safe_eligible=safe_eligible,
            speak_counts=speak_counts,
            last_speaker_id=last_sid,
            last_speaker_name=last_speaker_name,
            latest_reply_text=latest_reply_text,
            recent_messages=effective_recent,
            bot_chain_count=bot_chain_count,
            max_bot_chain=effective_max,
            hop_initial_followup=hop_initial_followup,
            timeout_s=effective_timeout,
            cancel_event=cancel_event,
        )
        return _finalize(judge_decision)

    async def evaluate_followup_speaker(
        self,
        room_key: str,
        speaker_id: str,
        reply_text: str,
        present_characters: Sequence[str | dict[str, Any] | CharacterProfile],
        initial_followup: bool = False,
        max_bot_chain: int | None = None,
        spoken_ids: Iterable[str] | None = None,
        pending_queue: list[str] | None = None,
        recent_messages: Sequence[dict[str, Any]] | None = None,
        *,
        speak_counts: dict[str, int] | None = None,
        allow_banter: bool | None = None,
    ) -> str | None:
        """Backwards-compatible deterministic followup helper adapted to `speak_counts` & `per_char_cap`.

        - Immediately terminates chain if `reply_text` is `[SILENT]` (unless queued unspoken peers remain).
        - Supports both legacy `spoken_ids` (each treated as count=1) and new `speak_counts`.
        - Enforces `per_char_cap` (2 when `allow_banter=True`, 1 when `allow_banter=False`) and
          strictly forbids returning `speaker_id` (no consecutive self-replies).
        - Runs 0ms deterministic rule logic without invoking LLM judges.
        """
        profiles = await self.resolve_profiles(present_characters, room_key=room_key)
        last_sid = str(speaker_id)

        effective_allow_banter = (
            bool(allow_banter) if allow_banter is not None else await self._load_allow_banter()
        )
        per_char_cap = 2 if effective_allow_banter else 1

        effective_counts: dict[str, int] = {}
        if speak_counts is not None:
            for cid, cnt in speak_counts.items():
                if str(cid):
                    effective_counts[str(cid)] = max(0, int(cnt))
        elif spoken_ids is not None:
            for cid in spoken_ids:
                if str(cid):
                    effective_counts[str(cid)] = 1
        effective_counts[last_sid] = max(1, effective_counts.get(last_sid, 0))

        eligible_profiles = [
            p
            for p in profiles
            if p.id != last_sid and effective_counts.get(p.id, 0) < per_char_cap
        ]
        effective_max = (
            clamp_max_bot_chain(max_bot_chain)
            if max_bot_chain is not None
            else await self._load_max_bot_chain(None)
        )
        current_count = self._bot_chain_count.get(room_key, 0)

        decision = await self.decide_followup_speaker(
            room_key=room_key,
            speak_counts=effective_counts,
            last_speaker_id=last_sid,
            eligible_profiles=eligible_profiles,
            bot_chain_count=current_count,
            max_bot_chain=effective_max,
            recent_messages=recent_messages,
            latest_reply_text=reply_text,
            hop_initial_followup=initial_followup,
            pending_mentioned_queue=pending_queue,
            all_profiles=profiles,
            allow_banter=effective_allow_banter,
            followup_mode="rule",
        )
        if decision.next_char_id is None:
            return None
        self._bot_chain_count[room_key] = current_count + 1
        return decision.next_char_id

    # ------------------------------------------------------------------
    # High-level serialized multi-character turn execution
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_generation_result(raw_result: Any) -> tuple[str, dict[str, Any] | None, bool]:
        """Extract (reply_text, message_dict_or_none, explicit_silent) from callback return."""
        if raw_result is None:
            return "", None, True
        if isinstance(raw_result, str):
            return raw_result, None, is_silent_reply(raw_result)
        if isinstance(raw_result, dict):
            nested = raw_result.get("message")
            if isinstance(nested, dict):
                msg_obj: dict[str, Any] | None = nested
            elif "seq" in raw_result or "id" in raw_result:
                msg_obj = raw_result
            else:
                msg_obj = None
            content = str(
                raw_result.get("content")
                if raw_result.get("content") is not None
                else (msg_obj.get("content", "") if msg_obj else "")
            )
            explicit_silent = bool(raw_result.get("silent", False)) or is_silent_reply(content)
            return content, msg_obj, explicit_silent

        content = str(getattr(raw_result, "content", "") or "")
        msg_obj = getattr(raw_result, "message", None)
        explicit_silent = bool(getattr(raw_result, "silent", False)) or is_silent_reply(content)
        return content, (msg_obj if isinstance(msg_obj, dict) else None), explicit_silent

    async def _advance_blackboard_after_reply(
        self,
        *,
        room_key: str,
        char_id: str,
        visible_char_ids: Sequence[str],
        content: str,
        message_dict: dict[str, Any] | None,
        channel: str,
        room_id: str | None,
        persist_if_missing: bool,
        blackboard_limit: int,
        now_utc: datetime | None = None,
    ) -> tuple[dict[str, Any] | None, SharedBlackboard]:
        """Ensure the just-finished character reply is committed & reflected on the blackboard
        BEFORE the next character begins building context.
        """
        saved_msg = message_dict
        if saved_msg is None and persist_if_missing and self.timeline_service is not None:
            saved_msg = await self.timeline_service.append_message(
                channel=channel,
                room_key=room_key,
                room_id=room_id,
                sender_type="character",
                sender_id=char_id,
                visible_char_ids=list(visible_char_ids),
                content=content,
            )

        seq: int | None = None
        if isinstance(saved_msg, dict) and saved_msg.get("seq") is not None:
            seq = int(saved_msg["seq"])
        else:
            active_world_id, active_world_created_at = await self._resolve_active_world_context()
            page_size = 16
            cursor_seq: int | None = None
            while seq is None:
                params: list[Any] = [room_key, char_id]
                cursor_clause = ""
                if cursor_seq is not None:
                    cursor_clause = "AND tm.seq < ?"
                    params.append(cursor_seq)
                params.append(page_size)
                rows = await self.db.fetchall(
                    f"""
                    SELECT tm.id, tm.seq, tm.channel, tm.room_id, tm.room_key, tm.metadata_json
                    FROM timeline_messages tm
                    WHERE tm.room_key = ?
                      AND tm.sender_type = 'character'
                      AND tm.sender_id = ?
                      AND tm.recalled_at IS NULL
                      {cursor_clause}
                    ORDER BY tm.seq DESC
                    LIMIT ?
                    """,
                    params,
                )
                if not rows:
                    break
                kept = await self._filter_db_rows_by_active_world(
                    rows,
                    active_world_id=active_world_id,
                    active_world_created_at=active_world_created_at,
                    room_key=room_key,
                    context="advance_blackboard_seq",
                )
                if kept:
                    seq = int(kept[0]["seq"])
                    break
                if len(rows) < page_size:
                    break
                oldest_seq = int(rows[-1]["seq"])
                if cursor_seq is not None and oldest_seq >= cursor_seq:
                    break
                cursor_seq = oldest_seq

        if seq is not None and self.timeline_service is not None:
            await self.timeline_service.update_read_cursor(char_id, room_key, seq, spoke=True)
            await self.timeline_service.update_read_cursor(char_id, "global", seq, spoke=True)

        board = await self.build_shared_blackboard(
            room_key,
            visible_char_ids,
            limit=blackboard_limit,
            now_utc=now_utc,
        )
        return saved_msg, board

    async def _resolve_effective_max_bot_chain(self, max_bot_chain: int | None) -> int:
        if max_bot_chain is not None:
            return clamp_max_bot_chain(max_bot_chain)
        configured = await self.db.get_config("air_max_bot_chain", DEFAULT_MAX_BOT_CHAIN)
        return clamp_max_bot_chain(configured)

    async def _resolve_configured_max_bot_chain(self, max_bot_chain: int | None) -> int | None:
        if max_bot_chain is not None:
            return clamp_max_bot_chain(max_bot_chain)
        configured = await self.db.get_config("air_max_bot_chain", None)
        if configured is None:
            return None
        return clamp_max_bot_chain(configured)

    async def run_multi_character_turn(
        self,
        *,
        room_key: str,
        user_message: str,
        present_characters: Sequence[str | dict[str, Any] | CharacterProfile],
        generate_for_char: Callable[..., Awaitable[Any]],
        max_bot_chain: int | None = None,
        group_wake_words: Sequence[str] | None = None,
        judge_timeout_s: float | None = None,
        blackboard_limit: int = DEFAULT_BLACKBOARD_LIMIT,
        channel: str = "in_person",
        room_id: str | None = None,
        persist_if_missing: bool = False,
        acquire_lock: bool = True,
        now_utc: datetime | None = None,
        reply_to: dict[str, Any] | None = None,
        allow_banter: bool | None = None,
        followup_mode: str | None = None,
        cancel_event: asyncio.Event | None = None,
        allow_silent: bool = False,
        hedge_delay_s: float | None = None,
    ) -> MultiTurnResult:
        """Run a full serialized multi-character turn:
        1. Acquire room lock (unless caller already holds it).
        2. Reset bot chain counter for this human message.
        3. Decide initial speaker(s) via the 5-level funnel.
        4. Execute each selected speaker STRICTLY SEQUENTIALLY, advancing the shared blackboard
           immediately after each reply so the next speaker sees the complete reply.
        5. Run the multi-turn followup coordinator (`decide_followup_speaker`) with per-character
           speak_counts (cap=2 when `air_allow_banter=True`, cap=1 when False), forbidding
           same-speaker consecutive turns and swallowing `[SILENT]`.
        """

        async def _call_generate(
            char_id: str,
            *,
            is_followup: bool,
            followup_style: str | None = None,
        ) -> Any:
            try:
                sig = inspect.signature(generate_for_char)
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if followup_style is not None and (has_var_kw or "followup_style" in sig.parameters):
                    return await generate_for_char(
                        char_id,
                        is_followup=is_followup,
                        followup_style=followup_style,
                    )
            except (TypeError, ValueError):
                pass
            return await generate_for_char(char_id, is_followup=is_followup)

        async def _execute() -> MultiTurnResult:
            self.reset_bot_chain(room_key)

            decision = await self.decide_speakers(
                room_key=room_key,
                user_message=user_message,
                present_characters=present_characters,
                group_wake_words=group_wake_words,
                judge_timeout_s=judge_timeout_s,
                blackboard_limit=blackboard_limit,
                now_utc=now_utc,
                reply_to=reply_to,
                cancel_event=cancel_event,
                allow_silent=allow_silent,
                hedge_delay_s=hedge_delay_s,
            )

            visible_ids = _dedupe_preserve_order(
                self._extract_char_id(item) for item in present_characters
            )
            outcomes: list[SpeakerTurnOutcome] = []
            latest_seq = 0

            if not decision.targets:
                return MultiTurnResult(
                    room_key=room_key,
                    decision=decision,
                    outcomes=[],
                    bot_chain_count=self.get_bot_chain_count(room_key),
                    blackboard_latest_seq=0,
                )

            # Strictly sequential execution of initial targets (NEVER concurrent!).
            speak_counts: dict[str, int] = {}
            silent_ids: set[str] = set()
            for char_id in decision.targets:
                if cancel_event is not None and cancel_event.is_set():
                    break
                raw_res = await _call_generate(char_id, is_followup=False)
                content, msg_dict, silent = self._normalize_generation_result(raw_res)

                if silent:
                    logger.info(
                        "Initial speaker %s returned [SILENT] in room_key=%s; swallowing bubble",
                        char_id,
                        room_key,
                    )
                    silent_ids.add(char_id)
                    outcomes.append(
                        SpeakerTurnOutcome(
                            character_id=char_id,
                            is_followup=False,
                            content=content,
                            silent=True,
                            message=None,
                            raw_result=raw_res,
                        )
                    )
                    continue

                saved_msg, board = await self._advance_blackboard_after_reply(
                    room_key=room_key,
                    char_id=char_id,
                    visible_char_ids=visible_ids,
                    content=content,
                    message_dict=msg_dict,
                    channel=channel,
                    room_id=room_id,
                    persist_if_missing=persist_if_missing,
                    blackboard_limit=blackboard_limit,
                    now_utc=now_utc,
                )
                latest_seq = board.latest_seq
                speak_counts[char_id] = speak_counts.get(char_id, 0) + 1
                outcomes.append(
                    SpeakerTurnOutcome(
                        character_id=char_id,
                        is_followup=False,
                        content=content,
                        silent=False,
                        message=saved_msg,
                        raw_result=raw_res,
                    )
                )

            # Controlled multi-turn followup relay (supports banter A->B->A and 3+ relays).
            non_silent_initial = [o for o in outcomes if not o.silent]
            if (
                len(visible_ids) > 1
                and non_silent_initial
                and not (cancel_event is not None and cancel_event.is_set())
            ):
                relay_cfg = await self.load_relay_config(
                    max_bot_chain=max_bot_chain,
                    allow_banter=allow_banter,
                    followup_mode=followup_mode,
                )
                eff_max_chain = int(relay_cfg["max_bot_chain"])
                eff_allow_banter = bool(relay_cfg["allow_banter"])
                per_char_cap = int(relay_cfg["per_char_cap"])
                eff_followup_mode = str(relay_cfg["followup_mode"])

                if eff_max_chain > 0:
                    all_profiles = await self.resolve_profiles(
                        present_characters,
                        room_key=room_key,
                        now_utc=now_utc,
                    )
                    has_judge_route = (
                        eff_followup_mode == "judge" and await self.has_followup_judge_route()
                    )
                    initial_spoken = set(speak_counts.keys()) | silent_ids
                    pending_followup_queue = await self.collect_initial_followup_queue(
                        room_key=room_key,
                        initial_replies=[o.content for o in non_silent_initial],
                        present_characters=all_profiles,
                        spoken_ids=initial_spoken,
                        explicit_only=has_judge_route,
                    )
                    cached_board = await self.get_cached_blackboard_for_active_world(room_key)
                    recent_messages = cached_board.entries if cached_board is not None else None
                    last_speaker_id = non_silent_initial[-1].character_id
                    last_reply_content = non_silent_initial[-1].content
                    bot_chain_count = 0
                    hop = 0

                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        eligible_profiles = [
                            p
                            for p in all_profiles
                            if p.id != last_speaker_id
                            and p.id not in silent_ids
                            and speak_counts.get(p.id, 0) < per_char_cap
                        ]
                        hop_initial_followup = decision.followup if hop == 0 else False
                        fu_decision = await self.decide_followup_speaker(
                            room_key=room_key,
                            speak_counts=dict(speak_counts),
                            last_speaker_id=last_speaker_id,
                            eligible_profiles=eligible_profiles,
                            bot_chain_count=bot_chain_count,
                            max_bot_chain=eff_max_chain,
                            recent_messages=recent_messages,
                            latest_reply_text=last_reply_content,
                            hop_initial_followup=hop_initial_followup,
                            pending_mentioned_queue=pending_followup_queue,
                            cancel_event=cancel_event,
                            all_profiles=all_profiles,
                            allow_banter=eff_allow_banter,
                            followup_mode=eff_followup_mode,
                            followup_noul=decision.followup_noul if hop == 0 else None,
                            hop=hop,
                        )
                        next_char_id = fu_decision.next_char_id
                        if (
                            next_char_id is None
                            or next_char_id == last_speaker_id
                            or next_char_id in silent_ids
                            or speak_counts.get(next_char_id, 0) >= per_char_cap
                        ):
                            break

                        bot_chain_count += 1
                        self.record_followup_hop(room_key, bot_chain_count)
                        logger.info(
                            "air_followup room_key=%s hop=%d prev_speaker=%s next_speaker=%s "
                            "style=%s path=%s reason=%s latency_ms=%d speak_count=%d queue_remaining=%d",
                            room_key,
                            hop,
                            last_speaker_id,
                            next_char_id,
                            fu_decision.style,
                            fu_decision.path,
                            fu_decision.reason,
                            fu_decision.latency_ms,
                            speak_counts.get(next_char_id, 0) + 1,
                            len(pending_followup_queue),
                        )

                        raw_res = await _call_generate(
                            next_char_id,
                            is_followup=True,
                            followup_style=fu_decision.style,
                        )
                        content, msg_dict, silent = self._normalize_generation_result(raw_res)

                        if silent:
                            silent_ids.add(next_char_id)
                            outcomes.append(
                                SpeakerTurnOutcome(
                                    character_id=next_char_id,
                                    is_followup=True,
                                    content=content,
                                    silent=True,
                                    message=None,
                                    raw_result=raw_res,
                                )
                            )
                            if pending_followup_queue:
                                logger.info(
                                    "Followup speaker %s returned [SILENT] in room_key=%s; "
                                    "swallowing bubble and continuing remaining queued peers (%d)",
                                    next_char_id,
                                    room_key,
                                    len(pending_followup_queue),
                                )
                                last_speaker_id = next_char_id
                                last_reply_content = SILENT_TOKEN
                                hop += 1
                                continue
                            logger.info(
                                "Followup speaker %s returned [SILENT] in room_key=%s; "
                                "swallowing bubble and terminating chain",
                                next_char_id,
                                room_key,
                            )
                            break

                        saved_msg, board = await self._advance_blackboard_after_reply(
                            room_key=room_key,
                            char_id=next_char_id,
                            visible_char_ids=visible_ids,
                            content=content,
                            message_dict=msg_dict,
                            channel=channel,
                            room_id=room_id,
                            persist_if_missing=persist_if_missing,
                            blackboard_limit=blackboard_limit,
                            now_utc=now_utc,
                        )
                        latest_seq = board.latest_seq
                        recent_messages = board.entries
                        speak_counts[next_char_id] = speak_counts.get(next_char_id, 0) + 1
                        outcomes.append(
                            SpeakerTurnOutcome(
                                character_id=next_char_id,
                                is_followup=True,
                                content=content,
                                silent=False,
                                message=saved_msg,
                                raw_result=raw_res,
                            )
                        )
                        last_speaker_id = next_char_id
                        last_reply_content = content
                        hop += 1

            return MultiTurnResult(
                room_key=room_key,
                decision=decision,
                outcomes=outcomes,
                bot_chain_count=self.get_bot_chain_count(room_key),
                blackboard_latest_seq=latest_seq,
            )

        if acquire_lock:
            async with self.get_room_lock(room_key):
                return await _execute()
        return await _execute()
