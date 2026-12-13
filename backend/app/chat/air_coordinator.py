"""Multi-character 'air reading' (读空气) coordinator: room lock, shared blackboard,
5-level wake-up funnel, dual-model concurrent race judge, sequential handoff, and
controlled bot-to-bot followup chain with [SILENT] anti-loop protection.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Iterable, Sequence
from zoneinfo import ZoneInfo

from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.database import Database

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
DEFAULT_JUDGE_MAX_TOKENS: int = 220
DEFAULT_ACTIVE_WINDOW_S: float = 240.0
DEFAULT_BLACKBOARD_LIMIT: int = 8
DEFAULT_MAX_BOT_CHAIN: int = 2
MAX_BOT_CHAIN_HARD_LIMIT: int = 4
DEFAULT_ALLOW_BANTER: bool = True
DEFAULT_FOLLOWUP_MODE: str = "judge"
VALID_FOLLOWUP_MODES: frozenset[str] = frozenset({"judge", "rule"})
DEFAULT_FOLLOWUP_JUDGE_TIMEOUT_S: float = 2.5
DEFAULT_FOLLOWUP_JUDGE_MAX_TOKENS: int = 32
DEFAULT_FOLLOWUP_BLACKBOARD_LIMIT: int = 6
FOLLOWUP_TRAIT_MAX_CHARS: int = 36
VALID_FOLLOWUP_STYLES: frozenset[str] = frozenset({"banter", "add_on", "answer", "stop"})
SHORT_BIO_MAX_CHARS: int = 120
SILENT_TOKEN: str = "[SILENT]"

_JUDGE_PURPOSES: tuple[str, str] = ("air_judge_a", "air_judge_b")
_AT_PREFIX_CHARS: frozenset[str] = frozenset({"@", "＠"})
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "targets": list(self.targets),
            "followup": self.followup,
            "level": self.level,
            "reason": self.reason,
            "judge_trace_ids": list(self.judge_trace_ids),
            "fallback_used": self.fallback_used,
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "room_key": self.room_key,
            "visible_char_ids": list(self.visible_char_ids),
            "entries": list(self.entries),
            "participants": list(self.participants),
            "formatted_text": self.formatted_text,
            "latest_seq": self.latest_seq,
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


def _extract_json_object_raw(text: str) -> dict[str, Any]:
    """Extract a single JSON object from raw LLM judge output."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty judge output")

    stripped = text.strip()
    candidates: list[str] = [stripped]

    for fence_match in _CODE_FENCE_RE.finditer(stripped):
        inner = fence_match.group(1).strip()
        if inner:
            candidates.append(inner)

    for cand in candidates:
        if cand.startswith("{") and cand.endswith("}"):
            try:
                parsed = json.loads(cand)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

    # Fallback: locate the first balanced JSON object {...}
    start = stripped.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escaped = False
        for i in range(start, len(stripped)):
            ch = stripped[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = stripped[start : i + 1]
                    try:
                        parsed = json.loads(snippet)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
        start = stripped.find("{", start + 1)

    raise ValueError(f"no valid JSON object found in judge output: {stripped[:160]!r}")


def parse_air_judge_json(
    raw_content: str,
    valid_char_ids: Sequence[str],
) -> tuple[list[str], bool, str]:
    """Parse and strictly validate Level 4 judge JSON.

    Expected schema:
      {"targets": ["char_id", ...], "followup": false, "reason": "..."}

    Returns (validated_targets, followup_bool, reason_str).
    Raises ValueError if JSON is malformed, missing 'targets', or contains only
    hallucinated/unknown IDs when non-empty.
    """
    payload = _extract_json_object_raw(raw_content)

    if "targets" not in payload or not isinstance(payload["targets"], list):
        raise ValueError("judge JSON missing list field 'targets'")

    raw_targets = payload["targets"]
    valid_set = set(valid_char_ids)

    validated: list[str] = []
    unknown: list[Any] = []
    seen: set[str] = set()
    for item in raw_targets:
        if not isinstance(item, str):
            unknown.append(item)
            continue
        cid = item.strip()
        if cid in valid_set:
            if cid not in seen:
                seen.add(cid)
                validated.append(cid)
        else:
            unknown.append(item)

    if raw_targets and not validated:
        raise ValueError(f"judge returned only unknown target IDs: {unknown!r}")

    if unknown:
        logger.warning("Air judge included unknown target IDs %r; filtered to %r", unknown, validated)

    raw_followup = payload.get("followup", False)
    followup = raw_followup if isinstance(raw_followup, bool) else str(raw_followup).lower() == "true"
    if len(validated) == 0 or len(validated) >= len(valid_set):
        followup = False

    reason = str(payload.get("reason") or "").strip()
    return validated, followup, reason


def parse_followup_judge_json(
    raw_content: str,
    eligible_profiles: Sequence[CharacterProfile],
) -> tuple[str | None, str]:
    """Parse and strictly validate ultra-compact followup judge JSON.

    Expected schema:
      {"n": "<char_id or null>", "s": "banter|add_on|answer|stop"}

    Validation guarantees:
    - `n` must be `null` (or empty/`"null"`/`"none"`/`"stop"`) OR match an ID in
      `eligible_profiles`.
    - If the model outputs a candidate's name/alias instead of ID, reverse-lookup ONLY when
      there is a unique exact match in `eligible_profiles`.
    - Any unknown, ineligible, or ambiguous target raises `ValueError` so the caller safely
      converges to stop (`None`) with logging.
    """
    payload = _extract_json_object_raw(raw_content)
    if "n" not in payload:
        raise ValueError("followup judge JSON missing key 'n'")

    raw_n = payload.get("n")
    raw_s = str(payload.get("s") or "").strip().lower()

    if raw_n is None:
        return None, "stop"
    if not isinstance(raw_n, str):
        raise ValueError(f"followup judge 'n' must be string or null, got {type(raw_n).__name__}")

    cand = raw_n.strip()
    if not cand or cand.lower() in ("null", "none", "stop"):
        return None, "stop"

    eligible_ids = {p.id for p in eligible_profiles}
    matched_id: str | None = None
    if cand in eligible_ids:
        matched_id = cand
    else:
        # Exact unique name reverse lookup
        cand_lower = cand.lower()
        name_matches = [
            p.id
            for p in eligible_profiles
            if p.name.strip() == cand or (cand.isascii() and p.name.strip().lower() == cand_lower)
        ]
        if len(name_matches) == 1:
            matched_id = name_matches[0]
            logger.info(
                "Followup judge returned candidate name %r instead of ID; resolved uniquely to %s",
                cand,
                matched_id,
            )
        elif len(name_matches) > 1:
            raise ValueError(f"followup judge returned ambiguous candidate name: {cand!r}")
        else:
            # Exact unique alias reverse lookup
            alias_matches = [
                p.id
                for p in eligible_profiles
                if any(
                    a.strip() == cand or (cand.isascii() and a.strip().lower() == cand_lower)
                    for a in p.aliases
                )
            ]
            if len(alias_matches) == 1:
                matched_id = alias_matches[0]
                logger.info(
                    "Followup judge returned candidate alias %r instead of ID; resolved uniquely to %s",
                    cand,
                    matched_id,
                )
            else:
                raise ValueError(
                    f"followup judge returned ineligible/unknown target {cand!r} "
                    f"(eligible={sorted(eligible_ids)!r})"
                )

    style = raw_s if raw_s in ("banter", "add_on", "answer") else "add_on"
    return matched_id, style


def _build_followup_judge_prompts(
    *,
    eligible_profiles: Sequence[CharacterProfile],
    speak_counts: dict[str, int],
    last_speaker_id: str,
    last_speaker_name: str,
    latest_reply_text: str,
    recent_messages: Sequence[dict[str, Any]] | None,
    bot_chain_count: int,
    max_bot_chain: int,
    hop_initial_followup: bool = False,
) -> tuple[str, str]:
    """Build ultra-compact prompts for 1-second followup director judge (no verbose reason)."""
    remaining_hops = max(0, max_bot_chain - bot_chain_count)
    system_prompt = (
        "你是群聊接力导演。只输出一个极短JSON，禁止输出任何多余文字或解释：\n"
        '{"n":"候选ID或null","s":"banter|add_on|answer|stop"}\n'
        "判断规则：\n"
        "1. n只能填写下方候选ID之一，或填null把话筒交还用户。\n"
        "2. 若刚回复在调侃/反问/逗某位候选人，或候选人有明显接梗、吃醋插嘴、吐槽或被点名回应的戏份，选她；\n"
        "   s取值：banter=回嘴调侃，add_on=起哄/吃醋补充，answer=回应点名或提问，stop=收麦。\n"
        "3. 若话题已自然闭环、只是礼貌附和，或跳数偏高且无明显互动点，果断返回{\"n\":null,\"s\":\"stop\"}。"
    )

    msg_lines: list[str] = []
    trimmed_recent = list(recent_messages[-DEFAULT_FOLLOWUP_BLACKBOARD_LIMIT:]) if recent_messages else []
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

    compact_latest = re.sub(r"\s+", " ", str(latest_reply_text or "")).strip()
    if compact_latest and not is_silent_reply(compact_latest):
        if len(compact_latest) > 180:
            compact_latest = compact_latest[:179].rstrip() + "…"
        already_last = bool(msg_lines) and (compact_latest[:40] in msg_lines[-1])
        if not already_last:
            speaker_label = last_speaker_name or last_speaker_id
            msg_lines.append(f"{speaker_label}: {compact_latest}")
            if len(msg_lines) > DEFAULT_FOLLOWUP_BLACKBOARD_LIMIT:
                msg_lines = msg_lines[-DEFAULT_FOLLOWUP_BLACKBOARD_LIMIT:]

    cand_lines: list[str] = []
    for p in eligible_profiles:
        trait = _compact_one_line_trait(p.short_bio)
        cnt = int(speak_counts.get(p.id, 0))
        cand_lines.append(f"- {p.id} | {p.name} | {trait} | 已说{cnt}次")

    progress_line = f"当前第{bot_chain_count}跳 / 上限{max_bot_chain}跳（剩余{remaining_hops}跳）"
    if hop_initial_followup:
        progress_line += "；首轮裁判提示可能有同伴顺势补一句"

    user_prompt = (
        "【近期对话】\n"
        + ("\n".join(msg_lines) if msg_lines else "(暂无近期对话)")
        + "\n\n【合格候选人】\n"
        + "\n".join(cand_lines)
        + "\n\n【接力进度】\n"
        + progress_line
    )
    return system_prompt, user_prompt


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


def _build_judge_prompts(
    *,
    blackboard: SharedBlackboard,
    user_message: str,
    reply_to: dict[str, Any] | None = None,
    quoted_profile: CharacterProfile | None = None,
    profiles: Sequence[CharacterProfile] | None = None,
    trigger_context: str | None = None,
) -> tuple[str, str]:
    """Build compact, deterministic system + user prompts for air_judge_a / air_judge_b."""
    present_count = len(profiles) if profiles is not None else len(blackboard.participants)
    if present_count <= 2:
        selection_rule = (
            f"当前在场共 {present_count} 位角色，请判断最应该开口回复的角色"
            f"（0位至最多{present_count}位，按发言先后顺序排列；日常闲聊平时选0~2位避免刷屏）。"
        )
    else:
        selection_rule = (
            f"当前在场共 {present_count} 位角色，请判断最应该开口回复的角色（按发言先后顺序排列）："
            f"平时一般选 0~2 位避免刷屏；当遇到全员集合、互相打招呼、合照、新成员登场、"
            f"或明显需要全员表态时，可选最多 {present_count} 位（全部在场角色）。"
        )

    clean_trigger = str(trigger_context or "").strip()
    if clean_trigger:
        lead = (
            "你是多人聊天室的「读空气」发言裁判。请根据在场角色信息、最近共享黑板与本轮触发语境"
            "（以【本轮触发语境】为主，切勿误把更早的历史消息当成本轮触发），"
        )
    else:
        lead = "你是多人聊天室的「读空气」发言裁判。请根据在场角色信息、最近共享黑板与用户最新消息，"

    system_prompt = (
        f"{lead}"
        f"{selection_rule}\n"
        "严格要求：\n"
        "1. 只输出一个合法 JSON 对象，禁止输出任何多余文字或解释。\n"
        '2. 格式固定为：{"targets": ["角色ID"], "followup": false, "reason": "简短中文理由"}\n'
        "3. targets 只能填写下方提供的角色 ID；若此刻大家都适合保持安静，targets 返回 []。\n"
        "4. 若本轮还有未发言的在场同伴，且先发言者说完后未发言的在场同伴很可能自然接一句，"
        "followup 设为 true；若全员均已排入 targets 或无需接话，设为 false。"
    )

    char_lines: list[str] = []
    for p in blackboard.participants:
        bio = truncate_short_bio(p.get("short_bio", ""), SHORT_BIO_MAX_CHARS) or "无简介"
        char_lines.append(
            f"- ID={p['id']} | 名称={p['name']} | 状态={p['presence_status']} | 简介={bio}"
        )

    board_text = blackboard.formatted_text or "(暂无同场历史发言)"
    latest_text = user_message if user_message.strip() else "(用户发送了图片或空文本)"
    reply_signal = _format_reply_signal_for_judge(reply_to, quoted_profile)

    sections = [
        "【在场角色】\n" + "\n".join(char_lines),
        "【共享黑板（最近同场发言）】\n" + board_text,
    ]
    if reply_signal:
        sections.append(reply_signal)
    if clean_trigger:
        sections.append("【本轮触发语境】\n" + clean_trigger)
        if user_message.strip() and user_message.strip() not in clean_trigger:
            sections.append("【附带用户备注】\n" + user_message.strip())
    else:
        sections.append("【最新用户消息】\n" + latest_text)
    user_prompt = "\n\n".join(sections)
    return system_prompt, user_prompt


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
    reason: str = ""
    error: str = ""


class AirCoordinator:
    """Coordinates multi-character speaker selection, shared blackboard, and turn handoff."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        llm_client: Any = None,
        timeline_service: TimelineService | None = None,
        *,
        group_wake_words: Sequence[str] = DEFAULT_GROUP_WAKE_WORDS,
        judge_timeout_s: float = DEFAULT_JUDGE_TIMEOUT_S,
        active_window_s: float = DEFAULT_ACTIVE_WINDOW_S,
    ) -> None:
        self.db = db
        self.settings = settings
        self.llm_client = llm_client
        self.timeline_service = timeline_service or TimelineService(db, settings)
        self.default_group_wake_words: tuple[str, ...] = tuple(group_wake_words)
        self.judge_timeout_s: float = float(judge_timeout_s)
        self.active_window_s: float = float(active_window_s)

        self._room_locks: dict[str, asyncio.Lock] = {}
        self._bot_chain_count: dict[str, int] = {}
        self._last_followup_reason: dict[str, str] = {}
        self._latest_blackboards: dict[str, SharedBlackboard] = {}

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

    def get_cached_blackboard(self, room_key: str) -> SharedBlackboard | None:
        """Return the most recently refreshed shared blackboard snapshot for room_key."""
        return self._latest_blackboards.get(room_key)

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
    ) -> dict[str, str]:
        """Determine each character's latest speak timestamp in this co-visible room."""
        char_ids = _dedupe_preserve_order(visible_char_ids)
        if not char_ids:
            return {}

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

        # 1. Check character_read_cursors for this room_key.
        placeholders = ",".join("?" for _ in char_ids)
        cursor_rows = await self.db.fetchall(
            f"""
            SELECT character_id, last_spoke_at
            FROM character_read_cursors
            WHERE scope_key = ? AND character_id IN ({placeholders}) AND last_spoke_at IS NOT NULL
            """,
            [room_key, *char_ids],
        )
        for row in cursor_rows:
            _consider(str(row["character_id"]), row["last_spoke_at"])

        # 2. Check non-recalled co-visible messages in timeline_messages for this room_key.
        vis_clauses = " AND ".join(
            "EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)"
            for _ in char_ids
        )
        msg_rows = await self.db.fetchall(
            f"""
            SELECT tm.sender_id, MAX(tm.created_at) AS latest_at
            FROM timeline_messages tm
            WHERE tm.room_key = ?
              AND tm.recalled_at IS NULL
              AND tm.sender_type = 'character'
              AND tm.sender_id IN ({placeholders})
              AND {vis_clauses}
            GROUP BY tm.sender_id
            """,
            [room_key, *char_ids, *char_ids],
        )
        for row in msg_rows:
            _consider(str(row["sender_id"]), row["latest_at"])

        return last_spoke

    async def resolve_profiles(
        self,
        present_characters: Sequence[str | dict[str, Any] | CharacterProfile],
        *,
        room_key: str | None = None,
        now_utc: datetime | None = None,
    ) -> list[CharacterProfile]:
        """Normalize character specs (IDs, dicts, or profiles) and enrich from DB."""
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
            last_spoke_map = await self._load_last_spoke_map(room_key, ids)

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
        """Build the co-visible shared blackboard from non-recalled timeline_messages.

        STRICT ISOLATION: only messages in `room_key` whose `visible_char_ids_json`
        contains EVERY character in `visible_char_ids` are included, preventing
        private 1v1 messages from ever leaking into a shared multi-character room.
        """
        clean_visible = _dedupe_preserve_order(visible_char_ids)
        now_dt = _ensure_utc(now_utc)
        profiles = await self.resolve_profiles(clean_visible, room_key=room_key, now_utc=now_dt)

        if not clean_visible:
            board = SharedBlackboard(
                room_key=room_key,
                visible_char_ids=[],
                entries=[],
                participants=[],
                formatted_text="",
                latest_seq=0,
            )
            self._latest_blackboards[room_key] = board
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
        rows = await self.db.fetchall(
            f"""
            SELECT tm.id, tm.seq, tm.channel, tm.room_key, tm.sender_type, tm.sender_id,
                   tm.visible_char_ids_json, tm.content, tm.created_at,
                   c.name AS sender_name
            FROM timeline_messages tm
            LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
            WHERE tm.room_key = ?
              AND tm.recalled_at IS NULL
              AND {vis_clauses}
            ORDER BY tm.seq DESC
            LIMIT ?
            """,
            [room_key, *clean_visible, safe_limit],
        )

        required_set = set(clean_visible)
        entries: list[dict[str, Any]] = []
        lines: list[str] = []
        latest_seq = 0

        for row in reversed(rows):
            msg_visible = json.loads(row["visible_char_ids_json"] or "[]")
            if not required_set.issubset(set(msg_visible)):
                logger.critical(
                    "Blackboard isolation safeguard blocked message_id=%s in room_key=%s",
                    row["id"],
                    room_key,
                )
                continue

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
        )
        self._latest_blackboards[room_key] = board
        return board

    # ------------------------------------------------------------------
    # Level 4 dual-judge concurrent race
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_route_signature(resolved: Any) -> tuple[str, str | None, str] | None:
        """Extract canonical `(provider_id, provider_key_id, model_id)` from a resolved LLM route."""
        if resolved is None:
            return None
        provider_obj = getattr(resolved, "provider", None)
        model_id_raw = getattr(resolved, "model_id", None)
        key_id_raw = getattr(resolved, "provider_key_id", None)

        if provider_obj is None and isinstance(resolved, (tuple, list)) and len(resolved) >= 2:
            provider_obj = resolved[0]
            model_id_raw = resolved[1]

        if isinstance(provider_obj, dict):
            provider_id = str(provider_obj.get("id") or "").strip()
            if key_id_raw is None:
                key_id_raw = provider_obj.get("provider_key_id")
        else:
            provider_id = str(getattr(provider_obj, "id", "") or "").strip()
            if key_id_raw is None:
                key_id_raw = getattr(provider_obj, "provider_key_id", None)

        model_id = str(model_id_raw or "").strip()
        if not provider_id or not model_id:
            return None

        provider_key_id = str(key_id_raw).strip() if key_id_raw is not None else None
        if provider_key_id == "":
            provider_key_id = None
        return (provider_id, provider_key_id, model_id)

    async def _select_judge_purposes(self) -> list[str]:
        """Select active initial L4 judge route purpose(s):
        - Prefer `air_judge_a`; if `air_judge_b` has a distinct `(provider_id, provider_key_id, model_id)`,
          run concurrent dual race.
        - If `air_judge_a` is unconfigured/unavailable, fall back to `air_judge_b` -> `utility_default`.
        """
        if self.llm_client is None:
            return []

        resolve_fn = getattr(self.llm_client, "resolve_route", None)
        if not callable(resolve_fn):
            # Duck-typed test mock implementing complete(purpose=...) without DB routing.
            return list(_JUDGE_PURPOSES)

        rows = await self.db.fetchall(
            """
            SELECT purpose, provider_id, model_id
            FROM model_routes
            WHERE purpose IN ('air_judge_a', 'air_judge_b', 'utility_default')
            """
        )
        row_map = {str(r["purpose"]): r for r in rows}

        def _is_explicit(purpose: str) -> bool:
            r = row_map.get(purpose)
            return bool(r is not None and r["provider_id"] and r["model_id"] and str(r["model_id"]).strip())

        explicit: list[str] = [p for p in _JUDGE_PURPOSES if _is_explicit(p)]

        available: list[str] = []
        seen_signatures: dict[tuple[str, str | None, str], str] = {}

        async def _try_add(purpose: str) -> bool:
            try:
                res = resolve_fn(purpose)
                if inspect.isawaitable(res):
                    res = await res
                sig = self._extract_route_signature(res)
                if sig is not None and sig in seen_signatures:
                    logger.info(
                        "Air judge route '%s' resolved to identical target %s as '%s'; "
                        "deduplicating to single call",
                        purpose,
                        sig,
                        seen_signatures[sig],
                    )
                    return True
                if sig is not None:
                    seen_signatures[sig] = purpose
                available.append(purpose)
                return True
            except AppError as exc:
                logger.warning("Air judge route '%s' unavailable: %s", purpose, exc.message)
            except Exception as exc:
                logger.warning("Air judge route '%s' resolution error: %s", purpose, exc)
            return False

        if explicit:
            for purpose in explicit:
                await _try_add(purpose)
            if not available:
                # Configured judge route(s) unavailable (e.g. disabled provider) -> fall back to utility_default.
                await _try_add("utility_default")
            return available

        fallback_order = (
            ("utility_default",)
            if _is_explicit("utility_default")
            else ("air_judge_a", "air_judge_b", "utility_default")
        )
        for purpose in fallback_order:
            if await _try_add(purpose):
                break
        return available

    async def _select_followup_judge_purpose(self) -> str | None:
        """Resolve followup director judge route: `air_judge_b` -> `air_judge_a` -> `utility_default`.

        Checks explicit DB rows first so an unconfigured `air_judge_b` properly falls back to
        `air_judge_a` before `utility_default` (instead of letting `LLMClient.resolve_route`
        jump directly from `air_judge_b` to `utility_default`).
        """
        if self.llm_client is None:
            return None
        complete_fn = getattr(self.llm_client, "complete", None)
        if not callable(complete_fn):
            return None

        resolve_fn = getattr(self.llm_client, "resolve_route", None)
        if not callable(resolve_fn):
            # Duck-typed test stub without DB route resolution -> always invoke air_judge_b.
            return "air_judge_b"

        rows = await self.db.fetchall(
            """
            SELECT purpose, provider_id, model_id
            FROM model_routes
            WHERE purpose IN ('air_judge_b', 'air_judge_a', 'utility_default')
            """
        )
        row_map = {str(r["purpose"]): r for r in rows}
        priority_order = ("air_judge_b", "air_judge_a", "utility_default")
        explicit_candidates = [
            p
            for p in priority_order
            if (r := row_map.get(p)) is not None
            and r["provider_id"]
            and r["model_id"]
            and str(r["model_id"]).strip()
        ]
        candidates = explicit_candidates if explicit_candidates else list(priority_order)

        for purpose in candidates:
            try:
                res = resolve_fn(purpose)
                if inspect.isawaitable(res):
                    res = await res
                if res is not None:
                    return purpose
            except AppError as exc:
                logger.warning("Air followup judge route '%s' unavailable: %s", purpose, exc.message)
            except Exception as exc:
                logger.warning("Air followup judge route '%s' resolution error: %s", purpose, exc)

        return None

    async def has_followup_judge_route(self) -> bool:
        """Return True if a followup judge route (`air_judge_b`/`air_judge_a`/`utility_default`) is usable."""
        return (await self._select_followup_judge_purpose()) is not None

    async def _invoke_single_judge(
        self,
        *,
        purpose: str,
        system_prompt: str,
        user_prompt: str,
        manifest: dict[str, Any],
        timeout_s: float,
        valid_char_ids: Sequence[str],
        cancel_event: asyncio.Event,
    ) -> _JudgeAttemptResult:
        """Invoke one judge route and parse its JSON response, preserving trace_id on failure."""
        complete_fn = getattr(self.llm_client, "complete", None)
        if not callable(complete_fn):
            return _JudgeAttemptResult(
                purpose=purpose,
                ok=False,
                error="RuntimeError: llm_client lacks complete() method",
            )

        candidate_kwargs: dict[str, Any] = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "manifest": manifest,
            "character_id": None,
            "params": {
                "temperature": 0.0,
                "max_tokens": DEFAULT_JUDGE_MAX_TOKENS,
                "timeout_s": timeout_s,
                "disable_thinking": True,
            },
            "cancel_event": cancel_event,
            "disable_thinking": True,
        }

        sig = inspect.signature(complete_fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        call_kwargs = (
            candidate_kwargs
            if has_var_kw
            else {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        )

        trace_id: str | None = None
        try:
            llm_res = await complete_fn(**call_kwargs)
            raw_tid = getattr(llm_res, "trace_id", None)
            trace_id = str(raw_tid) if raw_tid else None
            content = llm_res if isinstance(llm_res, str) else getattr(llm_res, "content", "")
            targets, followup, reason = parse_air_judge_json(str(content or ""), valid_char_ids)
            return _JudgeAttemptResult(
                purpose=purpose,
                ok=True,
                trace_id=trace_id,
                targets=targets,
                followup=followup,
                reason=reason,
            )
        except asyncio.CancelledError:
            raise
        except AppError as exc:
            if trace_id is None and isinstance(exc.detail, dict) and exc.detail.get("trace_id"):
                trace_id = str(exc.detail["trace_id"])
            return _JudgeAttemptResult(
                purpose=purpose,
                ok=False,
                trace_id=trace_id,
                error=f"{exc.code}: {exc.message}",
            )
        except Exception as exc:
            return _JudgeAttemptResult(
                purpose=purpose,
                ok=False,
                trace_id=trace_id,
                error=f"{type(exc).__name__}: {exc}",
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
    ) -> AirDecision:
        """Run concurrent race across air_judge_a / air_judge_b with FIRST_COMPLETED & fallback."""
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
        purposes = await self._select_judge_purposes()

        if not purposes:
            fallback_id = (
                quoted_profile.id
                if quoted_profile is not None
                else self._pick_fallback_recent(profiles, blackboard)
            )
            logger.warning(
                "Air judge unavailable (no configured routes) for room_key=%s; "
                "falling back to fallback_recent=%s",
                room_key,
                fallback_id,
            )
            return AirDecision(
                targets=[fallback_id],
                followup=False,
                level="fallback_recent",
                reason="no_judge_routes_configured",
                judge_trace_ids=[],
                fallback_used=True,
            )

        clean_trigger = str(trigger_context or "").strip()
        system_prompt, user_prompt = _build_judge_prompts(
            blackboard=blackboard,
            user_message=user_message,
            reply_to=reply_to,
            quoted_profile=quoted_profile,
            profiles=profiles,
            trigger_context=clean_trigger or None,
        )

        base_manifest: dict[str, Any] = {
            "component": "air_coordinator",
            "room_key": room_key,
            "present_character_ids": valid_char_ids,
            "blackboard_count": len(blackboard.entries),
            "blackboard_latest_seq": blackboard.latest_seq,
            "judge_purposes": list(purposes),
            "slots": [
                {
                    "slot_key": "air_judge_system",
                    "chars": len(system_prompt),
                    "rendered_text": system_prompt,
                },
                {
                    "slot_key": "air_judge_blackboard",
                    "chars": len(user_prompt),
                    "rendered_text": user_prompt,
                },
            ],
        }
        if clean_trigger:
            base_manifest["trigger_context"] = clean_trigger

        tasks: dict[asyncio.Task[Any], tuple[str, asyncio.Event]] = {}
        for purpose in purposes:
            cancel_ev = asyncio.Event()
            manifest_copy = dict(base_manifest)
            manifest_copy["purpose"] = purpose
            task = asyncio.create_task(
                self._invoke_single_judge(
                    purpose=purpose,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    manifest=manifest_copy,
                    timeout_s=timeout_s,
                    valid_char_ids=valid_char_ids,
                    cancel_event=cancel_ev,
                ),
                name=f"air-judge-{purpose}",
            )
            tasks[task] = (purpose, cancel_ev)

        pending: set[asyncio.Task[Any]] = set(tasks.keys())
        cancel_waiter: asyncio.Task[Any] | None = (
            asyncio.create_task(cancel_event.wait(), name="air-judge-cancel-waiter")
            if cancel_event is not None
            else None
        )
        trace_ids: list[str] = []
        failures: list[str] = []

        loop = asyncio.get_running_loop()
        effective_timeout = max(0.05, float(timeout_s))
        deadline = loop.time() + effective_timeout

        async def _cancel_remaining(remaining_tasks: set[asyncio.Task[Any]]) -> None:
            if not remaining_tasks:
                return
            for t in remaining_tasks:
                p_name, c_ev = tasks[t]
                c_ev.set()
                if not t.done():
                    t.cancel()
                    logger.debug("Cancelled slower/timed-out air judge task: %s", p_name)
            # Reap cancelled tasks cleanly without letting a misbehaving task stall shutdown.
            done_reap, still_running = await asyncio.wait(remaining_tasks, timeout=0.25)
            for t in done_reap:
                if not t.cancelled():
                    _ = t.exception()
            if still_running:
                logger.warning(
                    "Some cancelled air judge tasks did not exit within 250ms: %s",
                    [tasks[t][0] for t in still_running],
                )

        try:
            while pending:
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

                remaining_s = deadline - loop.time()
                if remaining_s <= 0:
                    failures.append(f"timeout({effective_timeout:.2f}s)")
                    break

                wait_set: set[asyncio.Task[Any]] = set(pending)
                if cancel_waiter is not None:
                    wait_set.add(cancel_waiter)

                done, _still_waiting = await asyncio.wait(
                    wait_set,
                    timeout=remaining_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    failures.append(f"timeout({effective_timeout:.2f}s)")
                    break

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
                        failures.append(f"{purpose_name}:cancelled")
                        continue
                    exc = finished.exception()
                    if exc is not None:
                        logger.warning(
                            "Air judge '%s' raised unexpected error in room_key=%s: %s",
                            purpose_name,
                            room_key,
                            exc,
                        )
                        failures.append(f"{purpose_name}:{type(exc).__name__}")
                        continue

                    attempt: _JudgeAttemptResult = finished.result()
                    if attempt.trace_id:
                        trace_ids.append(attempt.trace_id)

                    if not attempt.ok:
                        logger.warning(
                            "Air judge '%s' failed/invalid in room_key=%s (trace_id=%s): %s",
                            attempt.purpose,
                            room_key,
                            attempt.trace_id,
                            attempt.error,
                        )
                        failures.append(f"{attempt.purpose}:{attempt.error}")
                        continue

                    # Winner found: immediately cancel any slower judge task(s)!
                    await _cancel_remaining(pending)
                    pending = set()

                    if not attempt.targets:
                        logger.info(
                            "Air judge '%s' returned Level 5 silent decision for room_key=%s: %s",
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
                        )

                    return AirDecision(
                        targets=attempt.targets,
                        followup=attempt.followup,
                        level="level4_judge",
                        reason=attempt.reason or f"{attempt.purpose}:selected",
                        judge_trace_ids=trace_ids,
                        fallback_used=False,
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

        fallback_id = (
            quoted_profile.id
            if quoted_profile is not None
            else self._pick_fallback_recent(profiles, blackboard)
        )
        failure_summary = "; ".join(failures) if failures else "all_judges_failed"
        logger.warning(
            "All air judges failed/timed out in room_key=%s (%s); "
            "falling back to fallback_recent=%s",
            room_key,
            failure_summary,
            fallback_id,
        )
        return AirDecision(
            targets=[fallback_id],
            followup=False,
            level="fallback_recent",
            reason=f"judge_failed_fallback_recent:{failure_summary}",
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
    ) -> AirDecision:
        """Execute the 5-level speaker selection funnel (with single-character 0-cost bypass)."""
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
        profiles = await self.resolve_profiles(present_characters, room_key=room_key, now_utc=now_dt)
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

        # Level 2 (0ms): Configurable group wake words -> all present characters by sort_order.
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

        # Level 3 (0ms): Data-driven name/alias mentions strictly ordered by earliest char index.
        alias_hits = match_alias_mentions(effective_message, profiles)
        if alias_hits:
            targets = [cid for _, cid, _ in alias_hits]
            matched_terms = [term for _, _, term in alias_hits]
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

        # Level 3.5 (0ms): Direct quote of an in-room character's message prioritizes that character.
        quoted_profile = _resolve_quoted_profile(reply_to, profiles)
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

        # Level 4 (~0.4s): Dual small-model concurrent race judge (with Level 5 silence & fallback).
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
            reply_to=reply_to,
            quoted_profile=quoted_profile,
            cancel_event=cancel_event,
            trigger_context=clean_trigger or None,
        )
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
                cached_board = self._latest_blackboards.get(room_key)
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
        """Invoke the compact followup director judge with strict timeout and instant cancellation."""
        start_mono = time.monotonic()
        complete_fn = getattr(self.llm_client, "complete", None)
        if not callable(complete_fn):
            return FollowupDecision(
                next_char_id=None,
                style="stop",
                reason="judge_unavailable",
                path="judge_fallback_stop",
                latency_ms=0,
                purpose=purpose,
            )

        system_prompt, user_prompt = _build_followup_judge_prompts(
            eligible_profiles=safe_eligible,
            speak_counts=speak_counts,
            last_speaker_id=last_speaker_id,
            last_speaker_name=last_speaker_name,
            latest_reply_text=latest_reply_text,
            recent_messages=recent_messages,
            bot_chain_count=bot_chain_count,
            max_bot_chain=max_bot_chain,
            hop_initial_followup=hop_initial_followup,
        )

        effective_timeout = max(0.05, float(timeout_s))
        eligible_ids = [p.id for p in safe_eligible]
        manifest: dict[str, Any] = {
            "component": "air_followup_judge",
            "purpose": purpose,
            "room_key": room_key,
            "last_speaker_id": last_speaker_id,
            "eligible_character_ids": eligible_ids,
            "bot_chain_count": bot_chain_count,
            "max_bot_chain": max_bot_chain,
            "slots": [
                {
                    "slot_key": "air_followup_system",
                    "chars": len(system_prompt),
                    "rendered_text": system_prompt,
                },
                {
                    "slot_key": "air_followup_context",
                    "chars": len(user_prompt),
                    "rendered_text": user_prompt,
                },
            ],
        }

        # Use an internal cancel_event so judge timeouts NEVER mutate the caller's turn cancel_event.
        internal_cancel = asyncio.Event()
        candidate_kwargs: dict[str, Any] = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "manifest": manifest,
            "character_id": None,
            "params": {
                "temperature": 0.0,
                "max_tokens": DEFAULT_FOLLOWUP_JUDGE_MAX_TOKENS,
                "timeout_s": effective_timeout,
                "disable_thinking": True,
            },
            "cancel_event": internal_cancel,
            "disable_thinking": True,
        }
        sig = inspect.signature(complete_fn)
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
            complete_fn(**call_kwargs),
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
                    "Swallowed late exception from aborted followup judge task "
                    "(room_key=%s, purpose=%s): %s: %s",
                    room_key,
                    purpose,
                    type(exc).__name__,
                    exc,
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
                    "Air followup judge '%s' timed out after %.2fs in room_key=%s; stopping chain safely",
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
                if isinstance(exc, AppError) and isinstance(exc.detail, dict) and exc.detail.get("trace_id"):
                    trace_id = str(exc.detail["trace_id"])
                err_desc = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Air followup judge '%s' failed in room_key=%s (trace_id=%s): %s",
                    purpose,
                    room_key,
                    trace_id,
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
                    err_desc[:160],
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

            llm_res = judge_task.result()
            raw_tid = getattr(llm_res, "trace_id", None)
            trace_id = str(raw_tid) if raw_tid else None
            raw_content = llm_res if isinstance(llm_res, str) else getattr(llm_res, "content", "")

            try:
                next_char_id, style = parse_followup_judge_json(str(raw_content or ""), safe_eligible)
            except Exception as parse_exc:
                logger.warning(
                    "Air followup judge '%s' returned invalid/ineligible output in room_key=%s "
                    "(trace_id=%s): %s",
                    purpose,
                    room_key,
                    trace_id,
                    parse_exc,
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
                    str(parse_exc)[:160],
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

            # Final iron-rule guard: NEVER allow next_char_id == last_speaker_id.
            if next_char_id is not None and next_char_id == last_speaker_id:
                logger.warning(
                    "Blocked self-consecutive followup %s == last_speaker_id in room_key=%s",
                    next_char_id,
                    room_key,
                )
                next_char_id = None
                style = "stop"

            reason = f"judge_{style}" if next_char_id is not None else "judge_stop"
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
                    recent_messages=recent_messages,
                    allow_banter=effective_allow_banter,
                    path="rule",
                )
            )

        # 4. Smart compact director judge (`air_judge_b` -> `air_judge_a` -> `utility_default`).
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
                recent_messages=recent_messages,
                allow_banter=effective_allow_banter,
                path="rule_fallback",
            )
            logger.info(
                "air_followup_judge room_key=%s purpose=none status=fallback_rule next_char_id=%s "
                "style=%s latency_ms=0 trace_id=None eligible=%s bot_chain=%d/%d detail=no_judge_route_configured",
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

        effective_recent = recent_messages
        if effective_recent is None:
            cached_board = self._latest_blackboards.get(room_key)
            if cached_board is not None:
                effective_recent = cached_board.entries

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
            row = await self.db.fetchone(
                """
                SELECT seq FROM timeline_messages
                WHERE room_key = ? AND sender_type = 'character' AND sender_id = ? AND recalled_at IS NULL
                ORDER BY seq DESC LIMIT 1
                """,
                (room_key, char_id),
            )
            if row is not None:
                seq = int(row["seq"])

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
                    cached_board = self.get_cached_blackboard(room_key)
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
