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
DEFAULT_MAX_BOT_CHAIN: int = 1
MAX_BOT_CHAIN_HARD_LIMIT: int = 4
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
    if max_bot_chain is None:
        return DEFAULT_MAX_BOT_CHAIN
    try:
        value = int(max_bot_chain)
    except (TypeError, ValueError):
        return DEFAULT_MAX_BOT_CHAIN
    return max(0, min(value, MAX_BOT_CHAIN_HARD_LIMIT))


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
    if not reply_text or is_silent_reply(reply_text) or not profiles:
        return []
    spoken_set = {str(cid) for cid in (spoken_ids or ())}
    ordered: list[str] = []
    seen: set[str] = set()
    for hits in (
        match_explicit_mentions(reply_text, profiles),
        match_alias_mentions(reply_text, profiles),
    ):
        for _, char_id, _ in hits:
            if char_id in spoken_set or char_id in seen:
                continue
            seen.add(char_id)
            ordered.append(char_id)
    return ordered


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

    system_prompt = (
        "你是多人聊天室的「读空气」发言裁判。请根据在场角色信息、最近共享黑板与用户最新消息，"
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

    def get_last_followup_reason(self, room_key: str) -> str:
        """Return the reason recorded by the most recent `evaluate_followup_speaker` call."""
        return self._last_followup_reason.get(room_key, "")

    def get_cached_blackboard(self, room_key: str) -> SharedBlackboard | None:
        """Return the most recently refreshed shared blackboard snapshot for room_key."""
        return self._latest_blackboards.get(room_key)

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

    async def _resolve_profiles(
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
        profiles = await self._resolve_profiles(clean_visible, room_key=room_key, now_utc=now_dt)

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
        """Select active judge route purpose(s): dual race when distinct routes configured,
        single call when only one route exists or both resolve to the identical
        `(provider_id, provider_key_id, model_id)`.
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
            WHERE purpose IN ('air_judge_a', 'air_judge_b')
            """
        )
        explicit: list[str] = []
        row_map = {str(r["purpose"]): r for r in rows}
        for purpose in _JUDGE_PURPOSES:
            r = row_map.get(purpose)
            if r is not None and r["provider_id"] and r["model_id"]:
                explicit.append(purpose)

        # If explicit judge route(s) are set, validate them; otherwise try single fallback via utility_default.
        candidates = explicit if explicit else ["air_judge_a"]

        available: list[str] = []
        seen_signatures: dict[tuple[str, str | None, str], str] = {}
        for purpose in candidates:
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
                    continue
                if sig is not None:
                    seen_signatures[sig] = purpose
                available.append(purpose)
            except AppError as exc:
                logger.warning("Air judge route '%s' unavailable: %s", purpose, exc.message)
            except Exception as exc:
                logger.warning("Air judge route '%s' resolution error: %s", purpose, exc)

        return available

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
            },
            "cancel_event": cancel_event,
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
    ) -> AirDecision:
        """Run concurrent race across air_judge_a / air_judge_b with FIRST_COMPLETED & fallback."""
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

        system_prompt, user_prompt = _build_judge_prompts(
            blackboard=blackboard,
            user_message=user_message,
            reply_to=reply_to,
            quoted_profile=quoted_profile,
            profiles=profiles,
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
                remaining_s = deadline - loop.time()
                if remaining_s <= 0:
                    failures.append(f"timeout({effective_timeout:.2f}s)")
                    break

                done, pending = await asyncio.wait(
                    pending,
                    timeout=remaining_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    failures.append(f"timeout({effective_timeout:.2f}s)")
                    break

                for finished in done:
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
        profiles = await self._resolve_profiles(present_characters, room_key=room_key, now_utc=now_dt)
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

        # Level 1 (0ms): Explicit @name / @alias ordered by '@' appearance index.
        at_hits = match_explicit_mentions(user_message, profiles)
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
        group_word = match_group_wake_words(user_message, wake_words)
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
        alias_hits = match_alias_mentions(user_message, profiles)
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
        )
        return self._log_decision(
            room_key=room_key,
            present_count=present_count,
            decision=decision,
        )

    # ------------------------------------------------------------------
    # Controlled bot-to-bot followup evaluation
    # ------------------------------------------------------------------

    async def collect_initial_followup_queue(
        self,
        *,
        room_key: str,
        initial_replies: Sequence[str],
        present_characters: Sequence[str | dict[str, Any] | CharacterProfile],
        spoken_ids: Iterable[str],
    ) -> list[str]:
        """Scan all non-silent initial replies and collect mentioned unspoken peers in order."""
        if not initial_replies:
            return []
        profiles = await self._resolve_profiles(present_characters, room_key=room_key)
        spoken_set = {str(cid) for cid in spoken_ids}
        queue: list[str] = []
        seen: set[str] = set()
        for text in initial_replies:
            for peer_id in extract_mentioned_unspoken_peers(text, profiles, spoken_set):
                if peer_id not in seen:
                    seen.add(peer_id)
                    queue.append(peer_id)
        return queue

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
    ) -> str | None:
        """Determine whether an unspoken present character gets a controlled followup turn.

        - Immediately terminates chain if `reply_text` is `[SILENT]`.
        - Excludes `speaker_id` and every ID in `spoken_ids` (at most 1 turn per speaker
          per round, eliminating A->B->A ping-pong).
        - Extracts ALL newly mentioned unspoken peers from `reply_text` into `pending_queue`
          (preserving appearance order and deduplicating), then pops the next queued peer
          with reason `peer_mentioned`.
        - When `pending_queue` is empty and `initial_followup=True`, selects the unspoken
          peer who has gone the longest without speaking (using `recent_messages` and DB
          `last_spoke_at`), with reason `initial_followup`.
        - Smart anti-spam cap:
          * When `max_bot_chain` is explicitly provided (not None), clamps to `[0, 4]`.
          * When `max_bot_chain` is None (unconfigured), keeps spontaneous unmentioned
            followup conservative at `1` hop, while allowing explicitly mentioned unspoken
            peers to drain up to `min(len(present) - 1, MAX_BOT_CHAIN_HARD_LIMIT)`.
        """
        if is_silent_reply(reply_text):
            logger.info(
                "Followup chain terminated immediately due to [SILENT] from %s in room_key=%s",
                speaker_id,
                room_key,
            )
            self._last_followup_reason[room_key] = "silent"
            return None

        profiles = await self._resolve_profiles(present_characters, room_key=room_key)
        effective_spoken = {str(speaker_id)}
        if spoken_ids is not None:
            effective_spoken.update(str(cid) for cid in spoken_ids if str(cid))

        unspoken_profiles = [p for p in profiles if p.id not in effective_spoken]
        unspoken_id_set = {p.id for p in unspoken_profiles}

        queue = pending_queue if pending_queue is not None else []
        if queue:
            cleaned_queue: list[str] = []
            seen_q: set[str] = set()
            for cid in queue:
                if cid in unspoken_id_set and cid not in seen_q:
                    seen_q.add(cid)
                    cleaned_queue.append(cid)
            queue[:] = cleaned_queue

        if not unspoken_profiles:
            self._last_followup_reason[room_key] = "no_unspoken_peers"
            return None

        # Merge newly mentioned unspoken peers from reply_text into pending_queue in order.
        existing_in_queue = set(queue)
        for peer_id in extract_mentioned_unspoken_peers(reply_text, profiles, effective_spoken):
            if peer_id not in existing_in_queue:
                existing_in_queue.add(peer_id)
                queue.append(peer_id)

        has_mentioned = bool(queue)
        if max_bot_chain is not None:
            effective_max = clamp_max_bot_chain(max_bot_chain)
        elif has_mentioned:
            effective_max = min(max(0, len(profiles) - 1), MAX_BOT_CHAIN_HARD_LIMIT)
        else:
            effective_max = DEFAULT_MAX_BOT_CHAIN

        current_count = self._bot_chain_count.get(room_key, 0)
        if current_count >= effective_max:
            logger.info(
                "Followup chain capped in room_key=%s: count=%d >= max=%d (raw=%r, queue_len=%d)",
                room_key,
                current_count,
                effective_max,
                max_bot_chain,
                len(queue),
            )
            self._last_followup_reason[room_key] = "capped"
            return None

        if has_mentioned:
            next_char_id = queue.pop(0)
            self._bot_chain_count[room_key] = current_count + 1
            self._last_followup_reason[room_key] = "peer_mentioned"
            return next_char_id

        if initial_followup:
            effective_recent = recent_messages
            if effective_recent is None:
                cached_board = self._latest_blackboards.get(room_key)
                if cached_board is not None:
                    effective_recent = cached_board.entries
            picked = _pick_least_recently_spoken(unspoken_profiles, effective_recent)
            if picked is None:
                self._last_followup_reason[room_key] = "no_unspoken_peers"
                return None
            self._bot_chain_count[room_key] = current_count + 1
            self._last_followup_reason[room_key] = "initial_followup"
            return picked.id

        self._last_followup_reason[room_key] = "no_trigger"
        return None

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
    ) -> MultiTurnResult:
        """Run a full serialized multi-character turn:
        1. Acquire room lock (unless caller already holds it).
        2. Reset bot chain counter for this human message.
        3. Decide initial speaker(s) via the 5-level funnel.
        4. Execute each selected speaker STRICTLY SEQUENTIALLY, advancing the shared blackboard
           immediately after each reply so the next speaker sees the complete reply.
        5. Whenever unspoken present peers remain after non-silent initial replies, run the
           controlled unspoken-peer followup queue (at most 1 turn per character per round,
           bounded by configured `air_max_bot_chain` or smart anti-spam cap up to
           `MAX_BOT_CHAIN_HARD_LIMIT`), swallowing `[SILENT]`.
        """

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
            for char_id in decision.targets:
                raw_res = await generate_for_char(char_id, is_followup=False)
                content, msg_dict, silent = self._normalize_generation_result(raw_res)

                if silent:
                    logger.info(
                        "Initial speaker %s returned [SILENT] in room_key=%s; swallowing bubble",
                        char_id,
                        room_key,
                    )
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

            # Controlled unspoken-peer followup queue: unified across 2+ and 3+ character rooms.
            spoken_ids: set[str] = {str(cid) for cid in decision.targets}
            non_silent_initial = [o for o in outcomes if not o.silent]
            if len(visible_ids) > 1 and non_silent_initial and len(spoken_ids) < len(visible_ids):
                configured_max_chain = await self._resolve_configured_max_bot_chain(max_bot_chain)
                pending_followup_queue = await self.collect_initial_followup_queue(
                    room_key=room_key,
                    initial_replies=[o.content for o in non_silent_initial],
                    present_characters=present_characters,
                    spoken_ids=spoken_ids,
                )
                cached_board = self.get_cached_blackboard(room_key)
                recent_messages = cached_board.entries if cached_board is not None else None
                last_speaker_id = non_silent_initial[-1].character_id
                last_reply_content = non_silent_initial[-1].content
                hop = 0

                while len(spoken_ids) < len(visible_ids):
                    hop_initial_followup = decision.followup if hop == 0 else False
                    next_char_id = await self.evaluate_followup_speaker(
                        room_key=room_key,
                        speaker_id=last_speaker_id,
                        reply_text=last_reply_content,
                        present_characters=present_characters,
                        initial_followup=hop_initial_followup,
                        max_bot_chain=configured_max_chain,
                        spoken_ids=spoken_ids,
                        pending_queue=pending_followup_queue,
                        recent_messages=recent_messages,
                    )
                    if next_char_id is None or next_char_id in spoken_ids:
                        break

                    followup_reason = self.get_last_followup_reason(room_key)
                    logger.info(
                        "air_followup room_key=%s hop=%d prev_speaker=%s next_speaker=%s reason=%s queue_remaining=%d",
                        room_key,
                        hop,
                        last_speaker_id,
                        next_char_id,
                        followup_reason,
                        len(pending_followup_queue),
                    )
                    spoken_ids.add(next_char_id)

                    raw_res = await generate_for_char(next_char_id, is_followup=True)
                    content, msg_dict, silent = self._normalize_generation_result(raw_res)

                    if silent:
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
                            last_reply_content = ""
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
