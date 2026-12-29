"""Offline dual-character backstage theater, 4-tier evidence daily diary with QA, and 04:00 consolidation.

Design guarantees:
- Offline backstage theater (`maybe_run_backstage_theater`) runs strictly when ALL 5 conditions hold:
  (1) >= 2 enabled characters exist, (2) two enabled characters share the exact same non-empty room_id,
  (3) both have sleep_state == 'awake', (4) user has been idle >= backstage_idle_minutes (default 45),
  (5) daily backstage session count < backstage_daily_limit (default 3). Every skip logs a clear reason.
- Daily diary (`generate_daily_diary`) enforces per-character hard isolation (`visible_char_ids_json`),
  idempotency via `(character_id, diary_date)` lookup + DB `idx_memories_diary_unique` fallback,
  4-tier evidence ledger (`[已确认发生]` / `[幕后推演]` / `[原计划，不能声称已完成]` / `[状态底色，不是事件]`),
  local anti-hallucination QA (`validate_diary_draft`), at most 1 error-guided rewrite, and honest
  short-diary degradation if the rewrite still fails QA.
- Nightly consolidation (`maybe_run_nightly_consolidation`) runs at local 04:00 (or force=True) once
  per day across all enabled characters via `app.memory.lifecycle.consolidate_old_memories`, 100%
  protecting `imprint`, `pinned`, `durable`, and `diary` memories untouched.
"""

from __future__ import annotations

import asyncio
import difflib
import inspect
import json
import logging
import re
import sqlite3
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any, Sequence
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.chat.timeline_service import (
    format_phone_channel_label,
    get_unread_sleep_group_floor_seq,
)
from app.chat.window_summary import load_world_created_at
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.proactive.dispatcher import schedule_town_event_nonblocking
from app.memory.classifier import tokenize_zh
from app.memory.lifecycle import consolidate_old_memories
from app.memory.retriever import encode_vector, normalize_vector
from app.world.calendar_context import get_calendar_context
from app.world.schedule_service import (
    _extract_json_object,
    _extract_persona_profile,
    load_character_core_card_brief,
    _resolve_local_dt,
    format_slot_time_label,
    load_active_world_meta,
)
from app.world.state_service import format_mood_whisper
from app.world.wardrobe_assets import format_outfit_one_line

logger = logging.getLogger(__name__)

DEFAULT_BACKSTAGE_IDLE_MINUTES: int = 45
DEFAULT_BACKSTAGE_DAILY_LIMIT: int = 3
DEFAULT_BACKSTAGE_ROOM_COOLDOWN_MINUTES: int = 60
BACKSTAGE_PERSONA_SUMMARY_MAX_CHARS: int = 900
MAX_BACKSTAGE_PARTICIPANTS: int = 3
DIARY_SIMILARITY_THRESHOLD: float = 0.48
DIARY_CONFIRMED_LINES_LIMIT: int = 24
DIARY_CONFIRMED_TAIL_RESERVE: int = 8
DIARY_BOOKMARK_LIMIT: int = 2
DIARY_PLANNED_LINES_LIMIT: int = 32
DIARY_EMBEDDING_TIMEOUT_SECONDS: float = 10.0
CONSOLIDATION_HOUR: int = 4

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# ---------------------------------------------------------------------------
# Local Anti-Hallucination Diary QA Patterns
# ---------------------------------------------------------------------------

_RAW_STATE_FIELD_RE = re.compile(
    r"\b(?:mood_joy|mood_anger|mood_sorrow|mood_fear|sleep_state|activity_basis|"
    r"input_epoch|execution_receipt|mood_updated_at)\b",
    re.IGNORECASE,
)

_KEY_VALUE_NUMERIC_RE = re.compile(
    r"\b(?:energy|mood|joy|anger|sorrow|fear|stamina|hp|fatigue|affection)\s*[:=]\s*\d+(?:\.\d+)?",
    re.IGNORECASE,
)

_CN_STATE_NUMERIC_RE = re.compile(
    r"(?:能量|精力|体力|心情|愉悦度?|喜悦度?|愤怒值?|悲伤值?|恐惧值?|开心值?|情绪值?|好感度?|疲劳度?|困意值?)"
    r"\s*(?:值|指数|分数|是|为|[:：=])?\s*\d+(?:\.\d+)?(?:\s*/\s*\d+|%|分|点)?",
)

_CN_FRACTION_STATE_RE = re.compile(
    r"(?:心情|能量|精力|情绪|体力|状态)[^，。！？!?\n]{0,6}\d+(?:\.\d+)?\s*/\s*(?:10|100)"
)

_HEDGE_OR_NEGATION_RE = re.compile(
    r"(?:原本打算|本来打算|原本计划|本来计划|原计划|原本想|本来想|本想|打算去|计划去|想着去|"
    r"没去|没有去|没能去|没做成|没来得及|还没去|还没做|还没吃|还没喝|还没看|还没买|还没完成|"
    r"未完成|未执行|取消了|放弃了|推迟了|留到明天|改天再|不确定有没有|不知道有没有|"
    r"记不清有没有|只是计划|只是打算|不算完成|没有完成|未能完成|并没有去|并未去|并不确定)"
)

_CONTRASTIVE_HINGE_RE = re.compile(r"(?:但是|不过|结果|后来|最后|还是|却|反而)")

_COMPLETION_CLAIM_RE = re.compile(
    r"(?:已经完成|已完成|完成了|顺利完成|按计划完成|做完了|办完了|干完了|写完了|看完了|读完了|"
    r"吃完了|喝完了|逛完了|买完了|拍完了|整理完了|打扫完了|散步完了|画完了|跑完了|"
    r"去过了|如约去了|按计划去了|照常去了|去了一趟|去了|吃过了|吃了|喝过了|喝了|"
    r"逛过了|逛了|买过了|买了|看过了|读过了|做过了|画过了|整理了|打扫了|散了步|散了会儿步|"
    r"点了一杯|点了杯|待了一下午|待了好久|待了一会儿|坐了一会儿)"
)

_GENERIC_ACTIVITY_STOPWORDS = frozenset(
    {
        "今天",
        "上午",
        "中午",
        "下午",
        "傍晚",
        "晚上",
        "清晨",
        "深夜",
        "小时",
        "时候",
        "安排",
        "计划",
        "准备",
        "一下",
        "一会儿",
        "自己",
        "房间",
        "活动",
        "日常",
        "休息",
        "发呆",
        "放松",
        "待着",
        "在家",
    }
)

_GENERIC_HOME_ROOM_TOKENS = frozenset(
    {
        "客厅",
        "厨房",
        "卧室",
        "浴室",
        "书房",
        "阳台",
        "房间",
        "屋里",
        "家里",
        "主角的家",
    }
)

_GENERIC_VERB_ONLY = frozenset(
    {
        "看书",
        "聊天",
        "吃饭",
        "喝水",
        "出门",
        "回家",
        "整理",
        "打扫",
        "散步",
        "学习",
        "工作",
        "做饭",
        "听歌",
        "刷手机",
    }
)


def _to_utc_iso(dt: datetime) -> str:
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_iso_utc(raw: str | datetime | None) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.astimezone(timezone.utc) if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
        return parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _local_day_utc_bounds(local_date: str, tz: ZoneInfo) -> tuple[str, str]:
    d = date.fromisoformat(local_date)
    start_local = datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=tz)
    end_local = start_local + timedelta(days=1)
    return _to_utc_iso(start_local), _to_utc_iso(end_local)


def _token_in_compact(token: str, compact: str) -> bool:
    if token in compact:
        return True
    # Match split Chinese verb-object phrases like "看书" -> "看完了两章书", "散步" -> "散了会儿步"
    if len(token) == 2 and all("\u4e00" <= ch <= "\u9fff" for ch in token):
        a, b = token[0], token[1]
        if re.search(rf"{re.escape(a)}[\u4e00-\u9fff0-9]{{1,4}}{re.escape(b)}", compact):
            return True
    return False


def _extract_activity_anchors(activity: str) -> tuple[str, list[str], list[str]]:
    """Return (core_phrase, non_room_tokens, specific_tokens) for matching a planned-only activity."""
    raw = re.sub(r"\s+", "", (activity or "").strip())
    core = re.sub(r"^(?:在|去|到|回)", "", raw)
    tokens = [
        t
        for t in tokenize_zh(raw).split()
        if len(t) >= 2 and t not in _GENERIC_ACTIVITY_STOPWORDS
    ]
    dedup_tokens: list[str] = []
    seen: set[str] = set()
    for t in tokens:
        if t not in seen:
            seen.add(t)
            dedup_tokens.append(t)

    # Also capture explicit place/object spans following 去/在/到/吃/喝/逛/买
    for m in re.finditer(r"(?:去|在|到|吃|喝|逛|买)([\u4e00-\u9fffA-Za-z0-9]{2,8})", raw):
        span = m.group(1)
        if span not in seen and span not in _GENERIC_ACTIVITY_STOPWORDS:
            seen.add(span)
            dedup_tokens.append(span)

    non_room_tokens = [t for t in dedup_tokens if t not in _GENERIC_HOME_ROOM_TOKENS]
    effective_tokens = non_room_tokens if non_room_tokens else dedup_tokens
    specific_tokens = [t for t in effective_tokens if t not in _GENERIC_VERB_ONLY]
    return core, effective_tokens, specific_tokens


def _clause_matches_activity(clause: str, core: str, effective_tokens: list[str], specific_tokens: list[str]) -> bool:
    if not clause:
        return False
    compact = re.sub(r"\s+", "", clause)
    if core and len(core) >= 2 and core in compact:
        return True
    if not effective_tokens:
        return False

    hit_all = [t for t in effective_tokens if _token_in_compact(t, compact)]
    if not hit_all:
        return False

    if len(effective_tokens) == 1:
        return True
    if len(hit_all) >= 2:
        return True
    # Single hit suffices for concrete outing venues/objects (e.g. "咖啡馆", "拉面", "手冲")
    hit_specific = [t for t in specific_tokens if _token_in_compact(t, compact)]
    return len(hit_specific) >= 1


def _split_diary_clauses(draft: str) -> list[tuple[str, str]]:
    """Return list of `(clause, sentence_context)` for fine-grained fabrication checking."""
    pairs: list[tuple[str, str]] = []
    sentences = [s.strip() for s in re.split(r"[。！？!?\n]+", draft) if s.strip()]
    for sent in sentences:
        sub_clauses = [c.strip() for c in re.split(r"[，,；;]+", sent) if c.strip()]
        if not sub_clauses:
            continue
        for clause in sub_clauses:
            pairs.append((clause, sent))
    return pairs


def _is_hedged_in_context(clause: str, sentence: str) -> bool:
    """Return True if the completion claim is hedged/negated rather than asserted as accomplished."""
    if _HEDGE_OR_NEGATION_RE.search(clause):
        return True
    if clause == sentence:
        return False

    # If the clause itself starts with a contrastive hinge ("不过/结果/后来/最后/还是..."),
    # an earlier hedge in the first half of the sentence does NOT excuse a completion claim here.
    if _CONTRASTIVE_HINGE_RE.search(clause):
        return False

    # Check if an earlier clause in the same sentence hedged the activity without a contrastive flip
    pos = sentence.find(clause)
    if pos > 0:
        prefix = sentence[:pos]
        if _HEDGE_OR_NEGATION_RE.search(prefix) and not _CONTRASTIVE_HINGE_RE.search(prefix):
            return True
    return False


def validate_diary_draft(
    draft: str,
    *,
    planned_only_activities: Sequence[str] = (),
    recent_diaries: Sequence[str] = (),
    similarity_threshold: float = DIARY_SIMILARITY_THRESHOLD,
) -> tuple[bool, list[str]]:
    """Local anti-hallucination QA for character daily diary drafts.

    Checks:
      1. Non-empty substantive text.
      2. Zero low-level numeric state leaks (e.g. `energy=`, `mood_joy`, `能量 80`, `心情 6.0`).
      3. Never fabricates `[原计划，不能声称已完成]` activities as completed/visited/eaten.
      4. `difflib.SequenceMatcher` similarity against recent 3-day diaries must be `< 0.48`.

    Returns `(passed, error_reasons)`.
    """
    errors: list[str] = []
    text = (draft or "").strip()

    if len(text) < 8:
        errors.append("日记正文为空或过短，请写出自然的第一人称每日记录")
        return False, errors

    # 1. Numeric state leak detection
    leak_hits: list[str] = []
    for pattern in (_RAW_STATE_FIELD_RE, _KEY_VALUE_NUMERIC_RE, _CN_STATE_NUMERIC_RE, _CN_FRACTION_STATE_RE):
        for match in pattern.finditer(text):
            snippet = match.group(0).strip()
            if snippet and snippet not in leak_hits:
                leak_hits.append(snippet)
    if leak_hits:
        errors.append(
            f"泄露了低层状态字段或数值（{', '.join(leak_hits[:4])}），日记严禁出现任何能量/心情数字或内部字段名"
        )

    # 2. Fabricated completion of planned-only activities
    clauses = _split_diary_clauses(text)
    flagged_activities: set[str] = set()
    for raw_act in planned_only_activities:
        act = (raw_act or "").strip()
        if not act or act in flagged_activities:
            continue
        core, all_tokens, specific_tokens = _extract_activity_anchors(act)
        if not core and not all_tokens:
            continue

        for clause, sentence in clauses:
            if not _clause_matches_activity(clause, core, all_tokens, specific_tokens):
                continue
            if not _COMPLETION_CLAIM_RE.search(clause):
                continue
            if _is_hedged_in_context(clause, sentence):
                continue
            flagged_activities.add(act)
            errors.append(
                f"将未确认执行的原计划「{act}」写成了已完成或已发生（问题片段：「{clause[:50]}」），"
                "未确认计划只能诚实表述为原本打算/未确认是否去成"
            )
            break

    # 3. Repetitive similarity against recent 3-day diaries
    norm_draft = re.sub(r"\s+", "", text)
    max_ratio = 0.0
    for prev in recent_diaries:
        prev_clean = (prev or "").strip()
        if not prev_clean:
            continue
        norm_prev = re.sub(r"\s+", "", prev_clean)
        raw_ratio = difflib.SequenceMatcher(None, text, prev_clean).ratio()
        norm_ratio = difflib.SequenceMatcher(None, norm_draft, norm_prev).ratio()
        ratio = max(raw_ratio, norm_ratio)
        if ratio > max_ratio:
            max_ratio = ratio

    if max_ratio >= similarity_threshold:
        errors.append(
            f"与近 3 天历史日记内容过于雷同（相似度 {max_ratio:.2f} >= {similarity_threshold:.2f}），"
            "请更换句式并聚焦今天独有的真实细节"
        )

    return len(errors) == 0, errors


def _format_qualitative_mood_fallback(state_row: Any | None) -> str:
    """Purely qualitative mood description used when state_service is not injected (ZERO numbers)."""
    if state_row is None:
        return "情绪平稳自然"
    try:
        joy = float(state_row["mood_joy"])
        anger = float(state_row["mood_anger"])
        sorrow = float(state_row["mood_sorrow"])
        fear = float(state_row["mood_fear"])
    except Exception:
        return "情绪平稳自然"

    phrases: list[str] = []
    if anger >= 7.5:
        phrases.append("心里还带着一点闷气")
    elif anger >= 6.6:
        phrases.append("略微有些小脾气")
    if sorrow >= 7.5:
        phrases.append("情绪有些低落")
    elif sorrow >= 6.6:
        phrases.append("心里隐约有点失落")
    if fear >= 7.5:
        phrases.append("有点不安和紧张")
    elif fear >= 6.6:
        phrases.append("略带一点忐忑")
    if not phrases:
        if joy >= 7.5:
            phrases.append("心情明朗轻快")
        elif joy >= 6.6:
            phrases.append("心情温和舒展")
        elif joy <= 4.5:
            phrases.append("兴致偏淡、比较安静")
        else:
            phrases.append("情绪平稳自然")
    return "，".join(phrases)


def _strip_numeric_leaks_from_mood(mood_text: str) -> str:
    """Defense-in-depth scrub guaranteeing Tier 4 mood input never feeds numbers to the LLM."""
    cleaned = _RAW_STATE_FIELD_RE.sub("", mood_text or "")
    cleaned = _KEY_VALUE_NUMERIC_RE.sub("", cleaned)
    cleaned = _CN_STATE_NUMERIC_RE.sub("", cleaned)
    cleaned = _CN_FRACTION_STATE_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ；;，,")
    return cleaned or "情绪平稳自然"


def _extract_backstage_persona_summary(
    persona_text: str,
    max_chars: int = BACKSTAGE_PERSONA_SUMMARY_MAX_CHARS,
) -> str:
    """Extract a concise core persona summary (<= max_chars) for backstage theater prompts."""
    extracted = _extract_persona_profile(persona_text or "", max_chars=max_chars)
    if not extracted:
        return ""
    compact = re.sub(r"[ \t]+", " ", extracted)
    compact = re.sub(r"\n{2,}", "\n", compact).strip()
    if len(compact) > max_chars:
        return compact[:max_chars].rstrip()
    return compact


def _parse_backstage_turns(
    raw_text: str,
    char_a: dict[str, Any] | Sequence[dict[str, Any]],
    char_b: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Parse 2..6 turns of multi-character (2~3) backstage dialogue from JSON or speaker-prefixed text."""
    if isinstance(char_a, dict):
        participants: list[dict[str, str]] = [
            {"id": str(char_a["id"]), "name": str(char_a["name"])},
        ]
        if isinstance(char_b, dict):
            participants.append({"id": str(char_b["id"]), "name": str(char_b["name"])})
    else:
        participants = [
            {"id": str(item["id"]), "name": str(item["name"])}
            for item in char_a
            if isinstance(item, dict) and item.get("id")
        ]

    if not participants:
        return []

    id_by_alias: dict[str, str] = {}
    for p in participants:
        id_by_alias[p["id"].lower()] = p["id"]
        id_by_alias[p["name"].lower()] = p["id"]

    def _match_speaker(speaker_raw: str, turn_idx: int, *, allow_fallback: bool) -> str | None:
        resolved = id_by_alias.get(speaker_raw.lower())
        if resolved is not None:
            return resolved
        for p in participants:
            if p["name"] and p["name"] in speaker_raw:
                return p["id"]
        if allow_fallback:
            return participants[turn_idx % len(participants)]["id"]
        return None

    turns: list[dict[str, str]] = []
    try:
        obj = _extract_json_object(raw_text)
        raw_turns = obj.get("turns") or obj.get("dialogue") or obj.get("messages") or []
        if isinstance(raw_turns, list):
            for item in raw_turns:
                if not isinstance(item, dict):
                    continue
                speaker_raw = str(
                    item.get("speaker_id") or item.get("character_id") or item.get("speaker") or ""
                ).strip()
                content = str(item.get("content") or item.get("text") or "").strip()
                if not content:
                    continue
                resolved_id = _match_speaker(speaker_raw, len(turns), allow_fallback=True)
                if resolved_id is not None:
                    turns.append({"speaker_id": resolved_id, "content": content})
    except Exception:
        # Tolerant fallback: parse lines like "林晚：..." or "苏晴: ..."
        for line in (raw_text or "").splitlines():
            stripped = line.strip().lstrip("-•0123456789. ")
            if not stripped:
                continue
            m = re.match(r"^([^：:]{1,24})[：:]\s*(.+)$", stripped)
            if not m:
                continue
            speaker_raw = m.group(1).strip()
            content = m.group(2).strip()
            if not content:
                continue
            resolved_id = _match_speaker(speaker_raw, len(turns), allow_fallback=False)
            if resolved_id is None:
                continue
            turns.append({"speaker_id": resolved_id, "content": content})

    max_turns = 6 if len(participants) >= 3 else 4
    return turns[:max_turns]


def _extract_diary_text(raw_text: str) -> str:
    """Extract clean first-person diary body whether LLM answered in plain text or JSON."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    if text.startswith("{") or "```" in text:
        try:
            obj = _extract_json_object(text)
            for key in ("diary", "content", "text", "entry"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        except Exception:
            pass
    # Strip surrounding markdown fences if any
    fence = re.match(r"^```(?:\w+)?\s*([\s\S]*?)\s*```$", text)
    if fence:
        return fence.group(1).strip()
    return text


def _build_honest_fallback_diary(
    *,
    char_name: str,
    target_date: str,
    confirmed_events: Sequence[str],
    backstage_events: Sequence[str],
    planned_only_activities: Sequence[str],
    mood_text: str,
) -> str:
    """Build a deterministic, strictly truthful short diary guaranteed to pass local QA."""
    parts: list[str] = [f"{target_date}，今晚静下来记几句今天的流水。"]
    if confirmed_events:
        # Include at most 2 concise confirmed highlights
        highlights = "；".join(item[:48] for item in confirmed_events[:2])
        parts.append(f"今天确定发生过的事有：{highlights}。")
    if backstage_events:
        parts.append(f"屋里相处时聊起过：{backstage_events[0][:48]}。")
    if not confirmed_events and not backstage_events:
        parts.append("今天过得比较安静，没有留下太多明确记下来的对话或外出记录。")
    if planned_only_activities:
        planned_preview = "、".join(planned_only_activities[:2])
        parts.append(f"日程里原本打算过「{planned_preview}」，不过这些只停留在原计划里，今天并不确认是否真的做成。")
    safe_mood = _strip_numeric_leaks_from_mood(mood_text)
    parts.append(f"收尾时我的整体感受是：{safe_mood}。晚安，{char_name}留记。")
    return "".join(parts)


def _sample_uniform_indices(indices: Sequence[int], count: int) -> list[int]:
    """Select `count` evenly spaced items from `indices`, spanning start to end without duplicates."""
    n = len(indices)
    if count <= 0 or n == 0:
        return []
    if count >= n:
        return list(indices)
    if count == 1:
        return [indices[n // 2]]
    return [indices[round(i * (n - 1) / (count - 1))] for i in range(count)]


def _select_diary_confirmed_lines(
    entries: Sequence[tuple[str, bool]],
    *,
    limit: int = DIARY_CONFIRMED_LINES_LIMIT,
    tail_reserve: int = DIARY_CONFIRMED_TAIL_RESERVE,
    character_id: str = "",
    target_date: str = "",
    label: str = "confirmed_lines",
) -> list[str]:
    """Select up to `limit` confirmed/backstage lines in chronological order.

    Guarantees:
      1. Pinned entries (bookmarked highlights & gifted outfits) are NEVER truncated away.
      2. The newest `tail_reserve` regular entries are preserved so late-evening/night talks survive.
      3. Earlier regular entries are uniformly sampled across the day via `_sample_uniform_indices`.
      4. Logs INFO whenever truncation occurs.
    """
    cap = max(1, int(limit))
    total = len(entries)
    if total <= cap:
        return [line for line, _pinned in entries]

    pinned_indices = [idx for idx, (_line, is_pinned) in enumerate(entries) if is_pinned]
    regular_indices = [idx for idx, (_line, is_pinned) in enumerate(entries) if not is_pinned]

    if len(pinned_indices) >= cap:
        chosen_pinned = _sample_uniform_indices(pinned_indices, cap)
        chosen_early: list[int] = []
        chosen_tail: list[int] = []
    else:
        chosen_pinned = list(pinned_indices)
        remaining = cap - len(chosen_pinned)
        tail_count = min(max(0, int(tail_reserve)), remaining, len(regular_indices))
        chosen_tail = list(regular_indices[-tail_count:]) if tail_count > 0 else []
        head_regular = regular_indices[:-tail_count] if tail_count > 0 else regular_indices
        early_budget = remaining - len(chosen_tail)
        chosen_early = _sample_uniform_indices(head_regular, early_budget) if early_budget > 0 else []

    selected_indices = sorted(chosen_pinned + chosen_early + chosen_tail)
    logger.info(
        "Diary %s sampled for char=%s date=%s: total=%d kept=%d "
        "(pinned=%d/%d, early_sampled=%d, tail_reserved=%d, limit=%d)",
        label,
        character_id,
        target_date,
        total,
        len(selected_indices),
        len(chosen_pinned),
        len(pinned_indices),
        len(chosen_early),
        len(chosen_tail),
        cap,
    )
    return [entries[idx][0] for idx in selected_indices]


def _select_diary_planned_lines(
    entries: Sequence[tuple[str, bool]],
    *,
    limit: int = DIARY_PLANNED_LINES_LIMIT,
    character_id: str = "",
    target_date: str = "",
) -> list[str]:
    """Select up to `limit` planned-only diary lines in chronological order.

    Prioritizes non-default / modified / user-locked segments first, then uniformly samples
    the remaining slots across the full day so split sub-slots never truncate afternoon/evening
    plans. Logs INFO whenever truncation occurs.
    """
    cap = max(1, int(limit))
    total = len(entries)
    if total <= cap:
        return [line for line, _is_priority in entries]

    priority_indices = [idx for idx, (_line, is_prio) in enumerate(entries) if is_prio]
    regular_indices = [idx for idx, (_line, is_prio) in enumerate(entries) if not is_prio]

    if len(priority_indices) >= cap:
        chosen_priority = _sample_uniform_indices(priority_indices, cap)
        chosen_regular: list[int] = []
    else:
        chosen_priority = list(priority_indices)
        chosen_regular = _sample_uniform_indices(regular_indices, cap - len(chosen_priority))

    selected_indices = sorted(chosen_priority + chosen_regular)
    logger.info(
        "Diary planned_only_lines truncated for char=%s date=%s: total=%d kept=%d "
        "(priority=%d/%d, regular=%d/%d, limit=%d)",
        character_id,
        target_date,
        total,
        len(selected_indices),
        len(chosen_priority),
        len(priority_indices),
        len(chosen_regular),
        len(regular_indices),
        cap,
    )
    return [entries[idx][0] for idx in selected_indices]


class BackstageService:
    """Coordinates offline backstage theater, 4-tier evidence daily diaries, and 04:00 consolidation."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        llm_client: Any = None,
        timeline_service: Any = None,
        state_service: Any = None,
        ws_hub: Any = None,
        push_dispatcher: Any = None,
        memory_retriever: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.llm_client = llm_client
        self.timeline_service = timeline_service
        self.state_service = state_service
        self.ws_hub = ws_hub
        self.push_dispatcher = push_dispatcher
        self.memory_retriever = memory_retriever

    async def _sync_diary_embedding(
        self,
        *,
        character_id: str,
        memory_id: int,
        content: str,
        diary_date: str,
    ) -> bool:
        """Best-effort embed & persist vector for a newly created diary without ever failing diary creation."""
        clean_content = str(content or "").strip()
        if memory_id <= 0 or not clean_content:
            logger.warning(
                "Daily diary embedding skipped: invalid memory_id=%s or empty content (char=%s date=%s)",
                memory_id,
                character_id,
                diary_date,
            )
            return False

        if self.memory_retriever is None:
            logger.info(
                "Daily diary embedding skipped: memory_retriever not configured "
                "(char=%s date=%s memory_id=%d)",
                character_id,
                diary_date,
                memory_id,
            )
            return False

        embed_fn = getattr(self.memory_retriever, "embed_text", None)
        if not callable(embed_fn):
            logger.warning(
                "Daily diary embedding skipped: memory_retriever lacks callable embed_text "
                "(char=%s date=%s memory_id=%d)",
                character_id,
                diary_date,
                memory_id,
            )
            return False

        try:
            raw_timeout = float(DIARY_EMBEDDING_TIMEOUT_SECONDS)
            timeout_s = raw_timeout if raw_timeout > 0.0 else 10.0
        except (TypeError, ValueError):
            timeout_s = 10.0

        embed_kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(embed_fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if "character_id" in sig.parameters or has_var_kw:
                embed_kwargs["character_id"] = character_id
            if "timeout_s" in sig.parameters or has_var_kw:
                embed_kwargs["timeout_s"] = timeout_s
        except (TypeError, ValueError):
            embed_kwargs["character_id"] = character_id

        try:
            res = await asyncio.wait_for(
                embed_fn(clean_content, **embed_kwargs),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Daily diary embedding timed out after %.2fs (char=%s date=%s memory_id=%d); "
                "diary persisted without vector embedding",
                timeout_s,
                character_id,
                diary_date,
                memory_id,
            )
            return False
        except Exception as exc:
            logger.warning(
                "Daily diary embedding failed (char=%s date=%s memory_id=%d): %s: %s; "
                "diary persisted without vector embedding",
                character_id,
                diary_date,
                memory_id,
                type(exc).__name__,
                exc,
            )
            return False

        if res is None:
            logger.info(
                "Daily diary embedding unavailable (embedding route unconfigured or upstream degraded) "
                "(char=%s date=%s memory_id=%d); diary persisted with FTS5 only",
                character_id,
                diary_date,
                memory_id,
            )
            return False

        try:
            raw_model_id, raw_vec = res
        except (TypeError, ValueError):
            logger.warning(
                "Daily diary embedding returned malformed result (char=%s date=%s memory_id=%d)",
                character_id,
                diary_date,
                memory_id,
            )
            return False

        model_id = str(raw_model_id or "").strip()
        normed = normalize_vector(raw_vec)
        if not model_id or normed is None:
            logger.warning(
                "Daily diary embedding returned invalid model_id or vector "
                "(char=%s date=%s memory_id=%d model=%r)",
                character_id,
                diary_date,
                memory_id,
                model_id,
            )
            return False

        try:
            vstore = getattr(self.memory_retriever, "vector_store", None)
            persist_fn = getattr(vstore, "persist_vector", None) if vstore is not None else None
            if callable(persist_fn):
                ok = await persist_fn(self.db, character_id, memory_id, model_id, normed)
                if not ok:
                    logger.warning(
                        "Daily diary vector persist_vector returned False "
                        "(char=%s date=%s memory_id=%d model=%s)",
                        character_id,
                        diary_date,
                        memory_id,
                        model_id,
                    )
                    return False
            else:
                blob, dim = encode_vector(normed)
                now_iso = utc_now_iso()
                await self.db.execute_write(
                    """
                    INSERT INTO memory_embeddings
                      (memory_id, character_id, model_id, dim, vector_blob, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(memory_id) DO UPDATE SET
                      character_id = excluded.character_id,
                      model_id = excluded.model_id,
                      dim = excluded.dim,
                      vector_blob = excluded.vector_blob,
                      updated_at = excluded.updated_at
                    """,
                    (int(memory_id), character_id, model_id, dim, blob, now_iso),
                )
                upsert_fn = getattr(vstore, "upsert_vector", None) if vstore is not None else None
                if callable(upsert_fn):
                    upsert_fn(character_id, model_id, int(memory_id), normed)
        except Exception as exc:
            logger.warning(
                "Daily diary vector persistence failed (char=%s date=%s memory_id=%d): %s: %s; "
                "diary persisted without vector embedding",
                character_id,
                diary_date,
                memory_id,
                type(exc).__name__,
                exc,
            )
            return False

        logger.info(
            "Daily diary embedding persisted: char=%s date=%s memory_id=%d model=%s dim=%d",
            character_id,
            diary_date,
            memory_id,
            model_id,
            int(normed.shape[0]),
        )
        return True

    async def _get_timezone(self) -> ZoneInfo:
        tz_name = await self.db.get_config("system_timezone", "Asia/Shanghai")
        try:
            return ZoneInfo(str(tz_name or "Asia/Shanghai"))
        except ZoneInfoNotFoundError:
            logger.warning("Unknown system_timezone=%r; falling back to Asia/Shanghai", tz_name)
            return ZoneInfo("Asia/Shanghai")

    async def _broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.ws_hub is None:
            return
        broadcast_fn = getattr(self.ws_hub, "broadcast", None)
        if not callable(broadcast_fn):
            return
        try:
            res = broadcast_fn(event_type, payload)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.warning("BackstageService broadcast(%s) failed: %s", event_type, exc)

    async def _load_weather_for_date(self, target_date: str, *, allow_legacy_fallback: bool = True) -> str:
        """Read virtual weather for `target_date` from `town_weather_by_date` (fallback `town_weather`)."""
        weather_map = await self.db.get_config("town_weather_by_date", {})
        if isinstance(weather_map, dict):
            raw_val = weather_map.get(target_date)
            if isinstance(raw_val, str) and raw_val.strip():
                return " ".join(raw_val.split()).strip()
        if allow_legacy_fallback:
            legacy = await self.db.get_config("town_weather", "")
            if isinstance(legacy, dict):
                raw_legacy = str(legacy.get("weather") or legacy.get("text") or "")
            else:
                raw_legacy = str(legacy or "")
            cleaned = " ".join(raw_legacy.split()).strip()
            if cleaned:
                return cleaned
        return ""

    @staticmethod
    def _parse_outfit_dict(raw: Any) -> dict[str, Any] | None:
        if isinstance(raw, dict):
            return raw if raw else None
        if not raw or not isinstance(raw, str):
            return None
        cleaned = raw.strip()
        if not cleaned or cleaned == "{}":
            return None
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) and parsed else None
        except json.JSONDecodeError:
            logger.warning("BackstageService encountered malformed current_outfit_json")
            return None

    async def _load_outfit_summary(
        self,
        character_id: str,
        target_date: str,
        *,
        today_str: str,
        state_row: Any | None = None,
    ) -> str:
        """Resolve concise 1-line outfit summary for `character_id` on `target_date`."""
        raw_state_json = None
        if state_row is not None and hasattr(state_row, "keys") and "current_outfit_json" in state_row.keys():
            raw_state_json = state_row["current_outfit_json"]
        else:
            row = await self.db.fetchone(
                "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
                (character_id,),
            )
            if row is not None:
                raw_state_json = row["current_outfit_json"]

        parsed_state = self._parse_outfit_dict(raw_state_json)
        if parsed_state is not None:
            state_date = str(parsed_state.get("local_date") or "").strip()
            if state_date == target_date or (not state_date and target_date == today_str):
                summary = format_outfit_one_line(parsed_state, max_chars=80)
                if summary:
                    return summary

        # For historical dates (or when live state moved to another day), check outfit logs first
        log_row = await self.db.fetchone(
            """
            SELECT l.outfit_name, l.outfit_description, l.accessories_text, l.state_note, l.source AS log_source,
                   w.source AS joined_item_source, w.wear_count AS joined_wear_count
            FROM character_outfit_logs l
            LEFT JOIN wardrobe_items w ON l.wardrobe_item_id = w.id
            WHERE l.character_id = ? AND l.local_date = ?
            ORDER BY l.created_at DESC
            LIMIT 1
            """,
            (character_id, target_date),
        )
        if log_row is not None:
            log_source = str(log_row["log_source"] or "")
            joined_item_source = log_row["joined_item_source"]
            summary = format_outfit_one_line(
                {
                    "outfit_name": log_row["outfit_name"],
                    "outfit_description": log_row["outfit_description"],
                    "accessories_text": log_row["accessories_text"],
                    "state_note": log_row["state_note"],
                    "source": log_source,
                    "item_source": joined_item_source or ("gift" if log_source == "chat_gift" else None),
                    "wear_count": log_row["joined_wear_count"],
                },
                max_chars=80,
            )
            if summary:
                return summary

        outfit_map = await self.db.get_config("daily_outfit_by_char_date", {})
        if isinstance(outfit_map, dict):
            legacy = outfit_map.get(f"{character_id}:{target_date}")
            if isinstance(legacy, str) and legacy.strip():
                return format_outfit_one_line({"description": legacy}, max_chars=80)

        # Final same-day fallback to whatever live outfit the character is wearing right now
        if target_date == today_str and parsed_state is not None:
            return format_outfit_one_line(parsed_state, max_chars=80)
        return ""

    async def _count_backstage_sessions_today(self, local_date: str, tz: ZoneInfo) -> int:
        """Count backstage theater sessions on `local_date` via config counter + DB cross-check."""
        raw_counts = await self.db.get_config("backstage_daily_counts", {})
        cfg_count = 0
        if isinstance(raw_counts, dict):
            try:
                cfg_count = max(0, int(raw_counts.get(local_date, 0)))
            except (TypeError, ValueError):
                cfg_count = 0

        day_start_utc, day_end_utc = _local_day_utc_bounds(local_date, tz)
        rows = await self.db.fetchall(
            """
            SELECT trace_id, room_key, created_at
            FROM timeline_messages
            WHERE channel = 'backstage'
              AND recalled_at IS NULL
              AND created_at >= ?
              AND created_at < ?
            ORDER BY seq ASC
            """,
            (day_start_utc, day_end_utc),
        )

        trace_ids: set[str] = set()
        null_trace_sessions = 0
        prev_null_room: str | None = None
        prev_null_dt: datetime | None = None
        for r in rows:
            tid = (r["trace_id"] or "").strip()
            if tid:
                trace_ids.add(tid)
                continue
            cur_room = str(r["room_key"] or "")
            cur_dt = _parse_iso_utc(r["created_at"])
            if (
                prev_null_room is None
                or cur_room != prev_null_room
                or cur_dt is None
                or prev_null_dt is None
                or abs((cur_dt - prev_null_dt).total_seconds()) > 300
            ):
                null_trace_sessions += 1
            prev_null_room = cur_room
            prev_null_dt = cur_dt

        db_count = len(trace_ids) + null_trace_sessions
        return max(cfg_count, db_count)

    async def _load_today_backstage_sessions(
        self,
        local_date: str,
        tz: ZoneInfo,
        *,
        origin_world_id: str | None = None,
        origin_world_created_at: str | None = None,
    ) -> list[dict[str, Any]]:
        """Load today's backstage sessions strictly scoped to `(origin_world_id, origin_world_created_at)`."""
        resolved_world_id = str(origin_world_id or "").strip()
        resolved_world_created_at = str(origin_world_created_at or "").strip()
        if not resolved_world_id:
            wmeta = await load_active_world_meta(self.db)
            resolved_world_id = str(wmeta.get("id") or "tide_town").strip() or "tide_town"
        if not resolved_world_created_at and resolved_world_id:
            resolved_world_created_at = await load_world_created_at(self.db, resolved_world_id)

        day_start_utc, day_end_utc = _local_day_utc_bounds(local_date, tz)
        rows = await self.db.fetchall(
            """
            SELECT tm.id, tm.trace_id, tm.room_id, tm.room_key, tm.sender_id, tm.visible_char_ids_json,
                   tm.content, tm.metadata_json, tm.created_at,
                   r.name AS room_name,
                   tp.world_id AS room_world_id,
                   w.created_at AS room_world_created_at,
                   c.name AS sender_name
            FROM timeline_messages tm
            LEFT JOIN rooms r ON r.id = tm.room_id
            LEFT JOIN town_places tp ON tp.id = r.place_id
            LEFT JOIN worlds w ON w.id = tp.world_id
            LEFT JOIN characters c ON c.id = tm.sender_id
            WHERE tm.channel = 'backstage'
              AND tm.recalled_at IS NULL
              AND tm.created_at >= ?
              AND tm.created_at < ?
            ORDER BY tm.seq ASC
            """,
            (day_start_utc, day_end_utc),
        )
        if not rows:
            return []

        sessions: list[dict[str, Any]] = []
        session_by_trace: dict[str, dict[str, Any]] = {}
        last_null_session: dict[str, Any] | None = None
        dropped_count = 0

        for r in rows:
            raw_meta = r["metadata_json"]
            meta: dict[str, Any] = {}
            if isinstance(raw_meta, str) and raw_meta.strip():
                try:
                    parsed_meta = json.loads(raw_meta)
                    if isinstance(parsed_meta, dict):
                        meta = parsed_meta
                except (TypeError, ValueError):
                    meta = {}

            meta_wid = str(meta.get("world_id") or "").strip()
            meta_wca = str(meta.get("world_created_at") or "").strip()
            raw_room_id = str(r["room_id"] or "").strip()
            room_wid = str(r["room_world_id"] or "").strip()
            room_wca = str(r["room_world_created_at"] or "").strip()

            # P1-R4-03A: Strict world-incarnation provenance filtering; NEVER resurrect
            # orphan `room_id IS NULL` rows via mutable `room_key` slugs.
            drop_reason = ""
            if meta_wid:
                if meta_wid != resolved_world_id:
                    drop_reason = f"metadata.world_id={meta_wid!r}!=origin_world_id={resolved_world_id!r}"
                elif meta_wca and resolved_world_created_at and meta_wca != resolved_world_created_at:
                    drop_reason = (
                        f"metadata.world_created_at={meta_wca!r}"
                        f"!=origin_world_created_at={resolved_world_created_at!r}"
                    )
                elif raw_room_id and room_wid and room_wid != resolved_world_id:
                    drop_reason = f"room.world_id={room_wid!r}!=origin_world_id={resolved_world_id!r}"
            else:
                if not raw_room_id:
                    drop_reason = f"orphan_null_room_id:{str(r['room_key'] or '')!r}"
                elif room_wid != resolved_world_id:
                    drop_reason = f"room.world_id={room_wid!r}!=origin_world_id={resolved_world_id!r}"
                elif resolved_world_created_at and room_wca and room_wca != resolved_world_created_at:
                    drop_reason = (
                        f"room.world_created_at={room_wca!r}"
                        f"!=origin_world_created_at={resolved_world_created_at!r}"
                    )

            if drop_reason:
                dropped_count += 1
                logger.debug(
                    "Excluded cross-world/orphan backstage session row id=%r room_key=%r "
                    "for world=(%r, %r): %s",
                    r["id"],
                    r["room_key"],
                    resolved_world_id,
                    resolved_world_created_at,
                    drop_reason,
                )
                continue

            tid = str(r["trace_id"] or "").strip()
            cur_dt = _parse_iso_utc(r["created_at"])
            cur_room_id = raw_room_id
            cur_room_name = str(r["room_name"] or cur_room_id or "房间").strip()
            sender_name = str(r["sender_name"] or r["sender_id"] or "角色").strip()
            content = " ".join(str(r["content"] or "").split()).strip()

            try:
                vis_ids = [str(x) for x in json.loads(r["visible_char_ids_json"] or "[]") if x]
            except Exception:
                vis_ids = []

            sess: dict[str, Any] | None = None
            if tid:
                sess = session_by_trace.get(tid)
                if sess is None:
                    sess = {
                        "trace_id": tid,
                        "room_id": cur_room_id,
                        "room_name": cur_room_name,
                        "first_utc": cur_dt,
                        "last_utc": cur_dt,
                        "hour": cur_dt.astimezone(tz).hour if cur_dt else -1,
                        "hhmm": cur_dt.astimezone(tz).strftime("%H:%M") if cur_dt else "--:--",
                        "participant_ids": list(vis_ids),
                        "snippets": [],
                    }
                    session_by_trace[tid] = sess
                    sessions.append(sess)
            else:
                if (
                    last_null_session is not None
                    and last_null_session["room_id"] == cur_room_id
                    and cur_dt is not None
                    and last_null_session["last_utc"] is not None
                    and abs((cur_dt - last_null_session["last_utc"]).total_seconds()) <= 300
                ):
                    sess = last_null_session
                else:
                    sess = {
                        "trace_id": "",
                        "room_id": cur_room_id,
                        "room_name": cur_room_name,
                        "first_utc": cur_dt,
                        "last_utc": cur_dt,
                        "hour": cur_dt.astimezone(tz).hour if cur_dt else -1,
                        "hhmm": cur_dt.astimezone(tz).strftime("%H:%M") if cur_dt else "--:--",
                        "participant_ids": list(vis_ids),
                        "snippets": [],
                    }
                    last_null_session = sess
                    sessions.append(sess)

            if cur_dt is not None:
                if sess["first_utc"] is None or cur_dt < sess["first_utc"]:
                    sess["first_utc"] = cur_dt
                    sess["hour"] = cur_dt.astimezone(tz).hour
                    sess["hhmm"] = cur_dt.astimezone(tz).strftime("%H:%M")
                if sess["last_utc"] is None or cur_dt > sess["last_utc"]:
                    sess["last_utc"] = cur_dt
            for vid in vis_ids:
                if vid not in sess["participant_ids"]:
                    sess["participant_ids"].append(vid)
            if content and len(sess["snippets"]) < 2:
                sess["snippets"].append(f"{sender_name}「{content[:32]}」")

        if dropped_count > 0:
            logger.info(
                "BackstageService._load_today_backstage_sessions excluded %d cross-world/orphan row(s) "
                "for local_date=%s world_id=%r",
                dropped_count,
                local_date,
                resolved_world_id,
            )

        for sess in sessions:
            body = " / ".join(sess["snippets"]) if sess["snippets"] else "简短闲聊"
            sess["one_line_recap"] = f"{sess['hhmm']}（{sess['room_name']}）：{body}"
        return sessions

    # -----------------------------------------------------------------------
    # 1. Offline Multi-Character Backstage Theater (2~3 awake chars in same room)
    # -----------------------------------------------------------------------

    async def maybe_run_backstage_theater(self, now: datetime | None = None) -> dict[str, Any]:
        """Run one offline backstage theater scene if all preconditions & room cooldown pass."""
        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        now_utc = local_dt.astimezone(timezone.utc)
        today_str = local_dt.strftime("%Y-%m-%d")

        enabled_cfg = await self.db.get_config("backstage_enabled", True)
        if enabled_cfg is False:
            logger.info("Skipping backstage theater: disabled by system_config.backstage_enabled")
            return {"triggered": False, "skipped_reason": "backstage_disabled", "local_date": today_str}

        # Condition 1: >= 2 enabled characters
        char_rows = await self.db.fetchall(
            """
            SELECT id, name, short_bio, persona_text, sort_order
            FROM characters
            WHERE enabled = 1
            ORDER BY sort_order ASC, id ASC
            """
        )
        if len(char_rows) < 2:
            logger.info(
                "Skipping backstage theater: requires >= 2 enabled characters (found %d)",
                len(char_rows),
            )
            return {"triggered": False, "skipped_reason": "insufficient_characters", "local_date": today_str}

        char_ids = [str(r["id"]) for r in char_rows]
        placeholders = ",".join("?" for _ in char_ids)
        state_rows = await self.db.fetchall(
            f"""
            SELECT character_id, room_id, activity_text, sleep_state, current_outfit_json,
                   mood_joy, mood_anger, mood_sorrow, mood_fear, conditions_json
            FROM character_states
            WHERE character_id IN ({placeholders})
            """,
            tuple(char_ids),
        )
        state_by_char: dict[str, Any] = {str(r["character_id"]): r for r in state_rows}
        world_meta = await load_active_world_meta(self.db)
        active_world_id = str(world_meta.get("id") or "tide_town")
        world_name = str(world_meta.get("name") or "潮汐小镇")
        active_world_created_at = await load_world_created_at(self.db, active_world_id)
        active_room_rows = await self.db.fetchall(
            """
            SELECT r.id
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE tp.world_id = ? AND r.enabled = 1 AND tp.enabled = 1
            """,
            (active_world_id,),
        )
        active_world_room_ids: set[str] = {str(r["id"]) for r in active_room_rows}

        all_chars: list[dict[str, Any]] = []
        rooms_by_char: dict[str, str | None] = {}
        sleep_by_char: dict[str, str] = {}
        chars_by_room: dict[str, list[dict[str, Any]]] = {}

        for idx, row in enumerate(char_rows):
            cid = str(row["id"])
            st = state_by_char.get(cid)
            room_id = str(st["room_id"]).strip() if (st is not None and st["room_id"]) else ""
            sleep_state = str(st["sleep_state"] or "awake") if st is not None else "awake"
            activity_text = str(st["activity_text"] or "待在房间里") if st is not None else "待在房间里"
            short_bio = str(row["short_bio"] or "").strip()
            core_brief = await load_character_core_card_brief(self.db, cid, max_chars=300)
            profile = _extract_backstage_persona_summary(
                str(row["persona_text"] or ""), max_chars=600,
            )
            persona_summary = "\n".join(
                part for part in (short_bio, core_brief, profile) if part
            )
            persona_summary = re.sub(r"[ \t]+", " ", persona_summary)
            persona_summary = re.sub(r"\n{2,}", "\n", persona_summary).strip()
            persona_summary = persona_summary[:BACKSTAGE_PERSONA_SUMMARY_MAX_CHARS].rstrip()
            entry = {
                "id": cid,
                "name": str(row["name"]),
                "short_bio": short_bio,
                "persona_text": str(row["persona_text"] or ""),
                "persona_summary": persona_summary,
                "sort_index": idx,
                "room_id": room_id,
                "sleep_state": sleep_state,
                "activity_text": activity_text,
                "state_row": st,
            }
            all_chars.append(entry)
            rooms_by_char[cid] = room_id or None
            sleep_by_char[cid] = sleep_state
            if room_id and (not active_world_room_ids or room_id in active_world_room_ids):
                chars_by_room.setdefault(room_id, []).append(entry)

        # Condition 2: at least 2 enabled characters share the exact same non-empty room
        shared_rooms = [(rid, group) for rid, group in chars_by_room.items() if len(group) >= 2]
        if not shared_rooms:
            logger.info(
                "Skipping backstage theater: no room has >= 2 enabled characters (rooms=%s)",
                rooms_by_char,
            )
            return {
                "triggered": False,
                "skipped_reason": "not_in_same_room",
                "local_date": today_str,
                "rooms": rooms_by_char,
            }

        # Condition 3: at least 2 awake characters in one shared room
        awake_candidate_rooms: list[tuple[str, list[dict[str, Any]]]] = []
        for rid, group in shared_rooms:
            awake_group = [c for c in group if c["sleep_state"] == "awake"]
            if len(awake_group) >= 2:
                awake_candidate_rooms.append((rid, awake_group))

        if not awake_candidate_rooms:
            logger.info(
                "Skipping backstage theater: no shared room has >= 2 awake characters (sleep_states=%s)",
                sleep_by_char,
            )
            return {
                "triggered": False,
                "skipped_reason": "character_not_awake",
                "local_date": today_str,
                "sleep_states": sleep_by_char,
            }

        # Condition 4: user offline idle >= backstage_idle_minutes (default 45)
        raw_idle = await self.db.get_config("backstage_idle_minutes", DEFAULT_BACKSTAGE_IDLE_MINUTES)
        try:
            idle_limit_min = max(0.0, float(raw_idle))
        except (TypeError, ValueError):
            idle_limit_min = float(DEFAULT_BACKSTAGE_IDLE_MINUTES)

        last_user_row = await self.db.fetchone(
            """
            SELECT MAX(created_at) AS last_user_at
            FROM timeline_messages
            WHERE sender_type = 'user' AND recalled_at IS NULL
            """
        )
        last_user_dt = _parse_iso_utc(last_user_row["last_user_at"]) if last_user_row is not None else None
        if last_user_dt is not None:
            idle_minutes = (now_utc - last_user_dt).total_seconds() / 60.0
            if idle_minutes < idle_limit_min:
                logger.info(
                    "Skipping backstage theater: user recently active (idle=%.1fm < %.1fm)",
                    idle_minutes,
                    idle_limit_min,
                )
                return {
                    "triggered": False,
                    "skipped_reason": "user_recently_active",
                    "local_date": today_str,
                    "idle_minutes": round(idle_minutes, 2),
                    "required_idle_minutes": idle_limit_min,
                }

        # Condition 5: daily backstage limit (default 3/day)
        raw_limit = await self.db.get_config("backstage_daily_limit", DEFAULT_BACKSTAGE_DAILY_LIMIT)
        try:
            daily_limit = max(0, int(raw_limit))
        except (TypeError, ValueError):
            daily_limit = DEFAULT_BACKSTAGE_DAILY_LIMIT

        used_today = await self._count_backstage_sessions_today(today_str, tz)
        if daily_limit <= 0 or used_today >= daily_limit:
            logger.info(
                "Skipping backstage theater: daily limit reached (%d/%d) on %s",
                used_today,
                daily_limit,
                today_str,
            )
            return {
                "triggered": False,
                "skipped_reason": "daily_limit_reached",
                "local_date": today_str,
                "daily_count": used_today,
                "daily_limit": daily_limit,
            }

        # Condition 6: Same-room / same-hour activity slot cooldown (anti-repetition)
        raw_room_cd = await self.db.get_config(
            "backstage_room_cooldown_minutes", DEFAULT_BACKSTAGE_ROOM_COOLDOWN_MINUTES
        )
        try:
            room_cooldown_min = max(0.0, float(raw_room_cd))
        except (TypeError, ValueError):
            room_cooldown_min = float(DEFAULT_BACKSTAGE_ROOM_COOLDOWN_MINUTES)

        today_sessions = await self._load_today_backstage_sessions(
            today_str,
            tz,
            origin_world_id=active_world_id,
            origin_world_created_at=active_world_created_at,
        )
        selected_room_id = ""
        selected_awake_group: list[dict[str, Any]] = []
        cooldown_reasons: dict[str, str] = {}

        for rid, awake_group in awake_candidate_rooms:
            in_cooldown = False
            if room_cooldown_min > 0.0:
                for sess in reversed(today_sessions):
                    if sess["room_id"] != rid:
                        continue
                    anchor_dt = sess.get("first_utc") or sess.get("last_utc")
                    if sess.get("hour") == local_dt.hour:
                        in_cooldown = True
                        cooldown_reasons[rid] = f"same_hour({local_dt.hour:02d})"
                        break
                    if anchor_dt is not None:
                        elapsed_min = (now_utc - anchor_dt).total_seconds() / 60.0
                        if 0.0 <= elapsed_min < room_cooldown_min:
                            in_cooldown = True
                            cooldown_reasons[rid] = f"elapsed={elapsed_min:.1f}m<{room_cooldown_min:.0f}m"
                            break
            if not in_cooldown:
                selected_room_id = rid
                selected_awake_group = awake_group
                break

        if not selected_room_id:
            logger.info(
                "Skipping backstage theater: same room/hour slot cooldown active (date=%s hour=%02d detail=%s)",
                today_str,
                local_dt.hour,
                cooldown_reasons,
            )
            return {
                "triggered": False,
                "skipped_reason": "same_room_cooldown",
                "local_date": today_str,
                "cooldown_detail": cooldown_reasons,
            }

        if self.llm_client is None or not hasattr(self.llm_client, "complete"):
            logger.warning("Skipping backstage theater: llm_client is not configured")
            return {
                "triggered": False,
                "skipped_reason": "llm_unavailable",
                "local_date": today_str,
            }

        # Pick 2~3 awake participants from the room (prefer least-featured today if > 3 present)
        if len(selected_awake_group) <= MAX_BACKSTAGE_PARTICIPANTS:
            participants = list(selected_awake_group)
        else:
            appearances: dict[str, int] = {c["id"]: 0 for c in selected_awake_group}
            for sess in today_sessions:
                for pid in sess.get("participant_ids") or []:
                    if pid in appearances:
                        appearances[pid] += 1
            ranked = sorted(
                selected_awake_group,
                key=lambda c: (appearances.get(c["id"], 0), c["sort_index"]),
            )
            participants = ranked[:MAX_BACKSTAGE_PARTICIPANTS]
            participants.sort(key=lambda c: c["sort_index"])

        # P1-R4-02: Snapshot authoritative origin world incarnation `(origin_world_id, origin_world_created_at)`
        # via `rooms JOIN town_places JOIN worlds` BEFORE calling LLM so an in-flight delete + same-ID
        # recreation can never stamp the new world's incarnation onto stale LLM output.
        room_info = await self.db.fetchone(
            """
            SELECT r.id, r.name AS room_name, r.description AS room_desc,
                   tp.name AS place_name,
                   tp.world_id AS origin_world_id,
                   w.created_at AS origin_world_created_at
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            JOIN worlds w ON w.id = tp.world_id
            WHERE r.id = ? AND tp.world_id = ?
            """,
            (selected_room_id, active_world_id),
        )
        origin_world_id = (
            str(room_info["origin_world_id"] or "").strip() if room_info is not None else ""
        )
        origin_world_created_at = (
            str(room_info["origin_world_created_at"] or "").strip() if room_info is not None else ""
        )
        if not origin_world_id or not origin_world_created_at:
            logger.info(
                "Skipping backstage theater: unable to resolve authoritative world incarnation before LLM "
                "(room_id=%s active_world_id=%s)",
                selected_room_id,
                active_world_id,
            )
            return {
                "triggered": False,
                "skipped_reason": "world_incarnation_unavailable",
                "local_date": today_str,
                "room_id": selected_room_id,
            }
        if active_world_created_at and origin_world_created_at != active_world_created_at:
            logger.info(
                "Skipping backstage theater: active world incarnation changed during preparation "
                "(room_id=%s world_id=%s expected=%r observed=%r)",
                selected_room_id,
                origin_world_id,
                active_world_created_at,
                origin_world_created_at,
            )
            return {
                "triggered": False,
                "skipped_reason": "world_incarnation_changed",
                "local_date": today_str,
                "room_id": selected_room_id,
            }
        place_name = str(room_info["place_name"]) if (room_info and room_info["place_name"]) else world_name
        room_name = str(room_info["room_name"]) if (room_info and room_info["room_name"]) else selected_room_id
        room_desc = str(room_info["room_desc"] or "") if room_info else ""

        town_weather = await self._load_weather_for_date(today_str, allow_legacy_fallback=True)
        participant_lines: list[str] = []
        for idx, char in enumerate(participants, start=1):
            outfit = await self._load_outfit_summary(
                char["id"], today_str, today_str=today_str, state_row=char["state_row"]
            )
            outfit_seg = f"，当前穿着={outfit}" if outfit else ""
            mood_whisper = format_mood_whisper(char["state_row"], now=now_utc)
            mood_seg = f"，此刻隐约流露的情绪氛围={mood_whisper}" if mood_whisper else ""
            header = (
                f"角色 {idx}：id={char['id']}，名字={char['name']}，"
                f"简介={char['short_bio'] or '同伴'}，当前手头计划={char['activity_text']}{outfit_seg}{mood_seg}"
            )
            if char["persona_summary"]:
                header += f"\n  核心人设摘要：{char['persona_summary']}"
            participant_lines.append(header)

        participant_count = len(participants)
        turns_range = "3~6" if participant_count >= 3 else "2~4"
        role_count_label = "几位" if participant_count >= 3 else "两位"
        names_spec = "、".join(f"{c['name']}({c['id']})" for c in participants)

        system_prompt = (
            f"你是{world_name}的幕后日常推演助手。用户此刻离线，{role_count_label}角色恰好清醒且同处一个房间。\n"
            f"请严格结合每位角色的核心人设摘要与口吻，生成 {turns_range} 轮简短、自然、富有个性的日常对话"
            "（每轮 1~2 句，不推进重大剧情，不编造用户说过的话，不出现任何能量/心情数值或系统字段）。\n"
            "若提供了「今日已演绎过的幕后小剧场提要」，严禁重复相同话题、桥段或雷同台词，必须切入全新的生活细节。\n"
            "严格仅输出 JSON 对象：\n"
            '{"turns":[{"speaker_id":"角色ID","content":"对话内容"}]}'
        )
        weather_line = f"今日天气：{town_weather}\n" if town_weather else ""
        recap_block = ""
        if today_sessions:
            recap_lines = "\n".join(f"- {s['one_line_recap']}" for s in today_sessions[-5:])
            recap_block = (
                "今日已演绎过的幕后小剧场提要（请避开重复桥段与台词，换一个全新话题）：\n"
                f"{recap_lines}\n"
            )
        user_prompt = (
            f"时间：{local_dt.strftime('%Y-%m-%d %H:%M')}\n"
            f"{weather_line}"
            f"所在房间：{place_name} · {room_name}（{room_desc or '舒适的日常空间'}）\n"
            + "\n".join(participant_lines)
            + "\n"
            + recap_block
            + f"请输出 {names_spec} 之间 {turns_range} 轮自然闲聊 JSON。"
        )

        visible_ids = [c["id"] for c in participants]
        try:
            llm_res = await self.llm_client.complete(
                purpose="backstage",
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                manifest={
                    "source": "backstage_theater",
                    "local_date": today_str,
                    "room_id": selected_room_id,
                    "character_ids": visible_ids,
                    "session_index": used_today + 1,
                    "prior_recaps_count": len(today_sessions),
                },
                character_id=None,
                params={"temperature": 0.75},
            )
        except Exception as exc:
            logger.warning("Backstage theater LLM call failed (room=%s): %s", selected_room_id, exc)
            return {
                "triggered": False,
                "skipped_reason": "llm_error",
                "local_date": today_str,
                "error": str(exc),
            }

        turns = _parse_backstage_turns(llm_res.content, participants)
        if len(turns) < 2:
            logger.warning(
                "Backstage theater produced insufficient valid turns (%d < 2); skipping persistence",
                len(turns),
            )
            return {
                "triggered": False,
                "skipped_reason": "invalid_llm_output",
                "local_date": today_str,
                "trace_id": llm_res.trace_id,
            }

        room_key = f"backstage:{selected_room_id}"
        visible_json = json.dumps(visible_ids, ensure_ascii=False)
        trace_id = (llm_res.trace_id or "").strip() or f"bs_{uuid.uuid4().hex[:12]}"
        written_messages: list[dict[str, Any]] = []
        new_count = used_today + 1

        # Atomically write all turns and bump daily counter in one write transaction
        raw_counts = await self.db.get_config("backstage_daily_counts", {})
        updated_counts: dict[str, int] = {}
        cutoff_date = (local_dt.date() - timedelta(days=14)).isoformat()
        if isinstance(raw_counts, dict):
            for k, v in raw_counts.items():
                if isinstance(k, str) and k >= cutoff_date:
                    try:
                        updated_counts[k] = int(v)
                    except (TypeError, ValueError):
                        pass
        updated_counts[today_str] = new_count
        counts_payload = json.dumps(updated_counts, ensure_ascii=False)
        config_now_iso = utc_now_iso()

        stale_incarnation = False
        async with self.db.write_transaction() as conn:
            # P1-R4-02: Re-verify inside the write transaction that `selected_room_id` still exists
            # and belongs to the EXACT pre-LLM world incarnation `(origin_world_id, origin_world_created_at)`.
            # NEVER fall back to current `active_world_id` or a recreated world's `created_at`.
            live_world_row = None
            async with conn.execute(
                """
                SELECT tp.world_id AS current_world_id,
                       w.created_at AS current_world_created_at
                FROM rooms r
                JOIN town_places tp ON tp.id = r.place_id
                JOIN worlds w ON w.id = tp.world_id
                WHERE r.id = ?
                """,
                (selected_room_id,),
            ) as cur:
                live_world_row = await cur.fetchone()

            live_world_id = (
                str(live_world_row["current_world_id"] or "").strip()
                if live_world_row is not None
                else ""
            )
            live_world_created_at = (
                str(live_world_row["current_world_created_at"] or "").strip()
                if live_world_row is not None
                else ""
            )
            if (
                live_world_row is None
                or live_world_id != origin_world_id
                or live_world_created_at != origin_world_created_at
            ):
                stale_incarnation = True
                logger.info(
                    "Discarded in-flight backstage theater write: world incarnation changed during LLM "
                    "(room_id=%s origin=(%r, %r) live=(%r, %r) trace_id=%s)",
                    selected_room_id,
                    origin_world_id,
                    origin_world_created_at,
                    live_world_id or None,
                    live_world_created_at or None,
                    trace_id,
                )
            else:
                turn_metadata: dict[str, Any] = {
                    "world_id": origin_world_id,
                    "world_created_at": origin_world_created_at,
                }
                turn_metadata_json = json.dumps(turn_metadata, ensure_ascii=False)

                for idx, turn in enumerate(turns):
                    seq = await self.db.next_timeline_seq(conn)
                    turn_iso = _to_utc_iso(now_utc + timedelta(seconds=idx))
                    cur = await conn.execute(
                        """
                        INSERT INTO timeline_messages (
                          seq, channel, room_key, room_id, sender_type, sender_id,
                          visible_char_ids_json, content, attachments_json,
                          thought_content, raw_reasoning, audio_asset_id,
                          is_proactive, recalled_at, trace_id, metadata_json, created_at
                        )
                        VALUES (?, 'backstage', ?, ?, 'character', ?, ?, ?, '[]', NULL, NULL, NULL, 0, NULL, ?, ?, ?)
                        """,
                        (
                            seq,
                            room_key,
                            selected_room_id,
                            turn["speaker_id"],
                            visible_json,
                            turn["content"],
                            trace_id,
                            turn_metadata_json,
                            turn_iso,
                        ),
                    )
                    msg_id = int(cur.lastrowid or 0)
                    written_messages.append(
                        {
                            "id": msg_id,
                            "seq": seq,
                            "channel": "backstage",
                            "room_key": room_key,
                            "room_id": selected_room_id,
                            "sender_type": "character",
                            "sender_id": turn["speaker_id"],
                            "visible_char_ids": visible_ids,
                            "content": turn["content"],
                            "trace_id": trace_id,
                            "metadata": dict(turn_metadata),
                            "created_at": turn_iso,
                        }
                    )

                await conn.execute(
                    """
                    INSERT INTO system_config (key, value_json, updated_at)
                    VALUES ('backstage_daily_counts', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (counts_payload, config_now_iso),
                )

        if stale_incarnation:
            return {
                "triggered": False,
                "skipped_reason": "world_incarnation_changed",
                "local_date": today_str,
                "room_id": selected_room_id,
                "origin_world_id": origin_world_id,
                "trace_id": trace_id,
            }

        logger.info(
            "Backstage theater persisted: date=%s room=%s chars=%s turns=%d session=%d/%d trace_id=%s",
            today_str,
            selected_room_id,
            visible_ids,
            len(written_messages),
            new_count,
            daily_limit,
            trace_id,
        )

        event_payload = {
            "local_date": today_str,
            "room_id": selected_room_id,
            "room_key": room_key,
            "room_name": room_name,
            "place_name": place_name,
            "character_ids": visible_ids,
            "turn_count": len(written_messages),
            "message_ids": [m["id"] for m in written_messages],
            "daily_count": new_count,
            "daily_limit": daily_limit,
            "trace_id": trace_id,
        }
        await self._broadcast("backstage.updated", event_payload)
        await self._broadcast("backstage.created", event_payload)

        where = f"{place_name}·{room_name}" if place_name and room_name else (room_name or place_name)
        event_body = (
            f"小镇在「{where}」发生了一场新的幕后小剧场（共 {len(written_messages)} 句）"
            if where
            else f"小镇里发生了一场新的幕后小剧场（共 {len(written_messages)} 句）"
        )
        schedule_town_event_nonblocking(
            self.push_dispatcher,
            event_type="backstage.created",
            title="小镇发生了新的幕后小剧场",
            body=event_body,
            deep_link_path="/schedule?tab=backstage",
            character_id=None,
            event_id=str(trace_id or "") or None,
        )

        return {
            "triggered": True,
            "skipped_reason": None,
            "local_date": today_str,
            "room_id": selected_room_id,
            "room_key": room_key,
            "character_ids": visible_ids,
            "messages": written_messages,
            "turn_count": len(written_messages),
            "daily_count": new_count,
            "daily_limit": daily_limit,
            "trace_id": trace_id,
        }

    # -----------------------------------------------------------------------
    # 2. Per-Character 4-Tier Evidence Ledger Daily Diary + Local QA + Rewrite
    # -----------------------------------------------------------------------

    async def has_diary_for_date(self, character_id: str, local_date: str) -> bool:
        row = await self.db.fetchone(
            "SELECT 1 FROM memories WHERE character_id = ? AND tier = 'diary' AND diary_date = ? LIMIT 1",
            (character_id, local_date),
        )
        return row is not None

    async def has_activity_on_date(self, character_id: str, local_date: str) -> bool:
        """Check whether `character_id` had any schedule slots or visible messages on `local_date`."""
        slot_row = await self.db.fetchone(
            "SELECT 1 FROM schedule_slots WHERE character_id = ? AND local_date = ? LIMIT 1",
            (character_id, local_date),
        )
        if slot_row is not None:
            return True
        tz = await self._get_timezone()
        day_start_utc, day_end_utc = _local_day_utc_bounds(local_date, tz)
        msg_row = await self.db.fetchone(
            """
            SELECT 1 FROM timeline_messages tm
            WHERE tm.recalled_at IS NULL
              AND tm.sender_type != 'system_event'
              AND tm.room_key NOT LIKE 'phone:peer:%'
              AND tm.created_at >= ? AND tm.created_at < ?
              AND EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)
            LIMIT 1
            """,
            (day_start_utc, day_end_utc, character_id),
        )
        return msg_row is not None

    async def _collect_diary_evidence(
        self,
        character_id: str,
        target_date: str,
        tz: ZoneInfo,
        now_utc: datetime,
    ) -> dict[str, Any]:
        """Collect strictly character-isolated 4-tier evidence ledger for `target_date`."""
        world_meta = await load_active_world_meta(self.db)
        world_name = str(world_meta.get("name") or "潮汐小镇")
        day_start_utc, day_end_utc = _local_day_utc_bounds(target_date, tz)
        today_str = now_utc.astimezone(tz).strftime("%Y-%m-%d")
        is_historical_catchup = target_date != today_str

        user_persona_cfg = await self.db.get_config("user_persona", {})
        raw_user_name = (
            str(user_persona_cfg.get("name") or "").strip()
            if isinstance(user_persona_cfg, dict)
            else ""
        )
        user_display_name = raw_user_name if (raw_user_name and raw_user_name != "你") else "你"

        # A1: Resolve calendar / festival / solar term / important dates (with notes) for target_date
        anchor = date.fromisoformat(target_date)
        calendar_summary = ""
        try:
            important_dates = await self.db.get_config("important_dates", [])
            holiday_overrides = await self.db.get_config("holiday_overrides", {})
            cal_ctx = get_calendar_context(
                datetime(anchor.year, anchor.month, anchor.day, 12, 0, tzinfo=tz),
                important_dates=important_dates if isinstance(important_dates, list) else [],
                holiday_overrides=holiday_overrides if isinstance(holiday_overrides, dict) else {},
            )
            calendar_summary = str(cal_ctx.get("summary") or "").strip()
        except Exception as exc:
            logger.warning("Failed computing calendar context for diary date=%s: %s", target_date, exc)

        unread_group_floor = await get_unread_sleep_group_floor_seq(self.db, character_id)
        excluded_sleep_group_cnt = 0

        # D3: Query up to 2 character-visible bookmarked moments from target_date (strict isolation, zero fourth-wall break)
        bookmarked_msg_ids: set[int] = set()
        try:
            bm_rows = await self.db.fetchall(
                """
                SELECT mb.message_id, tm.seq, tm.room_key, tm.visible_char_ids_json, tm.content
                FROM message_bookmarks mb
                JOIN timeline_messages tm ON tm.id = mb.message_id
                WHERE tm.recalled_at IS NULL
                  AND tm.sender_type != 'system_event'
                  AND tm.room_key NOT LIKE 'phone:peer:%'
                  AND tm.created_at >= ?
                  AND tm.created_at < ?
                  AND EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)
                ORDER BY mb.created_at DESC, mb.id DESC
                LIMIT 8
                """,
                (day_start_utc, day_end_utc, character_id),
            )
            for bmr in bm_rows:
                try:
                    bm_vis = json.loads(bmr["visible_char_ids_json"] or "[]")
                except Exception:
                    bm_vis = []
                if character_id not in bm_vis:
                    logger.critical(
                        "Diary bookmark isolation safeguard blocked msg_id=%s from char=%s",
                        bmr["message_id"],
                        character_id,
                    )
                    continue
                if (
                    unread_group_floor is not None
                    and str(bmr["room_key"] or "") == "phone:group"
                    and int(bmr["seq"]) > unread_group_floor
                ):
                    logger.debug(
                        "Diary bookmark skipped unread sleeping phone:group msg_id=%s for char=%s",
                        bmr["message_id"],
                        character_id,
                    )
                    continue
                if not str(bmr["content"] or "").strip():
                    continue
                bookmarked_msg_ids.add(int(bmr["message_id"]))
                if len(bookmarked_msg_ids) >= DIARY_BOOKMARK_LIMIT:
                    break
        except sqlite3.OperationalError as exc:
            logger.debug("message_bookmarks table unavailable during diary evidence collection: %s", exc)
        except Exception as exc:
            logger.warning("Failed loading diary bookmarks for char=%s date=%s: %s", character_id, target_date, exc)

        # Fetch strictly visible non-recalled timeline messages on target_date
        msg_rows = await self.db.fetchall(
            """
            SELECT tm.*, r.name AS room_name, tp.name AS place_name, c.name AS sender_name
            FROM timeline_messages tm
            LEFT JOIN rooms r ON r.id = tm.room_id
            LEFT JOIN town_places tp ON tp.id = r.place_id
            LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
            WHERE tm.recalled_at IS NULL
              AND tm.sender_type != 'system_event'
              AND tm.room_key NOT LIKE 'phone:peer:%'
              AND tm.created_at >= ?
              AND tm.created_at < ?
              AND EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)
            ORDER BY tm.seq ASC
            """,
            (day_start_utc, day_end_utc, character_id),
        )

        confirmed_entries: list[tuple[str, str, bool]] = []
        confirmed_highlights: list[str] = []
        backstage_entries: list[tuple[str, bool]] = []
        backstage_highlights: list[str] = []
        source_msg_ids: list[int] = []

        for r in msg_rows:
            # Defense-in-depth hard isolation check
            try:
                visible = json.loads(r["visible_char_ids_json"] or "[]")
            except Exception:
                visible = []
            if character_id not in visible:
                logger.critical(
                    "Diary evidence isolation safeguard blocked msg_id=%s from char=%s",
                    r["id"],
                    character_id,
                )
                continue

            row_room_key = str(r["room_key"] or "")
            if (
                unread_group_floor is not None
                and row_room_key == "phone:group"
                and int(r["seq"]) > unread_group_floor
            ):
                excluded_sleep_group_cnt += 1
                continue

            msg_id = int(r["id"])
            content = str(r["content"] or "").strip()
            if not content:
                continue
            source_msg_ids.append(msg_id)
            is_deep_moment = msg_id in bookmarked_msg_ids

            msg_dt = _parse_iso_utc(r["created_at"])
            hhmm = msg_dt.astimezone(tz).strftime("%H:%M") if msg_dt else "--:--"
            msg_sort = f"{hhmm}:1:{int(r['seq']):010d}" if msg_dt else f"99:99:1:{int(r['seq']):010d}"
            channel = str(r["channel"])
            sender_label = (
                user_display_name
                if r["sender_type"] == "user"
                else (str(r["sender_name"]) if r["sender_name"] else str(r["sender_id"]))
            )
            loc = str(r["room_name"] or "")
            if channel == "backstage":
                tag = "[幕后推演 · 今天印象格外深的一瞬]" if is_deep_moment else "[幕后推演]"
                line = f"{tag} {hhmm} {loc or '房间'} · {sender_label}：{content[:120]}"
                backstage_entries.append((line, is_deep_moment))
                backstage_highlights.append(f"{sender_label}提到“{content[:36]}”")
            else:
                if channel == "phone":
                    mode_tag = format_phone_channel_label(row_room_key)
                elif channel == "in_person" and loc:
                    mode_tag = f"{loc}当面"
                else:
                    mode_tag = "当面"
                tag = "[已确认发生 · 今天印象格外深的一瞬]" if is_deep_moment else "[已确认发生]"
                line = f"{tag} {hhmm}（{mode_tag}）{sender_label}：{content[:120]}"
                confirmed_entries.append((msg_sort, line, is_deep_moment))
                confirmed_highlights.append(f"在{mode_tag}聊起“{content[:36]}”")

        if excluded_sleep_group_cnt > 0:
            logger.info(
                "Diary evidence excluded %d unread sleeping phone:group message(s) "
                "(seq > %d) for char=%s on %s",
                excluded_sleep_group_cnt,
                unread_group_floor,
                character_id,
                target_date,
            )

        # D1: Include today's chat-gifted outfits (source='chat_gift') as pinned confirmed evidence
        try:
            gift_log_rows = await self.db.fetchall(
                """
                SELECT hour, outfit_name, outfit_description, created_at
                FROM character_outfit_logs
                WHERE character_id = ? AND local_date = ? AND source = 'chat_gift'
                ORDER BY created_at ASC, rowid ASC
                LIMIT 6
                """,
                (character_id, target_date),
            )
            for idx_g, glr in enumerate(gift_log_rows):
                g_name = " ".join(str(glr["outfit_name"] or "").split()).strip()
                g_desc = " ".join(str(glr["outfit_description"] or "").split()).strip()
                if g_name and g_desc:
                    gift_label = g_desc if g_name in g_desc else f"{g_name}（{g_desc[:40]}）"
                else:
                    gift_label = g_name or g_desc
                if not gift_label:
                    continue
                gl_dt = _parse_iso_utc(glr["created_at"])
                if gl_dt is not None:
                    g_time = gl_dt.astimezone(tz).strftime("%H:%M")
                    g_sort = f"{g_time}:2:{idx_g:010d}"
                elif glr["hour"] is not None:
                    g_time = f"{int(glr['hour']):02d}:00"
                    g_sort = f"{g_time}:2:{idx_g:010d}"
                else:
                    g_time = "今日"
                    g_sort = f"12:00:2:{idx_g:010d}"
                confirmed_entries.append(
                    (
                        g_sort,
                        f"[已确认发生] {g_time} 收到了{user_display_name}送的新衣服「{gift_label[:64]}」并换上试穿",
                        True,
                    )
                )
                confirmed_highlights.append(f"收到了{user_display_name}送的新衣服「{(g_name or g_desc)[:28]}」")
        except sqlite3.OperationalError as exc:
            logger.debug("character_outfit_logs unavailable during diary evidence collection: %s", exc)
        except Exception as exc:
            logger.warning("Failed loading chat_gift outfit logs for diary (char=%s date=%s): %s", character_id, target_date, exc)

        # Fetch today's schedule slots for this character
        slot_rows = await self.db.fetchall(
            """
            SELECT s.*, r.name AS room_name, tp.name AS place_name
            FROM schedule_slots s
            LEFT JOIN rooms r ON r.id = s.room_id
            LEFT JOIN town_places tp ON tp.id = r.place_id
            WHERE s.character_id = ? AND s.local_date = ?
            ORDER BY s.hour ASC, s.start_minute ASC
            """,
            (character_id, target_date),
        )

        planned_only_entries: list[tuple[str, bool]] = []
        planned_only_activities: list[str] = []
        confirmed_slot_activities: set[str] = set()

        for s in slot_rows:
            s_keys = set(s.keys()) if hasattr(s, "keys") else set()
            hour = int(s["hour"])
            raw_sm = s["start_minute"] if "start_minute" in s_keys else 0
            raw_dm = s["duration_minutes"] if "duration_minutes" in s_keys else 60
            start_minute = int(raw_sm) if raw_sm is not None else 0
            duration_minutes = int(raw_dm) if raw_dm is not None else 60
            time_label = format_slot_time_label(hour, start_minute, duration_minutes)

            status = str(s["status"] or "planned")
            source = str(s["source"] or "daily_gen") if "source" in s_keys else "daily_gen"
            locked_by_user = bool(int(s["locked_by_user"] or 0)) if "locked_by_user" in s_keys else False
            receipt = str(s["execution_receipt"] or "").strip()
            activity = str(s["activity"] or "").strip()
            if not activity:
                continue
            place_room = "·".join(p for p in (str(s["place_name"] or "").strip(), str(s["room_name"] or "").strip()) if p)

            if status == "completed" and receipt:
                confirmed_slot_activities.add(activity)
                slot_sort = f"{hour:02d}:{start_minute:02d}:0:0000000000"
                confirmed_entries.append(
                    (
                        slot_sort,
                        f"[已确认发生] {time_label} {place_room or world_name} · {activity}（执行回执：{receipt}）",
                        False,
                    )
                )
                confirmed_highlights.append(receipt)
            elif status != "skipped" and not receipt:
                is_priority = (
                    source not in ("daily_gen", "fallback")
                    or status == "modified"
                    or locked_by_user
                )
                planned_only_entries.append(
                    (
                        f"[原计划，不能声称已完成] {time_label} {place_room or world_name} · {activity}（未确认执行）",
                        is_priority,
                    )
                )
                if activity not in planned_only_activities:
                    planned_only_activities.append(activity)

        confirmed_entries.sort(key=lambda item: item[0])
        confirmed_lines = _select_diary_confirmed_lines(
            [(line, is_pinned) for _sk, line, is_pinned in confirmed_entries],
            limit=DIARY_CONFIRMED_LINES_LIMIT,
            tail_reserve=DIARY_CONFIRMED_TAIL_RESERVE,
            character_id=character_id,
            target_date=target_date,
            label="confirmed_lines",
        )
        backstage_lines = _select_diary_confirmed_lines(
            backstage_entries,
            limit=12,
            tail_reserve=4,
            character_id=character_id,
            target_date=target_date,
            label="backstage_lines",
        )

        planned_only_lines = _select_diary_planned_lines(
            planned_only_entries,
            limit=DIARY_PLANNED_LINES_LIMIT,
            character_id=character_id,
            target_date=target_date,
        )

        # Exclude any planned activity that was independently confirmed in a completed slot
        filtered_planned_activities = [a for a in planned_only_activities if a not in confirmed_slot_activities]

        # Tier 4: Qualitative mood atmosphere (NEVER expose numeric values; skip live state on historical catch-up!)
        mood_text = ""
        if is_historical_catchup:
            safe_mood = "回想起那天的点滴，心里安稳平静"
            mood_line = (
                "[状态底色，不是事件] 次日回溯补记（不沿用今日实时心境），"
                "请仅依据当日真实对话与经历自然体会当时感受"
            )
            logger.info(
                "Diary catch-up for historical date=%s (today=%s, char=%s): skipped live character_states mood",
                target_date,
                today_str,
                character_id,
            )
        else:
            if self.state_service is not None:
                fmt_fn = getattr(self.state_service, "format_state_for_prompt", None)
                if callable(fmt_fn):
                    try:
                        res = fmt_fn(character_id, include_care_context=False, now=now_utc)
                        if inspect.isawaitable(res):
                            res = await res
                        mood_text = str(res or "")
                    except Exception as exc:
                        logger.warning("state_service.format_state_for_prompt(%s) failed: %s", character_id, exc)

            if not mood_text:
                st_row = await self.db.fetchone(
                    "SELECT mood_joy, mood_anger, mood_sorrow, mood_fear FROM character_states WHERE character_id = ?",
                    (character_id,),
                )
                mood_text = _format_qualitative_mood_fallback(st_row)

            safe_mood = _strip_numeric_leaks_from_mood(mood_text)
            mood_line = f"[状态底色，不是事件] {safe_mood}"

        # Fetch recent 3 days' diaries for this character only
        start_recent = (anchor - timedelta(days=3)).isoformat()
        recent_rows = await self.db.fetchall(
            """
            SELECT diary_date, content
            FROM memories
            WHERE character_id = ?
              AND tier = 'diary'
              AND status = 'active'
              AND diary_date IS NOT NULL
              AND diary_date >= ?
              AND diary_date < ?
            ORDER BY diary_date DESC
            LIMIT 3
            """,
            (character_id, start_recent, target_date),
        )
        recent_diaries = [str(r["content"]) for r in recent_rows if str(r["content"] or "").strip()]

        town_weather = await self._load_weather_for_date(
            target_date,
            allow_legacy_fallback=(target_date == today_str),
        )
        outfit_summary = await self._load_outfit_summary(
            character_id,
            target_date,
            today_str=today_str,
        )

        return {
            "confirmed_lines": confirmed_lines,
            "confirmed_highlights": confirmed_highlights,
            "backstage_lines": backstage_lines,
            "backstage_highlights": backstage_highlights,
            "planned_only_lines": planned_only_lines,
            "planned_only_activities": filtered_planned_activities,
            "mood_line": mood_line,
            "mood_text": safe_mood,
            "source_msg_ids": source_msg_ids,
            "recent_diaries": recent_diaries,
            "town_weather": town_weather,
            "outfit_summary": outfit_summary,
            "calendar_summary": calendar_summary,
            "user_display_name": user_display_name,
            "bookmarked_count": len(bookmarked_msg_ids),
            "world_name": world_name,
        }

    def _build_diary_evidence_prompt(
        self,
        *,
        char_name: str,
        short_bio: str,
        target_date: str,
        evidence: dict[str, Any],
        persona_summary: str = "",
    ) -> str:
        world_name = str(evidence.get("world_name") or "潮汐小镇")
        user_display_name = str(evidence.get("user_display_name") or "你")
        sections: list[str] = [
            f"角色：{char_name}（{short_bio or f'{world_name}居民'}）",
        ]
        if persona_summary:
            sections.append(f"角色口吻与核心人设摘要：\n{persona_summary}")
        if user_display_name and user_display_name != "你":
            sections.append(f"主角称呼：{user_display_name}")
        sections.append(f"日记日期：{target_date}")
        if evidence.get("calendar_summary"):
            sections.append(f"当日历法与特别日子：{evidence['calendar_summary']}")
        if evidence.get("town_weather"):
            sections.append(f"当日天气：{evidence['town_weather']}")
        if evidence.get("outfit_summary"):
            sections.append(f"当日穿搭：{evidence['outfit_summary']}")
        sections.extend(
            [
                "",
                "=== 1. [已确认发生]（真实发生过的对话与带回执的已完成事项） ===",
                *(evidence["confirmed_lines"] or ["[已确认发生] 今日暂无明确记录到的对话或带回执事项"]),
                "",
                "=== 2. [幕后推演]（同房离线小剧场互动） ===",
                *(evidence["backstage_lines"] or ["[幕后推演] 今日无幕后小剧场记录"]),
                "",
                "=== 3. [原计划，不能声称已完成]（严禁把以下条目写成“今天已经完成/去过了/吃完了”） ===",
                *(evidence["planned_only_lines"] or ["[原计划，不能声称已完成] 无"]),
                "",
                "=== 4. [状态底色，不是事件]（仅作情绪氛围参考，绝不写任何数字） ===",
                evidence["mood_line"],
            ]
        )
        if evidence["recent_diaries"]:
            sections.extend(
                [
                    "",
                    "=== 近 3 天旧日记摘要（请换新视角与句式，严禁照抄雷同） ===",
                    *[f"- {d[:90]}" for d in evidence["recent_diaries"]],
                ]
            )
        return "\n".join(sections)

    async def generate_daily_diary(
        self,
        character_id: str,
        local_date: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Generate (or return existing) character-isolated daily diary with 4-tier evidence QA & 1 rewrite."""
        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        now_utc = local_dt.astimezone(timezone.utc)
        target_date = (local_date or "").strip() or local_dt.strftime("%Y-%m-%d")
        if not _DATE_RE.match(target_date):
            raise ValueError(f"Invalid diary local_date: {target_date!r} (expected YYYY-MM-DD)")

        # Idempotent dedup pre-check
        existing = await self.db.fetchone(
            """
            SELECT id, content, diary_date, source_msg_ids_json
            FROM memories
            WHERE character_id = ? AND tier = 'diary' AND diary_date = ?
            LIMIT 1
            """,
            (character_id, target_date),
        )
        if existing is not None:
            logger.info(
                "Daily diary already exists for char=%s date=%s (memory_id=%d); returning existing",
                character_id,
                target_date,
                int(existing["id"]),
            )
            return {
                "created": False,
                "already_exists": True,
                "character_id": character_id,
                "diary_date": target_date,
                "memory_id": int(existing["id"]),
                "content": str(existing["content"]),
                "rewritten": False,
                "degraded": False,
                "qa_issues": [],
                "final_qa_issues": [],
                "source_msg_ids": json.loads(existing["source_msg_ids_json"] or "[]"),
                "trace_ids": [],
            }

        char_row = await self.db.fetchone(
            "SELECT id, name, short_bio, persona_text FROM characters WHERE id = ?",
            (character_id,),
        )
        if char_row is None:
            raise ValueError(f"Character not found for daily diary: {character_id!r}")

        char_name = str(char_row["name"])
        short_bio = str(char_row["short_bio"] or "")
        core_brief = await load_character_core_card_brief(self.db, character_id, max_chars=400)
        profile_summary = _extract_backstage_persona_summary(
            str(char_row["persona_text"] or ""), max_chars=600
        )
        persona_voice = "\n".join(part for part in (core_brief, profile_summary) if part)
        persona_voice = re.sub(r"[ \t]+", " ", persona_voice)
        persona_voice = re.sub(r"\n{2,}", "\n", persona_voice).strip()
        persona_voice = persona_voice[:BACKSTAGE_PERSONA_SUMMARY_MAX_CHARS].rstrip()

        evidence = await self._collect_diary_evidence(character_id, target_date, tz, now_utc)
        user_display_name = str(evidence.get("user_display_name") or "你")
        ledger_prompt = self._build_diary_evidence_prompt(
            char_name=char_name,
            short_bio=short_bio,
            target_date=target_date,
            evidence=evidence,
            persona_summary=persona_voice,
        )

        address_hint = (
            f"请严格贴合你的核心人设与说话口吻来写，提起主角时自然称呼「{user_display_name}」或符合你核心卡设定的专属称呼。\n"
            if user_display_name != "你"
            else "请严格贴合你的核心人设与说话口吻来写，保留鲜明的个人语气与称呼习惯。\n"
        )
        system_prompt = (
            f"你是{char_name}，正在以第一人称写一篇简短真诚的睡前日记（80~220 字）。\n"
            f"{address_hint}"
            "严格遵守 4 级证据边界：\n"
            "1. 只能把 `[已确认发生]` 与 `[幕后推演]` 当作今天确实发生的事来写；标有「今天印象格外深的一瞬」的真实片段，值得在心里自然流露一笔触动；\n"
            "2. 对 `[原计划，不能声称已完成]` 的活动，绝不能声称已经完成了、去过了或吃完了，若提及只能诚实说原本打算/不确定去没去成；\n"
            "3. `[状态底色，不是事件]` 只用于体会文字里的情绪基调，严禁写出任何能量/心情/情绪数字或英文字段名；\n"
            "4. 句式自然细腻，不要与近 3 天历史日记雷同。直接输出日记正文即可。"
        )

        trace_ids: list[str] = []
        rewritten = False
        degraded = False
        initial_issues: list[str] = []
        final_issues: list[str] = []
        final_content = ""

        if self.llm_client is not None and hasattr(self.llm_client, "complete"):
            try:
                first_res = await self.llm_client.complete(
                    purpose="backstage",
                    system_prompt=system_prompt,
                    messages=[{"role": "user", "content": ledger_prompt}],
                    manifest={
                        "source": "daily_diary",
                        "attempt": 1,
                        "character_id": character_id,
                        "diary_date": target_date,
                    },
                    character_id=character_id,
                    params={"temperature": 0.6},
                )
                if first_res.trace_id:
                    trace_ids.append(first_res.trace_id)
                draft_1 = _extract_diary_text(first_res.content)

                ok_1, initial_issues = validate_diary_draft(
                    draft_1,
                    planned_only_activities=evidence["planned_only_activities"],
                    recent_diaries=evidence["recent_diaries"],
                )
                if ok_1:
                    final_content = draft_1
                else:
                    logger.warning(
                        "Daily diary QA failed on attempt 1 (char=%s date=%s): %s",
                        character_id,
                        target_date,
                        initial_issues,
                    )
                    rewritten = True
                    error_bullets = "\n".join(f"{idx + 1}. {err}" for idx, err in enumerate(initial_issues))
                    rewrite_prompt = (
                        f"{ledger_prompt}\n\n"
                        "=== 上一版草稿（未通过反幻觉质检） ===\n"
                        f"{draft_1}\n\n"
                        "=== 必须全部修正的质检错误 ===\n"
                        f"{error_bullets}\n\n"
                        "请严格对照 4 级证据账本重写一遍第一人称日记：逐条消除上述所有错误，直接输出修正后的日记正文。"
                    )
                    try:
                        second_res = await self.llm_client.complete(
                            purpose="backstage",
                            system_prompt=system_prompt,
                            messages=[{"role": "user", "content": rewrite_prompt}],
                            manifest={
                                "source": "daily_diary_rewrite",
                                "attempt": 2,
                                "character_id": character_id,
                                "diary_date": target_date,
                                "qa_issues": initial_issues,
                            },
                            character_id=character_id,
                            params={"temperature": 0.5},
                        )
                        if second_res.trace_id:
                            trace_ids.append(second_res.trace_id)
                        draft_2 = _extract_diary_text(second_res.content)
                        ok_2, final_issues = validate_diary_draft(
                            draft_2,
                            planned_only_activities=evidence["planned_only_activities"],
                            recent_diaries=evidence["recent_diaries"],
                        )
                        if ok_2:
                            final_content = draft_2
                        else:
                            logger.warning(
                                "Daily diary QA failed again after 1 rewrite (char=%s date=%s): %s; "
                                "degrading to honest short diary",
                                character_id,
                                target_date,
                                final_issues,
                            )
                            degraded = True
                    except Exception as exc:
                        logger.warning(
                            "Daily diary rewrite LLM call failed (char=%s date=%s): %s; "
                            "degrading to honest short diary",
                            character_id,
                            target_date,
                            exc,
                        )
                        final_issues = list(initial_issues)
                        degraded = True
            except Exception as exc:
                logger.warning(
                    "Daily diary initial LLM call failed (char=%s date=%s): %s; "
                    "degrading to honest short diary",
                    character_id,
                    target_date,
                    exc,
                )
                degraded = True
        else:
            logger.warning(
                "Daily diary llm_client unavailable (char=%s date=%s); degrading to honest short diary",
                character_id,
                target_date,
            )
            degraded = True

        if degraded or not final_content:
            degraded = True
            final_content = _build_honest_fallback_diary(
                char_name=char_name,
                target_date=target_date,
                confirmed_events=evidence["confirmed_highlights"],
                backstage_events=evidence["backstage_highlights"],
                planned_only_activities=evidence["planned_only_activities"],
                mood_text=evidence["mood_text"],
            )

        tokenized = tokenize_zh(final_content)
        topics_json = json.dumps(["每日日记", target_date], ensure_ascii=False)
        source_ids_json = json.dumps(evidence["source_msg_ids"])
        ts_iso = _to_utc_iso(now_utc)

        try:
            async with self.db.write_transaction() as conn:
                cur = await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, atom_type, durability, imprint_level,
                      diary_date, subject, polarity, content, evidence_excerpt,
                      tokenized_content, topics_json, importance, salience,
                      reinforcement_count, mention_policy, event_time,
                      source_msg_ids_json, status, created_at, updated_at
                    )
                    VALUES (?, 'diary', 'episodic', 'normal', 'normal',
                            ?, ?, 'affirm', ?, NULL,
                            ?, ?, 0.55, 0.55,
                            0, 'direct', ?,
                            ?, 'active', ?, ?)
                    """,
                    (
                        character_id,
                        target_date,
                        char_name,
                        final_content,
                        tokenized,
                        topics_json,
                        target_date,
                        source_ids_json,
                        ts_iso,
                        ts_iso,
                    ),
                )
                memory_id = int(cur.lastrowid or 0)
        except sqlite3.IntegrityError:
            # DB unique index idx_memories_diary_unique prevented concurrent duplicate insert
            logger.info(
                "Concurrent diary insert hit idx_memories_diary_unique (char=%s date=%s); returning existing",
                character_id,
                target_date,
            )
            race_existing = await self.db.fetchone(
                "SELECT id, content, source_msg_ids_json FROM memories WHERE character_id = ? AND tier = 'diary' AND diary_date = ? LIMIT 1",
                (character_id, target_date),
            )
            assert race_existing is not None
            return {
                "created": False,
                "already_exists": True,
                "character_id": character_id,
                "diary_date": target_date,
                "memory_id": int(race_existing["id"]),
                "content": str(race_existing["content"]),
                "rewritten": False,
                "degraded": False,
                "qa_issues": [],
                "final_qa_issues": [],
                "source_msg_ids": json.loads(race_existing["source_msg_ids_json"] or "[]"),
                "trace_ids": trace_ids,
            }

        logger.info(
            "Daily diary persisted: char=%s date=%s memory_id=%d rewritten=%s degraded=%s sources=%d",
            character_id,
            target_date,
            memory_id,
            rewritten,
            degraded,
            len(evidence["source_msg_ids"]),
        )

        embedding_synced = False
        if memory_id > 0:
            embedding_synced = await self._sync_diary_embedding(
                character_id=character_id,
                memory_id=memory_id,
                content=final_content,
                diary_date=target_date,
            )

        diary_event_payload = {
            "character_id": character_id,
            "character_name": char_name,
            "diary_date": target_date,
            "memory_id": memory_id,
            "rewritten": rewritten,
            "degraded": degraded,
        }
        await self._broadcast("diary.created", diary_event_payload)
        schedule_town_event_nonblocking(
            self.push_dispatcher,
            event_type="diary.created",
            title=f"{char_name}写了新的今日日记",
            body=f"{char_name}写下了一篇新的今日日记，点击查看",
            deep_link_path=f"/schedule?tab=diary&char={quote(character_id, safe='')}",
            character_id=character_id,
            event_id=f"{character_id}:{target_date}:{memory_id}",
        )

        return {
            "created": True,
            "already_exists": False,
            "character_id": character_id,
            "diary_date": target_date,
            "memory_id": memory_id,
            "content": final_content,
            "rewritten": rewritten,
            "degraded": degraded,
            "embedding_synced": embedding_synced,
            "qa_issues": initial_issues,
            "final_qa_issues": final_issues,
            "source_msg_ids": evidence["source_msg_ids"],
            "evidence_counts": {
                "confirmed": len(evidence["confirmed_lines"]),
                "backstage": len(evidence["backstage_lines"]),
                "planned_only": len(evidence["planned_only_lines"]),
            },
            "trace_ids": trace_ids,
        }

    # -----------------------------------------------------------------------
    # 3. 04:00 Nightly Low-Frequency Memory Consolidation
    # -----------------------------------------------------------------------

    async def maybe_run_nightly_consolidation(
        self,
        now: datetime | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Run nightly semantic consolidation at local 04:00 (once per day) or when `force=True`."""
        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        now_utc = local_dt.astimezone(timezone.utc)
        today_str = local_dt.strftime("%Y-%m-%d")
        current_hour = local_dt.hour

        if not force and current_hour != CONSOLIDATION_HOUR:
            logger.debug(
                "Skipping nightly consolidation: current_hour=%d != %d",
                current_hour,
                CONSOLIDATION_HOUR,
            )
            return {
                "ran": False,
                "skipped_reason": "outside_04_window",
                "local_date": today_str,
                "current_hour": current_hour,
                "results": [],
            }

        last_date = await self.db.get_config("nightly_consolidation_last_date", None)
        if not force and str(last_date or "") == today_str:
            logger.info("Skipping nightly consolidation: already ran on %s", today_str)
            return {
                "ran": False,
                "skipped_reason": "already_ran_today",
                "local_date": today_str,
                "current_hour": current_hour,
                "results": [],
            }

        char_rows = await self.db.fetchall(
            "SELECT id, name FROM characters WHERE enabled = 1 ORDER BY sort_order ASC, id ASC"
        )
        results: list[dict[str, Any]] = []
        total_archived = 0
        total_created = 0

        for row in char_rows:
            char_id = str(row["id"])
            try:
                res = await consolidate_old_memories(
                    self.db,
                    self.llm_client,
                    char_id,
                    now=now_utc,
                )
                results.append(res)
                total_archived += int(res.get("archived_count", 0))
                total_created += len(res.get("created_ids", []))
            except Exception as exc:
                logger.warning("Nightly consolidation failed for char=%s: %s", char_id, exc)
                results.append(
                    {
                        "character_id": char_id,
                        "error": str(exc),
                        "archived_count": 0,
                        "created_ids": [],
                    }
                )

        await self.db.set_config("nightly_consolidation_last_date", today_str)

        if total_archived > 0 or total_created > 0:
            await self._broadcast(
                "memory.updated",
                {
                    "reason": "nightly_consolidation",
                    "local_date": today_str,
                    "archived_count": total_archived,
                    "created_count": total_created,
                },
            )

        logger.info(
            "Nightly consolidation completed: date=%s chars=%d archived=%d created=%d force=%s",
            today_str,
            len(results),
            total_archived,
            total_created,
            force,
        )

        return {
            "ran": True,
            "skipped_reason": None,
            "local_date": today_str,
            "current_hour": current_hour,
            "characters_processed": len(results),
            "total_archived": total_archived,
            "total_created": total_created,
            "results": results,
        }
