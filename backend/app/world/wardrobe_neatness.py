"""Pre-departure clothing neatness evaluator, 0ms chat signal sync, and atomic CAS dressing applicator.

Design guarantees:
- Zero-LLM object+clause-sequence state machine with strict incomplete-negation, reverse-order
  negation, temporal resolution, and hair-only-wet guards (shared base vocabulary with
  ``wardrobe_assets.py`` so chat gating and departure checks never drift).
- Atomic single-transaction CAS writes via ``wardrobe_store.wear_outfit_if_unchanged`` so manual
  outfit changes or user locks during dressing are NEVER overwritten, and tidying NEVER inflates
  ``wear_count`` while preserving strict idempotency.
- Optional decision-model boundary fallback bounded by a single wall-clock total budget (<= 2.5s)
  spanning both active-route check and decision call, strictly fail-open.
- Custom-world-safe home recognition (public places with auxiliary kitchen/bath are NOT home;
  cross-building trips treat leaving the current place as going external).
- Privacy-safe logging: logs ONLY IDs, stable enums, exception class names, durations, and room IDs.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from app.config import DEFAULT_DRESS_CHANGE_SECONDS as _CFG_DEFAULT_DRESS_CHANGE_SECONDS
from app.config import DEFAULT_DRESS_TIDY_SECONDS as _CFG_DEFAULT_DRESS_TIDY_SECONDS
from app.config import MAX_DRESS_SECONDS as _CFG_MAX_DRESS_SECONDS
from app.db.database import Database
from app.world import weather_codes, weather_service
from app.world.map_service import get_active_world_id
from app.world.wardrobe_ai import _broadcast_ws, _unpack_wear_result
from app.world.wardrobe_assets import (
    OUTFIT_LOG_SOURCES,
    SHARED_DISHEVELED_CUE_PATTERN,
    SHARED_UNDRESSED_CUE_PATTERN,
)
from app.world.wardrobe_store import (
    compute_outfit_fingerprint,
    get_current_outfit,
    get_town_weather,
    get_wardrobe_item,
    list_wardrobe_items,
    wear_outfit_if_unchanged,
)
from app.world.wardrobe_state import free_layers_readiness, wear_state

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public Constants & Shared Contract
# ---------------------------------------------------------------------------

DEFAULT_DRESS_TIDY_SECONDS: float = _CFG_DEFAULT_DRESS_TIDY_SECONDS
DEFAULT_DRESS_CHANGE_SECONDS: float = _CFG_DEFAULT_DRESS_CHANGE_SECONDS
DEFAULT_FAST_SUMMON_DRESS_MAX_SECONDS: float = 10.0
DEFAULT_FAST_SUMMON_TIDY_MAX_SECONDS: float = 6.0

_DECISION_NEATNESS_TIMEOUT_S: float = 2.5
_DECISION_NEATNESS_THRESHOLD: float = 0.60

_STRONG_HOME_ROOM_ROLES: frozenset[str] = frozenset({"user_bedroom", "char_bedroom"})
_HOME_ROOM_ROLES: frozenset[str] = frozenset(
    {"user_bedroom", "char_bedroom", "living", "kitchen", "bath"}
)
_DEFAULT_FAST_SUMMON_SOURCES: frozenset[str] = frozenset(
    {"move_tag", "user_interaction", "invite", "follow_user"}
)

_SEASONAL_DEFAULT_OUTDOOR: dict[str, tuple[str, str]] = {
    "spring": ("春日日常常服", "整洁得体的春日浅色针织开衫与休闲长裤"),
    "summer": ("夏日日常常服", "整洁清爽的夏日棉质短袖上衣与轻薄下装"),
    "autumn": ("秋日日常常服", "整洁得体的秋日长袖衬衫与微厚外套"),
    "winter": ("冬日日常常服", "整洁保暖的冬日针织毛衣与厚实大衣"),
}
_SEASONAL_DEFAULT_HOMEWEAR: dict[str, tuple[str, str]] = {
    "spring": ("日常居家常服", "干净舒适的棉质长袖居家常服"),
    "summer": ("日常居家常服", "干净清爽的纯棉短袖居家常服"),
    "autumn": ("日常居家常服", "干净柔和的针织居家常服"),
    "winter": ("日常居家常服", "干净柔软的加绒保暖居家常服"),
}


@dataclass(frozen=True)
class OutfitNeatnessPlan:
    needs_dressing: bool
    mode: str  # "none" | "tidy" | "dress_up" | "change_outdoor"
    reason: str  # "clean" | "undressed" | "disheveled" | "sleepwear_outdoor" | "decision_disheveled" | "disabled" | "same_room" | "bath_exempt" | "no_outfit"
    label: str  # "" | "正在整理衣衫" | "正在穿好衣服" | "正在换外出装"
    duration_sec: float
    target_action: str  # "none" | "clear_state_note" | "wear_wardrobe_item" | "wear_default_outdoor"
    target_wardrobe_item_id: str | None = None
    target_outfit_name: str = ""
    target_outfit_category: str = ""
    target_outfit_description: str = ""
    target_visual_tags: str = ""
    target_accessories_text: str = ""
    preserve_locked_by_user: bool = False
    expected_updated_at: str = ""
    expected_fingerprint: str = ""
    expected_base_wardrobe_item_id: str | None = None
    expected_base_name: str = ""
    expected_base_category: str = ""
    expected_locked_by_user: bool = False
    expected_trigger_message_id: int | None = None


__all__ = [
    "DEFAULT_DRESS_TIDY_SECONDS",
    "DEFAULT_DRESS_CHANGE_SECONDS",
    "DEFAULT_FAST_SUMMON_DRESS_MAX_SECONDS",
    "OutfitNeatnessPlan",
    "evaluate_departure_neatness",
    "apply_outfit_neatness_plan",
    "apply_outfit_neatness_plan_detailed",
    "apply_chat_reply_outfit_signal",
    "is_home_place",
]


# ---------------------------------------------------------------------------
# Object + Temporal-Order Clause Clothing State Machine
# ---------------------------------------------------------------------------

# Split clauses on punctuation AND adversative/concessive boundaries
# (keeps "衣服还没穿好" & "衣领依然散开着" intact while splitting "已经穿好衣服仍然衣衫不整"!)
_CLAUSE_SPLIT_RE = re.compile(
    r"[，,。！？!?;；、\n]+"
    r"|(?<=.)(?=(?:但是|但|不过|却|只是|然而|可是))"
    r"|(?<=.)(?=(?:仍然|依然|依旧)(?:衣衫|衣服|衣冠|没穿好|未穿好|凌乱|不整|半解|赤裸|全裸|半裸|没穿|未穿|湿透|湿漉漉))"
)

# Incomplete-action OR unfulfilled obligation/intent prefixes before completion verbs
# (blocks BOTH "衣服还没穿好" AND "需要整理好衣服再出门" / "得先整理好" / "要系好扣子"!)
_INCOMPLETE_NEG_PREFIX_RE = re.compile(
    r"(?:"
    r"还没|还未|仍未|尚未|没有|并未|并没|不曾|没能|未能|没|未|不"
    r"|需要|需|还得|还需|得|必须|务必|应该|应当|想要|打算|准备|正要|正准备|待会|待会儿|回头|等下|等会儿|一会儿|一会|快去|记得|别忘了|要|先"
    r")(?:先|再|去|把.{0,6})?\s*$"
)

# Future-conditional suffixes after a completion verb (e.g. "整理好衣服再出门" / "系好扣子才行")
_UNFULFILLED_SUFFIX_RE = re.compile(
    r"^\s*(?:再(?:出门|出去|走|去|过去|离开|动身|见)|才(?:行|可以|能|好|出发|出门)|吧)"
)

# Outer negation immediately before a positive dirty cue (e.g. "没解开扣子", "并未衣衫不整", "不再凌乱")
_NEGATION_PREFIX_POSITIVE_RE = re.compile(
    r"(?:"
    r"不是|并非|并未|并没|不再|已不再|毫不|绝非|并无|已无|没有再|并非处于|已经不是|早就不"
    r"|没有(?:衣衫|衣服|衣冠|半点|一点|一丝)?"
    r"|没把|未把|没|未|不"
    r"|换下|换掉|脱下|脱掉|放下|收起|叠好|挂着|递来|拿着|备好"
    r"|\b(?:not|no\s+longer|never|already\s+changed\s+out\s+of|without\s+being)\s*$"
    r")$",
    re.IGNORECASE,
)

# Outer negation before a cue that ALREADY starts with a negative word ("没穿衣服", "没穿好", "未穿好")
_NEGATION_PREFIX_DOUBLE_NEG_RE = re.compile(
    r"(?:不是|并非|并未|不再|已不再|毫不|绝非|并非处于|已经不是|早就不)$",
    re.IGNORECASE,
)

# Intra-clause suffix resolution (e.g. "把扣子解开后又重新系好了") — strictly rejects incomplete/intent negators!
_RESOLVED_SUFFIX_RE = re.compile(
    r"^[^不没未非无需要得打算准备待回头等]{0,8}(?:"
    r"(?:已经|已|重新|都|全|全部)?(?:穿好|穿回|套回|换好|换上|换回|系好|扣好|扣上|拉好|拉上|整理好|理好|理平|擦干|吹干|烘干|恢复整齐|穿戴整齐)"
    r"|\b(?:now\s+)?(?:fixed|tidied|buttoned|fastened|dressed|dried|changed)\b"
    r")(?!\s*(?:再(?:出门|出去|走|去|过去|离开|动身|见)|才(?:行|可以|能|好|出发|出门)|吧))",
    re.IGNORECASE,
)

# Hair/face-only wetness exclusion (supports trailing modal particles like "头发湿漉漉的", "发梢有点湿")
_HAIR_ONLY_WET_RE = re.compile(
    r"^(?:只是|仅仅|只有|也就)?(?:头发|发丝|发梢|刘海|长发|短发|鬓角)"
    r"(?:还|仍|依然|有点|有些|略微|微微|稍微|刚洗完|还是)?(?:湿漉漉|湿答答|打湿|湿润|微湿|湿了|有点湿)"
    r"(?:的|地|呀|呢|啦|了|罢了|而已)*$"
)
_CLOTHING_OR_BODY_NOUN_RE = re.compile(r"衣服|衣衫|衣角|上衣|衬衫|裙子|外套|睡衣|裤子|袜子|浑身|全身|身子|身体|湿身")

# Category A: Undressed / bare / underwear-only / bath-towel-only
_UNDRESSED_RE = re.compile(
    r"(?:" + SHARED_UNDRESSED_CUE_PATTERN + r"|^(?:仅)?浴巾$)",
    re.IGNORECASE,
)

# Per-object disheveled patterns (strong cues safe across all 4 fields)
_OBJECT_DIRTY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "buttons",
        re.compile(
            r"(?:"
            r"(?:扣子|纽扣|衣扣)(?:还|仍|都)?(?:没|未|没有|还没|还未|仍未|尚未)(?:系|扣)好?"
            r"|(?:还没|还未|仍未|尚未|没|未)(?:系|扣)好?(?:扣子|纽扣|衣扣)"
            r"|(?:扣子|纽扣|衣扣)[^不没未非无]{0,4}(?:解开|松开|散开|崩开|敞开|松了|开了)"
            r"|(?:解开|松开|敞开)(?:了)?(?:几颗|两颗|三颗|上方|领口|胸前)?(?:扣子|纽扣|衣扣)"
            r"|\bunbuttoned\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "collar",
        re.compile(
            r"(?:"
            r"衣衫微敞"
            r"|衣襟[^不没未非无]{0,4}(?:敞开|散开|大开|凌乱)"
            r"|(?:领口|衣领)[^不没未非无]{0,4}(?:散开|敞开|微敞|大开|歪斜|凌乱)"
            r"|(?:领口|衣领)(?:还|仍|都)?(?:没|未|没有|还没|还未|仍未|尚未)(?:整理好?|理好|扣好?)"
            r"|\bcollar\s+open\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "strap",
        re.compile(
            r"(?:(?:肩带)[^不没未非无]{0,4}(?:滑落|滑下|掉下|脱落)|滑落肩头|\bstrap\s+slipped\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "zipper",
        re.compile(
            r"(?:"
            r"(?:拉链|裤链)(?:还|仍|都)?(?:没|未|没有|还没|还未|仍未|尚未)拉(?:好|上)?"
            r"|(?:还没|还未|仍未|尚未|没|未)拉(?:好|上)?(?:拉链|裤链)"
            r"|(?:拉链|裤链)[^不没未非无]{0,4}(?:拉开|半开|滑落|敞开)"
            r"|\bunzipped\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "hem",
        re.compile(
            r"(?:"
            r"(?:裙摆|衣摆|下摆)(?:还|仍|都)?(?:没|未|没有|还没|还未|仍未|尚未)(?:理好|整理好?)"
            r"|(?:还没|还未|仍未|尚未|没|未)(?:理好|整理好?)(?:裙摆|衣摆|下摆)"
            r"|(?:裙摆|衣摆|下摆)[^不没未非无]{0,4}(?:撩起|掀起|卷起|凌乱|翻起)"
            r"|\bskirt\s+lifted\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "wet",
        re.compile(
            r"(?:"
            r"湿透|湿漉漉|浑身湿|衣服湿|衣衫湿|打湿|淋湿|浸湿|湿身|湿答答|滴着水"
            r"|\b(?:soaked|drenched|wet\s+(?:clothes|shirt|dress|outfit))\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "general",
        re.compile(
            r"(?:"
            r"衣衫不整|衣服不整|衣冠不整|衣衫凌乱|衣服凌乱|衣着凌乱|衣衫半解"
            r"|(?:衣服|衣衫|上衣|衬衫|衬衣|裙子|外套|睡衣|裤子)?(?:还|仍|都)?(?:没|未|没有|还没|还未|仍未|尚未)穿好"
            r"|穿得不整齐|穿得歪歪扭扭|穿反了"
            r"|(?:衣服|衣衫|上衣|衬衫|衬衣|裙子|外套|睡衣|裤子)[^不没未非无]{0,4}(?:凌乱|褶皱凌乱|皱巴巴|半褪|褪到|褪至|滑落|掀开|撩起|卷起)"
            r"|半褪|褪至|褪到|扯松|扯乱|弄乱(?:了)?(?:衣服|衣衫|裙子|衬衫|领口)"
            r"|\b(?:disheveled|untidy\s+clothes|messy\s+(?:clothes|outfit|shirt|skirt)|half[- ]?undressed|clothes\s+askew)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
)

# Subtle state-only patterns checked ONLY on state_note (all SHARED_DISHEVELED_CUE_PATTERN cues
# including 衣衫微敞/领口微敞 live in _OBJECT_DIRTY_PATTERNS for 4-field parity)
_STATE_ONLY_DIRTY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("general", re.compile(r"略显凌乱|有些凌乱|有点凌乱|皱成一团|歪歪扭扭|敞着怀|松松垮垮没系好")),
)

_SUB_OBJECT_MENTION_RE = re.compile(r"扣子|纽扣|衣扣|领口|衣领|衣襟|肩带|拉链|裤链|裙摆|衣摆|下摆")

# Per-object resolution patterns (a later clause resolving object X clears prior dirty state of X;
# whole-garment dressing/tidying clears garment domains ONLY when the clause does not scope to a single sub-object).
_RESOLVE_PATTERNS: tuple[tuple[frozenset[str], bool, re.Pattern[str]], ...] = (
    (
        frozenset({"undressed", "general", "buttons", "collar", "strap", "zipper", "hem"}),
        True,  # whole-garment scope: blocked if clause only names a specific sub-object like 裙摆
        re.compile(
            r"(?:"
            r"(?:穿戴整齐|衣冠整齐|着装整齐|衣服整整齐齐|衣衫整整齐齐|恢复整齐|恢复整洁)"
            r"|(?:穿好|穿回|套回|换好|换上|换回|整理好|理好)(?:了)?(?:衣服|衣衫|常服|外套|裙子|衬衫|套装|外出服|家居服|干净衣服)"
            r"|(?:把)?(?:衣服|衣衫|常服|衣着|服装)(?:已经|已|都|全部|重新|刚|刚刚){0,2}(?:穿好|整理好|理好|换好|穿戴整齐|整齐|平整)"
            r"|(?:已经|已|刚|刚刚|全部|都|重新){1,2}(?:把(?:衣服|衣衫|它们))?(?:整理好|理好|穿好|换好)"
            r"|(?:不再|已不再|并不|并非|不是|毫不|绝无|并无|没有再)(?:一点|半点|丝毫)?(?:衣衫|衣服|衣冠)?(?:不整|凌乱|裸露|赤裸|全裸|半裸|没穿衣服)"
            r"|\b(?:already\s+(?:dressed|tidied|neat)|fully\s+dressed|neatly\s+dressed|no\s+longer\s+(?:disheveled|undressed|naked))\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        frozenset({"buttons"}),
        False,
        re.compile(
            r"(?:"
            r"(?:扣子|纽扣|衣扣)(?:已经|已|都|全部|重新){0,2}(?:系好|扣好|扣上|系上)"
            r"|(?:系好|扣好|扣上)(?:了)?(?:扣子|纽扣|衣扣)"
            r"|(?:已经|已|都|全部|重新){1,2}(?:系好|扣好|扣上)"
            r"|\bbuttoned\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        frozenset({"collar"}),
        False,
        re.compile(
            r"(?:(?:领口|衣领|衣襟)(?:已经|已|都|全部|重新){0,2}(?:整理好|理好|理平|扣好|合拢)|(?:整理好|理好|理平)(?:了)?(?:领口|衣领|衣襟))",
            re.IGNORECASE,
        ),
    ),
    (
        frozenset({"strap"}),
        False,
        re.compile(
            r"(?:(?:肩带)(?:已经|已|都|重新){0,2}(?:拉好|提好|整理好|理好|挂好)|(?:拉好|提好)(?:了)?肩带)",
            re.IGNORECASE,
        ),
    ),
    (
        frozenset({"zipper"}),
        False,
        re.compile(
            r"(?:(?:拉链|裤链)(?:已经|已|都|重新){0,2}(?:拉好|拉上)|(?:拉好|拉上)(?:了)?(?:拉链|裤链)|\bzipped\s+up\b)",
            re.IGNORECASE,
        ),
    ),
    (
        frozenset({"hem"}),
        False,
        re.compile(
            r"(?:(?:裙摆|衣摆|下摆)(?:已经|已|都|重新){0,2}(?:整理好|理好|理平|抚平|放下)|(?:整理好|理好|理平|抚平)(?:了)?(?:裙摆|衣摆|下摆))",
            re.IGNORECASE,
        ),
    ),
    (
        frozenset({"wet"}),
        False,
        re.compile(
            r"(?:(?:衣服|衣衫|浑身|全身)?(?:已经|已|都){0,2}(?:擦干|吹干|烘干|干爽|干透)|(?:不再|已不再|没有再)湿(?:透|漉漉|身|答答)?|\b(?:dried|no\s+longer\s+wet)\b)",
            re.IGNORECASE,
        ),
    ),
)

# Category C: Sleepwear / bathrobe / lounge-slipper attire
_SLEEPWEAR_TEXT_RE = re.compile(
    r"(?:"
    r"睡衣|睡裙|睡袍|睡裤|浴袍|晨袍|家居睡衣|居家拖鞋装|丝绸睡裙|吊带睡裙|法兰绒睡衣"
    r"|\b(?:pajamas?|pyjamas?|nightgown|nightwear|sleepwear|bathrobe)\b"
    r")",
    re.IGNORECASE,
)

# Combined strong dirty pattern for stripping disheveled clauses cleanly
_ANY_DISHEVELED_RE = re.compile(
    r"(?:" + SHARED_DISHEVELED_CUE_PATTERN + r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _ClothingStateAnalysis:
    undressed: bool
    disheveled: bool
    wet_only: bool
    explicitly_resolved: bool
    active_domains: frozenset[str]
    resolved_domains: frozenset[str] = frozenset()


def _no_dressing_plan(reason: str) -> OutfitNeatnessPlan:
    return OutfitNeatnessPlan(
        needs_dressing=False,
        mode="none",
        reason=reason,
        label="",
        duration_sec=0.0,
        target_action="none",
    )


def _sanitize_seconds(value: Any, default: float) -> float:
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed) or parsed < 0.0:
        return 0.0
    if parsed > _CFG_MAX_DRESS_SECONDS:
        logger.warning(
            "Invalid dress duration %.2f (must be <= %.1f); falling back to %.1f",
            parsed,
            _CFG_MAX_DRESS_SECONDS,
            default,
        )
        return default
    return parsed


def _cap_duration(
    base_seconds: float,
    source: str,
    fast_summon_sources: frozenset[str] | set[str] | tuple[str, ...],
    *,
    fast_cap: float,
) -> float:
    if base_seconds <= 0.0:
        return 0.0
    clean_source = str(source or "").strip()
    if clean_source and clean_source in fast_summon_sources:
        return min(base_seconds, fast_cap)
    return base_seconds


def _split_clauses(text: str) -> list[str]:
    if not text or not isinstance(text, str):
        return []
    return [part.strip() for part in _CLAUSE_SPLIT_RE.split(text) if part and part.strip()]


def _match_is_active_in_clause(clause: str, match: re.Match[str]) -> bool:
    """Return True iff ``match`` inside ``clause`` is NOT negated before and NOT resolved after."""
    matched_text = match.group(0)
    prefix = clause[max(0, match.start() - 10) : match.start()].strip()
    suffix = clause[match.end() : min(len(clause), match.end() + 14)].strip()

    starts_with_neg = matched_text.startswith(("没", "未", "没有", "还没", "还未", "仍未", "尚未"))
    if starts_with_neg:
        if _NEGATION_PREFIX_DOUBLE_NEG_RE.search(prefix):
            return False
    else:
        if _NEGATION_PREFIX_POSITIVE_RE.search(prefix):
            return False

    if _RESOLVED_SUFFIX_RE.search(suffix):
        return False
    return True


def _clause_has_active_match(clause: str, pattern: re.Pattern[str]) -> bool:
    for match in pattern.finditer(clause):
        if _match_is_active_in_clause(clause, match):
            return True
    return False


def _clause_is_hair_only_wet(clause: str) -> bool:
    if _HAIR_ONLY_WET_RE.fullmatch(clause):
        return True
    if any(tok in clause for tok in ("头发", "发丝", "发梢", "刘海", "眼眶", "眼角", "睫毛")):
        if not _CLOTHING_OR_BODY_NOUN_RE.search(clause):
            return True
    return False


def _clause_resolved_domains(clause: str) -> set[str]:
    """Return object domains explicitly resolved to clean/neat in ``clause`` (guarding against '还没穿好')."""
    # If this clause is solely about hair drying (e.g. "头发已经擦干了"), do not clear clothing domains
    if _clause_is_hair_only_wet(clause) or (
        any(tok in clause for tok in ("头发", "发丝", "发梢", "刘海"))
        and not _CLOTHING_OR_BODY_NOUN_RE.search(clause)
    ):
        return set()

    has_sub_obj = _SUB_OBJECT_MENTION_RE.search(clause) is not None
    has_whole_garment_word = bool(re.search(r"衣服|衣衫|衣冠|常服|穿戴整齐|着装整齐", clause))

    resolved: set[str] = set()
    for domains, whole_only, pat in _RESOLVE_PATTERNS:
        if whole_only and has_sub_obj and not has_whole_garment_word:
            continue
        for match in pat.finditer(clause):
            prefix = clause[max(0, match.start() - 10) : match.start()].strip()
            suffix = clause[match.end() : min(len(clause), match.end() + 10)].strip()
            if _INCOMPLETE_NEG_PREFIX_RE.search(prefix):
                continue
            if _UNFULFILLED_SUFFIX_RE.search(suffix):
                continue
            if re.search(
                r"(?:还没|还未|仍未|尚未|没有|并未|并没|没能|未能|没|未|需要|需|还得|还需|得|必须|打算|准备|正要|待会|回头|等下|要|先)"
                r"(?:先|再|把.{0,4})?(?:穿好|整理好|理好|系好|扣好|扣上|拉好|拉上|擦干|吹干|烘干)",
                match.group(0),
            ):
                continue
            resolved.update(domains)
            break
    return resolved


def _analyze_clothing_state(
    text: str,
    *,
    include_state_only: bool = True,
) -> _ClothingStateAnalysis:
    """Evaluate clause sequence in temporal order across object domains."""
    clauses = _split_clauses(text)
    if not clauses:
        return _ClothingStateAnalysis(
            undressed=False,
            disheveled=False,
            wet_only=False,
            explicitly_resolved=False,
            active_domains=frozenset(),
        )

    active_domains: set[str] = set()
    resolved_domains: set[str] = set()
    any_resolved = False

    for clause in clauses:
        clause_dirty: set[str] = set()

        if _clause_has_active_match(clause, _UNDRESSED_RE):
            clause_dirty.add("undressed")

        hair_wet = _clause_is_hair_only_wet(clause)
        for domain, pat in _OBJECT_DIRTY_PATTERNS:
            if domain == "wet" and hair_wet:
                continue
            if _clause_has_active_match(clause, pat):
                clause_dirty.add(domain)

        if include_state_only:
            for domain, pat in _STATE_ONLY_DIRTY_PATTERNS:
                if _clause_has_active_match(clause, pat):
                    clause_dirty.add(domain)

        if clause_dirty:
            active_domains.update(clause_dirty)
            resolved_domains.difference_update(clause_dirty)
            continue

        resolved = _clause_resolved_domains(clause)
        if resolved:
            any_resolved = True
            active_domains.difference_update(resolved)
            resolved_domains.update(resolved)

    undressed = "undressed" in active_domains
    disheveled_domains = active_domains - {"undressed"}
    disheveled = bool(disheveled_domains)
    wet_only = disheveled and disheveled_domains == {"wet"}
    return _ClothingStateAnalysis(
        undressed=undressed,
        disheveled=disheveled,
        wet_only=wet_only,
        explicitly_resolved=any_resolved and not undressed and not disheveled,
        active_domains=frozenset(active_domains),
        resolved_domains=frozenset(resolved_domains),
    )


def _text_has_undressed_cue(text: str) -> bool:
    return _analyze_clothing_state(text, include_state_only=False).undressed


def _text_has_disheveled_cue(text: str, *, include_state_only: bool) -> bool:
    return _analyze_clothing_state(text, include_state_only=include_state_only).disheveled


def _text_is_explicitly_clean_only(text: str) -> bool:
    clauses = _split_clauses(text)
    if not clauses:
        return True
    analysis = _analyze_clothing_state(text, include_state_only=True)
    if analysis.undressed or analysis.disheveled:
        return False
    # Explicitly clean ONLY if every clause is either a resolved clean statement,
    # a hair-only wet remark, or an explicit negated-dirty statement (e.g. "扣子没解开").
    for clause in clauses:
        if _clause_resolved_domains(clause):
            continue
        if _clause_is_hair_only_wet(clause):
            continue
        if _ANY_DISHEVELED_RE.search(clause) or _UNDRESSED_RE.search(clause):
            # Matched a dirty word in raw text, yet active_domains was empty -> negated clean!
            continue
        return False
    return True


def _strip_disheveled_clauses(text: str) -> str:
    """Remove active disheveled/undressed clauses when sanitizing outfit text for strict idempotency."""
    clauses = _split_clauses(text)
    if not clauses:
        return ""
    kept: list[str] = []
    for clause in clauses:
        an = _analyze_clothing_state(clause, include_state_only=False)
        if not an.undressed and not an.disheveled:
            kept.append(clause)
    return "，".join(kept).strip()


def _strip_disheveled_visual_tags(vtags: str) -> str:
    if not vtags or not isinstance(vtags, str):
        return ""
    kept: list[str] = []
    for raw_tok in vtags.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        an = _analyze_clothing_state(tok, include_state_only=False)
        if not an.undressed and not an.disheveled:
            kept.append(tok)
    return ", ".join(kept)


def _outfit_active_domains(outfit: dict[str, Any]) -> frozenset[str]:
    """Return the union of active undressed/disheveled object domains across all 4 outfit fields."""
    domains: set[str] = set()
    state_note = str(outfit.get("state_note") or "").strip()
    if state_note:
        domains.update(_analyze_clothing_state(state_note, include_state_only=True).active_domains)
    for field_name in ("description", "name", "visual_tags"):
        val = str(outfit.get(field_name) or "").strip()
        if val:
            domains.update(_analyze_clothing_state(val, include_state_only=False).active_domains)
    return frozenset(domains)


def _is_outfit_undressed(outfit: dict[str, Any]) -> bool:
    for field_name in ("state_note", "description", "name", "visual_tags"):
        val = str(outfit.get(field_name) or "").strip()
        if val and _text_has_undressed_cue(val):
            return True
    return False


def _is_outfit_disheveled(outfit: dict[str, Any]) -> bool:
    """Uniformly inspect all 4 outfit text fields (state_note, description, name, visual_tags)."""
    state_note = str(outfit.get("state_note") or "").strip()
    if state_note and _text_has_disheveled_cue(state_note, include_state_only=True):
        return True
    for field_name in ("description", "name", "visual_tags"):
        val = str(outfit.get(field_name) or "").strip()
        if val and _text_has_disheveled_cue(val, include_state_only=False):
            return True
    return False


def _is_sleepwear_text(text: str) -> bool:
    for clause in _split_clauses(text):
        if _clause_has_active_match(clause, _SLEEPWEAR_TEXT_RE):
            return True
    return False


def _is_sleepwear_outfit(outfit: dict[str, Any]) -> bool:
    cat = str(outfit.get("category") or "").strip().lower()
    if cat == "sleepwear":
        return True
    for field_name in ("name", "description", "visual_tags"):
        val = str(outfit.get(field_name) or "").strip()
        if val and _is_sleepwear_text(val):
            return True
    return False


def _needs_pre_departure_dressing(outfit: dict[str, Any]) -> bool:
    """Deterministic gate: bare *or* structurally under-dressed characters never leave as-is.

    Text cues can miss a cleared outfit (``EMPTY_NOTE``) or a layer set that only keeps
    socks/footwear/accessories, so both signals are checked before any "clean" fallback.
    """
    if wear_state(outfit) == "empty":
        return True
    readiness = free_layers_readiness(outfit)
    if readiness in ("empty", "insufficient"):
        return True
    return _is_outfit_undressed(outfit)


# ---------------------------------------------------------------------------
# Geography & Home-Place Recognition (Custom-World Safe, Public-Building Safe)
# ---------------------------------------------------------------------------


async def _resolve_room_role(db: Database | None, geo: dict[str, Any] | None) -> str:
    if isinstance(geo, dict):
        raw_role = geo.get("room_role")
        if isinstance(raw_role, str) and raw_role.strip():
            return raw_role.strip().lower()
        room_id = str(geo.get("room_id") or "").strip()
        if db is not None and room_id:
            try:
                row = await db.fetchone("SELECT room_role FROM rooms WHERE id = ?", (room_id,))
                if row is not None and row["room_role"]:
                    return str(row["room_role"]).strip().lower()
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "wardrobe_neatness failed resolving room_role: room=%s err=%s",
                    room_id,
                    type(exc).__name__,
                )
    return "general"


async def is_home_place(
    db: Database | None,
    place_id: str | None,
    *,
    room_role: str | None = None,
) -> bool:
    """Return True if ``place_id`` (and ``room_role``) represents a residential/home place.

    Rules (P2-04):
    - If ``room_role`` itself is ``public`` or ``private_excluded`` -> ALWAYS False.
    - ``place_id == "home"`` -> True.
    - Strong residential room roles (``user_bedroom`` / ``char_bedroom``) -> True.
    - In DB lookup for custom places:
      * Strong residential evidence (any ``user_bedroom`` / ``char_bedroom`` room in that place) -> True;
      * Explicit ``town_places.category == 'residential'`` (without target being ``public``) -> True;
      * If the place contains ANY ``public`` room (e.g., restaurant with back ``kitchen`` or restroom ``bath``),
        auxiliary ``kitchen`` / ``bath`` / ``living`` rooms NEVER classify the place as home -> False;
      * Otherwise (no ``public`` rooms), ``living`` room role -> True; auxiliary ``kitchen``/``bath`` alone -> False.
    """
    norm_role = str(room_role or "").strip().lower()
    if norm_role in ("public", "private_excluded"):
        return False

    clean_place = str(place_id or "").strip()
    if clean_place == "home":
        return True
    if norm_role in _STRONG_HOME_ROOM_ROLES:
        return True

    if db is not None and clean_place:
        try:
            place_row = await db.fetchone(
                "SELECT category FROM town_places WHERE id = ?",
                (clean_place,),
            )
            place_cat = str(place_row["category"] or "").strip().lower() if place_row is not None else ""

            role_rows = await db.fetchall(
                "SELECT DISTINCT LOWER(TRIM(COALESCE(room_role, ''))) AS role FROM rooms WHERE place_id = ?",
                (clean_place,),
            )
            roles = {str(r["role"] or "") for r in role_rows if r["role"]}

            if roles & _STRONG_HOME_ROOM_ROLES:
                return True
            if place_cat == "residential":
                return True
            if "public" in roles:
                return False
            if "living" in roles or norm_role == "living":
                return True
            return False
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "is_home_place DB lookup failed: place=%s err=%s",
                clean_place,
                type(exc).__name__,
            )

    return norm_role == "living"


# ---------------------------------------------------------------------------
# Seasonal / Weather-Aware Outfit Selection
# ---------------------------------------------------------------------------


async def _resolve_current_season(db: Database) -> str:
    tz_name = "Asia/Shanghai"
    try:
        tz_val = await db.get_config("system_timezone", "Asia/Shanghai")
        if isinstance(tz_val, str) and tz_val.strip():
            tz_name = tz_val.strip()
    except Exception:  # noqa: BLE001
        tz_name = "Asia/Shanghai"
    try:
        tz = ZoneInfo(tz_name)
    except Exception:  # noqa: BLE001
        tz = ZoneInfo("UTC")
    month = datetime.now(timezone.utc).astimezone(tz).month
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "autumn"
    return "winter"


async def _load_character_default_outfit(db: Database, character_id: str) -> str:
    try:
        row = await db.fetchone(
            "SELECT default_routine_json FROM characters WHERE id = ?",
            (character_id,),
        )
    except Exception:  # noqa: BLE001
        return ""
    if row is None or not row["default_routine_json"]:
        return ""
    try:
        routine = json.loads(row["default_routine_json"])
    except (TypeError, ValueError):
        return ""
    if not isinstance(routine, dict):
        return ""
    raw_default = routine.get("default_outfit")
    if isinstance(raw_default, str) and raw_default.strip():
        return raw_default.strip()
    return ""


def _is_wardrobe_item_usable(item: dict[str, Any], *, for_external: bool) -> bool:
    """Return True iff a wardrobe item is clean, non-archived, non-accessory, non-sleepwear, and neat."""
    if not isinstance(item, dict) or item.get("archived"):
        return False
    cat = str(item.get("category") or "").strip().lower()
    if cat in ("accessory", "sleepwear"):
        return False
    for field_name in ("name", "description", "visual_tags"):
        val = str(item.get(field_name) or "").strip()
        if not val:
            continue
        an = _analyze_clothing_state(val, include_state_only=False)
        if an.undressed or an.disheveled:
            return False
        if for_external and _is_sleepwear_text(val):
            return False
    return True


def _score_wardrobe_item_for_context(
    item: dict[str, Any],
    *,
    category_priority: tuple[str, ...],
    season: str,
    town_weather: str = "",
    weather_derived: dict[str, Any] | None = None,
) -> tuple[int, int, int, int, int, str]:
    cat = str(item.get("category") or "outdoor").strip().lower()
    cat_rank = category_priority.index(cat) if cat in category_priority else len(category_priority)

    seasons = [str(s).strip().lower() for s in (item.get("seasons") or []) if str(s).strip()]
    if season in seasons:
        season_score = 2
    elif not seasons:
        season_score = 1
    else:
        season_score = 0

    weather_score = 0
    if weather_derived is not None:
        weather_score = weather_codes.score_weather_tags_structured(item.get("weather_tags") or (), weather_derived)
    elif town_weather:
        for tag in item.get("weather_tags") or ():
            tok = str(tag or "").strip()
            if tok and tok in town_weather:
                weather_score += 1
        weather_score = min(weather_score, 3)

    is_fav = 1 if item.get("is_favorite") else 0
    wear_count = int(item.get("wear_count") or 0)
    scores = (weather_score, season_score) if weather_derived is not None else (season_score, weather_score)
    return (-cat_rank, *scores, is_fav, -wear_count, str(item.get("id") or ""))


_score_wardrobe_candidate = _score_wardrobe_item_for_context


async def _pick_replacement_outfit(
    db: Database,
    character_id: str,
    current_outfit: dict[str, Any],
    *,
    for_external: bool,
    allow_re_wear_current: bool,
) -> dict[str, Any]:
    """Select the best clean replacement outfit (existing wardrobe item or default fallback)."""
    if allow_re_wear_current:
        cur_wid = str(current_outfit.get("wardrobe_item_id") or "").strip()
        if cur_wid:
            cur_item = await get_wardrobe_item(db, cur_wid, character_id=character_id)
            if cur_item is not None and _is_wardrobe_item_usable(cur_item, for_external=for_external):
                return {
                    "target_action": "wear_wardrobe_item",
                    "target_wardrobe_item_id": cur_item["id"],
                    "target_outfit_name": str(cur_item.get("name") or ""),
                    "target_outfit_category": str(cur_item.get("category") or "outdoor"),
                    "target_outfit_description": str(cur_item.get("description") or ""),
                    "target_visual_tags": str(cur_item.get("visual_tags") or ""),
                    "target_accessories_text": str(current_outfit.get("accessories_text") or ""),
                    "preserve_locked_by_user": bool(current_outfit.get("locked_by_user", False)),
                }

    season = await _resolve_current_season(db)
    weather_derived = None
    town_weather = ""
    try:
        view = await weather_service.get_effective_weather_view(db)
        if view["mode"] in ("real", "override"):
            snapshot = view.get("snapshot") or {}
            current = snapshot.get("current") or snapshot
            weather_derived = weather_codes.derive_weather_tags(
                current.get("feels_like_c"), current.get("weather_code"), current.get("wind_kmh"),
                (snapshot.get("today") or {}).get("range_c"),
            )
        else:
            town_weather = await get_town_weather(db)
    except Exception:  # noqa: BLE001
        town_weather = ""

    items = await list_wardrobe_items(db, character_id, include_archived=False)
    usable = [it for it in items if _is_wardrobe_item_usable(it, for_external=for_external)]

    if usable:
        cat_priority = (
            ("outdoor", "homewear", "formal", "special")
            if for_external
            else ("homewear", "outdoor", "formal", "special")
        )
        best = max(
            usable,
            key=lambda it: _score_wardrobe_candidate(
                it,
                category_priority=cat_priority,
                season=season,
                town_weather=town_weather,
                weather_derived=weather_derived,
            ),
        )
        return {
            "target_action": "wear_wardrobe_item",
            "target_wardrobe_item_id": best["id"],
            "target_outfit_name": str(best.get("name") or ""),
            "target_outfit_category": str(best.get("category") or "outdoor"),
            "target_outfit_description": str(best.get("description") or ""),
            "target_visual_tags": str(best.get("visual_tags") or ""),
            "target_accessories_text": "",
            "preserve_locked_by_user": False,
        }

    char_default = await _load_character_default_outfit(db, character_id)
    if (
        char_default
        and not _text_has_undressed_cue(char_default)
        and not _text_has_disheveled_cue(char_default, include_state_only=False)
        and (not for_external or not _is_sleepwear_text(char_default))
    ):
        return {
            "target_action": "wear_default_outdoor",
            "target_wardrobe_item_id": None,
            "target_outfit_name": "日常常服",
            "target_outfit_category": "outdoor" if for_external else "homewear",
            "target_outfit_description": char_default,
            "target_visual_tags": "",
            "target_accessories_text": "",
            "preserve_locked_by_user": False,
        }

    fallback_table = _SEASONAL_DEFAULT_OUTDOOR if for_external else _SEASONAL_DEFAULT_HOMEWEAR
    fallback_name, fallback_desc = fallback_table.get(season, ("日常常服", "整洁得体的日常常服"))
    return {
        "target_action": "wear_default_outdoor",
        "target_wardrobe_item_id": None,
        "target_outfit_name": fallback_name,
        "target_outfit_category": "outdoor" if for_external else "homewear",
        "target_outfit_description": fallback_desc,
        "target_visual_tags": "",
        "target_accessories_text": "",
        "preserve_locked_by_user": False,
    }


def _has_clean_base_garment(outfit: dict[str, Any]) -> bool:
    """Return True if the outfit's base name/description/visual_tags describe a real garment (not nude/towel)."""
    base_name = str(outfit.get("name") or "").strip()
    base_desc = str(outfit.get("description") or "").strip()
    base_vtags = str(outfit.get("visual_tags") or "").strip()
    if not base_name and not base_desc:
        return False
    for val in (base_name, base_desc, base_vtags):
        if val and _text_has_undressed_cue(val):
            return False
    return True


# ---------------------------------------------------------------------------
# Decision-Model Boundary Fallback (Single Strict <= 2.5s Total Budget, Fail-Open)
# ---------------------------------------------------------------------------


async def _is_decision_client_active(decision_client: Any) -> bool:
    if decision_client is None or not callable(getattr(decision_client, "decide", None)):
        return False
    has_active_fn = getattr(decision_client, "has_active_decision_route", None)
    if callable(has_active_fn):
        try:
            res = has_active_fn("decision_default")
            if inspect.isawaitable(res):
                res = await res
            return bool(res)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "wardrobe_neatness decision route check failed; failing open: err=%s",
                type(exc).__name__,
            )
            return False
    resolve_fn = getattr(decision_client, "resolve_decision_route", None)
    if callable(resolve_fn):
        try:
            res = resolve_fn("decision_default")
            if inspect.isawaitable(res):
                res = await res
            return res is not None
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "wardrobe_neatness decision route resolve failed; failing open: err=%s",
                type(exc).__name__,
            )
            return False
    return True


async def _decision_fallback_needs_tidy(
    decision_client: Any,
    *,
    character_id: str,
    state_note: str,
    to_is_external: bool,
) -> bool:
    """Short binary decision check under a single total wall-clock budget (<= 2.5s, strictly fail-open)."""
    if not state_note or _text_is_explicitly_clean_only(state_note):
        return False
    if decision_client is None or not callable(getattr(decision_client, "decide", None)):
        return False

    loop = asyncio.get_running_loop()
    total_budget = max(0.01, float(_DECISION_NEATNESS_TIMEOUT_S))
    overall_deadline = loop.time() + total_budget

    try:
        remaining = overall_deadline - loop.time()
        if remaining <= 0.0:
            raise asyncio.TimeoutError()
        active = await asyncio.wait_for(
            _is_decision_client_active(decision_client),
            timeout=remaining,
        )
        if not active:
            return False

        remaining = overall_deadline - loop.time()
        if remaining <= 0.0:
            raise asyncio.TimeoutError()

        from app.llm.decision_client import DecisionQuestion

        dest_kind = "an external public place" if to_is_external else "another room"
        state_text = (
            f"Destination: {dest_kind}\n"
            f"Current clothing state_note: {state_note[:160]}"
        )
        question = DecisionQuestion(
            type="noul",
            instructions=(
                "Does this clothing state_note describe clothing that is currently disheveled, unbuttoned, "
                "undressed, soaked/wet, or improperly worn such that the character must tidy up or dress "
                "before moving to another room? Answer low/no for normal accessories, benign style notes, "
                "or already-tidied clothing."
            ),
        )
        res = await asyncio.wait_for(
            decision_client.decide(
                purpose="decision_default",
                state=state_text,
                questions={"needs_tidy": question},
                timeout_s=remaining,
                character_id=character_id,
                task="wardrobe_departure_neatness",
            ),
            timeout=remaining,
        )
    except asyncio.CancelledError:
        raise
    except asyncio.TimeoutError:
        logger.warning(
            "wardrobe_neatness decision fallback timed out (budget=%.2fs); failing open: char=%s",
            total_budget,
            character_id,
        )
        return False
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "wardrobe_neatness decision fallback failed; failing open: char=%s err=%s",
            character_id,
            type(exc).__name__,
        )
        return False

    answers = getattr(res, "answers", None) or {}
    ans = answers.get("needs_tidy")
    raw_noul = getattr(ans, "noul", None) if ans is not None else None
    if raw_noul is None or isinstance(raw_noul, bool):
        return False
    try:
        noul = float(raw_noul)
    except (TypeError, ValueError):
        return False
    return math.isfinite(noul) and noul >= _DECISION_NEATNESS_THRESHOLD


# ---------------------------------------------------------------------------
# Public API: evaluate_departure_neatness
# ---------------------------------------------------------------------------


async def evaluate_departure_neatness(
    db: Database,
    character_id: str,
    from_geo: dict[str, Any] | None,
    to_geo: dict[str, Any] | None,
    *,
    source: str = "schedule",
    decision_client: Any = None,
    tidy_seconds: float = DEFAULT_DRESS_TIDY_SECONDS,
    change_seconds: float = DEFAULT_DRESS_CHANGE_SECONDS,
    fast_summon_sources: frozenset[str] = _DEFAULT_FAST_SUMMON_SOURCES,
) -> OutfitNeatnessPlan:
    """Evaluate whether a character must tidy up or change clothes before moving rooms."""
    from_room_id = str((from_geo or {}).get("room_id") or "").strip()
    to_room_id = str((to_geo or {}).get("room_id") or "").strip()
    if not from_room_id or not to_room_id or from_room_id == to_room_id:
        return _no_dressing_plan("same_room")

    eff_tidy_sec = _sanitize_seconds(tidy_seconds, DEFAULT_DRESS_TIDY_SECONDS)
    eff_change_sec = _sanitize_seconds(change_seconds, DEFAULT_DRESS_CHANGE_SECONDS)
    if eff_tidy_sec <= 0.0 and eff_change_sec <= 0.0:
        return _no_dressing_plan("disabled")

    current_outfit = await get_current_outfit(db, character_id)
    if current_outfit is None:
        return _no_dressing_plan("no_outfit")

    from_role = await _resolve_room_role(db, from_geo)
    to_role = await _resolve_room_role(db, to_geo)
    from_place_id = str((from_geo or {}).get("place_id") or "").strip()
    to_place_id = str((to_geo or {}).get("place_id") or "").strip()
    from_is_home = await is_home_place(db, from_place_id, room_role=from_role)
    to_is_home = await is_home_place(db, to_place_id, room_role=to_role)
    leaving_building = bool(from_place_id and to_place_id and from_place_id != to_place_id)
    to_is_external = (not to_is_home) or leaving_building

    # Same residential place -> bathroom exemption (e.g. bedroom -> bath to shower)
    if from_is_home and to_is_home and from_place_id == to_place_id and to_role == "bath":
        logger.debug(
            "wardrobe_neatness exempt: char=%s mode=none reason=bath_exempt duration_sec=0.0 from=%s to=%s",
            character_id,
            from_room_id,
            to_room_id,
        )
        return _no_dressing_plan("bath_exempt")

    locked_by_user = bool(current_outfit.get("locked_by_user", False))
    is_sleepwear = _is_sleepwear_outfit(current_outfit)
    expected_updated_at = str(current_outfit.get("updated_at") or "")
    expected_fingerprint = compute_outfit_fingerprint(current_outfit)
    raw_trig_msg = current_outfit.get("trigger_message_id")
    expected_trigger_msg_id: int | None = None
    if raw_trig_msg is not None and not isinstance(raw_trig_msg, bool):
        try:
            parsed_tm = int(raw_trig_msg)
            if parsed_tm > 0:
                expected_trigger_msg_id = parsed_tm
        except (TypeError, ValueError):
            expected_trigger_msg_id = None

    base_cas_fields: dict[str, Any] = {
        "expected_updated_at": expected_updated_at,
        "expected_fingerprint": expected_fingerprint,
        "expected_base_wardrobe_item_id": current_outfit.get("wardrobe_item_id"),
        "expected_base_name": str(current_outfit.get("name") or ""),
        "expected_base_category": str(current_outfit.get("category") or "outdoor"),
        "expected_locked_by_user": locked_by_user,
        "expected_trigger_message_id": expected_trigger_msg_id,
    }

    # Category A: Undressed / bare / underwear-only / bath-towel-only / structurally under-dressed
    if _needs_pre_departure_dressing(current_outfit):
        if locked_by_user:
            # Never replace a user-locked base outfit or clear locked_by_user;
            # only allow tidying/re-wearing the SAME valid base garment while preserving the lock.
            cur_wid = str(current_outfit.get("wardrobe_item_id") or "").strip()
            usable_same_item = None
            if cur_wid:
                item_rec = await get_wardrobe_item(db, cur_wid, character_id=character_id)
                if item_rec is not None and not item_rec.get("archived") and not _text_has_undressed_cue(
                    f"{item_rec.get('name', '')} {item_rec.get('description', '')} {item_rec.get('visual_tags', '')}"
                ):
                    usable_same_item = item_rec
            if usable_same_item is None and not _has_clean_base_garment(current_outfit):
                logger.info(
                    "wardrobe_neatness skipped (locked_by_user): char=%s mode=none reason=clean from=%s to=%s",
                    character_id,
                    from_room_id,
                    to_room_id,
                )
                return _no_dressing_plan("clean")
            dur = _cap_duration(
                eff_change_sec,
                source,
                fast_summon_sources,
                fast_cap=DEFAULT_FAST_SUMMON_DRESS_MAX_SECONDS,
            )
            if dur <= 0.0:
                return _no_dressing_plan("disabled")
            plan = OutfitNeatnessPlan(
                needs_dressing=True,
                mode="dress_up",
                reason="undressed",
                label="正在穿好衣服",
                duration_sec=dur,
                target_action="clear_state_note",
                target_wardrobe_item_id=usable_same_item["id"] if usable_same_item else current_outfit.get("wardrobe_item_id"),
                target_outfit_name=str((usable_same_item or current_outfit).get("name") or ""),
                target_outfit_category=str((usable_same_item or current_outfit).get("category") or "outdoor"),
                target_outfit_description=str((usable_same_item or current_outfit).get("description") or ""),
                target_visual_tags=str((usable_same_item or current_outfit).get("visual_tags") or ""),
                target_accessories_text=str(current_outfit.get("accessories_text") or ""),
                preserve_locked_by_user=True,
                **base_cas_fields,
            )
        else:
            dur = _cap_duration(
                eff_change_sec,
                source,
                fast_summon_sources,
                fast_cap=DEFAULT_FAST_SUMMON_DRESS_MAX_SECONDS,
            )
            if dur <= 0.0:
                return _no_dressing_plan("disabled")
            picked = await _pick_replacement_outfit(
                db,
                character_id,
                current_outfit,
                for_external=to_is_external,
                allow_re_wear_current=True,
            )
            plan = OutfitNeatnessPlan(
                needs_dressing=True,
                mode="dress_up",
                reason="undressed",
                label="正在穿好衣服",
                duration_sec=dur,
                **base_cas_fields,
                **picked,
            )
        logger.info(
            "wardrobe_neatness planned: char=%s mode=%s reason=%s duration_sec=%.2f from=%s to=%s",
            character_id,
            plan.mode,
            plan.reason,
            plan.duration_sec,
            from_room_id,
            to_room_id,
        )
        return plan

    # Category B: Disheveled / unfastened / wet -> tidy (or upgrade to change_outdoor if unlocked sleepwear going external)
    if _is_outfit_disheveled(current_outfit):
        if to_is_external and is_sleepwear and not locked_by_user:
            dur = _cap_duration(
                eff_change_sec,
                source,
                fast_summon_sources,
                fast_cap=DEFAULT_FAST_SUMMON_DRESS_MAX_SECONDS,
            )
            if dur <= 0.0:
                return _no_dressing_plan("disabled")
            picked = await _pick_replacement_outfit(
                db,
                character_id,
                current_outfit,
                for_external=True,
                allow_re_wear_current=False,
            )
            plan = OutfitNeatnessPlan(
                needs_dressing=True,
                mode="change_outdoor",
                reason="sleepwear_outdoor",
                label="正在换外出装",
                duration_sec=dur,
                **base_cas_fields,
                **picked,
            )
        else:
            dur = _cap_duration(
                eff_tidy_sec,
                source,
                fast_summon_sources,
                fast_cap=DEFAULT_FAST_SUMMON_TIDY_MAX_SECONDS,
            )
            if dur <= 0.0:
                return _no_dressing_plan("disabled")
            plan = OutfitNeatnessPlan(
                needs_dressing=True,
                mode="tidy",
                reason="disheveled",
                label="正在整理衣衫",
                duration_sec=dur,
                target_action="clear_state_note",
                target_wardrobe_item_id=current_outfit.get("wardrobe_item_id"),
                target_outfit_name=str(current_outfit.get("name") or ""),
                target_outfit_category=str(current_outfit.get("category") or "outdoor"),
                target_outfit_description=str(current_outfit.get("description") or ""),
                target_visual_tags=str(current_outfit.get("visual_tags") or ""),
                target_accessories_text=str(current_outfit.get("accessories_text") or ""),
                preserve_locked_by_user=locked_by_user,
                **base_cas_fields,
            )
        logger.info(
            "wardrobe_neatness planned: char=%s mode=%s reason=%s duration_sec=%.2f from=%s to=%s",
            character_id,
            plan.mode,
            plan.reason,
            plan.duration_sec,
            from_room_id,
            to_room_id,
        )
        return plan

    # Category C: Leaving home / cross-building trip in unlocked sleepwear -> change_outdoor
    if to_is_external and is_sleepwear and not locked_by_user:
        dur = _cap_duration(
            eff_change_sec,
            source,
            fast_summon_sources,
            fast_cap=DEFAULT_FAST_SUMMON_DRESS_MAX_SECONDS,
        )
        if dur <= 0.0:
            return _no_dressing_plan("disabled")
        picked = await _pick_replacement_outfit(
            db,
            character_id,
            current_outfit,
            for_external=True,
            allow_re_wear_current=False,
        )
        plan = OutfitNeatnessPlan(
            needs_dressing=True,
            mode="change_outdoor",
            reason="sleepwear_outdoor",
            label="正在换外出装",
            duration_sec=dur,
            **base_cas_fields,
            **picked,
        )
        logger.info(
            "wardrobe_neatness planned: char=%s mode=%s reason=%s duration_sec=%.2f from=%s to=%s",
            character_id,
            plan.mode,
            plan.reason,
            plan.duration_sec,
            from_room_id,
            to_room_id,
        )
        return plan

    # Category D: Decision-model boundary fallback (ONLY when state_note is non-empty & rules didn't match)
    state_note = str(current_outfit.get("state_note") or "").strip()
    if state_note and decision_client is not None:
        needs_tidy = await _decision_fallback_needs_tidy(
            decision_client,
            character_id=character_id,
            state_note=state_note,
            to_is_external=to_is_external,
        )
        if needs_tidy:
            dur = _cap_duration(
                eff_tidy_sec,
                source,
                fast_summon_sources,
                fast_cap=DEFAULT_FAST_SUMMON_TIDY_MAX_SECONDS,
            )
            if dur <= 0.0:
                return _no_dressing_plan("disabled")
            plan = OutfitNeatnessPlan(
                needs_dressing=True,
                mode="tidy",
                reason="decision_disheveled",
                label="正在整理衣衫",
                duration_sec=dur,
                target_action="clear_state_note",
                target_wardrobe_item_id=current_outfit.get("wardrobe_item_id"),
                target_outfit_name=str(current_outfit.get("name") or ""),
                target_outfit_category=str(current_outfit.get("category") or "outdoor"),
                target_outfit_description=str(current_outfit.get("description") or ""),
                target_visual_tags=str(current_outfit.get("visual_tags") or ""),
                target_accessories_text=str(current_outfit.get("accessories_text") or ""),
                preserve_locked_by_user=locked_by_user,
                **base_cas_fields,
            )
            logger.info(
                "wardrobe_neatness planned: char=%s mode=%s reason=%s duration_sec=%.2f from=%s to=%s",
                character_id,
                plan.mode,
                plan.reason,
                plan.duration_sec,
                from_room_id,
                to_room_id,
            )
            return plan

    return _no_dressing_plan("clean")


# ---------------------------------------------------------------------------
# Public API: apply_outfit_neatness_plan_detailed & apply_outfit_neatness_plan
# ---------------------------------------------------------------------------


def _is_latest_outfit_already_resolved(
    latest_outfit: dict[str, Any],
    plan: OutfitNeatnessPlan,
) -> tuple[bool, str]:
    """Check lock & clean resolution priority before attempting write (fallback when plan lacks CAS metadata)."""
    # Lock priority FIRST (before undressed check!) so locked garments are never silently swapped.
    if plan.target_action != "clear_state_note" and not plan.preserve_locked_by_user:
        if bool(latest_outfit.get("locked_by_user", False)):
            return True, "skipped_locked"

    if _is_outfit_undressed(latest_outfit):
        return False, ""

    if plan.mode == "dress_up":
        return (not _is_outfit_disheveled(latest_outfit)), "skipped_resolved"

    if plan.mode == "tidy":
        if _is_outfit_disheveled(latest_outfit):
            return False, ""
        if plan.reason == "decision_disheveled":
            latest_note = str(latest_outfit.get("state_note") or "").strip()
            if not latest_note:
                return True, "skipped_resolved"
            if (
                latest_outfit.get("wardrobe_item_id") != plan.target_wardrobe_item_id
                or str(latest_outfit.get("name") or "") != plan.target_outfit_name
            ):
                return True, "skipped_changed"
            return False, ""
        return True, "skipped_resolved"

    if plan.mode == "change_outdoor":
        if bool(latest_outfit.get("locked_by_user", False)):
            return True, "skipped_locked"
        if _is_outfit_disheveled(latest_outfit):
            return False, ""
        return (not _is_sleepwear_outfit(latest_outfit)), "skipped_resolved"

    return False, ""


def _can_reconcile_same_base_chat_enrichment(
    latest_outfit: dict[str, Any] | None,
    plan: OutfitNeatnessPlan,
) -> bool:
    """Allow atomic CAS reconciliation ONLY when a same-turn ``chat_change`` enriched state_note
    for the SAME turn/message intent on the EXACT same base garment without changing lock status.

    Strictly rejects any manual outfit edit (``source != 'chat_change'``), any lock/unlock change,
    any base garment swap, any newer message/turn (``latest_msg_id > plan.expected_trigger_message_id``),
    or any outfit already resolved cleanly.
    """
    if not isinstance(latest_outfit, dict):
        return False
    if str(latest_outfit.get("source") or "").strip() != "chat_change":
        return False
    if bool(latest_outfit.get("locked_by_user", False)) != bool(plan.expected_locked_by_user):
        return False
    if latest_outfit.get("wardrobe_item_id") != plan.expected_base_wardrobe_item_id:
        return False
    if str(latest_outfit.get("name") or "") != plan.expected_base_name:
        return False
    if str(latest_outfit.get("category") or "outdoor") != (plan.expected_base_category or "outdoor"):
        return False

    # T43: Require explicit same-turn message identity so a newer turn (e.g. msg 101)
    # is NEVER cleared by an older turn's plan (msg 100). Same-turn enrichment may carry
    # either the exact reply msg_id (==) or its triggering user msg_id (<=).
    expected_msg_id = plan.expected_trigger_message_id
    latest_msg_raw = latest_outfit.get("trigger_message_id")
    if expected_msg_id is None or latest_msg_raw is None or isinstance(latest_msg_raw, bool):
        return False
    try:
        latest_msg_id = int(latest_msg_raw)
    except (TypeError, ValueError):
        return False
    if latest_msg_id <= 0 or latest_msg_id > expected_msg_id:
        return False

    if plan.mode == "tidy":
        return (not _is_outfit_undressed(latest_outfit)) and _is_outfit_disheveled(latest_outfit)
    if plan.mode == "dress_up":
        return _is_outfit_undressed(latest_outfit)
    if plan.mode == "change_outdoor":
        if bool(latest_outfit.get("locked_by_user", False)):
            return False
        return _is_sleepwear_outfit(latest_outfit) or _is_outfit_disheveled(latest_outfit)
    return False


async def apply_outfit_neatness_plan_detailed(
    db: Database,
    character_id: str,
    plan: OutfitNeatnessPlan | None,
    *,
    ws_hub: Any = None,
    source: str = "auto_dress",
    expected_world_id: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Atomically apply an ``OutfitNeatnessPlan`` with single-transaction CAS version, world & lock protection.

    Returns ``(status, event_payload_or_none)`` where ``status`` is one of:
    ``"applied" | "skipped_changed" | "skipped_locked" | "skipped_resolved" | "skipped_world_changed" | "failed"``.
    """
    if plan is None or not plan.needs_dressing or plan.target_action == "none":
        return "skipped_resolved", None

    try:
        latest_outfit = await get_current_outfit(db, character_id)
        if latest_outfit is None:
            logger.info(
                "wardrobe_neatness apply skipped: char=%s mode=%s reason=%s status=skipped_changed",
                character_id,
                plan.mode,
                plan.reason,
            )
            return "skipped_changed", None

        latest_updated_at = str(latest_outfit.get("updated_at") or "")
        latest_fp = compute_outfit_fingerprint(latest_outfit)

        # Authoritative CAS expectations: use plan's snapshot when present; fallback to current read for synthetic plans
        has_plan_cas = bool(plan.expected_updated_at or plan.expected_fingerprint)
        cas_updated_at = plan.expected_updated_at if has_plan_cas else latest_updated_at
        cas_fingerprint = plan.expected_fingerprint if has_plan_cas else latest_fp
        reconcile_fn = (
            (lambda cur: _can_reconcile_same_base_chat_enrichment(cur, plan))
            if has_plan_cas
            else None
        )

        if has_plan_cas and (
            (plan.expected_updated_at and latest_updated_at != plan.expected_updated_at)
            or (plan.expected_fingerprint and latest_fp != plan.expected_fingerprint)
        ):
            if not _can_reconcile_same_base_chat_enrichment(latest_outfit, plan):
                logger.info(
                    "wardrobe_neatness apply skipped: char=%s mode=%s reason=%s status=skipped_changed",
                    character_id,
                    plan.mode,
                    plan.reason,
                )
                return "skipped_changed", None

        already_done, done_status = _is_latest_outfit_already_resolved(latest_outfit, plan)
        if already_done:
            logger.info(
                "wardrobe_neatness apply skipped: char=%s mode=%s reason=%s status=%s",
                character_id,
                plan.mode,
                plan.reason,
                done_status or "skipped_resolved",
            )
            return (done_status or "skipped_resolved"), None

        db_source = source if source in OUTFIT_LOG_SOURCES else "fallback"

        if plan.target_action == "clear_state_note":
            effective_locked = bool(latest_outfit.get("locked_by_user", plan.preserve_locked_by_user))
            latest_wid = str(latest_outfit.get("wardrobe_item_id") or "").strip() or None
            resolved_wid = latest_wid
            resolved_name = str(latest_outfit.get("name") or plan.target_outfit_name or "")
            resolved_desc = str(latest_outfit.get("description") or "")
            resolved_vtags = str(latest_outfit.get("visual_tags") or plan.target_visual_tags or "")
            item_rec = None
            if latest_wid:
                item_rec = await get_wardrobe_item(db, latest_wid, character_id=character_id)
                if item_rec is None:
                    resolved_wid = None
                else:
                    item_desc = str(item_rec.get("description") or "")
                    if item_desc and not _text_has_disheveled_cue(item_desc, include_state_only=False) and not _text_has_undressed_cue(item_desc):
                        resolved_desc = item_desc

            # Sanitize all text fields regardless of resolved_wid so tidying is strictly idempotent (P1-07A/C)
            if _text_has_disheveled_cue(resolved_desc, include_state_only=False) or _text_has_undressed_cue(resolved_desc):
                cleaned_desc = _strip_disheveled_clauses(resolved_desc)
                resolved_desc = cleaned_desc or "整洁得体的日常常服"
            if _text_has_disheveled_cue(resolved_name, include_state_only=False) or _text_has_undressed_cue(resolved_name):
                cleaned_name = _strip_disheveled_clauses(resolved_name)
                resolved_name = cleaned_name or "日常常服"
            vtags_was_sanitized = False
            if _text_has_disheveled_cue(resolved_vtags, include_state_only=False) or _text_has_undressed_cue(resolved_vtags):
                resolved_vtags = _strip_disheveled_visual_tags(resolved_vtags)
                vtags_was_sanitized = True
            item_had_dirty_vtags = bool(
                item_rec is not None
                and str(item_rec.get("visual_tags") or "").strip()
                and (
                    _text_has_disheveled_cue(str(item_rec.get("visual_tags") or ""), include_state_only=False)
                    or _text_has_undressed_cue(str(item_rec.get("visual_tags") or ""))
                )
            )
            clear_vtags = (not resolved_vtags.strip()) and (vtags_was_sanitized or item_had_dirty_vtags)

            # `fallback` is not in AI_DRESSING_GUARDED_SOURCES, but this branch only
            # rewrites state_note/visual_tags of the SAME base outfit (layers preserved),
            # so it must never be turned into an AI-dressing bypass by that gap.
            wear_res = await wear_outfit_if_unchanged(
                db,
                character_id,
                expected_updated_at=cas_updated_at,
                expected_fingerprint=cas_fingerprint,
                expected_world_id=expected_world_id,
                increment_wear_count=False,
                clear_visual_tags=clear_vtags,
                forbid_override_if_locked=False,
                allow_same_base_chat_reconcile=has_plan_cas,
                reconcile_predicate=reconcile_fn,
                preserve_free_layers=True,
                respect_ai_dressing_guard=True,
                wardrobe_item_id=resolved_wid,
                name=resolved_name,
                description=resolved_desc,
                category=str(latest_outfit.get("category") or plan.target_outfit_category or "outdoor"),
                visual_tags=resolved_vtags,
                accessories_text=str(latest_outfit.get("accessories_text") or plan.target_accessories_text or ""),
                state_note="",
                image_asset_id=latest_outfit.get("image_asset_id"),
                image_etag=latest_outfit.get("image_etag"),
                image_style=str(latest_outfit.get("image_style") or ""),
                source=db_source,
                locked_by_user=effective_locked,
                dressed_for_message_id=plan.expected_trigger_message_id,
            )
        elif plan.target_action == "wear_wardrobe_item":
            same_item = bool(
                plan.target_wardrobe_item_id
                and plan.target_wardrobe_item_id == latest_outfit.get("wardrobe_item_id")
            )
            effective_locked = (
                bool(latest_outfit.get("locked_by_user", False)) if plan.preserve_locked_by_user else False
            )
            forbid_locked = not (same_item and plan.preserve_locked_by_user)
            target_wid = str(plan.target_wardrobe_item_id or "").strip() or None
            existing_target = (
                await get_wardrobe_item(db, target_wid, character_id=character_id) if target_wid else None
            )
            if existing_target is not None:
                wear_res = await wear_outfit_if_unchanged(
                    db,
                    character_id,
                    expected_updated_at=cas_updated_at,
                    expected_fingerprint=cas_fingerprint,
                    expected_world_id=expected_world_id,
                    increment_wear_count=not same_item,
                    forbid_override_if_locked=forbid_locked,
                    allow_same_base_chat_reconcile=has_plan_cas,
                    reconcile_predicate=reconcile_fn,
                    wardrobe_item_id=existing_target["id"],
                    accessories_text=plan.target_accessories_text,
                    state_note="",
                    source=db_source,
                    locked_by_user=effective_locked,
                    dressed_for_message_id=plan.expected_trigger_message_id,
                )
            else:
                wear_res = await wear_outfit_if_unchanged(
                    db,
                    character_id,
                    expected_updated_at=cas_updated_at,
                    expected_fingerprint=cas_fingerprint,
                    expected_world_id=expected_world_id,
                    increment_wear_count=False,
                    forbid_override_if_locked=forbid_locked,
                    allow_same_base_chat_reconcile=has_plan_cas,
                    reconcile_predicate=reconcile_fn,
                    wardrobe_item_id=None,
                    name=plan.target_outfit_name or "日常常服",
                    description=plan.target_outfit_description or plan.target_outfit_name or "整洁得体的日常常服",
                    category=plan.target_outfit_category or "outdoor",
                    visual_tags=plan.target_visual_tags,
                    accessories_text=plan.target_accessories_text,
                    state_note="",
                    source=db_source,
                    locked_by_user=effective_locked,
                    dressed_for_message_id=plan.expected_trigger_message_id,
                )
        elif plan.target_action == "wear_default_outdoor":
            effective_locked = (
                bool(latest_outfit.get("locked_by_user", False)) if plan.preserve_locked_by_user else False
            )
            wear_res = await wear_outfit_if_unchanged(
                db,
                character_id,
                expected_updated_at=cas_updated_at,
                expected_fingerprint=cas_fingerprint,
                expected_world_id=expected_world_id,
                increment_wear_count=False,
                forbid_override_if_locked=not plan.preserve_locked_by_user,
                allow_same_base_chat_reconcile=has_plan_cas,
                reconcile_predicate=reconcile_fn,
                wardrobe_item_id=None,
                name=plan.target_outfit_name or "日常常服",
                description=plan.target_outfit_description or "整洁得体的日常常服",
                category=plan.target_outfit_category or "outdoor",
                visual_tags=plan.target_visual_tags,
                accessories_text=plan.target_accessories_text,
                state_note="",
                source=db_source,
                locked_by_user=effective_locked,
                dressed_for_message_id=plan.expected_trigger_message_id,
            )
        else:
            logger.warning(
                "wardrobe_neatness unknown target_action: char=%s mode=%s reason=%s",
                character_id,
                plan.mode,
                plan.reason,
            )
            return "failed", None

        cas_status = str(wear_res.get("status") or "applied")
        if cas_status != "applied":
            logger.info(
                "wardrobe_neatness apply aborted by atomic CAS: char=%s mode=%s reason=%s status=%s",
                character_id,
                plan.mode,
                plan.reason,
                cas_status,
            )
            return cas_status, None

        cur_outfit, _log = _unpack_wear_result(wear_res)
        event_payload: dict[str, Any] = {
            "character_id": character_id,
            "current_outfit": cur_outfit,
            "source": source,
            "dress_mode": plan.mode,
            "dress_reason": plan.reason,
        }
        if ws_hub is not None:
            await _broadcast_ws(ws_hub, "outfit.updated", {**event_payload, "data": dict(event_payload)})

        logger.info(
            "wardrobe_neatness applied: char=%s mode=%s reason=%s duration_sec=%.2f",
            character_id,
            plan.mode,
            plan.reason,
            plan.duration_sec,
        )
        return "applied", event_payload
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "wardrobe_neatness apply failed: char=%s mode=%s reason=%s err=%s",
            character_id,
            plan.mode,
            plan.reason,
            type(exc).__name__,
        )
        return "failed", None


async def apply_outfit_neatness_plan(
    db: Database,
    character_id: str,
    plan: OutfitNeatnessPlan | None,
    *,
    ws_hub: Any = None,
    source: str = "auto_dress",
    expected_world_id: str | None = None,
) -> dict[str, Any] | None:
    """Backward-compatible wrapper returning event payload on ``applied`` or ``None`` otherwise."""
    status, payload = await apply_outfit_neatness_plan_detailed(
        db,
        character_id,
        plan,
        ws_hub=ws_hub,
        source=source,
        expected_world_id=expected_world_id,
    )
    return payload if status == "applied" else None


# ---------------------------------------------------------------------------
# Public API: 0ms Chat Reply Outfit Signal Sync (P1-06 for turn_orchestrator)
# ---------------------------------------------------------------------------


async def apply_chat_reply_outfit_signal(
    db: Database,
    character_id: str,
    reply_text: str,
    *,
    trigger_message_id: int | None = None,
    ws_hub: Any = None,
    expected_world_id: str | None = None,
) -> dict[str, Any] | None:
    """0ms zero-LLM clothing-state sync for a single character's reply before immediate ``<move>``.

    Only writes when ``reply_text`` contains an unambiguous undressed, disheveled, or
    explicitly tidied/re-dressed signal. Preserves base outfit, ``locked_by_user``, and
    does not increment ``wear_count``. Uses atomic CAS so concurrent manual changes win.
    """
    if not character_id or not isinstance(reply_text, str) or not reply_text.strip():
        return None

    # Capture the active world at entry (never at commit time) so a world switch
    # during reply processing aborts this CAS write instead of landing in the new world.
    if expected_world_id is None:
        expected_world_id = await get_active_world_id(db)

    analysis = _analyze_clothing_state(reply_text, include_state_only=True)
    if not analysis.undressed and not analysis.disheveled and not analysis.explicitly_resolved:
        return None

    current_outfit = await get_current_outfit(db, character_id)
    if current_outfit is None:
        return None

    snap_updated_at = str(current_outfit.get("updated_at") or "")
    snap_fp = compute_outfit_fingerprint(current_outfit)
    cur_locked = bool(current_outfit.get("locked_by_user", False))
    cur_wid = str(current_outfit.get("wardrobe_item_id") or "").strip() or None
    cur_name = str(current_outfit.get("name") or "")
    cur_desc = str(current_outfit.get("description") or "")
    cur_vtags = str(current_outfit.get("visual_tags") or "")
    cur_acc = str(current_outfit.get("accessories_text") or "")
    cur_cat = str(current_outfit.get("category") or "outdoor")

    signal_kind = ""
    new_state_note: str | None = None
    is_trigger_refresh = False
    sanitized_name = cur_name
    sanitized_desc = cur_desc
    sanitized_vtags = cur_vtags

    clean_trigger_msg_id: int | None = None
    if trigger_message_id is not None and not isinstance(trigger_message_id, bool):
        try:
            parsed_tmid = int(trigger_message_id)
            if parsed_tmid > 0:
                clean_trigger_msg_id = parsed_tmid
        except (TypeError, ValueError):
            clean_trigger_msg_id = None

    cur_trigger_msg_id: int | None = None
    raw_cur_tmid = current_outfit.get("trigger_message_id")
    if raw_cur_tmid is not None and not isinstance(raw_cur_tmid, bool):
        try:
            parsed_cur_tmid = int(raw_cur_tmid)
            if parsed_cur_tmid > 0:
                cur_trigger_msg_id = parsed_cur_tmid
        except (TypeError, ValueError):
            cur_trigger_msg_id = None

    has_newer_trigger_msg = clean_trigger_msg_id is not None and (
        cur_trigger_msg_id is None or clean_trigger_msg_id > cur_trigger_msg_id
    )

    if analysis.undressed:
        if _is_outfit_undressed(current_outfit):
            if not has_newer_trigger_msg:
                return None
            # T52: Already undressed, but this newer turn hit the same signal — atomically
            # refresh trigger_message_id while preserving current outfit/state_note/lock so
            # subsequent dressing binds and stamps dressed_for_message_id for this turn.
            signal_kind = "undressed"
            new_state_note = str(current_outfit.get("state_note") or "")
            is_trigger_refresh = True
        else:
            signal_kind = "undressed"
            if "浴巾" in reply_text:
                new_state_note = "仅裹浴巾"
            elif "内衣" in reply_text:
                new_state_note = "仅穿内衣"
            else:
                new_state_note = "未正常着衣"
    elif analysis.disheveled:
        if _is_outfit_undressed(current_outfit) or _is_outfit_disheveled(current_outfit):
            if not has_newer_trigger_msg:
                return None
            # T52: Already disheveled/undressed, refresh trigger_message_id for the new turn
            # without downgrading an undressed state or altering state_note/garment/lock.
            signal_kind = "disheveled"
            new_state_note = str(current_outfit.get("state_note") or "")
            is_trigger_refresh = True
        else:
            signal_kind = "disheveled"
            new_state_note = "衣物湿透" if analysis.wet_only else "衣衫不整"
    elif analysis.explicitly_resolved:
        current_dirty_domains = _outfit_active_domains(current_outfit)
        has_custom_note = bool(str(current_outfit.get("state_note") or "").strip())
        if current_dirty_domains:
            # Object-domain isolation (P1-07B): only clear when ALL active dirty domains
            # are resolved by reply_text (e.g., tidying hem MUST NOT clear unbuttoned buttons!).
            remaining_dirty = current_dirty_domains - analysis.resolved_domains
            if remaining_dirty:
                return None
        elif has_custom_note:
            # For unrecognized custom state_note, require explicit whole-garment resolution.
            if "general" not in analysis.resolved_domains:
                return None
        else:
            return None

        signal_kind = "resolved"
        new_state_note = ""
        if _text_has_disheveled_cue(sanitized_desc, include_state_only=False) or _text_has_undressed_cue(sanitized_desc):
            sanitized_desc = _strip_disheveled_clauses(sanitized_desc) or "整洁得体的日常常服"
        if _text_has_disheveled_cue(sanitized_name, include_state_only=False) or _text_has_undressed_cue(sanitized_name):
            sanitized_name = _strip_disheveled_clauses(sanitized_name) or "日常常服"
        vtags_sanitized = False
        if _text_has_disheveled_cue(sanitized_vtags, include_state_only=False) or _text_has_undressed_cue(sanitized_vtags):
            sanitized_vtags = _strip_disheveled_visual_tags(sanitized_vtags)
            vtags_sanitized = True

    if new_state_note is None:
        return None

    existing_item = None
    if cur_wid:
        existing_item = await get_wardrobe_item(db, cur_wid, character_id=character_id)
        if existing_item is None:
            cur_wid = None

    clear_vtags = False
    if is_trigger_refresh:
        clear_vtags = not sanitized_vtags.strip()
    elif signal_kind == "resolved":
        item_dirty_vtags = bool(
            existing_item is not None
            and str(existing_item.get("visual_tags") or "").strip()
            and (
                _text_has_disheveled_cue(str(existing_item.get("visual_tags") or ""), include_state_only=False)
                or _text_has_undressed_cue(str(existing_item.get("visual_tags") or ""))
            )
        )
        clear_vtags = (not sanitized_vtags.strip()) and (vtags_sanitized or item_dirty_vtags)

    wear_res = await wear_outfit_if_unchanged(
        db,
        character_id,
        expected_updated_at=snap_updated_at,
        expected_fingerprint=snap_fp,
        expected_world_id=expected_world_id,
        increment_wear_count=False,
        clear_visual_tags=clear_vtags,
        forbid_override_if_locked=False,
        skip_if_dressed_for_message=True,
        preserve_free_layers=True,
        wardrobe_item_id=cur_wid,
        name=sanitized_name or "日常常服",
        description=sanitized_desc or sanitized_name or "整洁得体的日常常服",
        category=cur_cat,
        visual_tags=sanitized_vtags,
        accessories_text=cur_acc,
        state_note=new_state_note,
        image_asset_id=current_outfit.get("image_asset_id"),
        image_etag=current_outfit.get("image_etag"),
        image_style=str(current_outfit.get("image_style") or ""),
        source="chat_change",
        locked_by_user=cur_locked,
        trigger_message_id=clean_trigger_msg_id,
    )
    if str(wear_res.get("status") or "") != "applied":
        logger.info(
            "apply_chat_reply_outfit_signal skipped (no write): char=%s signal=%s status=%s",
            character_id,
            signal_kind,
            wear_res.get("status"),
        )
        return None

    cur_outfit, _log = _unpack_wear_result(wear_res)
    event_payload: dict[str, Any] = {
        "character_id": character_id,
        "current_outfit": cur_outfit,
        "source": "chat_change",
        "signal": signal_kind,
    }
    if ws_hub is not None:
        await _broadcast_ws(ws_hub, "outfit.updated", {**event_payload, "data": dict(event_payload)})

    logger.info(
        "apply_chat_reply_outfit_signal applied: char=%s signal=%s",
        character_id,
        signal_kind,
    )
    return event_payload
