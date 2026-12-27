"""User-requested promise/reminder persistence and 0ms heuristic extraction.

Stores bounded ``UserPromise`` records atomically inside ``system_config``
under :data:`USER_PROMISES_CONFIG_KEY` (zero DB migration) and provides:

1. Zero-ms cue classifiers (:func:`has_user_promise_notify_cue`,
   :func:`has_user_promise_cancel_cue`, :func:`has_user_promise_reschedule_cue`)
   with systemic negation, meta-negation, cross-clause reported-speech,
   third-person subject/proper-name, word-boundary, and nickname exclusions.
2. Fallback extraction from ``schedule_revisor`` applied slot revisions
   (:func:`extract_fallback_promises_from_revisions`) with 60-minute
   cross-hour / cross-day rollover, strict user-target & self-agent matching,
   and activity-chain-aware same-room continuation / merging.
3. Atomic, per-``Database`` locked CRUD + expiry helpers and in-transaction
   ``*_in_conn`` primitives (lock-free inside caller-held ``write_transaction``)
   with strict target CAS for ``replaces_promise_id``, opt-in topic reschedule
   superseding, corrupt-JSON recovery, and strict allowlist error-code
   sanitization.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
import weakref
from collections.abc import Iterable
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from app.db.database import Database

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public contract constants
# ---------------------------------------------------------------------------

USER_PROMISES_CONFIG_KEY = "user_promises_v1"
MAX_STORED_PROMISES = 100
MAX_PENDING_PER_CHAR = 10
PROMISE_EXPIRE_GRACE_MINUTES = 120
PROMISE_RETRY_COOLDOWN_MINUTES = 3
PROMISE_MAX_ATTEMPTS = 3
PROMISE_SUPERSEDE_WINDOW_MINUTES = 15

VALID_PROMISE_STATUSES: frozenset[str] = frozenset(
    {
        "pending",
        "delivered",
        "cancelled_by_user",
        "cancelled_same_room",
        "cancelled_recalled",
        "superseded",
        "expired",
        "failed",
    }
)

# Internal policy constants
_NORMALIZE_PAST_GRACE_SECONDS = 120
_FALLBACK_PAST_GRACE_SECONDS = 60
_MAX_FUTURE_HOURS = 72
_MAX_PURPOSE_CHARS = 120
_MAX_ERROR_CODE_CHARS = 80
_SAFE_OPAQUE_PROMISE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,48}$")
_TERMINAL_RETENTION_HOURS = 48

_REPLACES_ID_KEYS: tuple[str, ...] = (
    "replaces_promise_id",
    "replace_promise_id",
    "supersedes_promise_id",
    "target_promise_id",
)

# Strict allowlist for sanitized error codes persisted to `last_error` / logs.
_TRUSTED_ERROR_CODES: frozenset[str] = frozenset(
    {
        "unknown_error",
        "error",
        "timeout",
        "upstream_429",
        "upstream_error",
        "upstream_timeout",
        "network_error",
        "parse_error",
        "empty_draft",
        "empty_or_invalid_draft",
        "draft_empty",
        "draft_skipped",
        "draft_error",
        "draft_failed",
        "runner_error",
        "exception",
        "invalid_trigger_at_utc",
        "precheck_rejected",
        "evaluate_rejected",
        "stage9_rejected",
        "global_switch",
        "character_switch",
        "character_disabled",
        "user_rest_silence",
        "character_busy",
        "character_asleep",
        "character_drowsy",
        "character_in_transit",
        "same_room_as_user",
        "character_in_same_room",
        "dedupe",
        "duplicate_dedupe_key",
        "promise_inactive",
        "promise_recalled",
        "user_message_arrived",
        "cancelled_by_user_message",
        "task_cancelled",
        "stale_pending_reclaimed",
        "quiet_hours",
        "recent_chat_cooldown",
        "judged_drop_cooldown",
        "daily_quota",
        "unanswered_circuit_breaker",
        "backoff_pacing",
        "persona_judge",
        "persona_judge_drop",
        "decision_persona_judge_drop",
        "decision_fail_closed",
        "decision_fail_closed_parse",
        "fail_closed_parse",
        "fail_closed_error",
        "fail_closed_timeout",
        "fail_closed_upstream",
        "fail_closed_score",
        "fail_closed_empty",
        "pre_judge",
        "pre_judge_self_claim",
        "pre_judge_remote_location",
        "unverified_claim_rule",
        "remote_location_rule",
        "unverified_self_claim",
        "remote_location_mismatch",
        "skipped",
        "blocked",
        "deferred",
        "failed",
        "no_delivery_receipt",
        "missing_delivery_receipt",
        "non_atomic_append",
        "atomic_commit_unsupported",
        "pre_commit_error",
        "pre_commit_check_failed",
        "pre_commit_check_invalid",
        "llm_client_unavailable",
    }
)

_TRUSTED_EXCEPTION_NAMES: frozenset[str] = frozenset(
    {
        "Exception",
        "RuntimeError",
        "ValueError",
        "TypeError",
        "KeyError",
        "LookupError",
        "TimeoutError",
        "CancelledError",
        "ConnectionError",
        "OSError",
        "IOError",
        "AssertionError",
        "AttributeError",
        "JSONDecodeError",
        "AppError",
        "HTTPError",
        "HTTPStatusError",
        "RequestError",
        "ConnectError",
        "ReadTimeout",
        "WriteTimeout",
        "ConnectTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
        "OperationalError",
        "DatabaseError",
        "IntegrityError",
    }
)

_TRUSTED_ERROR_PREFIXES: frozenset[str] = frozenset(
    {
        "draft_failed",
        "draft_error",
        "runner_error",
        "exception",
        "gate",
        "pre_judge",
        "persona_judge",
        "precheck",
        "evaluate",
        "stage9",
        "upstream",
        "http",
        "utility_default",
        "backstage",
        "chat_main",
        "decision_default",
        "schedule_revisor",
    }
)

_TRUSTED_HTTP_CODE_RE = re.compile(r"^http[_:/](?:4\d{2}|5\d{2})$")

__all__ = [
    "USER_PROMISES_CONFIG_KEY",
    "MAX_STORED_PROMISES",
    "MAX_PENDING_PER_CHAR",
    "PROMISE_EXPIRE_GRACE_MINUTES",
    "PROMISE_RETRY_COOLDOWN_MINUTES",
    "PROMISE_MAX_ATTEMPTS",
    "PROMISE_SUPERSEDE_WINDOW_MINUTES",
    "VALID_PROMISE_STATUSES",
    "sanitize_promise_error_code",
    "has_user_promise_notify_cue",
    "has_user_promise_cancel_cue",
    "has_user_promise_reschedule_cue",
    "extract_fallback_promises_from_revisions",
    "normalize_promise_item",
    "get_user_promise",
    "read_user_promises_in_conn",
    "get_user_promise_in_conn",
    "mark_user_promise_delivered_in_conn",
    "cancel_user_promise_in_conn",
    "upsert_user_promises",
    "list_due_user_promises",
    "list_pending_user_promises",
    "update_user_promise_status",
    "expire_stale_user_promises",
    "cancel_pending_user_promises_for_character",
]

# Per-Database serialization lock for standalone CRUD helpers.
# IMPORTANT: `*_in_conn` functions MUST NEVER acquire `_DB_LOCKS` because their
# callers already hold `db.write_transaction()` (`db._write_lock`), preserving a
# strictly acyclic lock order (`_DB_LOCKS -> db._write_lock`).
_DB_LOCKS: weakref.WeakKeyDictionary[Database, asyncio.Lock] = weakref.WeakKeyDictionary()

# ---------------------------------------------------------------------------
# Time, formatting & strict allowlist error-code sanitization
# ---------------------------------------------------------------------------

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
_WHITESPACE_RE = re.compile(r"\s+")


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc_iso(dt: datetime) -> str:
    return _ensure_utc(dt).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_utc_iso(raw: Any) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _clean_single_line(text: Any, *, max_chars: int | None = None) -> str:
    if text is None:
        return ""
    cleaned = _WHITESPACE_RE.sub(" ", str(text)).strip()
    if max_chars is not None and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_strict_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _extract_replaces_promise_id(raw: dict[str, Any]) -> str | None:
    for key in _REPLACES_ID_KEYS:
        val = raw.get(key)
        if isinstance(val, str):
            cleaned = val.strip()
            if not cleaned:
                continue
            if _SAFE_OPAQUE_PROMISE_ID_RE.match(cleaned):
                return cleaned
            logger.debug("Ignoring malformed replaces_promise_id value (key=%s)", key)
            return None
    return None


def _is_trusted_atomic_code(token: str) -> bool:
    return (
        token in _TRUSTED_ERROR_CODES
        or token in _TRUSTED_EXCEPTION_NAMES
        or bool(_TRUSTED_HTTP_CODE_RE.match(token))
    )


def _is_trusted_colon_code(token: str) -> bool:
    if _is_trusted_atomic_code(token):
        return True
    parts = token.split(":")
    if len(parts) < 2 or len(parts) > 3:
        return False
    # All leading parts must be trusted prefixes; final part must be a trusted code/exception.
    for prefix in parts[:-1]:
        if prefix not in _TRUSTED_ERROR_PREFIXES:
            return False
    return _is_trusted_atomic_code(parts[-1])


def _validate_trusted_error_code(candidate: str) -> str | None:
    cleaned = candidate.strip().rstrip(":")
    if not cleaned or len(cleaned) > _MAX_ERROR_CODE_CHARS:
        return None
    if _is_trusted_colon_code(cleaned):
        return cleaned

    # Allow multi-route draft error summaries such as:
    # "utility_default:TimeoutError/backstage:empty_or_invalid_draft" or
    # "draft_failed:utility_default:TimeoutError/backstage:empty_or_invalid_draft".
    if "/" in cleaned:
        outer_prefix = ""
        body = cleaned
        if ":" in cleaned:
            first_colon = cleaned.index(":")
            first_slash = cleaned.index("/")
            if first_colon < first_slash:
                cand_prefix = cleaned[:first_colon]
                if cand_prefix in _TRUSTED_ERROR_PREFIXES:
                    outer_prefix = f"{cand_prefix}:"
                    body = cleaned[first_colon + 1 :]
        segments = body.split("/")
        if 1 <= len(segments) <= 4 and all(_is_trusted_colon_code(seg) for seg in segments):
            assembled = outer_prefix + "/".join(segments)
            if len(assembled) <= _MAX_ERROR_CODE_CHARS:
                return assembled
    return None


def sanitize_promise_error_code(raw: str | None, fallback: str = "unknown_error") -> str:
    """Validate and normalize an error code against a strict trusted allowlist (<= 80 chars).

    Accepts ONLY known fixed error codes, standard exception class names, and
    ``<trusted_prefix>:<trusted_code_or_exception>`` combinations (including ``/``-joined
    draft route error summaries). Any arbitrary free-form ASCII or non-ASCII text (such as
    ``"CallDrLee-5551234 confidential"``) is strictly rejected and mapped to ``fallback``.
    """
    safe_fallback = _validate_trusted_error_code(str(fallback or "")) or "unknown_error"
    if raw is None:
        return safe_fallback
    text = str(raw).strip()
    if not text:
        return safe_fallback

    # 1. Exact trusted code (no prose/whitespace).
    exact = _validate_trusted_error_code(text)
    if exact is not None:
        return exact

    # 2. If raw looks like "<trusted_code>: <free-form exception message>", accept ONLY
    #    the leading token when it strictly matches the trusted allowlist.
    lead_token = text.split()[0].rstrip(":,;.")
    lead_valid = _validate_trusted_error_code(lead_token)
    if lead_valid is not None:
        return lead_valid

    return safe_fallback


def _get_db_lock(db: Database) -> asyncio.Lock:
    lock = _DB_LOCKS.get(db)
    if lock is None:
        lock = asyncio.Lock()
        _DB_LOCKS[db] = lock
    return lock


# ---------------------------------------------------------------------------
# Topic extraction & comparison (shared by supersede & contiguous slot merge)
# ---------------------------------------------------------------------------

_TOPIC_BOILERPLATE_RE = re.compile(
    r"(?:"
    r"\d{1,2}\s*[:：]\s*\d{2}"
    r"|(?:\d+|[一二两三四五六七八九十半]+)\s*(?:点半|点钟|点|分钟后?|刻钟后?|小时后?|个小时后?)"
    r"|今天|今晚|今夜|明天|明早|明晚|后天|早上|上午|中午|下午|傍晚|晚上|夜里|凌晨"
    r"|稍后|待会儿?|等会儿?|一会儿?|回头|到时候|准点|准时|推迟到?|延后到?|改到|改成|改为|换到|换成|提前到?|提前|早点|晚点|迟点"
    r"|完成|准备|开始|继续|烹制|做好了?|煮好了?|弄好了?|搞好了?|烧好了?|热好了?|洗好了?|写好了?|画好了?"
    r"|参加|参与|出席|服用|按时|及时"
    r"|发(?:个|条)?(?:消息|信息|微信|QQ|私信)|主动|记得|别忘了?|不要忘了?|再|然后|并且?|顺便|一下|一声"
    r"|(?:叫|喊|提醒|通知|告诉|联系|私聊)(?:用户|对方|主人|我)"
    r"|提醒|通知|告诉"
    r"|用户|对方|主人|下来|下楼|上楼|下去|上去|过来|过去|前面|之前|之后|以后|前|后"
    r")"
)

_TOPIC_PUNCT_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")
_TOPIC_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_TOPIC_NUMBER_RE = re.compile(r"\d+")

_SPECIFIC_MEAL_DOMAINS: frozenset[str] = frozenset({"breakfast", "lunch", "dinner", "supper"})
_COOKING_DOMAINS: frozenset[str] = frozenset({"breakfast", "lunch", "dinner", "supper", "meal_generic", "soup"})
_COOKING_FINISHING_CONTINUATION_RE = re.compile(
    r"(?:收汁|装盘|摆盘|盛饭|盛汤|出锅|端菜|端上桌|炒菜|翻炒|炖煮|慢炖|焖煮|焖饭|煮熟|煎炒|烤熟|熬汤|继续做|继续煮|继续炖|继续烤)"
)
_EXPLICIT_CONTINUATION_CUE_RE = re.compile(r"(?:继续|收尾|最后一步)")

_TOPIC_DOMAIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("breakfast", re.compile(r"(?:早饭|早餐|早点)")),
    ("lunch", re.compile(r"(?:午饭|午餐|中饭)")),
    ("dinner", re.compile(r"(?:晚饭|晚餐)")),
    ("supper", re.compile(r"(?:宵夜|夜宵)")),
    ("meal_generic", re.compile(r"(?:吃饭|开饭|用饭|做饭|煮饭|摆饭|上菜|干饭)")),
    ("soup", re.compile(r"(?:喝汤|炖汤|煲汤|汤好|鸡汤|排骨汤|蔬菜汤|汤)")),
    ("medicine", re.compile(r"(?:吃药|服药|喝药|药)")),
    ("water", re.compile(r"(?:喝水|温水|补水|喝茶|泡茶|茶)")),
    ("meeting", re.compile(r"(?:开会|会议|例会|早会|周会|站会|复盘)")),
    ("wakeup", re.compile(r"(?:起床|叫醒|喊醒|醒来|午睡醒|起早)")),
    ("sleep", re.compile(r"(?:睡觉|早睡|去睡|休息|午休|午睡)")),
    ("package", re.compile(r"(?:快递|包裹|驿站)")),
    ("delivery", re.compile(r"(?:外卖)")),
    ("stove", re.compile(r"(?:关火|熄火|关煤气|关灶|蒸锅|电饭煲)")),
    ("laundry", re.compile(r"(?:收衣服|晾衣服|洗衣服|洗衣机|烘干)")),
    ("bath", re.compile(r"(?:洗澡|泡澡|冲澡|洗漱)")),
    ("watch", re.compile(r"(?:看剧|看电视|看电影|追剧|直播|球赛)")),
    ("game", re.compile(r"(?:打游戏|开黑|上线|副本|排位)")),
    ("study", re.compile(r"(?:上课|下课|自习|作业|学习|背单词|考试|复习)")),
    ("commute", re.compile(r"(?:出门|出发|上班|下班|赶车|登机|值机)")),
)
_DOMAIN_PATTERN_MAP: dict[str, re.Pattern[str]] = dict(_TOPIC_DOMAIN_PATTERNS)


def _extract_topic_signature(text: str) -> tuple[frozenset[str], str, frozenset[str], frozenset[str]]:
    """Extract `(domains, compact_cjk, cjk_bigrams, ascii_tokens)` from promise/slot text."""
    raw = str(text or "").strip()
    if not raw:
        return frozenset(), "", frozenset(), frozenset()

    domains = frozenset(name for name, pat in _TOPIC_DOMAIN_PATTERNS if pat.search(raw))
    stripped = _TOPIC_BOILERPLATE_RE.sub(" ", raw)
    stripped = re.sub(r"[的了呢啊呀哦哈吧嘛着过把给跟和与就都也很太]", " ", stripped)
    core = _TOPIC_PUNCT_RE.sub(" ", stripped).strip().lower()
    compact_cjk = "".join(ch for ch in core if "\u4e00" <= ch <= "\u9fff")
    if len(compact_cjk) >= 2:
        cjk_bigrams = frozenset(compact_cjk[i : i + 2] for i in range(len(compact_cjk) - 1))
    elif len(compact_cjk) == 1:
        cjk_bigrams = frozenset({compact_cjk})
    else:
        cjk_bigrams = frozenset()

    ascii_tokens = frozenset(_TOPIC_ASCII_TOKEN_RE.findall(core))
    return domains, compact_cjk, cjk_bigrams, ascii_tokens


def _extract_domain_qualifier(compact_cjk: str, domains: frozenset[str]) -> str:
    """Strip matched domain headwords to isolate distinguishing modifiers (e.g. '项目组' vs '家长')."""
    rem = compact_cjk
    for dom in domains:
        pat = _DOMAIN_PATTERN_MAP.get(dom)
        if pat is not None:
            rem = pat.sub("", rem)
    return rem.strip()


def _strip_common_affixes(a: str, b: str) -> tuple[str, str]:
    prefix_len = 0
    max_pref = min(len(a), len(b))
    while prefix_len < max_pref and a[prefix_len] == b[prefix_len]:
        prefix_len += 1
    a_rem = a[prefix_len:]
    b_rem = b[prefix_len:]

    suffix_len = 0
    max_suf = min(len(a_rem), len(b_rem))
    while suffix_len < max_suf and a_rem[len(a_rem) - 1 - suffix_len] == b_rem[len(b_rem) - 1 - suffix_len]:
        suffix_len += 1
    if suffix_len > 0:
        a_rem = a_rem[:-suffix_len]
        b_rem = b_rem[:-suffix_len]
    return a_rem, b_rem


def _qualifiers_conflict(ex_qual: str, in_qual: str) -> bool:
    """Return True when both sides carry distinct distinguishing modifiers after affix stripping."""
    if not ex_qual or not in_qual:
        return False
    if ex_qual == in_qual or ex_qual in in_qual or in_qual in ex_qual:
        return False

    ex_diff, in_diff = _strip_common_affixes(ex_qual, in_qual)
    if not ex_diff or not in_diff:
        return False

    if len(ex_diff) >= 2 and len(in_diff) >= 2:
        ex_bg = {ex_diff[i : i + 2] for i in range(len(ex_diff) - 1)}
        in_bg = {in_diff[i : i + 2] for i in range(len(in_diff) - 1)}
        if ex_bg & in_bg:
            return False
    shared_chars = set(ex_diff) & set(in_diff)
    min_len = min(len(set(ex_diff)), len(set(in_diff)))
    return (len(shared_chars) / max(1, min_len)) < 0.5


def _are_promises_same_topic(
    existing: dict[str, Any],
    incoming: dict[str, Any],
    *,
    strict: bool = False,
) -> bool:
    """Return True when two promises/slots refer to the same reminder topic.

    Rejects conflicting numeric/indexed identifiers (``#0`` vs ``#1``), conflicting
    specific meals (breakfast vs dinner), disjoint domains, and conflicting noun-phrase
    qualifiers within the same domain (``项目组会议`` vs ``家长会议``, ``降压药`` vs ``感冒药``).
    """
    ex_domains, ex_cjk, ex_bigrams, ex_ascii = _extract_topic_signature(str(existing.get("purpose") or ""))
    in_domains, in_cjk, in_bigrams, in_ascii = _extract_topic_signature(str(incoming.get("purpose") or ""))

    ex_nums = frozenset(tok for tok in ex_ascii if _TOPIC_NUMBER_RE.search(tok))
    in_nums = frozenset(tok for tok in in_ascii if _TOPIC_NUMBER_RE.search(tok))
    if ex_nums and in_nums and ex_nums != in_nums:
        return False

    ex_meals = ex_domains & _SPECIFIC_MEAL_DOMAINS
    in_meals = in_domains & _SPECIFIC_MEAL_DOMAINS
    if ex_meals and in_meals and not (ex_meals & in_meals):
        return False

    shared_domains = ex_domains & in_domains
    if shared_domains:
        ex_qual = _extract_domain_qualifier(ex_cjk, ex_domains)
        in_qual = _extract_domain_qualifier(in_cjk, in_domains)
        if _qualifiers_conflict(ex_qual, in_qual):
            return False
        return True

    if (
        ("meal_generic" in ex_domains and bool(in_meals))
        or ("meal_generic" in in_domains and bool(ex_meals))
    ):
        ex_qual = _extract_domain_qualifier(ex_cjk, ex_domains)
        in_qual = _extract_domain_qualifier(in_cjk, in_domains)
        if _qualifiers_conflict(ex_qual, in_qual):
            return False
        return True

    if ex_domains and in_domains and not shared_domains:
        return False

    if not ex_cjk and not in_cjk and not ex_ascii and not in_ascii:
        return not strict

    if ex_cjk and in_cjk:
        if ex_cjk == in_cjk:
            return True
        if len(ex_cjk) >= 2 and len(in_cjk) >= 2 and (ex_cjk in in_cjk or in_cjk in ex_cjk):
            return True
        if ex_bigrams and in_bigrams:
            union = ex_bigrams | in_bigrams
            jaccard = len(ex_bigrams & in_bigrams) / len(union)
            if jaccard >= (0.5 if strict else 0.34):
                return True

    if ex_ascii and in_ascii:
        union_a = ex_ascii | in_ascii
        if len(ex_ascii & in_ascii) / len(union_a) >= 0.5:
            return True

    return False


def _is_same_activity_continuation(prev_slot: dict[str, Any], next_slot: dict[str, Any]) -> bool:
    """Return True only when ``next_slot`` continues the same activity chain as ``prev_slot``."""
    prev_text = str(prev_slot.get("topic_text") or "")
    next_text = str(next_slot.get("topic_text") or "")

    if _are_promises_same_topic({"purpose": prev_text}, {"purpose": next_text}, strict=False):
        return True

    if next_slot.get("matched"):
        return False

    prev_domains, _, _, _ = _extract_topic_signature(prev_text)
    next_domains, _, _, _ = _extract_topic_signature(next_text)

    # If next_slot clearly belongs to a recognized different domain (e.g. "开会" after "做晚饭"),
    # never extend across it.
    if next_domains and prev_domains and not (prev_domains & next_domains):
        return False

    if (prev_domains & _COOKING_DOMAINS) and _COOKING_FINISHING_CONTINUATION_RE.search(next_text):
        return True

    if _EXPLICIT_CONTINUATION_CUE_RE.search(next_text) and not (next_domains - prev_domains):
        return True

    return False


# ---------------------------------------------------------------------------
# 0ms Heuristics: notify / cancel / reschedule cue detection
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(r"[。！!？?；;\n]+")
# Never split inside HH:MM timestamps (e.g. "周明远 18:30 提醒用户吃药", "小王18:30会提醒我").
_NON_TIME_COLON = r"(?:(?<!\d)[:：]|[:：](?!\d))"
_SOFT_CLAUSE_SPLIT_RE = re.compile(rf"(?:[，,]|{_NON_TIME_COLON})+")
_CLAUSE_SPLIT_RE = re.compile(rf"(?:[，,。！!？?；;\n]|{_NON_TIME_COLON})+")

# Negative lookahead after "我" so "通知我妈" / "提醒我爸" / "叫我们" / "叫我妈" never mis-segment.
_ME_BOUNDARY = (
    r"我(?!(?:妈|爸|哥|姐|弟|妹|们|朋友|同事|室友|舍友|老板|领导|老师|对象|老婆|老公|家人|家|儿子|女儿|爷|奶|叔|姨))"
)
_NON_USER_RECIPIENT_AHEAD = (
    r"(?:他|她|它|别人|大家|同事|室友|舍友|朋友|老板|领导|老师|医生|客户|客服"
    r"|我(?:妈|爸|哥|姐|弟|妹|们|朋友|同事|室友|舍友|老板|领导|老师|对象|老婆|老公|家人|儿子|女儿))"
)

# Double-negative positive reminders ("别忘了叫我", "不要忘记提醒我", "不会忘了喊我吧").
_DOUBLE_NEG_REMEMBER_PREFIX_RE = re.compile(
    r"(?:别|不要|千万别|可别|一定别|千万不要|不会|切莫)"
    r"[^，,。！!？?；;\n]{0,6}"
    r"(?:忘|忘了|忘记|漏|漏了|落|落了|错过)[了的呀啊呢\s]*$"
)

# Anti-cancel / meta-negation guard before cancel verbs:
# "别取消提醒", "不要取消之前的提醒", "我没有说不用提醒我了", "我没说过不用叫我".
_ANTI_CANCEL_PREFIX_RE = re.compile(
    r"(?:(?:千万)?别|不要|可别|不许|不能|切忌|勿"
    r"|没(?:有)?说过?|并未说过?|并没有说过?|才没(?:有)?说过?|哪有说过?|不是说过?|并非说过?|并不是|不是|并非)"
    r"(?:要|把|将|给)?(?:(?:刚才的?|之前的?|那个|这个|那条|这条|我的?|所有|全部)){0,2}$"
)

# Negation immediately preceding a notify verb inside the same clause
# (includes meta-negation speech bridges like "我没说让你提醒我吃药").
_NEGATION_PREFIX_RE = re.compile(
    r"(?:不用|不必|不需要|无需|用不着|没必要|没有必要|不要|别|先别|千万别|可别|切忌|勿|取消"
    r"|不许|不准|不得|不能|不该|不想|不愿|不打算|不会|没|没有|从未|压根没|根本没"
    r"|就不|就别|也别|也不用|都别|都不用|再也别|再也不用|(?<!要)不)"
    r"(?:说过?|讲过?|提过?|再|去|来|过来|过去|上楼|下楼|下来|上来|你|你们|让你|叫你|喊你|要你|老|总|一直|随便|主动"
    r"|帮我|替我|让我|给我|向我|朝我|对我"
    r"|发消息|发信息|发个消息|发条消息|发个信息|发条信息|发微信|发QQ|发私信|专门|特意|特地|顺便)*$"
)

# High-frequency Chinese surnames (Baijiaxing 408 surnames + modern simplified forms 肖/闫/覃)
# for third-person proper-name detection (e.g. "小王", "张三", "周明远", "陈晓东", "李老师").
_BAIJIAXING_SURNAMES = (
    "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳酆鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮卞齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍虞万支柯昝管卢莫经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉钮龚程嵇邢滑裴陆荣翁荀羊於惠甄曲家封芮羿储靳汲邴糜松井段富巫乌焦巴弓牧隗山谷车侯宓蓬全郗班仰秋仲伊宫宁仇栾暴甘钭厉戎祖武符刘景詹束龙叶幸司韶郜黎蓟薄印宿白怀蒲邰从鄂索咸籍赖卓蔺屠蒙池乔阴鬱胥能苍双闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍卻璩桑桂濮牛寿通边扈燕冀郏浦尚农温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘匡国文寇广禄阙东欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空曾毋沙乜养鞠须丰巢关蒯相查后荆红游竺权逯盖益桓公"
    "肖闫覃"
)
_COMMON_SURNAMES = "".join(dict.fromkeys(_BAIJIAXING_SURNAMES))
# Exclude pure clause-leading prepositions/pronouns/adverbs from bare 2-3 char full names
# and surname+title compounds so phrases like "和周明远..." / "和同事..." / "从厨房..." /
# "向用户..." / "别忘了..." / "那会儿..." / "都做好..." / "能够..." / "边做饭..." never collide,
# while still permitting explicit prefix forms ("小和", "老和").
_NON_FUNCTION_SURNAMES = "".join(c for c in _COMMON_SURNAMES if c not in "和从向别那都能边")

# Object prepositions & non-delegating transitive verbs: a person immediately after these
# is the recipient/companion/object, NOT the agent executing the notification.
_OBJECT_PREP_LOOKBEHIND = r"(?<![给跟和对向替帮同与陪见约送接带把])"

# Pure grammatical particles, pronouns, measure words and kitchen/action verbs that never
# appear inside a Chinese given name (prevents ordinary verb phrases starting with a
# Baijiaxing character like "汤炖好" / "水烧开" / "红烧肉" / "空了" from matching as names).
_NON_GIVEN_NAME_CHAR_CLASS = (
    r"[了着过的地得吗呢吧呀啊哦嘛啦哈把被给跟对向替帮从往在按"
    r"不没别勿未已将要就都也还又再很更最挺蛮是"
    r"我你您他她它咱谁啥什怎哪几这那每各个次趟回顿碗杯盘锅份"
    r"做弄搞完烧煮炖炒蒸烤煎炸煲热烫熟闷焖熬烩卤拌腌焯浇晾晒洗泡倒端吃喝睡醒扫擦拿取放锁关掉坏漏毕快后叫喊提]"
)
_GIVEN_NAME_CHAR = rf"(?!{_NON_GIVEN_NAME_CHAR_CLASS})[\u4e00-\u9fff]"
_GIVEN_NAME_CHAR_FULLMATCH_RE = re.compile(rf"^{_GIVEN_NAME_CHAR}$")
# Non-greedy `{1,2}?` prevents a 3-char full name match from swallowing the 1st char of a
# following preposition/verb/marker (e.g. "李明负责开会前" / "李明于开会前" / "李明按我说的开会前"),
# keeping the 3rd char inside `bridge` for fail-closed whitelist inspection.
_SURNAME_GIVEN_NAME = rf"[{_NON_FUNCTION_SURNAMES}](?:{_GIVEN_NAME_CHAR}){{1,2}}?"
_BARE_2CHAR_SURNAME_NAME_RE = re.compile(rf"^[{_NON_FUNCTION_SURNAMES}]{_GIVEN_NAME_CHAR}$")

# Comprehensive exclusion of non-person time, event, food, household, self-action, and
# discourse words that could otherwise match surname-based 2-3 char full names or 小/老 prefixes.
_PROPER_NAME_PREFIX_EXCLUSIONS = (
    r"(?!(?:"
    # Time, weekday, calendar & timing adverbs
    r"小时|分钟|钟点|钟头|钟表|时间|时候|时刻|时机|时分|时差"
    r"|今天|明天|明早|明晚|明午|明日|明晨|明后|后天|昨天|昨晚|刚才|刚刚"
    r"|上午|中午|下午|晚上|早上|凌晨|半夜|黄昏|黎明|稍后|待会|等会|随后|稍候|片刻|一会"
    r"|周一|周二|周三|周四|周五|周六|周日|周天|周末|周中|周初|周底|周期|周年|周围|周全"
    r"|白天|白班|夏天|夏日|夏季|秋天|秋季|平时|平常|常年|常常|常规|常见|常温"
    r"|马上|及时|准时|按时|临时|随时|定时|届时|目前|当前"
    # Meals, cooking, food, household & daily activities
    r"|晚饭|午饭|早饭|做饭|吃饭|开会|会议|起床|苏醒|下楼|上楼|出门|干活|干完|干净|干饭"
    r"|米饭|米粥|米线|米粉|米熟|米糊|白粥|白米|白开水|白茶|白糖|红烧|红茶|红豆|红枣|红薯|红糖|红酒"
    r"|牛肉|牛奶|牛排|牛腩|牛油|羊肉|羊排|羊汤|鱼汤|鱼肉|鱼片|鱼丸|鱼熟|姜汤|姜茶|高汤|花茶|花开|花谢|花盆|鸡汤|皮蛋|寿司|沙拉|松饼|云吞|华夫|蓝莓|胡萝卜|胡椒|凤梨|凤爪|咸菜|咸鱼|龙虾|龙井|桂花|桂圆|梅酒|焦糖"
    r"|汤圆|汤好|汤热|汤凉|汤温|汤冷|汤浓|汤炖|汤煮|汤做|汤烧|汤熬|汤煲|汤锅|汤面|汤汁"
    r"|水开|水沸|水热|水凉|水冷|水满|水烧|水煮|水果|水饺|水杯|水温|温水|温热|温奶|温好|温暖|温度|冷却|冷静|冷面|冷饮|冷饭|冷掉|冷了"
    r"|包子|包饺|包裹|包括|盛饭|盛汤|盛菜|盛好|盛出|盛满|关火|关门|关灯|关窗|关机|关闭|关掉|文火|武火"
    r"|房间|房门|房里|卫生|打扫|宿舍|沙发|沙漏|毛巾|毛衣|毛豆|毛病|钱包|石锅|石头|空调|空气|空间"
    r"|东西|东边|东南|东北|文件|文档|文章|文字|作业|项目|家务|家里|家常|家用|家中"
    r"|班车|班级|班会|公园|公司|公交|公寓|公共|公告|广场|广播|路上|路口|路线|江边|山上|山下|山药|车子|车站|车票|车到"
    r"|游戏|游泳|游玩|田园|田径|戴好|戴上|完成|成品|成熟|成功|成为|成长|成菜|席间|叶子|国内|国际|国庆"
    # Self-action, modals, planning, adverbs & discourse connectors
    r"|准备|记得|主动|安排|安顿|安心|安静|安全|安装|安慰|计划|计时|计算|方便|方法|方案|方向|方式"
    r"|应该|应当|应付|应对|必须|须知|须先|须在|尽量|一定|顺便|顺路|顺道|陆续|陆地|连续|连接|连忙"
    r"|单独|单子|简单|简短|简历|专门|特意|特地|郑重|严密|严格|严重|尤其|曾经|已经|即将|终于|终点|终止"
    r"|全部|全程|全面|全家|全身|全套|全屋|空闲|空了|余下|余温|余额|任何|任务|任意|程序|程度|何时|何事|何必|何况|于是|张罗"
    r"|如果|要是|不过|但是|而且|并且|因为|所以|然后|接着|虽然|尽管|只要|除非|否则|不然|另外|此外|同时|以及|或者|还是|甚至"
    r"|居然|居家|果然|幸好|幸亏|幸运|万一|万能|大概|可能|也许|许多|许可|莫忘|莫非|杜绝|强调|强烈|祝福|祝贺|纪念|纪录"
    r"|舒服|舒缓|舒适|利用|管理|管好|管道|养好|养生|丰盛|丰富|感谢|谢谢|乐意|乐观|乐园|步骤|步行|容易|易碎|越来|越早|越晚|双方|双向|双份"
    r"|关于|关心|关键|相关|相应|相互|相信|相约|经过|经常|经历|经验|解决|解冻|解释|查看|查完|查好|查到|查收|查询|查明|检查"
    r"|通知|通过|通风|通常|通话|提醒|告诉|谈完|谈好|谈话|谈妥|后来|后面|后续|后半|后果"
    r"|小心|小声|小睡|小歇|小会|小点|小事|小吃|小菜|小火|小东西|老实|老是|老早|老忘|老化|老地方|老样子|老毛病"
    r"|高温|高速|高烧|高糖|高压|高兴|高铁|金鱼|金钱|金色|金针|范围|雷雨|雷阵雨|费心|费用|花束|花园|花费|明确|明白|明显|平安|平衡|平台"
    r"))"
)

_THIRD_PERSON_NAMED_ACTOR = (
    rf"{_PROPER_NAME_PREFIX_EXCLUSIONS}"
    rf"(?:"
    rf"{_OBJECT_PREP_LOOKBEHIND}(?:小|老|阿)[{_COMMON_SURNAMES}]"
    rf"|{_OBJECT_PREP_LOOKBEHIND}[{_NON_FUNCTION_SURNAMES}](?:总|老师|经理|医生|大夫|主任|教授|老板|领导|哥|姐|弟|妹|叔|姨|伯|嫂|师傅|师父|阿姨|叔叔|同学|同事|先生|女士|小姐)"
    rf"|(?<![我你您他她给跟和对向替帮同与陪见约送接带把\u4e00-\u9fff]){_SURNAME_GIVEN_NAME}"
    rf"|(?<=[\s，,。；;、并由让请托刚点半]){_SURNAME_GIVEN_NAME}"
    rf"|(?<=(?:今天|明天|后天|昨天|昨晚|刚才|刚刚|上午|中午|下午|晚上|早上|明早|明晚|今晚|稍后|待会|等会|然后|并且)){_SURNAME_GIVEN_NAME}"
    rf")"
)

_THIRD_PARTY_ROLE_NOUNS = (
    r"我(?:妈|妈妈|爸|爸爸|老妈|老爸|哥|哥哥|姐|姐姐|弟|弟弟|妹|妹妹|老公|老婆|对象|男友|女友|男朋友|女朋友|家人|父母|朋友|同事|同学|室友|舍友|老板|领导|老师|医生)"
    r"|妈妈|爸爸|老妈|老爸|父母|家里人|家人|爷爷|奶奶|外公|外婆|叔叔|阿姨|舅舅|姑姑"
    r"|哥哥|姐姐|弟弟|妹妹|表哥|表姐|表弟|表妹|堂哥|堂姐|堂弟|堂妹|老公|老婆|对象|男友|女友|男朋友|女朋友"
    r"|老板|领导|上司|主管|经理|总监|老师|教授|导师|班主任|医生|大夫|护士|房东|物业|快递员|外卖员|司机|客服"
    r"|同事|同伴|同学|室友|舍友|朋友|闺蜜|哥们|兄弟|客户|甲方|助理|秘书|保姆|邻居|前台|管家"
    r"|群里|系统|闹钟|其他人|所有人|他们|她们|它们|别人|人家|有人|大家"
    r"|(?<![其吉维排利])他|她|(?<![其])它"
)

_THIRD_PARTY_ROLE_NOUN_FULLMATCH_RE = re.compile(rf"^(?:{_THIRD_PARTY_ROLE_NOUNS})$")

# Canonical third-party actor (role noun or Baijiaxing full name), never preceded by an object preposition.
_THIRD_PARTY_ACTOR_CORE = (
    rf"(?:{_OBJECT_PREP_LOOKBEHIND}(?:{_THIRD_PARTY_ROLE_NOUNS})"
    rf"|{_THIRD_PERSON_NAMED_ACTOR})"
)
_THIRD_PARTY_ACTOR_RE = re.compile(_THIRD_PARTY_ACTOR_CORE)

_THIRD_PERSON_ACTOR = rf"(?:让|叫|喊|请|托|拜托)?{_THIRD_PARTY_ACTOR_CORE}"

# Explicit third-party delegation ("由同事...", "交由助理自己...", "请我的助理...", "让我的助理...")
# and standalone re-delegation phrases ("我托人...", "我请个人...", "我找个人...", "我让别人...").
# Unbounded within the already-split single clause (linear O(N), zero Fail-Open on 25/50/600+ chars)
# and NEVER exempted via condition-boundary whitelists.
_THIRD_PARTY_DELEGATION_PREFIX_RE = re.compile(
    r"(?:(?<![自理经])由(?!此|于|来|衷|得)|交由|委托)(?:(?:我们|你们|咱们|我|你|您|他|她)的?)?[^，,。！!？?；;\n]+$"
)
_NON_PERSON_COMPOUND_SUFFIX = (
    r"(?!民|生|间|工|群|气|情|格|品|际|文|权|道|性|心|世|和|事|力|寿|体|造|均|次|数|影|声)"
)
_DELEGATION_PERSON_MODIFIER = (
    r"[^，,。！!？?；;\n去来到在从往向给跟和把被为吃喝睡洗看听写画买做煮炖炒开打发叫喊提通告联你您]{0,6}?"
)
_STANDALONE_DELEGATION_PHRASE_RE = re.compile(
    rf"(?:托|让|请(?!你|您)|叫|派|找|安排|委派){_DELEGATION_PERSON_MODIFIER}人{_NON_PERSON_COMPOUND_SUFFIX}[^，,。！!？?；;\n]*$"
)
_CAUSATIVE_ACTOR_PREFIX_RE = re.compile(
    r"(?:(?<![自理经])由(?!此|于|来|衷|得)|交由|委托|托|让|请|拜托)(?:(?:我们|你们|咱们|我|你|您|他|她)的?)?$"
)
_THIRD_PARTY_BRIDGE_RE = re.compile(r"^[^，,。！!？?；;\n]*$")

# Fail-Closed Whitelist Structure 2 (no subject switchback):
# ONLY an unmodified, pure third-party arrival / deadline / event bridge may exempt via fullmatch
# (e.g. "妈妈回来前", "老板来之前", "等快递员到了", "李明回来前", "周明远回来前").
# Any extra preposition, modal, commitment, or executor phrase fails fullmatch fail-closed!
_PURE_EVENT_BRIDGE_RE = re.compile(
    r"^(?:刚|快|快要)?(?:"
    r"回来|回家|到达|离开|出发|出门|下班|下课|放学|睡着|醒来|做完饭|做好饭|吃完饭|开完会|散会|来|到|走|醒"
    r")(?:了(?:之?后|以后)?|之?后|以后|之?前|以前|的时候|(?<!到)时)$"
)
_PURE_WAIT_EVENT_BRIDGE_RE = re.compile(
    r"^(?:刚|快|快要)?(?:"
    r"到了|来了|回来|回家|到达|离开|下班|下课|放学|醒来|醒了|做完饭|做好饭|吃完饭|开完会|散会"
    r")(?:了(?:之?后|以后)?|之?后|以后)?$"
)
# Unambiguous personal arrival/completion events allowed after an ambiguous 3rd name char
# like "于"/"照" (e.g. "陈思于回来前", "李清照回来前"), explicitly excluding "开会前"/"睡觉前".
# Single-char modals/auxiliaries ("须/需/应/必/得/该/可/能/肯/敢/愿/拟/欲/当/会/要/将") NEVER exempt!
_AMBIGUOUS_THIRD_NAME_CHARS = frozenset(
    {
        "于", "在", "按", "照", "会", "要", "将",
        "须", "需", "应", "必", "得", "该", "可", "能", "肯", "敢", "愿", "拟", "欲", "当",
    }
)
_AMBIGUOUS_PREPOSITION_NAME_CHARS = frozenset({"于", "照"})
_PURE_PERSONAL_EVENT_BRIDGE_RE = re.compile(
    r"^(?:刚|快|快要)?(?:回来|回家|开完会|做好饭|做完饭|吃完饭)"
    r"(?:了(?:之?后|以后)?|之?后|以后|之?前|以前)$"
)

# Single source of truth for event stems shared by:
# - Whitelist Structure 1 (_CONDITION_CLAUSE_BOUNDARY_RE),
# - Future deadline timing cue (_TIMING_OR_COMPLETION_CUE_RE), and
# - Past-tense "之前" exclusion (_INTERROGATIVE_OR_PAST_PREFIX_RE).
_EVENT_CLAUSE_STEM_LIST: tuple[str, ...] = (
    "写完作业",
    "做好饭", "做完饭", "吃完饭", "开完会",
    "收拾好", "整理好", "打扫好", "准备好", "收拾完", "整理完", "打扫完",
    "回来", "回家", "到达", "离开", "出发", "出门", "下班", "下课", "放学",
    "开会", "开始", "结束", "入睡", "睡觉", "起床", "吃饭", "睡着", "醒来", "散会", "完成", "完事",
    "做好", "煮好", "弄好", "搞好", "写好", "画好", "洗好", "热好", "烧好", "炖好", "烤好",
    "做完", "煮完", "弄完", "搞完", "写完", "画完", "洗完", "开完", "吃完", "聊完", "忙完", "办完",
    "考完", "上完", "看完", "考试", "上楼", "下楼",
    "来", "到", "走", "回", "睡", "醒",
)
# Longest stems first for greedy matching inside _CONDITION_CLAUSE_BOUNDARY_RE.
_EVENT_CLAUSE_STEMS = "|".join(sorted(_EVENT_CLAUSE_STEM_LIST, key=len, reverse=True))


def _build_fixed_width_negative_lookbehinds(stems: Iterable[str]) -> str:
    """Group stems by character length so Python `re` gets valid fixed-width lookbehinds."""
    by_len: dict[int, list[str]] = {}
    for stem in stems:
        if stem:
            by_len.setdefault(len(stem), []).append(re.escape(stem))
    parts: list[str] = []
    for length in sorted(by_len):
        if length == 1:
            parts.append(f"(?<![{''.join(by_len[length])}])")
        else:
            parts.append(f"(?<!(?:{'|'.join(by_len[length])}))")
    return "".join(parts)


_BEFORE_EVENT_NEG_LOOKBEHINDS = _build_fixed_width_negative_lookbehinds(
    (*_EVENT_CLAUSE_STEM_LIST, "点", "分", "天", "午", "早", "晚")
)
_EVENT_BOUNDARY_SUFFIX = r"(?:了(?:之?后|以后|的时候|时)?|之?后|以后|之?前|以前|的时候|(?<!到)时)"
_CONDITION_CLAUSE_BOUNDARY_RE = re.compile(
    rf"(?:"
    rf"(?:{_EVENT_CLAUSE_STEMS}){_EVENT_BOUNDARY_SUFFIX}"
    rf"|(?:做好|煮好|弄好|搞好|写好|画好|洗好|热好|烧好|炖好|烤好|收拾好|整理好|打扫好|准备好"
    rf"|做完|煮完|弄完|搞完|写完|画完|洗完|开完|吃完|聊完|忙完|办完|收拾完|整理完|打扫完|考完|上完|看完|照顾完|照看完|照料完)"
    rf"[^，,。！!？?；;\n]{{0,4}}?(?:了(?:之?后|以后)?|之?后|以后)"
    rf"|(?<![说讲约定谈刚正只最])(?:好|完|熟|开|毕|热|凉)(?:了(?:之?后|以后)?|之?后|以后)"
    rf")"
)

# Residual clause after the last event boundary MUST strictly fullmatch a pure self-execution
# takeover (zero blacklists — "我托人/我让人/我请人/你托人/她自己/我妈/我找小王" all fail fullmatch!).
_SELF_TAIL_MODIFIER_ATOM = (
    r"再|就|才|会|一定|保证|记得|马上|立刻|赶紧|准时|准点|按时|顺便|主动|专门|特意|特地"
    r"|亲自|自己|直接|第一时间|去|来|过去|过来|下楼|上楼|下来|上来"
    r"|发(?:个|条)?(?:消息|信息|短信|微信|QQ|私信)|打电话|打个电话|\s"
)
_SELF_SWITCHBACK_FIRST_PERSON_RE = re.compile(
    rf"^(?:再|就|才)?我(?:{_SELF_TAIL_MODIFIER_ATOM})*$"
)
_SELF_SWITCHBACK_USER_TEXT_RE = re.compile(
    rf"^(?:再|就|才)?(?:我|你|您)(?:{_SELF_TAIL_MODIFIER_ATOM})*$"
)

_THIRD_PERSON_BRIDGE_UNIT = (
    r"(?:\d{1,2}|[一二两三四五六七八九十]+)\s*(?:点半|点钟|点|[:：]\d{2})"
    r"|(?:\d+|[一二两三四五六七八九十半]+)\s*(?:分钟|刻钟|小时|个小时|天)(?:后|之后|以后)?"
    r"|今天|明天|后天|昨天|昨晚|刚才|刚刚|刚|早上|明早|明晚|今晚|上午|中午|下午|傍晚|晚上|夜里|凌晨"
    r"|待会|待会儿|等会|等会儿|一会儿|回头|到时候|届时|稍后|准时|准点"
    r"|总是|老是|一直|又|也|都|已经|正|正在|在|还|非要|硬要|将会|将|要|会|可能|应该|准备|打算|帮忙?|负责"
    r"|打电话|拨打电话|来电|发微信|发消息|发信息|发短信|发QQ|发私信|联系|上门|过来|过去|亲自|直接|顺道|顺路"
    r"|顺便|专门|特意|特地|经常|常常|主动|再|就|来|去|说过?|讲过?"
    r"|\s"
)

_THIRD_PERSON_TIME_ADVERB_BRIDGE = rf"(?:{_THIRD_PERSON_BRIDGE_UNIT})*"

# Clause-level third-person reported speech ("他刚刚说做好饭会叫我", "张三说不用提醒我了")
# Explicitly requires NOT preceded by "跟/和/对/向/给" (so "我跟他说了你9点提醒我" is never misread)
# and requires NO addressee reset ("你"/"您") between the speech verb and the cue.
_THIRD_PERSON_REPORTED_SPEECH_PREFIX_RE = re.compile(
    rf"^(?:(?:今天|明天|昨天|昨晚|刚才|刚刚|刚)\s*)?"
    rf"(?:{_THIRD_PERSON_ACTOR}|(?!(?:我|你|您|咱|咱们|今天|明天|后天|昨天|昨晚|刚才|刚刚|刚|记得|别忘|不要|不用|先别|千万别|请问|麻烦|拜托))[\u4e00-\u9fff]{{2,3}})"
    rf"{_THIRD_PERSON_TIME_ADVERB_BRIDGE}"
    rf"(?:说过?|讲过?|发消息说|留言说|交代|吩咐|答应|承诺|表示)"
    rf"[^你您]{{0,24}}$"
)

# Standalone reporting intro clause before a comma/colon ("他说，不用提醒我了", "张三说，不用提醒我了").
_THIRD_PERSON_REPORTING_INTRO_CLAUSE_RE = re.compile(
    rf"^(?:(?:今天|明天|昨天|昨晚|刚才|刚刚|刚)\s*)?"
    rf"(?:{_THIRD_PERSON_ACTOR}|(?!(?:我|你|您|咱|咱们|今天|明天|后天|昨天|昨晚|刚才|刚刚|刚|记得|别忘|不要|不用|先别|千万别))[\u4e00-\u9fff]{{2,3}})"
    rf"(?:今天|昨天|昨晚|刚才|刚刚|刚|还|也|又|特意|专门|\s)*"
    rf"(?:说过?|讲过?|发消息说|留言说|交代|吩咐|来信说|告诉我|跟?我说)(?:了|道)?$"
)

# Dismissing a reminder/call affair ("提醒我的事算了", "叫我的事算了", "提醒的事算了").
_DISMISS_REMINDER_AFFAIR_SUFFIX_RE = re.compile(
    r"^(?:[^，,。！!？?；;\n]{0,8}?的?事(?:就算了|算了|作罢|取消|不用了)|就算了|算了|作罢)"
)

# Allowed suffixes for cancelling "叫我"/"喊我" (excludes nickname refusals like "别叫我宝宝"/"别叫我全名").
_CANCEL_CALL_ME_SUFFIX_RE = re.compile(
    r"^(?:"
    r"一声(?:[了啦呀啊哦呢吧哈~～\s]*$|就行|就好|下楼|上楼|下去|上去|下来|上来|吃饭|吃|喝|开饭|起床|起来)"
    r"|一下|下楼|上楼|下去|上去|下来|上来|过去|过来|出去|出来|进去|进来|回去|回来"
    r"|吃饭|吃早饭|吃午饭|吃晚饭|吃夜宵|吃宵夜|开饭|用饭|喝水|喝汤|喝茶|吃药"
    r"|吃(?!(?:货|瓜|醋|亏|惊|力|苦|香|紧))|喝(?!(?:倒彩|彩|醉))"
    r"|起床|起来|醒来|出门|出发|干活|开工|开会|上课|上班|看剧|看电视|看电影"
    r"|打游戏|开黑|上线|洗澡|睡觉|休息|拿快递|取外卖|收衣服|关火|走"
    r"|[了啦呀啊哦呢吧哈嘛呗~～\s]*$"
    r")"
)

_CANCEL_MSG_NOUN = r"(?:消息|信息|微信|QQ|私信)"

# Standalone explicit user cancellation of messaging/calling/reminders.
# Supports topic-bearing cancellation ("取消吃药的提醒", "取消开会提醒", "取消晚饭那个提醒"),
# affair dismissal ("提醒我的事算了", "叫我的事算了", "提醒的事算了"), and applies `_ME_BOUNDARY`
# to every "我" while rejecting non-user recipients ("不用发消息叫我妈了").
_EXPLICIT_USER_CANCEL_NOTIFY_RE = re.compile(
    rf"(?:"
    rf"(?:不用|不必|不需要|无需|用不着|没必要|没有必要|不要|别|先别|千万别|可别|就别|也不用|再也别|再也不用)"
    rf"(?:再|你|你们|帮我|替我|给我|让我|叫你|喊你|主动|专门|特意|特地|顺便|过来|过去|上楼|下楼|下来|上来|来|去|老|总|一直)*"
    rf"(?:发(?:个|条)?{_CANCEL_MSG_NOUN}(?:(?:叫|喊|提醒|通知|告诉|给){_ME_BOUNDARY}|(?!(?:叫|喊|提醒|通知|告诉|给){_NON_USER_RECIPIENT_AHEAD}))"
    rf"|提醒{_ME_BOUNDARY}|通知{_ME_BOUNDARY}|告诉{_ME_BOUNDARY}"
    rf"|叫醒{_ME_BOUNDARY}|喊醒{_ME_BOUNDARY}"
    rf"|联系{_ME_BOUNDARY}|私聊{_ME_BOUNDARY}"
    rf"|(?:跟我|给我)?说一声)"
    rf"|(?:没|没有)(?:说过?|讲过?)?(?:让你|叫你|喊你|要你)(?:再|主动|专门|特意|过来|过去|来|去)*"
    rf"(?:叫{_ME_BOUNDARY}|喊{_ME_BOUNDARY}|提醒{_ME_BOUNDARY}"
    rf"|通知{_ME_BOUNDARY}|告诉{_ME_BOUNDARY}|发(?:个|条)?{_CANCEL_MSG_NOUN}(?!(?:叫|喊|提醒|通知|告诉|给){_NON_USER_RECIPIENT_AHEAD}))"
    rf"|(?:不用|不必|不需要|无需|用不着|没必要|没有必要)(?:再|过来|过去|主动|专门|特意)*(?:叫|喊|提醒|通知)了"
    rf"|(?:别|不要|先别|千万别|可别)(?:再|过来|过去|主动|专门|特意)*(?:提醒|通知)了"
    rf"|取消(?!(?:{_NON_USER_RECIPIENT_AHEAD}的?))[^，,。！!？?；;\n]{{0,10}}?(?:提醒|约定|闹钟)"
    rf"|(?:提醒|约定)(?:都)?取消(?:吧|了|掉)?"
    rf"|(?:(?:提醒|叫|喊|通知)(?:{_ME_BOUNDARY})?[^，,。！!？?；;\n]{{0,6}}?的?事|提醒|约定)(?:就算了|算了|作罢)"
    rf")"
)

_EXPLICIT_USER_CANCEL_CALL_ME_RE = re.compile(
    rf"(?:不用|不必|不需要|无需|用不着|没必要|没有必要|不要|别|先别|千万别|可别|就别|也不用|再也别|再也不用)"
    rf"(?:再|你|你们|帮我|替我|给我|让我|叫你|喊你|主动|专门|特意|特地|顺便|过来|过去|上楼|下楼|下来|上来|来|去|老|总|一直)*"
    rf"(?:叫{_ME_BOUNDARY}|喊{_ME_BOUNDARY})"
)

# Completion / future timing / remember / messaging context cues.
_TIMING_OR_COMPLETION_CUE_RE = re.compile(
    r"(?:做好|煮好|弄好|搞好|准备好|烧好|炖好|热好|洗好|画好|写好|修好|收拾好|整理好|打扫好"
    r"|办好|买好|烤好|泡好|冲好|切好|配好|装好|打包好|做完|煮完|写完|画完|忙完|洗完|看完"
    r"|吃完|聊完|收拾完|整理完|打扫完|开完|上完|考完|练完|跑完|拍完|弄完|搞完|办完|完事"
    r"|结束|好了|到了|醒了|起了|起床了|回来了|到家|下班|下课|放学|出门|出发|开始|出锅|熟了"
    r"|开饭|上菜|有空|空了|方便了|有结果|结果出来|有消息|查到了|想好了|确定了|轮到|快到"
    r"|待会|待会儿|等会|等会儿|一会儿|一会|稍后|晚点|晚些|回头|到时候|到时|到点|准点|准时"
    r"|过会|过会儿|明天|后天|今晚|今夜|明早|明晚|明午|下午|晚上|中午|早上|上午|夜里|凌晨"
    r"|(?:\d+|[一二两三四五六七八九十半]+)\s*(?:点|分钟|刻钟|小时|个小时)"
    r"|半小时|一刻钟|记得|别忘|不要忘|别忘记|发消息|发信息|发个消息|发条消息|发微信|发QQ|私聊"
    rf"|之后|以后|完了|完后|好了就|到了就|醒了就|回来后"
    rf"|(?:{_EVENT_CLAUSE_STEMS}|[点分天午早晚])之?前)"
)

# Polite modal request prefixes (e.g. "能叫我吗", "可以提醒我吗", "帮我叫一下").
_MODAL_REQUEST_PREFIX_RE = re.compile(
    r"(?:能|能够|可以|能不能|可不可以|帮我|帮忙|麻烦|请|劳驾|顺便|务必|一定要)[你您]?"
    r"(?:再|就|去|来|主动|发消息|发信息|发微信|发QQ|发私信)?$"
)

# Interrogative / rhetorical / gratitude / past-tense markers immediately before a cue.
# Standalone past-tense "之前" (e.g. "之前提醒我了", "你之前叫过我") is blocked, whereas
# future event deadline clauses "<event>之前" built from the single-source-of-truth
# `_EVENT_CLAUSE_STEM_LIST` (e.g. "妈妈睡着之前", "妈妈到达之前", "老板来之前", "妈妈回来之前")
# are NEVER misclassified as past tense.
_INTERROGATIVE_OR_PAST_PREFIX_RE = re.compile(
    rf"(?:干嘛|干啥|干什么|为啥|为什么|凭什么|谁|谁在|怎么|咋|咋老|怎么老|怎么总|老是|总是"
    rf"|干嘛老|刚才|刚刚|刚|昨天|昨晚|上次"
    rf"|{_BEFORE_EVENT_NEG_LOOKBEHINDS}之前"
    rf"|以前|正在|是在|是不是在|是不是|还在|一直"
    rf"|谢谢你?|多亏你?|还好你?|幸好你?|幸亏你?|亏得你?|差点忘了你?)[的在]?$"
)

# Interrogative / rhetorical / past-tense markers immediately after a cue.
_INTERROGATIVE_OR_PAST_SUFFIX_RE = re.compile(
    r"^(?:干嘛|干啥|干什么|作甚|做啥|做什么|有事|有什么事|啥事|什么事|何事|了吗|了没|干嘛呢|干嘛呀|干嘛啊)"
)

# Past completion right after cue when no future/timing/modal cue exists ("刚才提醒我了").
_PAST_LE_SUFFIX_RE = re.compile(r"^了(?:吗|没|吧|呀|啊|呢|哦|！|!|。|$)")

# Pure addressing / nickname / affectionate-listening prefixes before "叫我"/"喊我".
_ADDRESSING_PREFIX_RE = re.compile(
    r"(?:大家都?|别人都?|朋友们?都?|同学们?都?|同事们?都?|家里人都?|他们都?|她们都?"
    r"|一般都?|通常都?|平时都?|以前都?|习惯|称呼我|怎么|咋"
    r"|(?:我就|我|就)?(?:想|爱|喜欢)?听你?)$"
)

# Action / wake-call tokens allowed right after "叫我"/"喊我" or "叫我一声"/"喊我一声".
_CALL_ME_ACTION_TOKENS = (
    r"一下|下楼|上楼|下去|上去|下来|上来|过去|过来|出去|出来|进去|进来|回去|回来"
    r"|吃饭|吃早饭|吃午饭|吃晚饭|吃夜宵|吃宵夜|开饭|用饭|喝水|喝汤|喝茶|吃药"
    r"|吃(?!(?:货|瓜|醋|亏|惊|力|苦|香|紧))|喝(?!(?:倒彩|彩|醉))"
    r"|起床|起来|醒来|出门|出发|干活|开工|开会|上课|上班|看剧|看电视|看电影"
    r"|打游戏|开黑|上线|洗澡|睡觉|休息|拿快递|取外卖|收衣服|关火|走"
)

_CALL_ME_ACTION_OR_END_SUFFIX_RE = re.compile(
    rf"^(?:"
    rf"一声(?:{_CALL_ME_ACTION_TOKENS}"
    rf"|就行|就好|就行了|就好了|行吗|好吗|好不好|可以吗|[吧哈哦呀啊呢嘛呗吗~～\s]*$)"
    rf"|{_CALL_ME_ACTION_TOKENS}"
    rf"|就行|就好|就行了|就好了|行吗|好吗|好不好|可以吗"
    rf"|[吧哈哦呀啊呢嘛呗~～\s]*$"
    rf")"
)

# Direct user-text candidate cue patterns: (kind, compiled_regex)
_USER_CUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "message",
        re.compile(
            rf"(?:发(?:个|条)?(?:消息|信息|微信|QQ|私信)(?:叫|喊|提醒|通知|告诉|给){_ME_BOUNDARY}"
            rf"|给我发(?:个|条)?(?:消息|信息|微信|QQ|私信))"
        ),
    ),
    (
        "remember_verb",
        re.compile(
            r"(?:记得|别忘了?|不要忘了?|别忘记|千万别忘了?|可别忘了?)"
            r"(?:再|去|来|主动|顺便|发消息|发信息|发微信|发QQ|发私信)?"
            r"(?:叫(?!外卖|车|滴滴|出租|网约车|快递|医生|人|客服|物业|维修|师父|师傅|服务员|他|她|它|你|醒他|醒她|醒它|醒你|我们|我妈|我爸|我哥|我姐|我弟|我妹|我朋友|我同事|我室友|我老板|我对象|我老婆|我老公|我家人)"
            r"|喊(?!人|他|她|它|你|醒他|醒她|醒它|醒你|我们|我妈|我爸|我哥|我姐|我弟|我妹|我朋友|我同事|我室友|我老板|我对象|我老婆|我老公|我家人)"
            r"|提醒(?!他|她|它|你|别人|大家|我们|我妈|我爸|我哥|我姐|我弟|我妹|我朋友|我同事|我室友|我老板|我对象|我老婆|我老公|我家人)"
            r"|通知(?!他|她|它|你|别人|大家|我们|我妈|我爸|我哥|我姐|我弟|我妹|我朋友|我同事|我室友|我老板|我对象|我老婆|我老公|我家人)"
            r"|发(?:个|条)?(?:消息|信息|微信|QQ|私信))"
        ),
    ),
    ("remind_notify", re.compile(rf"(?:提醒|通知){_ME_BOUNDARY}")),
    ("tell_me", re.compile(rf"告诉{_ME_BOUNDARY}")),
    ("remind_notify", re.compile(rf"(?:叫醒|喊醒){_ME_BOUNDARY}")),
    ("call_me", re.compile(rf"(?:叫|喊){_ME_BOUNDARY}")),
    (
        "timing_notify",
        re.compile(
            rf"(?:(?:跟|给){_ME_BOUNDARY}说一声"
            rf"|说一声"
            rf"|叫一声|喊一声"
            rf"|(?:联系|私聊){_ME_BOUNDARY})"
        ),
    ),
)

_TELL_ME_IMMEDIATE_PREFIX_RE = re.compile(
    r"(?:快|赶紧|赶快|快点|马上|立刻|直接|先|现在|老实|如实|坦白|悄悄|偷偷)$"
)
_TELL_ME_IMMEDIATE_OBJECT_SUFFIX_RE = re.compile(
    r"^(?:一下(?:这|那|你|他|她)|一个|一件事|你|他|她|它|这|那|什么|啥|怎么|咋|为啥|为什么"
    r"|谁|哪|几|多少|是不是|有没有|真相|秘密|答案|名字|密码|原因|理由|办法|方法|故事|细节|实话|结果是什么)"
)

# Reschedule action patterns (including relative shift phrases like "往后挪一挪", "往后推一下", "晚点再提醒我").
_RESCHEDULE_ACTION_RE = re.compile(
    r"(?:改到|改成|改为|换到|换成|调到|调成|调整到|调整一下|改一下|改一改|换个时间|重新定|重新设"
    r"|挪到|往后挪(?:一挪|一下|一点)?|往前挪(?:一挪|一下|一点)?|挪一挪|挪一下"
    r"|往后推(?:一推|一下|一点)?|往前推(?:一推|一下|一点)?|推迟(?:到|了|一下|一点)?|延后(?:到|了|一下|一点)?|推后(?:到|了|一下|一点)?|顺延(?:到|一下)?"
    r"|提前(?:到|了|一下|一点)?"
    r"|晚(?:点|些|一点|半小时|一会儿?|(?:\d+|[一二两三四五六七八九十]+)\s*(?:分钟|刻钟|小时|个小时))再"
    r"|迟(?:点|些|一点)再"
    r"|早(?:点|些|一点|半小时|(?:\d+|[一二两三四五六七八九十]+)\s*(?:分钟|刻钟|小时|个小时))再?)"
)
_RESCHEDULE_REMINDER_NOUN_RE = re.compile(r"(?:提醒|约定|闹钟)")
_NEGATED_BA_PREFIX_RE = re.compile(
    r"(?:不用|不必|不需要|无需|不要|别|先别|千万别|可别|不许|不准|不得|不能|切忌|勿)"
    r"(?:再)?(?:把|将)[^，,。！!？?；;\n]{0,14}$"
)

# Reply-text strict first-person future promise-to-notify patterns.
_REPLY_MSG_NOUN = r"(?:消息|信息|微信|QQ|私信)"
_REPLY_NOTIFY_VERB = (
    rf"(?:(?:发(?:个|条)?{_REPLY_MSG_NOUN})?"
    rf"(?:叫你|喊你|提醒你|通知你|告诉你|给你说一声|跟你说一声|和你说一声"
    rf"|给你发(?:个|条)?{_REPLY_MSG_NOUN}"
    rf"|发(?:个|条)?{_REPLY_MSG_NOUN}给你|私聊你))"
)
_REPLY_NOTIFY_VERB_RE = re.compile(_REPLY_NOTIFY_VERB)

_REPLY_PROMISE_NOTIFY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"(?:等|待会|待会儿|等会|等会儿|一会儿|一会|稍后|回头|晚点|到时候|到时|到点|准点|准时"
        rf"|做好|煮好|弄好|搞好|准备好|烧好|炖好|热好|洗好|画好|写好|做完|煮完|忙完|写完|画完|完事"
        rf"|好了|到了|醒了|到家|下班|下课|回来|开饭|出锅|熟了|改到|改成|推迟到?|延后到?|提前到?"
        rf"|(?:\d+|[一二两三四五六七八九十半]+)\s*(?:点|分钟|刻钟|小时|个小时)|半小时|一小时"
        rf"|记得|一定|保证|第一时间)"
        rf"[^，,。！!？?；;\n]{{0,16}}"
        rf"{_REPLY_NOTIFY_VERB}"
    ),
    re.compile(
        rf"(?:我|俺)(?:会|一定|到时候|等会|待会|回头|做好了?|煮好了?|弄好了?|好了|到了|醒了|完事了?)?"
        rf"(?:再|就|来|去|主动|记得|第一时间)?"
        rf"{_REPLY_NOTIFY_VERB}"
        rf"(?:一声|一下|下楼|上楼|下去|上去|下来|上来|吃饭|吃晚饭|吃早饭|吃午饭|吃|喝|开饭|起床|起来|过去|过来|的|哦|呀|哈|啦|吧|~|～|!|！|。|$)"
    ),
)

# Fulfillment intent patterns in schedule revision detail_note / activity.
# Every branch MUST bind to an explicit user target (用户/对方/主人).
_REV_USER_TARGET = r"(?:用户|对方|主人)"
_REV_MSG_NOUN = r"(?:消息|信息|短信|微信|QQ|私信)"
_REVISION_FULFILLMENT_CUE_RE = re.compile(
    rf"(?:"
    rf"(?:发(?:个|条)?{_REV_MSG_NOUN})?(?:叫|喊|提醒|通知|告诉|联系|私聊){_REV_USER_TARGET}"
    rf"|发(?:个|条)?{_REV_MSG_NOUN}给{_REV_USER_TARGET}"
    rf"|给{_REV_USER_TARGET}发(?:个|条)?{_REV_MSG_NOUN}"
    rf"|主动(?:发(?:个|条)?{_REV_MSG_NOUN}给|提醒|通知){_REV_USER_TARGET}"
    rf")"
)

_PURPOSE_NOTIFY_VERB_RE = re.compile(
    rf"(?:"
    rf"(?:发(?:个|条)?{_REV_MSG_NOUN})?(?:叫|喊|提醒|通知|告诉|联系|私聊)"
    rf"|发(?:个|条)?{_REV_MSG_NOUN}给"
    rf"|给{_REV_USER_TARGET}发(?:个|条)?{_REV_MSG_NOUN}"
    rf"|发(?:个|条)?{_REV_MSG_NOUN}"
    rf")"
)
_PURPOSE_ME_BOUNDARY = (
    r"我(?!(?:的|妈|爸|哥|姐|弟|妹|们|朋友|同事|同学|室友|舍友|老板|领导|老师|医生|大夫|护士|助理|秘书|保姆|邻居|房东|客户"
    r"|对象|老婆|老公|男友|女友|父母|家人|家|儿子|女儿|爷|奶|叔|姨|姑|舅|表|堂))"
)
_SELF_PERFORMED_PURPOSE_LEAD_RE = re.compile(
    rf"^(?:{_THIRD_PERSON_BRIDGE_UNIT})*(?:"
    rf"(?:(?:发(?:个|条)?{_REV_MSG_NOUN})?(?:叫|喊|提醒|通知|告诉|联系|私聊)|发(?:个|条)?{_REV_MSG_NOUN}给)(?:用户|对方|主人|{_PURPOSE_ME_BOUNDARY})"
    rf"|给(?:用户|对方|主人)发(?:个|条)?{_REV_MSG_NOUN})"
)
_PURPOSE_USER_TARGET_SUFFIX_RE = re.compile(rf"^(?:一声|一下|给)?(?:用户|对方|主人|{_PURPOSE_ME_BOUNDARY})")


def _is_exempt_condition_bridge(
    before_actor: str,
    bridge: str,
    *,
    matched_actor: str = "",
    allow_second_person_switchback: bool = False,
) -> bool:
    """Fail-Closed 2-structure whitelist for third-party event clauses (zero blacklists):

    - **Whitelist Structure 1 (Explicit 1st/2nd-person subject switchback, fullmatch)**:
      ``bridge`` contains an explicit event/completion boundary (``_CONDITION_CLAUSE_BOUNDARY_RE``)
      AND the residual ``tail`` after the last boundary strictly ``fullmatch``es a pure self-execution
      takeover (``_SELF_SWITCHBACK_FIRST_PERSON_RE`` or ``_SELF_SWITCHBACK_USER_TEXT_RE``).
      Any re-delegation (``我托人/我让人/我请人/你托人``) or third-party subject (``她自己/我妈``)
      fails ``fullmatch`` fail-closed!
    - **Whitelist Structure 2 (Pure unmodified third-party event, fullmatch)**:
      With no subject switchback, the ENTIRE ``bridge`` must strictly ``fullmatch`` a pure,
      unmodified arrival/deadline/completion event (``_PURE_EVENT_BRIDGE_RE``, or
      ``before_actor.endswith("等")`` + ``_PURE_WAIT_EVENT_BRIDGE_RE``).
      For 2-char non-greedy Baijiaxing surname matches (e.g. ``周明`` in ``周明远回来前`` or
      ``陈思`` in ``陈思于回来前``), also checks valid 3-char name disambiguation: non-ambiguous
      3rd name chars allow ``_PURE_EVENT_BRIDGE_RE`` / ``等`` + ``_PURE_WAIT_EVENT_BRIDGE_RE``,
      while ambiguous preposition name chars (``于``/``照``) ONLY allow unambiguous personal
      arrival/completion events (``_PURE_PERSONAL_EVENT_BRIDGE_RE``, excluding ``开会前``/``睡觉前``).
    """
    if not bridge:
        return False

    # Structure 2: Pure unmodified event (fullmatch only — zero extra prepositions/modifiers)
    if _PURE_EVENT_BRIDGE_RE.fullmatch(bridge):
        return True
    if before_actor.endswith("等") and _PURE_WAIT_EVENT_BRIDGE_RE.fullmatch(bridge):
        return True

    # P2-01: 3-char full-name disambiguation when a 2-char non-greedy surname matched first
    if (
        len(bridge) >= 2
        and _BARE_2CHAR_SURNAME_NAME_RE.fullmatch(matched_actor)
        and not _THIRD_PARTY_ROLE_NOUN_FULLMATCH_RE.fullmatch(matched_actor)
    ):
        third_char = bridge[0]
        bridge_3 = bridge[1:]
        if _GIVEN_NAME_CHAR_FULLMATCH_RE.fullmatch(third_char):
            if third_char not in _AMBIGUOUS_THIRD_NAME_CHARS:
                if _PURE_EVENT_BRIDGE_RE.fullmatch(bridge_3):
                    return True
                if before_actor.endswith("等") and _PURE_WAIT_EVENT_BRIDGE_RE.fullmatch(bridge_3):
                    return True
            elif third_char in _AMBIGUOUS_PREPOSITION_NAME_CHARS:
                if _PURE_PERSONAL_EVENT_BRIDGE_RE.fullmatch(bridge_3):
                    return True

    # Structure 1: Explicit event boundary + strict fullmatch self-execution takeover in tail
    boundary_matches = list(_CONDITION_CLAUSE_BOUNDARY_RE.finditer(bridge))
    if not boundary_matches:
        return False

    tail = bridge[boundary_matches[-1].end() :].strip()
    if not tail:
        return False
    switchback_re = (
        _SELF_SWITCHBACK_USER_TEXT_RE
        if allow_second_person_switchback
        else _SELF_SWITCHBACK_FIRST_PERSON_RE
    )
    return bool(switchback_re.fullmatch(tail))


def _has_third_party_agent_before_notify(
    prefix: str,
    *,
    allow_second_person_switchback: bool = False,
) -> bool:
    """Return True when ``prefix`` names a third party executing the upcoming notify verb.

    Single-source-of-truth structural guard shared by ``normalize_promise_item``,
    ``extract_fallback_promises_from_revisions``, and the 0ms user-text heuristics:
    - Any explicit delegation (``由/交由/委托`` + delegatee, standalone ``托人/让人/请人/叫人/
      派人/找人/安排人/委派人``, or ``托/让/请/拜托`` + optional possessive + third-party actor)
      ALWAYS blocks unconditionally with no length cap and no exemption.
    - Any third-party role noun or Baijiaxing full name (not preceded by an object preposition
      such as ``给/跟/和/对/向/替/帮/同/与``) followed by an unbounded single-clause bridge,
      exempted ONLY by the Fail-Closed 2-structure whitelist :func:`_is_exempt_condition_bridge`.
    """
    cleaned = (prefix or "").strip()
    if not cleaned:
        return False
    clause_prefix = _CLAUSE_SPLIT_RE.split(cleaned)[-1].strip()
    if not clause_prefix:
        return False

    if _THIRD_PARTY_DELEGATION_PREFIX_RE.search(clause_prefix):
        return True
    if _STANDALONE_DELEGATION_PHRASE_RE.search(clause_prefix):
        return True

    for match in _THIRD_PARTY_ACTOR_RE.finditer(clause_prefix):
        before_actor = clause_prefix[: match.start()]
        bridge = clause_prefix[match.end() :]
        if not _THIRD_PARTY_BRIDGE_RE.match(bridge):
            continue
        if _CAUSATIVE_ACTOR_PREFIX_RE.search(before_actor):
            return True
        if _is_exempt_condition_bridge(
            before_actor,
            bridge,
            matched_actor=match.group(0),
            allow_second_person_switchback=allow_second_person_switchback,
        ):
            continue
        return True

    return False


def _eval_purpose_clause_with_span(
    part: str,
    *,
    user_name: str = "",
) -> tuple[str, tuple[int, int] | None]:
    """Classify a single purpose clause into ``'third_party'``, ``'self_notify'``,
    ``'delegation_only'``, or ``'neutral'``, returning the verified self-notify span
    ``(start, end)`` when verdict is ``'self_notify'``.

    Only a notify verb explicitly bound to a user target (``用户/对方/主人/_ME_BOUNDARY`` or
    ``user_name``) with no third-party executor/re-delegation in its prefix qualifies as
    ``'self_notify'``. Causative ``叫一个人督促用户吃药``, non-user ``联系药店确认库存``, and
    kinship-prefixed ``联系我妈确认药量`` NEVER qualify!
    """
    lead_m = _SELF_PERFORMED_PURPOSE_LEAD_RE.match(part)
    if lead_m is not None:
        return "self_notify", (lead_m.start(), lead_m.end())

    cleaned_user_name = str(user_name or "").strip()
    user_name_suffix_re = (
        re.compile(rf"^(?:一声|一下|给)?{re.escape(cleaned_user_name)}")
        if cleaned_user_name
        else None
    )

    for match in _PURPOSE_NOTIFY_VERB_RE.finditer(part):
        prefix = part[: match.start()].strip()
        if prefix and _has_third_party_agent_before_notify(prefix):
            return "third_party", None
        matched_text = match.group(0)
        raw_after = part[match.end() :]
        leading_ws = len(raw_after) - len(raw_after.lstrip())
        after_text = raw_after[leading_ws:]

        if any(tok in matched_text for tok in ("用户", "对方", "主人")):
            return "self_notify", (match.start(), match.end())

        suf_m = _PURPOSE_USER_TARGET_SUFFIX_RE.match(after_text)
        if suf_m is not None:
            return "self_notify", (match.start(), match.end() + leading_ws + suf_m.end())

        if user_name_suffix_re is not None:
            un_m = user_name_suffix_re.match(after_text)
            if un_m is not None:
                return "self_notify", (match.start(), match.end() + leading_ws + un_m.end())

        if cleaned_user_name and prefix.endswith(f"给{cleaned_user_name}"):
            span_start = max(0, match.start() - len(cleaned_user_name) - 1)
            return "self_notify", (span_start, match.end())

    if (
        _THIRD_PARTY_DELEGATION_PREFIX_RE.search(part)
        or _STANDALONE_DELEGATION_PHRASE_RE.search(part)
    ):
        return "delegation_only", None
    return "neutral", None


def _eval_purpose_clause(part: str, *, user_name: str = "") -> str:
    verdict, _ = _eval_purpose_clause_with_span(part, user_name=user_name)
    return verdict


def _is_third_party_promise_purpose(purpose: str, *, user_name: str = "") -> bool:
    """Return True when ``purpose`` describes a third party (not the character) notifying the user.

    Evaluates clause by clause:
    - If any clause contains a notify verb whose prefix names a third-party executor or
      re-delegation, immediately reject.
    - If at least one clause contains a verified self-performed user-targeting notification
      (and no notify clause named a third-party executor), allow the promise (so unrelated
      background clauses such as ``我请人修水管，晚点我亲自提醒用户吃药`` are never false-rejected).
    - Only when NO clause contains a verified self-performed user-targeting notification do we
      reject pure delegation clauses (e.g. ``我叫一个人督促用户吃药``,
      ``委托我的助理跟进用户吃药，我联系药店确认库存``, or
      ``委托我的助理跟进用户吃药，我联系我妈确认药量``).
    """
    cleaned = (purpose or "").strip()
    if not cleaned:
        return False

    has_self_performed_notify_clause = False
    has_delegation_only_clause = False

    for clause in _CLAUSE_SPLIT_RE.split(cleaned):
        part = clause.strip()
        if not part:
            continue
        verdict = _eval_purpose_clause(part, user_name=user_name)
        if verdict == "third_party":
            return True
        if verdict == "self_notify":
            has_self_performed_notify_clause = True
        elif verdict == "delegation_only":
            has_delegation_only_clause = True

    if has_self_performed_notify_clause:
        return False
    return has_delegation_only_clause


def _truncate_purpose_preserving_notify_clause(
    full_purpose: str,
    max_chars: int = _MAX_PURPOSE_CHARS,
    *,
    user_name: str = "",
) -> str:
    """Truncate a validated ``full_purpose`` to ``<= max_chars`` while keeping the
    self-performed user-notification clause intact whenever head truncation would drop or clip it.

    - For multi-clause purposes where the notify clause fits inside ``max_chars``, joins prefix
      summary and preserved notify clause with ``"…，"`` so clause boundaries stay intact.
    - For single clauses longer than ``max_chars``, anchors the truncation window on the verified
      notify match span ``(m_start, m_end)`` so notifications at the start, middle, or end are
      100% preserved inside ``<= max_chars``.
    """
    if len(full_purpose) <= max_chars:
        return full_purpose

    head = full_purpose[:max_chars].rstrip()
    # Locate the last verified self-performed user-notify clause and its match span.
    notify_clause: str | None = None
    notify_span: tuple[int, int] | None = None
    for raw_clause in _CLAUSE_SPLIT_RE.split(full_purpose):
        part = raw_clause.strip()
        if not part:
            continue
        verdict, span = _eval_purpose_clause_with_span(part, user_name=user_name)
        if verdict == "self_notify":
            notify_clause = part
            notify_span = span

    if notify_clause is None:
        return head

    # Keep standard head truncation when the FULL notify clause already survives intact inside `head`.
    if notify_clause in head and not _is_third_party_promise_purpose(head, user_name=user_name):
        return head

    if len(notify_clause) > max_chars:
        if notify_span is not None:
            m_start, m_end = notify_span
            # Reserve up to 32 chars of action body after the notify target (e.g. "吃药", "下楼吃饭")
            # so boundary-adjacent reminders like 122-char "...提醒用户吃药" never clip the action tail.
            action_end = min(len(notify_clause), m_end + 32)
            if action_end <= max_chars:
                anchored = notify_clause[:max_chars].rstrip()
                if anchored and not _is_third_party_promise_purpose(anchored, user_name=user_name):
                    return anchored
            else:
                min_start = max(0, action_end - max_chars)
                max_start = max(0, len(notify_clause) - max_chars)
                for raw_start in (
                    max(min_start, min(max(0, m_start - 16), max_start)),
                    max(min_start, min(max(0, m_start - 4), max_start)),
                    max(min_start, min(max(0, m_start), max_start)),
                    max(min_start, max(0, m_start)),
                ):
                    start = raw_start
                    if start + max_chars < action_end:
                        start = max(0, action_end - max_chars)
                    anchored = notify_clause[start : start + max_chars].strip()
                    if anchored and not _is_third_party_promise_purpose(anchored, user_name=user_name):
                        return anchored
        return notify_clause[:max_chars].rstrip()

    if len(notify_clause) == max_chars:
        return notify_clause

    sep = "…，"
    head_budget = max_chars - len(notify_clause) - len(sep)
    if head_budget >= 4:
        prefix_summary = full_purpose[:head_budget].rstrip(" ，,。！!？?；;：:")
        if prefix_summary:
            candidate = f"{prefix_summary}{sep}{notify_clause}"
            if len(candidate) <= max_chars and not _is_third_party_promise_purpose(
                candidate, user_name=user_name
            ):
                return candidate

    return notify_clause


def _is_negated_prefix(prefix: str) -> bool:
    """Return True if the match prefix ends in a negation (excluding double-negation '别忘了')."""
    stripped = prefix.strip()
    if not stripped:
        return False
    if _DOUBLE_NEG_REMEMBER_PREFIX_RE.search(stripped):
        return False
    return bool(_NEGATION_PREFIX_RE.search(stripped))


def _is_third_person_prefix(prefix: str) -> bool:
    stripped = prefix.strip()
    if not stripped:
        return False
    return bool(
        _has_third_party_agent_before_notify(stripped, allow_second_person_switchback=True)
        or _THIRD_PERSON_REPORTED_SPEECH_PREFIX_RE.search(stripped)
    )


def _split_sentences_and_clauses(text: str) -> list[list[tuple[str, bool]]]:
    """Split text into sentences, each containing `(clause_text, ends_with_question)` pairs."""
    sentences: list[list[tuple[str, bool]]] = []
    pos = 0
    for sm in _SENTENCE_SPLIT_RE.finditer(text):
        sent = text[pos : sm.start()].strip()
        sep = sm.group(0)
        is_q = ("?" in sep or "？" in sep)
        if sent:
            sub = [c.strip() for c in _SOFT_CLAUSE_SPLIT_RE.split(sent) if c.strip()]
            if sub:
                sentences.append([(c, is_q and idx == len(sub) - 1) for idx, c in enumerate(sub)])
        pos = sm.end()
    tail = text[pos:].strip()
    if tail:
        sub = [c.strip() for c in _SOFT_CLAUSE_SPLIT_RE.split(tail) if c.strip()]
        if sub:
            sentences.append([(c, False) for c in sub])
    return sentences


def _clause_eval_user_notify_cue(
    clause: str,
    *,
    has_prior_timing_cue: bool,
    ends_with_question: bool,
    in_third_person_quote: bool,
) -> str:
    """Evaluate a single user-text clause and return `'match'`, `'rejected'`, or `'none'`."""
    if not clause:
        return "none"

    saw_rejected = False
    for kind, pattern in _USER_CUE_PATTERNS:
        for match in pattern.finditer(clause):
            prefix = clause[: match.start()]
            suffix = clause[match.end() :]
            prefix_s = prefix.strip()
            suffix_s = suffix.strip()

            if in_third_person_quote:
                saw_rejected = True
                continue

            if _DISMISS_REMINDER_AFFAIR_SUFFIX_RE.search(suffix_s):
                saw_rejected = True
                continue

            if _is_third_person_prefix(prefix_s):
                saw_rejected = True
                continue

            if kind == "remember_verb":
                if _is_negated_prefix(prefix):
                    saw_rejected = True
                    continue
                if _INTERROGATIVE_OR_PAST_PREFIX_RE.search(prefix_s):
                    continue
                if _INTERROGATIVE_OR_PAST_SUFFIX_RE.search(suffix_s):
                    continue
                return "match"

            if _is_negated_prefix(prefix):
                saw_rejected = True
                continue
            if _INTERROGATIVE_OR_PAST_PREFIX_RE.search(prefix_s):
                continue
            if _INTERROGATIVE_OR_PAST_SUFFIX_RE.search(suffix_s):
                continue

            has_local_timing = bool(_TIMING_OR_COMPLETION_CUE_RE.search(prefix_s))
            has_timing = has_local_timing or has_prior_timing_cue
            has_modal = bool(_MODAL_REQUEST_PREFIX_RE.search(prefix_s))

            if _PAST_LE_SUFFIX_RE.search(suffix_s) and not has_timing and not has_modal:
                continue

            if kind == "message":
                if ends_with_question and not has_timing and not has_modal and not re.search(
                    r"(?:行吗|好吗|好不好|可以吗|行不行)$", suffix_s
                ):
                    continue
                return "match"

            if kind == "remind_notify":
                if ends_with_question and not has_timing and not has_modal and not re.search(
                    r"(?:行吗|好吗|好不好|可以吗|行不行)$", suffix_s
                ):
                    continue
                return "match"

            if kind == "tell_me":
                if _TELL_ME_IMMEDIATE_PREFIX_RE.search(prefix_s) and not has_timing:
                    continue
                if _TELL_ME_IMMEDIATE_OBJECT_SUFFIX_RE.search(suffix_s) and not has_timing:
                    continue
                if ends_with_question and not has_timing and not has_modal:
                    continue
                return "match"

            if kind == "timing_notify":
                if not (has_timing or has_modal):
                    continue
                if _ADDRESSING_PREFIX_RE.search(prefix_s):
                    continue
                if ends_with_question and not has_modal and not re.search(
                    r"(?:行吗|好吗|好不好|可以吗|行不行|吗)$", suffix_s
                ):
                    continue
                return "match"

            if kind == "call_me":
                if _ADDRESSING_PREFIX_RE.search(prefix_s):
                    continue
                if has_timing:
                    if not suffix_s or _CALL_ME_ACTION_OR_END_SUFFIX_RE.search(suffix_s) or (
                        ends_with_question and re.search(r"^(?:吗|行吗|好吗|好不好|可以吗|吧)?$", suffix_s)
                    ):
                        return "match"
                    continue

                if prefix_s in {"你", "您"} and not _CALL_ME_ACTION_OR_END_SUFFIX_RE.search(suffix_s):
                    continue
                if prefix_s in {"你", "您"} and not suffix_s:
                    continue

                if ends_with_question:
                    if has_modal and (
                        not suffix_s
                        or _CALL_ME_ACTION_OR_END_SUFFIX_RE.search(suffix_s)
                        or re.search(r"^(?:一下|一声)?(?:吗|呢|呀|啊)?$", suffix_s)
                    ):
                        return "match"
                    continue

                if _CALL_ME_ACTION_OR_END_SUFFIX_RE.search(suffix_s):
                    return "match"

    return "rejected" if saw_rejected else "none"


def _reply_has_promise_notify_cue(reply_text: str) -> bool:
    """Detect explicit first-person future promise to notify the user in character reply_text."""
    text = (reply_text or "").strip()
    if not text:
        return False

    for clause in _CLAUSE_SPLIT_RE.split(text):
        cleaned = clause.strip()
        if not cleaned:
            continue
        for pat in _REPLY_PROMISE_NOTIFY_PATTERNS:
            for match in pat.finditer(cleaned):
                matched_text = match.group(0)
                verb_m = _REPLY_NOTIFY_VERB_RE.search(matched_text)
                verb_offset = match.start() + (verb_m.start() if verb_m else 0)
                prefix = cleaned[:verb_offset]
                if _is_negated_prefix(prefix):
                    continue
                if _INTERROGATIVE_OR_PAST_PREFIX_RE.search(prefix.strip()):
                    continue
                if _has_third_party_agent_before_notify(prefix, allow_second_person_switchback=False):
                    continue
                return True
    return False


def has_user_promise_cancel_cue(user_text: str) -> bool:
    """Return True when the user explicitly cancels or declines a reminder/notification.

    Supports topic-bearing cancellation (``取消吃药的提醒``, ``取消开会提醒``,
    ``取消晚饭那个提醒``) and affair dismissal (``提醒我的事算了``, ``叫我的事算了``),
    while rejecting anti-cancel/meta-negation (``别取消提醒``, ``我没说过不用叫我``),
    third-person actors & comma-reported speech (``他说，不用提醒我了``,
    ``张三说不用提醒我了``), non-user targets (``不用发消息叫我妈了``), and
    nickname refusals (``别叫我全名``).
    """
    raw_user = (user_text or "").strip()
    if not raw_user:
        return False

    for sentence_clauses in _split_sentences_and_clauses(raw_user):
        in_third_person_quote = False
        for clause, _ in sentence_clauses:
            if _THIRD_PERSON_REPORTING_INTRO_CLAUSE_RE.match(clause):
                in_third_person_quote = True
                continue
            if in_third_person_quote:
                # Comma-separated reported speech stays under the third-person speaker.
                continue

            for match in _EXPLICIT_USER_CANCEL_NOTIFY_RE.finditer(clause):
                matched_str = match.group(0)
                prefix = clause[: match.start()].strip()
                if not matched_str.startswith("取消") and _DOUBLE_NEG_REMEMBER_PREFIX_RE.search(prefix):
                    continue
                if _ANTI_CANCEL_PREFIX_RE.search(prefix):
                    continue
                if _is_third_person_prefix(prefix):
                    continue
                return True

            for match in _EXPLICIT_USER_CANCEL_CALL_ME_RE.finditer(clause):
                prefix = clause[: match.start()].strip()
                suffix = clause[match.end() :].strip()
                if _DOUBLE_NEG_REMEMBER_PREFIX_RE.search(prefix):
                    continue
                if _ANTI_CANCEL_PREFIX_RE.search(prefix):
                    continue
                if _is_third_person_prefix(prefix):
                    continue
                if _CANCEL_CALL_ME_SUFFIX_RE.search(suffix):
                    return True

    return False


def has_user_promise_reschedule_cue(user_text: str, reply_text: str = "") -> bool:
    """Return True when the turn expresses rescheduling or shifting an existing reminder.

    Matches e.g. ``改到9点再叫我``, ``推迟半小时提醒我``, ``把之前那个提醒往后挪一挪``,
    ``往后推一下提醒``, ``晚点再提醒我``, ``改一下提醒时间``, while excluding negated
    reschedules (``别推迟提醒``, ``不要把提醒改到9点``) and third-person events.
    """
    raw_user = (user_text or "").strip()
    raw_reply = (reply_text or "").strip()
    if not raw_user and not raw_reply:
        return False

    if raw_user:
        has_valid_reschedule_verb = False
        has_reminder_noun_reschedule = False
        for sentence_clauses in _split_sentences_and_clauses(raw_user):
            in_third_person_quote = False
            for clause, _ in sentence_clauses:
                if _THIRD_PERSON_REPORTING_INTRO_CLAUSE_RE.match(clause):
                    in_third_person_quote = True
                    continue
                if in_third_person_quote and not re.match(r"^(?:你|您)", clause):
                    continue
                for match in _RESCHEDULE_ACTION_RE.finditer(clause):
                    prefix = clause[: match.start()].strip()
                    if _is_negated_prefix(prefix) or _NEGATED_BA_PREFIX_RE.search(prefix):
                        continue
                    if _is_third_person_prefix(prefix):
                        continue
                    has_valid_reschedule_verb = True
                    noun_m = _RESCHEDULE_REMINDER_NOUN_RE.search(clause)
                    if noun_m:
                        noun_prefix = clause[: noun_m.start()].strip()
                        if (
                            _is_third_person_prefix(noun_prefix)
                            or _is_negated_prefix(noun_prefix)
                            or _ANTI_CANCEL_PREFIX_RE.search(noun_prefix)
                        ):
                            continue
                        has_reminder_noun_reschedule = True

        if has_reminder_noun_reschedule:
            return True
        if has_valid_reschedule_verb and has_user_promise_notify_cue(raw_user, ""):
            return True
        if has_user_promise_cancel_cue(raw_user):
            return False

    if raw_reply:
        for clause in _CLAUSE_SPLIT_RE.split(raw_reply):
            cleaned = clause.strip()
            if not cleaned:
                continue
            for match in _RESCHEDULE_ACTION_RE.finditer(cleaned):
                prefix = cleaned[: match.start()].strip()
                if _is_negated_prefix(prefix) or _NEGATED_BA_PREFIX_RE.search(prefix):
                    continue
                if _RESCHEDULE_REMINDER_NOUN_RE.search(cleaned) or _reply_has_promise_notify_cue(cleaned):
                    return True

    return False


def has_user_promise_notify_cue(user_text: str, reply_text: str = "") -> bool:
    """Return True when the turn expresses a clear promise/request to notify the user later.

    Runs in 0ms with strict guards against negations, meta-negation, third-person subjects /
    causatives / comma-reported speech, word-boundary collisions, affair dismissal,
    rhetorical questions, past tense, and nickname addressing.
    """
    raw_user = (user_text or "").strip()
    raw_reply = (reply_text or "").strip()
    if not raw_user and not raw_reply:
        return False

    if raw_user:
        prior_timing = False
        saw_rejected_cue = False
        for sentence_clauses in _split_sentences_and_clauses(raw_user):
            in_third_person_quote = False
            for clause, ends_with_question in sentence_clauses:
                if _THIRD_PERSON_REPORTING_INTRO_CLAUSE_RE.match(clause):
                    in_third_person_quote = True
                    continue
                effective_quote = in_third_person_quote and not bool(re.match(r"^(?:你|您)", clause))
                verdict = _clause_eval_user_notify_cue(
                    clause,
                    has_prior_timing_cue=prior_timing,
                    ends_with_question=ends_with_question,
                    in_third_person_quote=effective_quote,
                )
                if verdict == "match":
                    return True
                if verdict == "rejected":
                    saw_rejected_cue = True
                if not effective_quote and _TIMING_OR_COMPLETION_CUE_RE.search(clause):
                    prior_timing = True

        # Never let reply_text override explicit user cancellation, meta-negation, or
        # third-person reported-speech / third-person reminder mentions in user_text.
        if has_user_promise_cancel_cue(raw_user) or saw_rejected_cue:
            return False

    if raw_reply and _reply_has_promise_notify_cue(raw_reply):
        return True

    return False


# ---------------------------------------------------------------------------
# Normalization & Revision Fallback Extraction
# ---------------------------------------------------------------------------


def normalize_promise_item(
    raw: dict[str, Any],
    *,
    character_id: str,
    tz: ZoneInfo,
    now_utc: datetime,
    valid_room_ids: set[str] | None = None,
    source_room_key: str = "",
    source_message_id: int | None = None,
    reply_message_id: int | None = None,
    user_name: str = "",
) -> dict[str, Any] | None:
    """Validate and normalize a raw promise payload into a canonical storage record."""
    if not isinstance(raw, dict):
        logger.debug("Skipping promise item: expected dict, got %s", type(raw).__name__)
        return None

    char_id = str(character_id or "").strip()
    if not char_id:
        logger.debug("Skipping promise item: empty character_id")
        return None

    now_dt = _ensure_utc(now_utc)
    now_local = now_dt.astimezone(tz)

    # 1. Validate local_date (YYYY-MM-DD, defaults to now_local's date).
    raw_date = raw.get("local_date")
    if raw_date is None or (isinstance(raw_date, str) and not raw_date.strip()):
        parsed_date = now_local.date()
    elif isinstance(raw_date, str):
        date_str = raw_date.strip()
        if not _ISO_DATE_RE.match(date_str):
            logger.debug("Skipping promise item for %s: invalid local_date format", char_id)
            return None
        try:
            parsed_date = date.fromisoformat(date_str)
        except ValueError:
            logger.debug("Skipping promise item for %s: unparseable local_date", char_id)
            return None
    else:
        logger.debug("Skipping promise item for %s: non-string local_date type=%s", char_id, type(raw_date).__name__)
        return None

    # 2. Validate trigger_time (HH:MM, strictly 00:00..23:59).
    raw_time = raw.get("trigger_time")
    if raw_time is None or (isinstance(raw_time, str) and not raw_time.strip()):
        raw_time = raw.get("trigger_local_time")
    if not isinstance(raw_time, str):
        logger.debug("Skipping promise item for %s: missing/non-string trigger_time", char_id)
        return None

    time_match = _HHMM_RE.match(raw_time.strip())
    if not time_match:
        logger.debug("Skipping promise item for %s: malformed trigger_time", char_id)
        return None

    hour = int(time_match.group(1))
    minute = int(time_match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        logger.debug("Skipping promise item for %s: out-of-range trigger_time", char_id)
        return None

    # 3. Convert local date/time in tz -> UTC and check bounds (-2m .. +72h).
    trigger_local = datetime(
        parsed_date.year,
        parsed_date.month,
        parsed_date.day,
        hour,
        minute,
        tzinfo=tz,
    )
    trigger_utc = trigger_local.astimezone(timezone.utc)
    delta_seconds = (trigger_utc - now_dt).total_seconds()
    if delta_seconds < -_NORMALIZE_PAST_GRACE_SECONDS:
        logger.debug(
            "Skipping stale promise item for %s: trigger=%s is %.1fs in the past",
            char_id,
            _format_utc_iso(trigger_utc),
            -delta_seconds,
        )
        return None
    if delta_seconds > _MAX_FUTURE_HOURS * 3600:
        logger.debug(
            "Skipping far-future promise item for %s: trigger=%s exceeds %dh window",
            char_id,
            _format_utc_iso(trigger_utc),
            _MAX_FUTURE_HOURS,
        )
        return None

    # 4. Validate FULL untruncated purpose before truncating to <= 120 chars for storage
    #    (prevents 120+ char delegations from failing open AND preserves trailing notify clauses).
    full_purpose = _clean_single_line(raw.get("purpose"), max_chars=None)
    if not full_purpose:
        logger.debug("Skipping promise item for %s: empty purpose", char_id)
        return None
    if _is_third_party_promise_purpose(full_purpose, user_name=user_name):
        logger.info("Skipping promise item for %s: third-party agent purpose rejected", char_id)
        return None
    purpose = _truncate_purpose_preserving_notify_clause(
        full_purpose,
        max_chars=_MAX_PURPOSE_CHARS,
        user_name=user_name,
    )

    # 5. Validate optional target_room_id against valid_room_ids when provided.
    raw_room = raw.get("target_room_id") if "target_room_id" in raw else raw.get("room_id")
    room_candidate = str(raw_room).strip() if isinstance(raw_room, str) and raw_room.strip() else None
    if room_candidate is None:
        target_room_id = None
    elif valid_room_ids is not None:
        if room_candidate in valid_room_ids:
            target_room_id = room_candidate
        else:
            logger.debug("Clearing unknown target_room_id for promise of %s", char_id)
            target_room_id = None
    else:
        target_room_id = room_candidate

    now_iso = _format_utc_iso(now_dt)
    source_val = _clean_single_line(raw.get("source"), max_chars=40) or "revisor"
    replaces_id = _extract_replaces_promise_id(raw)

    return {
        "id": f"prm_{uuid.uuid4().hex[:12]}",
        "character_id": char_id,
        "local_date": parsed_date.isoformat(),
        "trigger_local_time": f"{hour:02d}:{minute:02d}",
        "trigger_at_utc": _format_utc_iso(trigger_utc),
        "purpose": purpose,
        "target_room_id": target_room_id,
        "replaces_promise_id": replaces_id,
        "source_room_key": str(source_room_key or "").strip(),
        "source_message_id": int(source_message_id) if source_message_id is not None else None,
        "reply_message_id": int(reply_message_id) if reply_message_id is not None else None,
        "status": "pending",
        "attempts": 0,
        "last_attempt_at": None,
        "last_error": None,
        "delivered_message_id": None,
        "source": source_val,
        "created_at": now_iso,
        "updated_at": now_iso,
    }


def _text_has_revision_fulfillment_cue(text: str, *, user_name: str = "") -> bool:
    """Return True if a schedule slot's detail_note or activity explicitly plans to notify the user.

    Rejects negated intents (``不叫用户``) and notes where a third party is the actor
    performing the reminder (e.g. ``明天由同事提醒用户吃药``).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False

    patterns: list[re.Pattern[str]] = [_REVISION_FULFILLMENT_CUE_RE]
    cleaned_user_name = str(user_name or "").strip()
    if cleaned_user_name:
        escaped = re.escape(cleaned_user_name)
        patterns.append(
            re.compile(
                rf"(?:"
                rf"(?:发(?:个|条)?{_REV_MSG_NOUN})?(?:叫|喊|提醒|通知|告诉|联系|私聊){escaped}"
                rf"|发(?:个|条)?{_REV_MSG_NOUN}给{escaped}"
                rf"|给{escaped}发(?:个|条)?{_REV_MSG_NOUN}"
                rf")"
            )
        )

    for pat in patterns:
        for match in pat.finditer(cleaned):
            prefix = cleaned[: match.start()].strip()
            if _is_negated_prefix(prefix):
                continue
            if _has_third_party_agent_before_notify(prefix):
                continue
            return True
    return False


def _parse_revision_window(
    rev: dict[str, Any],
    *,
    tz: ZoneInfo,
) -> tuple[datetime, datetime, datetime] | None:
    """Compute `(start_utc, end_utc, end_local)` for a single applied revision dict."""
    raw_date = rev.get("local_date")
    if not isinstance(raw_date, str) or not _ISO_DATE_RE.match(raw_date.strip()):
        return None
    try:
        slot_date = date.fromisoformat(raw_date.strip())
    except ValueError:
        return None

    hour = _parse_strict_int(rev.get("hour"))
    if hour is None or not (0 <= hour <= 23):
        return None

    raw_sm = rev.get("start_minute", 0)
    start_minute = 0 if raw_sm is None else _parse_strict_int(raw_sm)
    if start_minute is None or not (0 <= start_minute <= 59):
        return None

    raw_dm = rev.get("duration_minutes")
    if raw_dm is None:
        raw_end_min = rev.get("end_minute")
        if raw_end_min is not None:
            end_min = _parse_strict_int(raw_end_min)
            if end_min is None:
                return None
            duration_minutes = end_min - start_minute
        else:
            duration_minutes = 60 - start_minute
    else:
        duration_minutes = _parse_strict_int(raw_dm)
        if duration_minutes is None:
            return None

    if duration_minutes <= 0 or duration_minutes > 24 * 60:
        return None

    start_local = datetime(
        slot_date.year,
        slot_date.month,
        slot_date.day,
        hour,
        start_minute,
        tzinfo=tz,
    )
    start_utc = start_local.astimezone(timezone.utc)
    end_utc = start_utc + timedelta(minutes=duration_minutes)
    end_local = end_utc.astimezone(tz)
    return start_utc, end_utc, end_local


def extract_fallback_promises_from_revisions(
    *,
    character_id: str,
    user_text: str,
    reply_text: str,
    applied_revisions: list[dict[str, Any]],
    tz: ZoneInfo,
    now_utc: datetime,
    source_room_key: str = "",
    source_message_id: int | None = None,
    reply_message_id: int | None = None,
    user_name: str = "",
) -> list[dict[str, Any]]:
    """Extract fallback user promises from applied schedule revisions when LLM omitted `promises`.

    Only fires when :func:`has_user_promise_notify_cue` is True and a revised slot's
    ``detail_note`` or ``activity`` explicitly records a self-performed intent to notify
    the user. Extends contiguous same-room follow-up slots ONLY when they continue the
    same activity chain (never across unrelated follow-up activities like cooking -> meeting),
    and collapses contiguous matching segments only when room and topic align.
    """
    char_id = str(character_id or "").strip()
    if not char_id or not applied_revisions:
        return []
    if not has_user_promise_notify_cue(user_text, reply_text):
        return []

    now_dt = _ensure_utc(now_utc)
    parsed_slots: list[dict[str, Any]] = []

    for rev in applied_revisions:
        if not isinstance(rev, dict):
            continue
        window = _parse_revision_window(rev, tz=tz)
        if window is None:
            logger.debug(
                "Skipping fallback revision entry for %s: invalid slot timing field_count=%d",
                char_id,
                len(rev),
            )
            continue

        start_utc, end_utc, end_local = window
        raw_detail_note = (
            rev.get("_raw_detail_note")
            if rev.get("_raw_detail_note") is not None
            else rev.get("detail_note")
        )
        raw_activity = (
            rev.get("_raw_activity")
            if rev.get("_raw_activity") is not None
            else rev.get("activity")
        )
        full_detail_note = _clean_single_line(raw_detail_note, max_chars=None)
        full_activity = _clean_single_line(raw_activity, max_chars=None)

        detail_matches = _text_has_revision_fulfillment_cue(full_detail_note, user_name=user_name)
        activity_matches = _text_has_revision_fulfillment_cue(full_activity, user_name=user_name)
        raw_room = rev.get("room_id") if rev.get("room_id") is not None else rev.get("target_room_id")
        room_id = str(raw_room).strip() if isinstance(raw_room, str) and raw_room.strip() else None

        topic_text = f"{full_activity} {full_detail_note}".strip()
        parsed_slots.append(
            {
                "start_utc": start_utc,
                "end_utc": end_utc,
                "end_local": end_local,
                "room_id": room_id,
                "matched": bool(detail_matches or activity_matches),
                "purpose": full_detail_note if detail_matches else full_activity,
                "topic_text": topic_text,
            }
        )

    if not parsed_slots:
        return []

    parsed_slots.sort(key=lambda item: (item["start_utc"], item["end_utc"]))

    # Extend each matched slot across immediately contiguous same-room follow-up slots
    # ONLY when the follow-up slot continues the same activity chain (stopping immediately
    # on unrelated follow-up activities such as cooking -> meeting even when matched=False).
    candidates: list[dict[str, Any]] = []
    for idx, slot in enumerate(parsed_slots):
        if not slot["matched"]:
            continue
        run_end_utc: datetime = slot["end_utc"]
        run_end_local: datetime = slot["end_local"]
        run_room = slot["room_id"]
        if run_room is not None:
            for nxt in parsed_slots[idx + 1 :]:
                if nxt["start_utc"] > run_end_utc:
                    break
                if nxt["room_id"] != run_room:
                    if nxt["start_utc"] == run_end_utc:
                        break
                    continue
                if not _is_same_activity_continuation(slot, nxt):
                    break
                if nxt["end_utc"] > run_end_utc:
                    run_end_utc = nxt["end_utc"]
                    run_end_local = nxt["end_local"]
        candidates.append(
            {
                "start_utc": slot["start_utc"],
                "end_utc": run_end_utc,
                "end_local": run_end_local,
                "purpose": slot["purpose"],
                "topic_text": slot["topic_text"],
                "room_id": run_room,
            }
        )

    if not candidates:
        return []

    # Collapse contiguous/overlapping matching segments ONLY when they share the same
    # non-empty room_id AND belong to the same reminder/activity topic.
    candidates.sort(key=lambda item: (item["start_utc"], item["end_utc"]))
    collapsed: list[dict[str, Any]] = []
    for cand in candidates:
        can_merge = (
            bool(collapsed)
            and cand["start_utc"] <= collapsed[-1]["end_utc"]
            and cand["room_id"] is not None
            and cand["room_id"] == collapsed[-1]["room_id"]
            and _are_promises_same_topic(
                {"purpose": collapsed[-1]["topic_text"]},
                {"purpose": cand["topic_text"]},
                strict=False,
            )
        )
        if can_merge:
            if cand["end_utc"] >= collapsed[-1]["end_utc"]:
                collapsed[-1] = cand
        else:
            collapsed.append(cand)

    min_allowed_utc = now_dt - timedelta(seconds=_FALLBACK_PAST_GRACE_SECONDS)
    results: list[dict[str, Any]] = []
    for cand in collapsed:
        end_utc: datetime = cand["end_utc"]
        end_local: datetime = cand["end_local"]
        if end_utc <= min_allowed_utc:
            logger.debug(
                "Skipping fallback promise for %s: slot end %s is not in future (now=%s)",
                char_id,
                _format_utc_iso(end_utc),
                _format_utc_iso(now_dt),
            )
            continue

        normalized = normalize_promise_item(
            {
                "local_date": end_local.strftime("%Y-%m-%d"),
                "trigger_time": end_local.strftime("%H:%M"),
                "purpose": cand["purpose"],
                "target_room_id": cand["room_id"],
                "source": "fallback_revision",
            },
            character_id=char_id,
            tz=tz,
            now_utc=now_dt,
            valid_room_ids=None,
            source_room_key=source_room_key,
            source_message_id=source_message_id,
            reply_message_id=reply_message_id,
            user_name=user_name,
        )
        if normalized is not None:
            results.append(normalized)

    return results


# ---------------------------------------------------------------------------
# Internal & in-transaction atomic JSON store helpers (corrupt-JSON tolerant)
# ---------------------------------------------------------------------------


def _decode_promises_json(raw_value: Any) -> list[dict[str, Any]]:
    if raw_value is None:
        return []
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            logger.warning(
                "Corrupt JSON in system_config.%s (%s); recovering as empty list",
                USER_PROMISES_CONFIG_KEY,
                type(exc).__name__,
            )
            return []
    else:
        parsed = raw_value

    if not isinstance(parsed, list):
        logger.warning(
            "Unexpected JSON type in system_config.%s: expected list, got %s; recovering as empty list",
            USER_PROMISES_CONFIG_KEY,
            type(parsed).__name__,
        )
        return []

    items: list[dict[str, Any]] = []
    dropped = 0
    for elem in parsed:
        if isinstance(elem, dict):
            items.append(dict(elem))
        else:
            dropped += 1
    if dropped:
        logger.warning(
            "Dropped %d non-dict entries while loading system_config.%s",
            dropped,
            USER_PROMISES_CONFIG_KEY,
        )
    return items


async def read_user_promises_in_conn(conn: Any) -> list[dict[str, Any]]:
    """Read stored promise list inside a caller-owned SQLite connection/transaction.

    Never acquires ``_DB_LOCKS``.
    """
    async with conn.execute(
        "SELECT value_json FROM system_config WHERE key = ?",
        (USER_PROMISES_CONFIG_KEY,),
    ) as cur:
        row = await cur.fetchone()
    if row is None:
        return []
    return _decode_promises_json(row["value_json"])


async def get_user_promise_in_conn(conn: Any, promise_id: str) -> dict[str, Any] | None:
    """Lookup a single promise inside a caller-owned SQLite connection/transaction.

    Never acquires ``_DB_LOCKS``.
    """
    pid = str(promise_id or "").strip()
    if not pid:
        return None
    items = await read_user_promises_in_conn(conn)
    for item in items:
        if str(item.get("id") or "") == pid:
            return dict(item)
    return None


async def _read_promises_db(db: Database) -> list[dict[str, Any]]:
    row = await db.fetchone(
        "SELECT value_json FROM system_config WHERE key = ?",
        (USER_PROMISES_CONFIG_KEY,),
    )
    if row is None:
        return []
    return _decode_promises_json(row["value_json"])


async def get_user_promise(db: Database, promise_id: str) -> dict[str, Any] | None:
    """Read-only lookup of a single promise by ID."""
    pid = str(promise_id or "").strip()
    if not pid:
        return None
    items = await _read_promises_db(db)
    for item in items:
        if str(item.get("id") or "") == pid:
            return dict(item)
    return None


async def _write_promises_conn(
    conn: Any,
    items: list[dict[str, Any]],
    *,
    now_iso: str,
) -> None:
    payload = json.dumps(items, ensure_ascii=False)
    await conn.execute(
        """
        INSERT INTO system_config (key, value_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
        """,
        (USER_PROMISES_CONFIG_KEY, payload, now_iso),
    )


async def mark_user_promise_delivered_in_conn(
    conn: Any,
    promise_id: str,
    *,
    delivered_message_id: int,
    now_iso: str,
    expected_status: str = "pending",
    expected_updated_at: str | None = None,
) -> tuple[bool, dict[str, Any] | None]:
    """Atomically mark a promise ``delivered`` inside a caller-held ``write_transaction()``.

    Enforces CAS on ``expected_status`` (and optional ``expected_updated_at``) and NEVER
    acquires ``_DB_LOCKS``.
    """
    pid = str(promise_id or "").strip()
    if not pid:
        return False, None

    expected_clean = str(expected_status or "").strip()
    if expected_clean not in VALID_PROMISE_STATUSES:
        raise ValueError(f"Invalid expected_status: {expected_status!r}")

    effective_now_iso = str(now_iso or "").strip() or _format_utc_iso(_ensure_utc(None))
    items = await read_user_promises_in_conn(conn)
    target: dict[str, Any] | None = None
    for item in items:
        if str(item.get("id") or "") == pid:
            target = item
            break

    if target is None:
        logger.info("mark_user_promise_delivered_in_conn: promise not found")
        return False, None

    current_status = str(target.get("status") or "").strip()
    if current_status != expected_clean:
        logger.info(
            "Rejected mark_user_promise_delivered_in_conn for id=%s: current status=%r != expected_status=%r",
            pid,
            current_status,
            expected_clean,
        )
        return False, dict(target)

    if expected_updated_at is not None:
        current_updated = str(target.get("updated_at") or "").strip()
        if current_updated != str(expected_updated_at).strip():
            logger.info(
                "Rejected mark_user_promise_delivered_in_conn for id=%s: updated_at mismatch",
                pid,
            )
            return False, dict(target)

    target["status"] = "delivered"
    target["delivered_message_id"] = int(delivered_message_id)
    target["updated_at"] = effective_now_iso
    await _write_promises_conn(conn, items, now_iso=effective_now_iso)
    return True, dict(target)


async def cancel_user_promise_in_conn(
    conn: Any,
    promise_id: str,
    *,
    status: str,
    now_iso: str,
    expected_status: str = "pending",
) -> tuple[bool, dict[str, Any] | None]:
    """Atomically cancel a promise inside a caller-held ``write_transaction()``.

    Enforces CAS on ``expected_status`` and NEVER acquires ``_DB_LOCKS``.
    """
    pid = str(promise_id or "").strip()
    if not pid:
        return False, None

    cancel_status = str(status or "").strip()
    if cancel_status not in VALID_PROMISE_STATUSES or cancel_status == "pending":
        raise ValueError(f"Invalid cancel promise status: {status!r}")

    expected_clean = str(expected_status or "").strip()
    if expected_clean not in VALID_PROMISE_STATUSES:
        raise ValueError(f"Invalid expected_status: {expected_status!r}")

    effective_now_iso = str(now_iso or "").strip() or _format_utc_iso(_ensure_utc(None))
    items = await read_user_promises_in_conn(conn)
    target: dict[str, Any] | None = None
    for item in items:
        if str(item.get("id") or "") == pid:
            target = item
            break

    if target is None:
        logger.info("cancel_user_promise_in_conn: promise not found")
        return False, None

    current_status = str(target.get("status") or "").strip()
    if current_status != expected_clean:
        logger.info(
            "Rejected cancel_user_promise_in_conn for id=%s: current status=%r != expected_status=%r",
            pid,
            current_status,
            expected_clean,
        )
        return False, dict(target)

    target["status"] = cancel_status
    target["updated_at"] = effective_now_iso
    await _write_promises_conn(conn, items, now_iso=effective_now_iso)
    return True, dict(target)


def _record_timestamp(item: dict[str, Any], *fields: str) -> datetime:
    for field in fields:
        dt = _parse_utc_iso(item.get(field))
        if dt is not None:
            return dt
    return datetime.min.replace(tzinfo=timezone.utc)


def _prepare_incoming_promise(
    raw: dict[str, Any],
    *,
    character_id: str,
    now_iso: str,
    user_name: str = "",
) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        logger.warning("Ignoring non-dict promise during upsert for %s", character_id)
        return None
    trigger_dt = _parse_utc_iso(raw.get("trigger_at_utc"))
    if trigger_dt is None:
        logger.warning(
            "Ignoring promise without valid trigger_at_utc during upsert for %s",
            character_id,
        )
        return None
    full_purpose = _clean_single_line(raw.get("purpose"), max_chars=None)
    if not full_purpose:
        logger.warning("Ignoring promise without purpose during upsert for %s", character_id)
        return None
    if _is_third_party_promise_purpose(full_purpose, user_name=user_name):
        logger.info("Ignoring third-party agent promise during upsert for %s", character_id)
        return None
    purpose = _truncate_purpose_preserving_notify_clause(
        full_purpose,
        max_chars=_MAX_PURPOSE_CHARS,
        user_name=user_name,
    )

    item = dict(raw)
    raw_id = item.get("id")
    item["id"] = str(raw_id).strip() if isinstance(raw_id, str) and raw_id.strip() else f"prm_{uuid.uuid4().hex[:12]}"
    item["character_id"] = character_id
    item["trigger_at_utc"] = _format_utc_iso(trigger_dt)
    item["purpose"] = purpose
    item["status"] = "pending"
    item["attempts"] = max(0, _safe_int(item.get("attempts"), 0))
    item["replaces_promise_id"] = _extract_replaces_promise_id(raw)
    item.setdefault("last_attempt_at", None)
    raw_last_err = item.get("last_error")
    if raw_last_err is None or (isinstance(raw_last_err, str) and not raw_last_err.strip()):
        item["last_error"] = None
    else:
        item["last_error"] = sanitize_promise_error_code(str(raw_last_err))
    item.setdefault("delivered_message_id", None)
    item.setdefault("target_room_id", None)
    item.setdefault("source_room_key", "")
    item.setdefault("source_message_id", None)
    item.setdefault("reply_message_id", None)
    item["created_at"] = item.get("created_at") or now_iso
    item["updated_at"] = now_iso
    return item


def _prune_promises_store(
    items: list[dict[str, Any]],
    *,
    now_dt: datetime,
) -> list[dict[str, Any]]:
    """Prune stale terminal records (>48h) and trim oldest terminal entries above MAX_STORED_PROMISES.

    Never deletes unexpired ``pending`` promises.
    """
    terminal_cutoff = now_dt - timedelta(hours=_TERMINAL_RETENTION_HOURS)
    retained: list[dict[str, Any]] = []
    pruned_old_terminal = 0
    for item in items:
        if item.get("status") != "pending":
            ts = _record_timestamp(item, "updated_at", "created_at", "trigger_at_utc")
            if ts < terminal_cutoff:
                pruned_old_terminal += 1
                continue
        retained.append(item)

    if pruned_old_terminal:
        logger.debug("Pruned %d terminal promises older than %dh", pruned_old_terminal, _TERMINAL_RETENTION_HOURS)

    if len(retained) <= MAX_STORED_PROMISES:
        return retained

    excess = len(retained) - MAX_STORED_PROMISES
    terminal_indices = [idx for idx, item in enumerate(retained) if item.get("status") != "pending"]
    terminal_indices.sort(
        key=lambda idx: (
            _record_timestamp(retained[idx], "updated_at", "created_at", "trigger_at_utc"),
            idx,
        )
    )
    drop_indices = set(terminal_indices[:excess])

    remaining_excess = excess - len(drop_indices)
    if remaining_excess > 0:
        stale_cutoff = now_dt - timedelta(minutes=PROMISE_EXPIRE_GRACE_MINUTES)
        stale_pending_indices = [
            idx
            for idx, item in enumerate(retained)
            if idx not in drop_indices
            and item.get("status") == "pending"
            and _record_timestamp(item, "trigger_at_utc") < stale_cutoff
        ]
        stale_pending_indices.sort(
            key=lambda idx: (
                _record_timestamp(retained[idx], "trigger_at_utc", "created_at"),
                idx,
            )
        )
        drop_indices.update(stale_pending_indices[:remaining_excess])

    final_items = [item for idx, item in enumerate(retained) if idx not in drop_indices]
    if len(final_items) > MAX_STORED_PROMISES:
        logger.warning(
            "Preserving %d unexpired pending promises above MAX_STORED_PROMISES=%d to avoid dropping active reminders",
            len(final_items),
            MAX_STORED_PROMISES,
        )
    return final_items


# ---------------------------------------------------------------------------
# Public async persistence API
# ---------------------------------------------------------------------------


def _is_within_cancel_source_cap(existing: dict[str, Any], max_source_message_id: int | None) -> bool:
    if max_source_message_id is None:
        return True
    ex_src_mid = _parse_strict_int(existing.get("source_message_id"))
    if ex_src_mid is not None and ex_src_mid > max_source_message_id:
        return False
    return True


def _is_newer_generation_promise(
    existing: dict[str, Any],
    *,
    incoming_src_mid: int | None,
    max_cancel_src_mid: int | None,
    scope_id_set: set[str] | None,
) -> bool:
    """Return True when ``existing`` belongs to a strictly newer turn than the current upsert."""
    ex_id = str(existing.get("id") or "")
    ex_src_mid = _parse_strict_int(existing.get("source_message_id"))
    if ex_src_mid is not None and incoming_src_mid is not None and ex_src_mid > incoming_src_mid:
        return True
    if ex_src_mid is not None and max_cancel_src_mid is not None and ex_src_mid > max_cancel_src_mid:
        return True
    if scope_id_set is not None and ex_id not in scope_id_set:
        return True
    return False


async def upsert_user_promises(
    db: Database,
    *,
    character_id: str,
    new_promises: list[dict[str, Any]],
    cancel_existing: bool = False,
    cancel_promise_ids: list[str] | None = None,
    cancel_scope_ids: Iterable[str] | None = None,
    cancel_max_source_message_id: int | None = None,
    allow_topic_reschedule: bool = False,
    now_utc: datetime | None = None,
    user_name: str = "",
) -> list[dict[str, Any]]:
    """Atomically upsert user promises for ``character_id`` with scoped cancel, CAS & dedupe."""
    char_id = str(character_id or "").strip()
    if not char_id:
        logger.warning("Skipping upsert_user_promises: empty character_id")
        return []

    now_dt = _ensure_utc(now_utc)
    now_iso = _format_utc_iso(now_dt)

    target_cancel_ids = {
        str(pid).strip() for pid in (cancel_promise_ids or []) if isinstance(pid, str) and pid.strip()
    }
    scope_id_set: set[str] | None = (
        {str(pid).strip() for pid in cancel_scope_ids if isinstance(pid, str) and pid.strip()}
        if cancel_scope_ids is not None
        else None
    )
    max_cancel_src_mid = (
        _parse_strict_int(cancel_max_source_message_id)
        if cancel_max_source_message_id is not None
        else None
    )

    prepared_new: list[dict[str, Any]] = []
    for raw in new_promises or []:
        item = _prepare_incoming_promise(
            raw,
            character_id=char_id,
            now_iso=now_iso,
            user_name=user_name,
        )
        if item is not None:
            prepared_new.append(item)

    if not cancel_existing and not target_cancel_ids and not prepared_new:
        return []

    supersede_window = timedelta(minutes=PROMISE_SUPERSEDE_WINDOW_MINUTES)

    async with _get_db_lock(db):
        async with db.write_transaction() as conn:
            items = await read_user_promises_in_conn(conn)

            # 1. Optional cancellation:
            #    - Targeted `cancel_promise_ids` cancels ONLY matching pending promises of this
            #      character (and never newer items with source_message_id > cancel_max_source_message_id).
            #    - Bulk `cancel_existing=True` respects optional `cancel_scope_ids` (even empty set -> 0 cancelled)
            #      and `cancel_max_source_message_id` so stale late-arriving turns never delete newer promises.
            cancelled_count = 0
            if target_cancel_ids:
                for existing in items:
                    if (
                        existing.get("character_id") == char_id
                        and existing.get("status") == "pending"
                        and str(existing.get("id") or "") in target_cancel_ids
                    ):
                        if not _is_within_cancel_source_cap(existing, max_cancel_src_mid):
                            logger.info(
                                "Skipping targeted cancel for newer promise id=%s (character_id=%s)",
                                existing.get("id"),
                                char_id,
                            )
                            continue
                        existing["status"] = "cancelled_by_user"
                        existing["updated_at"] = now_iso
                        cancelled_count += 1
                if cancelled_count:
                    logger.info(
                        "Cancelled %d targeted pending user promise(s) for character_id=%s",
                        cancelled_count,
                        char_id,
                    )
            elif cancel_existing:
                for existing in items:
                    if existing.get("character_id") != char_id or existing.get("status") != "pending":
                        continue
                    ex_id = str(existing.get("id") or "")
                    if scope_id_set is not None and ex_id not in scope_id_set:
                        continue
                    if not _is_within_cancel_source_cap(existing, max_cancel_src_mid):
                        logger.info(
                            "Skipping bulk cancel for newer promise id=%s (character_id=%s)",
                            ex_id,
                            char_id,
                        )
                        continue
                    existing["status"] = "cancelled_by_user"
                    existing["updated_at"] = now_iso
                    cancelled_count += 1
                if cancelled_count:
                    logger.info(
                        "Cancelled %d pending user promise(s) for character_id=%s",
                        cancelled_count,
                        char_id,
                    )

            pre_existing_ids = {str(x.get("id") or "") for x in items}
            inserted_batch: list[dict[str, Any]] = []

            # 2. Insert each new promise:
            #    - Explicit `replaces_promise_id`: STRICT target CAS + generational protection.
            #      Target MUST exist in `pre_existing_ids` with same `character_id`,
            #      `status == "pending"`, and MUST NOT belong to a newer turn (`source_message_id`
            #      > incoming/cap or outside `cancel_scope_ids`); otherwise drop this stale
            #      replacement without inserting or superseding. When valid, supersede ONLY that
            #      target ID (never touching unrelated promises).
            #    - Without `replaces_promise_id`: supersede pre-existing pending promises on
            #      (a) same source_message_id (idempotent re-run),
            #      (b) ±15 min window + same topic,
            #      (c) same local_date + strict same topic ONLY when `allow_topic_reschedule=True`.
            for incoming in prepared_new:
                new_trigger_dt = _parse_utc_iso(incoming["trigger_at_utc"])
                assert new_trigger_dt is not None  # validated in _prepare_incoming_promise
                new_src_mid = incoming.get("source_message_id")
                new_src_mid_int = _parse_strict_int(new_src_mid)
                replaces_id = incoming.get("replaces_promise_id")
                new_local_date = str(incoming.get("local_date") or "").strip()

                existing_ids = {str(x.get("id") or "") for x in items}
                if incoming["id"] in existing_ids:
                    incoming["id"] = f"prm_{uuid.uuid4().hex[:12]}"

                if replaces_id:
                    target_existing: dict[str, Any] | None = None
                    matched_status = "missing"
                    for existing in items:
                        ex_id = str(existing.get("id") or "")
                        if ex_id == replaces_id and existing.get("character_id") == char_id:
                            matched_status = str(existing.get("status") or "unknown")
                            if ex_id in pre_existing_ids and matched_status == "pending":
                                target_existing = existing
                            break

                    if target_existing is None:
                        logger.info(
                            "Dropping stale replacement promise for character_id=%s: "
                            "target_matched=%s target_status=%s",
                            char_id,
                            matched_status != "missing",
                            matched_status,
                        )
                        continue

                    if _is_newer_generation_promise(
                        target_existing,
                        incoming_src_mid=new_src_mid_int,
                        max_cancel_src_mid=max_cancel_src_mid,
                        scope_id_set=scope_id_set,
                    ):
                        logger.info(
                            "Dropping stale replacement promise for character_id=%s: "
                            "target id=%s belongs to newer generation",
                            char_id,
                            target_existing.get("id"),
                        )
                        continue

                    # Also prevent a stale turn replacing an older ID from colliding inside ±15m
                    # with an already-committed newer generation promise on the same topic.
                    newer_window_conflict_id: str | None = None
                    for existing in items:
                        if existing.get("character_id") != char_id or existing.get("status") != "pending":
                            continue
                        ex_id = str(existing.get("id") or "")
                        if ex_id not in pre_existing_ids or ex_id == str(target_existing.get("id") or ""):
                            continue
                        if not _is_newer_generation_promise(
                            existing,
                            incoming_src_mid=new_src_mid_int,
                            max_cancel_src_mid=max_cancel_src_mid,
                            scope_id_set=scope_id_set,
                        ):
                            continue
                        ex_trigger_dt = _parse_utc_iso(existing.get("trigger_at_utc"))
                        if (
                            ex_trigger_dt is not None
                            and abs(ex_trigger_dt - new_trigger_dt) <= supersede_window
                            and _are_promises_same_topic(existing, incoming, strict=False)
                        ):
                            newer_window_conflict_id = ex_id
                            break

                    if newer_window_conflict_id is not None:
                        logger.info(
                            "Dropping stale replacement promise for character_id=%s: "
                            "superseded by newer pending id=%s",
                            char_id,
                            newer_window_conflict_id,
                        )
                        continue

                    target_existing["status"] = "superseded"
                    target_existing["updated_at"] = now_iso
                    logger.info(
                        "Superseded targeted pending promise id=%s for character_id=%s (replace=True)",
                        target_existing.get("id"),
                        char_id,
                    )
                    items.append(incoming)
                    inserted_batch.append(incoming)
                    continue

                # Pass A: Generational protection — never let a late/stale turn supersede or
                # duplicate a newer pending promise created after this turn's snapshot or message.
                stale_conflict_id: str | None = None
                for existing in items:
                    if existing.get("character_id") != char_id or existing.get("status") != "pending":
                        continue
                    ex_id = str(existing.get("id") or "")
                    if ex_id not in pre_existing_ids:
                        continue

                    if not _is_newer_generation_promise(
                        existing,
                        incoming_src_mid=new_src_mid_int,
                        max_cancel_src_mid=max_cancel_src_mid,
                        scope_id_set=scope_id_set,
                    ):
                        continue

                    ex_trigger_dt = _parse_utc_iso(existing.get("trigger_at_utc"))
                    ex_local_date = str(existing.get("local_date") or "").strip()
                    conflict_window = (
                        ex_trigger_dt is not None
                        and abs(ex_trigger_dt - new_trigger_dt) <= supersede_window
                        and _are_promises_same_topic(existing, incoming, strict=False)
                    )
                    conflict_same_day = (
                        bool(new_local_date)
                        and ex_local_date == new_local_date
                        and _are_promises_same_topic(existing, incoming, strict=True)
                    )
                    if conflict_window or conflict_same_day:
                        stale_conflict_id = ex_id
                        break

                if stale_conflict_id is not None:
                    logger.info(
                        "Dropping stale incoming promise for character_id=%s: "
                        "superseded by newer pending id=%s",
                        char_id,
                        stale_conflict_id,
                    )
                    continue

                # Pass B: Normal supersede against eligible (non-newer) pre-existing pending promises.
                for existing in items:
                    if existing.get("character_id") != char_id or existing.get("status") != "pending":
                        continue
                    ex_id = str(existing.get("id") or "")
                    if ex_id not in pre_existing_ids:
                        continue

                    if _is_newer_generation_promise(
                        existing,
                        incoming_src_mid=new_src_mid_int,
                        max_cancel_src_mid=max_cancel_src_mid,
                        scope_id_set=scope_id_set,
                    ):
                        continue

                    same_preexisting_msg = (
                        new_src_mid is not None and existing.get("source_message_id") == new_src_mid
                    )

                    ex_trigger_dt = _parse_utc_iso(existing.get("trigger_at_utc"))
                    within_window_same_topic = (
                        ex_trigger_dt is not None
                        and abs(ex_trigger_dt - new_trigger_dt) <= supersede_window
                        and _are_promises_same_topic(existing, incoming, strict=False)
                    )

                    ex_local_date = str(existing.get("local_date") or "").strip()
                    same_day_reschedule_topic = (
                        bool(allow_topic_reschedule)
                        and bool(new_local_date)
                        and ex_local_date == new_local_date
                        and _are_promises_same_topic(existing, incoming, strict=True)
                    )

                    if same_preexisting_msg or within_window_same_topic or same_day_reschedule_topic:
                        existing["status"] = "superseded"
                        existing["updated_at"] = now_iso
                        logger.info(
                            "Superseded pending promise id=%s for character_id=%s "
                            "(same_msg=%s window_topic=%s same_day_topic=%s)",
                            ex_id,
                            char_id,
                            same_preexisting_msg,
                            within_window_same_topic,
                            same_day_reschedule_topic,
                        )

                items.append(incoming)
                inserted_batch.append(incoming)

            # 3. Enforce per-character pending cap by evicting earliest-created pending promises.
            char_pending_indices = [
                idx
                for idx, item in enumerate(items)
                if item.get("character_id") == char_id and item.get("status") == "pending"
            ]
            if len(char_pending_indices) > MAX_PENDING_PER_CHAR:
                char_pending_indices.sort(
                    key=lambda idx: (
                        _record_timestamp(items[idx], "created_at", "updated_at"),
                        idx,
                    )
                )
                overflow = len(char_pending_indices) - MAX_PENDING_PER_CHAR
                for evict_idx in char_pending_indices[:overflow]:
                    evicted = items[evict_idx]
                    evicted["status"] = "superseded"
                    evicted["updated_at"] = now_iso
                    logger.info(
                        "Evicted oldest pending promise id=%s for character_id=%s (cap=%d)",
                        evicted.get("id"),
                        char_id,
                        MAX_PENDING_PER_CHAR,
                    )

            # 4. Prune old (>48h) and excess terminal records while preserving all unexpired pending.
            before_prune_len = len(items)
            items = _prune_promises_store(items, now_dt=now_dt)

            if cancelled_count > 0 or inserted_batch or len(items) != before_prune_len:
                await _write_promises_conn(conn, items, now_iso=now_iso)

    saved_active = [dict(item) for item in inserted_batch if item.get("status") == "pending"]
    return saved_active


async def list_due_user_promises(
    db: Database,
    *,
    now_utc: datetime | None = None,
    character_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return pending promises due at or before ``now_utc`` that are not in retry cooldown."""
    now_dt = _ensure_utc(now_utc)
    char_filter = str(character_id).strip() if character_id is not None else None
    cooldown_seconds = PROMISE_RETRY_COOLDOWN_MINUTES * 60

    items = await _read_promises_db(db)
    due_pairs: list[tuple[datetime, datetime, str, dict[str, Any]]] = []

    for item in items:
        if item.get("status") != "pending":
            continue
        if char_filter is not None and str(item.get("character_id") or "") != char_filter:
            continue

        trigger_dt = _parse_utc_iso(item.get("trigger_at_utc"))
        if trigger_dt is None:
            logger.warning("Skipping due check for promise id=%s with invalid trigger_at_utc", item.get("id"))
            continue
        if trigger_dt > now_dt:
            continue

        attempts = max(0, _safe_int(item.get("attempts"), 0))
        if attempts >= PROMISE_MAX_ATTEMPTS:
            logger.debug(
                "Skipping promise id=%s in list_due_user_promises: attempts=%d reached max=%d",
                item.get("id"),
                attempts,
                PROMISE_MAX_ATTEMPTS,
            )
            continue

        if attempts > 0:
            last_attempt_dt = _parse_utc_iso(item.get("last_attempt_at"))
            if last_attempt_dt is not None:
                elapsed_seconds = (now_dt - last_attempt_dt).total_seconds()
                if elapsed_seconds < cooldown_seconds:
                    logger.debug(
                        "Skipping promise id=%s in retry cooldown (elapsed=%.1fs < %ds)",
                        item.get("id"),
                        elapsed_seconds,
                        cooldown_seconds,
                    )
                    continue

        created_dt = _parse_utc_iso(item.get("created_at")) or trigger_dt
        due_pairs.append((trigger_dt, created_dt, str(item.get("id") or ""), dict(item)))

    due_pairs.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
    return [entry[3] for entry in due_pairs]


async def list_pending_user_promises(
    db: Database,
    *,
    character_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return all currently ``pending`` user promises ordered by ``trigger_at_utc ASC``."""
    char_filter = str(character_id).strip() if character_id is not None else None
    items = await _read_promises_db(db)

    pending_pairs: list[tuple[datetime, datetime, str, dict[str, Any]]] = []
    for item in items:
        if item.get("status") != "pending":
            continue
        if char_filter is not None and str(item.get("character_id") or "") != char_filter:
            continue
        trigger_dt = _record_timestamp(item, "trigger_at_utc", "created_at")
        created_dt = _record_timestamp(item, "created_at", "trigger_at_utc")
        pending_pairs.append((trigger_dt, created_dt, str(item.get("id") or ""), dict(item)))

    pending_pairs.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
    return [entry[3] for entry in pending_pairs]


def _is_pending_item_stale(
    item: dict[str, Any],
    *,
    now_dt: datetime,
    grace_delta: timedelta,
) -> bool:
    if item.get("status") != "pending":
        return False
    trigger_dt = _parse_utc_iso(item.get("trigger_at_utc"))
    if trigger_dt is None:
        return True
    return (now_dt - trigger_dt) > grace_delta


async def update_user_promise_status(
    db: Database,
    promise_id: str,
    *,
    status: str | None = None,
    delivered_message_id: int | None = None,
    increment_attempts: bool = False,
    last_error: str | None = None,
    now_utc: datetime | None = None,
    expected_status: str | None = "pending",
) -> dict[str, Any] | None:
    """Atomically update a single promise's status, delivery receipt, or retry attempt state.

    By default enforces CAS guard ``expected_status="pending"`` so concurrent cancellation
    or superseding cannot be overwritten or resurrected by an in-flight delivery task.
    All persisted ``last_error`` values are sanitized via :func:`sanitize_promise_error_code`.
    """
    pid = str(promise_id or "").strip()
    if not pid:
        return None

    explicit_status: str | None = None
    if status is not None:
        candidate_status = str(status).strip() if isinstance(status, str) else ""
        if candidate_status not in VALID_PROMISE_STATUSES:
            raise ValueError(f"Invalid user promise status: {status!r}")
        explicit_status = candidate_status

    expected_clean: str | None = None
    if expected_status is not None:
        candidate_expected = str(expected_status).strip() if isinstance(expected_status, str) else ""
        if candidate_expected not in VALID_PROMISE_STATUSES:
            raise ValueError(f"Invalid expected_status: {expected_status!r}")
        expected_clean = candidate_expected

    now_dt = _ensure_utc(now_utc)
    now_iso = _format_utc_iso(now_dt)

    async with _get_db_lock(db):
        async with db.write_transaction() as conn:
            items = await read_user_promises_in_conn(conn)
            target: dict[str, Any] | None = None
            for item in items:
                if str(item.get("id") or "") == pid:
                    target = item
                    break

            if target is None:
                logger.debug("update_user_promise_status: promise not found")
                return None

            current_status = str(target.get("status") or "").strip()
            if expected_clean is not None and current_status != expected_clean:
                logger.info(
                    "Rejected update_user_promise_status for id=%s: current status=%r != expected_status=%r "
                    "(requested=%r, increment_attempts=%s)",
                    pid,
                    current_status,
                    expected_clean,
                    explicit_status,
                    increment_attempts,
                )
                return dict(target)

            if increment_attempts:
                target["attempts"] = max(0, _safe_int(target.get("attempts"), 0)) + 1
                target["last_attempt_at"] = now_iso

            if delivered_message_id is not None:
                target["delivered_message_id"] = int(delivered_message_id)

            if last_error is not None:
                raw_err = str(last_error).strip()
                target["last_error"] = sanitize_promise_error_code(raw_err) if raw_err else None

            explicit_terminal = explicit_status is not None and explicit_status != "pending"
            if explicit_terminal:
                target["status"] = explicit_status
            elif increment_attempts and _safe_int(target.get("attempts"), 0) >= PROMISE_MAX_ATTEMPTS:
                target["status"] = "failed"
                logger.warning(
                    "Promise id=%s reached max attempts (%d); marking failed",
                    pid,
                    PROMISE_MAX_ATTEMPTS,
                )
            elif explicit_status is not None:
                target["status"] = explicit_status

            target["updated_at"] = now_iso
            await _write_promises_conn(conn, items, now_iso=now_iso)
            return dict(target)


async def expire_stale_user_promises(
    db: Database,
    *,
    now_utc: datetime | None = None,
    grace_minutes: int = PROMISE_EXPIRE_GRACE_MINUTES,
) -> list[dict[str, Any]]:
    """Atomically mark overdue pending promises older than ``grace_minutes`` as ``expired``.

    Performs a lock-free read-only pre-scan first so idle minutes never acquire the SQLite
    write lock.
    """
    now_dt = _ensure_utc(now_utc)
    now_iso = _format_utc_iso(now_dt)
    grace_delta = timedelta(minutes=max(0, int(grace_minutes)))

    snapshot = await _read_promises_db(db)
    if not any(_is_pending_item_stale(item, now_dt=now_dt, grace_delta=grace_delta) for item in snapshot):
        return []

    async with _get_db_lock(db):
        async with db.write_transaction() as conn:
            items = await read_user_promises_in_conn(conn)
            expired: list[dict[str, Any]] = []

            for item in items:
                if not _is_pending_item_stale(item, now_dt=now_dt, grace_delta=grace_delta):
                    continue
                trigger_dt = _parse_utc_iso(item.get("trigger_at_utc"))
                item["status"] = "expired"
                if trigger_dt is None:
                    item["last_error"] = item.get("last_error") or "invalid_trigger_at_utc"
                item["updated_at"] = now_iso
                expired.append(dict(item))

            if expired:
                await _write_promises_conn(conn, items, now_iso=now_iso)
                logger.info(
                    "Expired %d stale user promise(s) past grace=%d min",
                    len(expired),
                    max(0, int(grace_minutes)),
                )

            return expired


async def cancel_pending_user_promises_for_character(
    db: Database,
    character_id: str,
    *,
    reason: str = "character_disabled",
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Atomically cancel all ``pending`` promises for ``character_id`` (``_DB_LOCKS -> write_transaction``).

    Marks matching pending records as ``status="cancelled_by_user"`` with a sanitized
    ``last_error`` code (default ``"character_disabled"``) while leaving all other
    characters' promises and non-pending historical records untouched.
    """
    char_id = str(character_id or "").strip()
    if not char_id:
        logger.debug("Skipping cancel_pending_user_promises_for_character: empty character_id")
        return []

    error_code = sanitize_promise_error_code(reason, fallback="character_disabled")
    now_dt = _ensure_utc(now_utc)
    now_iso = _format_utc_iso(now_dt)

    async with _get_db_lock(db):
        async with db.write_transaction() as conn:
            items = await read_user_promises_in_conn(conn)
            cancelled: list[dict[str, Any]] = []

            for item in items:
                if str(item.get("character_id") or "") != char_id:
                    continue
                if item.get("status") != "pending":
                    continue
                item["status"] = "cancelled_by_user"
                item["last_error"] = error_code
                item["updated_at"] = now_iso
                cancelled.append(dict(item))

            if cancelled:
                await _write_promises_conn(conn, items, now_iso=now_iso)
                logger.info(
                    "Cancelled %d pending user promise(s) for character_id=%s (reason=%s)",
                    len(cancelled),
                    char_id,
                    error_code,
                )

            return cancelled
