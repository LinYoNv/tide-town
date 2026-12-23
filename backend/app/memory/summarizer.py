"""Character-isolated async memory summarizer, one-sentence curator (with undo), and hard delete.

Core invariants:
- Hard isolation by `character_id` on every SQL query, vector bucket, and graph edge.
- Recall-race fence (M3-06b): captures `character_states.input_epoch` and `source_msg_ids`
  before LLM call, supports `cancel_event`, double-checks inside the write transaction,
  and executes compensating physical delete + cursor rollback if a concurrent recall hits.
- JSON & polarity validation retries once with concrete error diagnostics; never silently drops.
- Anti-pollution gate, dual-signal imprint grading (`evidence_excerpt <= 240` + `durability='pinned'`),
  relative-to-absolute date normalization, and in-bucket cosine >= 0.92 dedup/merge.
- Hard delete physically removes the row (triggers clean FTS5, FK cascade cleans embeddings &
  graph edges) and evicts the in-memory vector bucket entry for zero cross-restart residue.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

from app.chat.timeline_service import (
    format_phone_channel_label,
    get_unread_sleep_group_floor_seq,
)
from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.memory.classifier import (
    VALID_POLARITIES,
    check_anti_pollution,
    clamp_evidence_excerpt,
    classify_atom_type,
    default_durability,
    detect_imprint_level,
    detect_polarity,
    normalize_and_validate_event_time,
    resolve_relative_dates,
    tokenize_zh,
)
from app.tv.discover import sanitize_external_media_text

logger = logging.getLogger(__name__)

VALID_TIERS = frozenset({"pinned", "atom", "episodic", "self_experience", "diary"})
VALID_MENTION_POLICIES = frozenset({"direct", "soft_echo", "tone_only", "avoid_unless_asked"})
VALID_CURATION_ACTIONS = frozenset({"supersede", "set_policy", "add_pinned", "record_feedback"})

_IMPRINT_RANK = {"normal": 0, "important": 1, "imprint": 2}
_DURABILITY_RANK = {"ephemeral": 0, "short": 1, "normal": 2, "durable": 3, "pinned": 4}
_GENERIC_SUBJECTS = frozenset({"用户", "某人", "对方", "user", "someone", ""})

_DEDUP_COSINE_THRESHOLD = 0.92
_TEXT_DEDUP_JACCARD_THRESHOLD = 0.72
_TEXT_DEDUP_STRIP_RE = re.compile(r"[\s\u3000，。！？、；：\"'“”‘’（）()【】\[\]《》<>·•\-—…,.!?;:~～]+")
_CURATION_CONFIG_KEY = "memory_curation_snapshots"
_MAX_PERSISTED_SNAPSHOTS = 50

_TV_THIRD_PARTY_ATTRIBUTION_MARKERS: tuple[str, ...] = (
    "第三方视频",
    "一起看电视",
    "一起看视频",
    "看电视",
    "看视频",
    "视频里",
    "视频中",
    "片中",
    "影片中",
    "影片里",
    "番剧里",
    "番剧中",
    "动画里",
    "动画中",
    "电影里",
    "电影中",
    "剧情里",
    "剧情中",
    "屏幕里",
    "屏幕中",
    "电视里",
    "电视上",
    "弹幕",
    "b站",
    "bilibili",
    "抖音",
    "up主",
    "伴看",
    "陪看",
    "观看《",
    "看了《",
    "看《",
    "分享的视频",
    "分享视频",
    "分享了《",
    "刷到视频",
    "刷到的视频",
    "刷到了《",
)
_TV_DISCUSSION_HINT_KEYWORDS: tuple[str, ...] = (
    "视频",
    "电视",
    "剧情",
    "镜头",
    "画面",
    "主角",
    "女主",
    "男主",
    "这一幕",
    "那幕",
    "那一幕",
    "片子",
    "片段",
    "番剧",
    "电影",
    "vlog",
    "博主",
    "直播",
    "剪辑",
    "台词",
    "字幕",
    "结局",
    "反转",
)
_TV_GENERIC_OVERLAP_STOPWORDS = frozenset(
    {
        "用户",
        "对方",
        "喜欢",
        "讨厌",
        "觉得",
        "感觉",
        "今天",
        "刚才",
        "刚刚",
        "一起",
        "非常",
        "特别",
        "真的",
        "有点",
        "现在",
        "然后",
        "这里",
        "那里",
    }
)


def _has_third_party_tv_attribution(text: str) -> bool:
    low = str(text or "").strip().lower()
    if not low:
        return False
    return any(marker in low for marker in _TV_THIRD_PARTY_ATTRIBUTION_MARKERS)


def _extract_tv_overlap_tokens(text: str) -> set[str]:
    if not text or not str(text).strip():
        return set()
    return {
        tok
        for tok in tokenize_zh(str(text)).split()
        if len(tok) >= 2 and tok not in _TV_GENERIC_OVERLAP_STOPWORDS
    }


def _extract_tv_share_context(raw: Any) -> tuple[str, str]:
    """Extract sanitized `(title, source_kind)` from message metadata/metadata_json when `tv_share` is present."""
    meta = _parse_json_dict(raw)
    tv_share = meta.get("tv_share")
    if not isinstance(tv_share, dict):
        return "", ""
    title = sanitize_external_media_text(tv_share.get("title"), 120)
    platform = str(tv_share.get("platform") or "").strip()
    bvid = str(tv_share.get("bvid") or "").strip()
    source_url = str(tv_share.get("source_url") or "").strip()
    if not (title or platform or bvid or source_url):
        return "", ""
    return title, f"tv_share:{platform or 'bilibili'}"


def _resolve_message_tv_context(msg: dict[str, Any]) -> tuple[str, str, bool]:
    """Resolve `(tv_title, source_kind, is_share_only)` from either `tv_message_tags` or `metadata.tv_share`."""
    tag_title = sanitize_external_media_text(msg.get("tv_title"), 120)
    tag_source = str(msg.get("source_kind") or "").strip()
    is_watch_flag = msg.get("is_tv_watch_together")
    if tag_title or tag_source:
        is_share_only = (
            bool(tag_source.startswith("tv_share:"))
            and not bool(is_watch_flag)
        )
        return tag_title, tag_source, is_share_only

    raw_meta = msg.get("metadata") if msg.get("metadata") is not None else msg.get("metadata_json")
    share_title, share_source = _extract_tv_share_context(raw_meta)
    if share_title or share_source:
        return share_title, share_source, True
    return "", "", False


def _guard_tv_memory_facts(
    parsed_payload: dict[str, Any],
    messages: list[dict[str, Any]],
) -> dict[str, Any]:
    """Post-LLM W1/W2 boundary guard preventing third-party TV plot lines from becoming durable personal facts.

    Preserves per-title provenance (`watched_titles` from `tv_message_tags` vs `shared_only_titles` from
    `metadata.tv_share` not in `watched_titles`) so mixed watch + share batches never misattribute a casually
    shared video as "watched together". Any unattributed `key_facts`, `self_experience`, or `summary` hitting
    TV context is annotated with its exact third-party provenance and downgraded to `durability='short'`,
    with warning logs (never silently dropped).
    """
    tv_entries: list[tuple[dict[str, Any], str, str, bool]] = []
    non_tv_messages: list[dict[str, Any]] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        title, src_kind, is_share_only = _resolve_message_tv_context(m)
        if title or src_kind:
            tv_entries.append((m, title, src_kind, is_share_only))
        else:
            non_tv_messages.append(m)

    if not tv_entries or not isinstance(parsed_payload, dict):
        return parsed_payload

    all_tv_batch = len(non_tv_messages) == 0

    # Per-title provenance: watched_titles take precedence over shared_only_titles if the same title was both.
    watched_titles: set[str] = {
        title for _m, title, _src_kind, is_share_only in tv_entries if title and not is_share_only
    }
    shared_only_titles: set[str] = {
        title
        for _m, title, _src_kind, is_share_only in tv_entries
        if title and is_share_only and title not in watched_titles
    }
    all_tv_share_only = all(
        (title in shared_only_titles if title else is_share_only)
        for _m, title, _src_kind, is_share_only in tv_entries
    )
    any_tv_share_only = any(
        (title in shared_only_titles if title else is_share_only)
        for _m, title, _src_kind, is_share_only in tv_entries
    )

    tv_titles: list[str] = []
    seen_titles: set[str] = set()
    # Bucket tokens by `(effective_title_or_empty, effective_is_share_only)` so untitled watched vs shared stay separate.
    tokens_by_bucket: dict[tuple[str, bool], set[str]] = {}
    watched_tokens: set[str] = set()
    shared_only_tokens: set[str] = set()
    tv_tokens: set[str] = set()

    for m, title, _src_kind, raw_is_share_only in tv_entries:
        if title and title not in seen_titles:
            seen_titles.add(title)
            tv_titles.append(title)
        eff_share_only = (title in shared_only_titles) if title else raw_is_share_only
        msg_tokens = _extract_tv_overlap_tokens(f"{title} {m.get('content') or ''}")
        tv_tokens.update(msg_tokens)
        if eff_share_only:
            shared_only_tokens.update(msg_tokens)
        else:
            watched_tokens.update(msg_tokens)
        tokens_by_bucket.setdefault((title, eff_share_only), set()).update(msg_tokens)

    # Prefer longer titles first when scanning explicit title mentions so substrings never shadow full titles.
    tv_titles_by_len = sorted(tv_titles, key=len, reverse=True)
    primary_title = tv_titles[0] if tv_titles else ""
    non_tv_tokens: set[str] = set()
    for m in non_tv_messages:
        non_tv_tokens.update(_extract_tv_overlap_tokens(str(m.get("content") or "")))
    tv_exclusive_tokens = tv_tokens - non_tv_tokens

    def _resolve_fallback_provenance(text_tokens: set[str]) -> tuple[str, bool]:
        if all_tv_share_only:
            return primary_title, True
        if not any_tv_share_only:
            return primary_title, False
        shared_ov = len(text_tokens & shared_only_tokens)
        watched_ov = len(text_tokens & watched_tokens)
        if shared_ov > watched_ov:
            return "", True
        if watched_ov > shared_ov:
            return "", False
        return "", False

    def _detect_tv_hit(text: str) -> tuple[bool, str, bool]:
        cleaned = str(text or "").strip()
        if not cleaned:
            return False, "", False
        low = cleaned.lower()

        # 1a. Exact full-title match across all titles (longest first)
        for title in tv_titles_by_len:
            if title.lower() in low:
                return True, title, (title in shared_only_titles)

        # 1b. Distinctive >=4-char title prefix span match
        for title in tv_titles_by_len:
            if len(title) >= 4:
                for span_len in (min(len(title), 6), 4):
                    if title[:span_len].lower() in low:
                        return True, title, (title in shared_only_titles)

        # 2. Pick best `(title, is_share_only)` bucket by token overlap
        text_tokens = _extract_tv_overlap_tokens(cleaned)
        best_title = ""
        best_share_only = all_tv_share_only
        best_overlap = 0
        for (bucket_title, bucket_share_only), b_toks in tokens_by_bucket.items():
            ov = len(text_tokens & b_toks)
            if ov > best_overlap:
                best_overlap = ov
                best_title = bucket_title
                best_share_only = bucket_share_only

        if best_overlap == 0:
            best_title, best_share_only = _resolve_fallback_provenance(text_tokens)

        # 3. Generic video/TV watching/sharing hint keyword
        if any(kw in low for kw in _TV_DISCUSSION_HINT_KEYWORDS):
            return True, best_title, best_share_only

        # 4. Entire batch consists solely of TV-tagged messages
        if all_tv_batch:
            return True, best_title, best_share_only

        # 5. Mixed batch: hits TV-message tokens more strongly than non-TV messages
        tv_overlap = len(text_tokens & tv_tokens)
        tv_only_overlap = len(text_tokens & tv_exclusive_tokens)
        non_tv_overlap = len(text_tokens & non_tv_tokens)
        if (
            (tv_only_overlap >= 1 and tv_overlap >= 2)
            or tv_only_overlap >= 2
            or (tv_overlap >= 1 and tv_overlap > non_tv_overlap)
        ):
            return True, best_title, best_share_only

        return False, "", False

    def _format_fact_prefix(title: str, is_share_only: bool) -> str:
        if is_share_only:
            return f"[分享第三方视频《{title}》时讨论]" if title else "[分享第三方视频时讨论]"
        return f"[观看第三方视频《{title}》时讨论]" if title else "[观看第三方视频时讨论]"

    def _format_exp_prefix(title: str, is_share_only: bool) -> str:
        if is_share_only:
            return f"（分享第三方视频《{title}》时）" if title else "（分享第三方视频时）"
        return f"（一起看第三方视频《{title}》时）" if title else "（一起看第三方视频时）"

    guarded = dict(parsed_payload)

    raw_facts = parsed_payload.get("key_facts")
    if isinstance(raw_facts, list):
        new_facts: list[Any] = []
        for idx, item in enumerate(raw_facts):
            if not isinstance(item, dict):
                new_facts.append(item)
                continue
            fact_copy = dict(item)
            fact_content = str(fact_copy.get("content") or "").strip()
            if fact_content and not _has_third_party_tv_attribution(fact_content):
                hit, matched_title, matched_share_only = _detect_tv_hit(fact_content)
                if hit:
                    prefix = _format_fact_prefix(matched_title, matched_share_only)
                    fact_copy["content"] = f"{prefix} {fact_content}"
                    fact_copy["durability"] = "short"
                    fact_copy["_tv_guarded"] = True
                    logger.warning(
                        "TV memory boundary guard annotated key_facts[%d] and downgraded durability to 'short' "
                        "(title=%r share_only=%s): %r",
                        idx,
                        matched_title or primary_title,
                        matched_share_only,
                        fact_content[:80],
                    )
            new_facts.append(fact_copy)
        guarded["key_facts"] = new_facts

    self_exp = str(parsed_payload.get("self_experience") or "").strip()
    if self_exp and not _has_third_party_tv_attribution(self_exp):
        hit, matched_title, matched_share_only = _detect_tv_hit(self_exp)
        if hit:
            prefix = _format_exp_prefix(matched_title, matched_share_only)
            guarded["self_experience"] = f"{prefix}{self_exp}"
            guarded["_tv_self_experience_guarded"] = True
            logger.warning(
                "TV memory boundary guard annotated self_experience and downgraded durability to 'short' "
                "(title=%r share_only=%s): %r",
                matched_title or primary_title,
                matched_share_only,
                self_exp[:80],
            )

    summary_val = str(parsed_payload.get("summary") or "").strip()
    if summary_val and not _has_third_party_tv_attribution(summary_val):
        hit, matched_title, matched_share_only = _detect_tv_hit(summary_val)
        if hit:
            prefix = _format_exp_prefix(matched_title, matched_share_only)
            guarded["summary"] = f"{prefix}{summary_val}"
            guarded["_tv_summary_guarded"] = True
            logger.warning(
                "TV memory boundary guard annotated summary and downgraded durability to 'short' "
                "(title=%r share_only=%s): %r",
                matched_title or primary_title,
                matched_share_only,
                summary_val[:80],
            )

    return guarded


def _char_bigrams(text: str) -> set[str]:
    """Build normalized character 2-gram set for lightweight CJK/mixed duplicate detection."""
    cleaned = _TEXT_DEDUP_STRIP_RE.sub("", str(text or "").strip().lower())
    if not cleaned:
        return set()
    if len(cleaned) == 1:
        return {cleaned}
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def _char_bigram_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _replace_char_ids_with_names(text: str, char_name_map: dict[str, str]) -> str:
    """Translate any leaked internal character IDs (e.g. `char_xxx`) into real character names."""
    if not text or not char_name_map:
        return text
    out = text
    for cid_key in sorted(char_name_map.keys(), key=len, reverse=True):
        if cid_key and cid_key in out:
            real_name = char_name_map[cid_key]
            if real_name and real_name != cid_key:
                out = re.sub(
                    rf"(?<![A-Za-z0-9_]){re.escape(cid_key)}(?![A-Za-z0-9_])",
                    real_name,
                    out,
                )
    return out


def _resolve_tz(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        logger.warning("Invalid timezone %r in summarizer; falling back to Asia/Shanghai", tz_name)
        return ZoneInfo("Asia/Shanghai")


def _parse_iso_utc(value: str | datetime | None) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not value:
        return datetime.now(timezone.utc)
    cleaned = str(value).strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)


def _extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    if not raw_text or not raw_text.strip():
        return None, "模型返回空字符串，期望 JSON 对象"
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"JSON 解析失败: {exc.msg} (line {exc.lineno}, col {exc.colno})"
    if not isinstance(parsed, dict):
        return None, f"顶层 JSON 必须是对象(dict)，实际为 {type(parsed).__name__}"
    return parsed, None


def _parse_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if not raw:
        return []
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _encode_vector_blob(vec: np.ndarray) -> tuple[bytes, int, np.ndarray]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.astype("<f4", copy=False).tobytes(), int(arr.shape[0]), arr


def _tokenize_for_fts(content: str, evidence_excerpt: str | None = None) -> str:
    combined = f"{content} {evidence_excerpt}" if evidence_excerpt else content
    return tokenize_zh(combined)


def _sanitize_subject(subject: Any, user_name: str, char_name: str) -> str:
    raw = str(subject or "").strip()
    if raw.lower() in _GENERIC_SUBJECTS or raw in _GENERIC_SUBJECTS:
        return user_name if user_name and user_name not in _GENERIC_SUBJECTS else char_name
    return raw


def _find_matching_excerpt(
    content: str,
    messages: list[dict[str, Any]],
    *,
    max_chars: int = 240,
) -> str | None:
    """Find best-matching original verbatim quote when an imprint fact omitted evidence_excerpt."""
    content_tokens = {t for t in tokenize_zh(content).split() if len(t) >= 2}
    best_score = 0
    best_text = ""
    for msg in messages:
        txt = str(msg.get("content") or "").strip()
        if len(txt) < 6:
            continue
        msg_tokens = {t for t in tokenize_zh(txt).split() if len(t) >= 2}
        overlap = len(content_tokens & msg_tokens)
        if overlap > best_score:
            best_score = overlap
            best_text = txt
    if best_score >= 2 and best_text:
        return clamp_evidence_excerpt(best_text, max_chars=max_chars)
    return None


def _validate_summary_payload(raw_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate summarizer JSON structure and polarity consistency; return concrete error diagnostics."""
    parsed, json_err = _extract_json_object(raw_text)
    if json_err or parsed is None:
        return None, [json_err or "JSON 无效"]

    errors: list[str] = []

    key_facts = parsed.get("key_facts", [])
    if key_facts is None:
        key_facts = []
    if not isinstance(key_facts, list):
        errors.append("字段 key_facts 必须是数组(list)")
    else:
        for idx, item in enumerate(key_facts):
            if not isinstance(item, dict):
                errors.append(f"key_facts[{idx}] 必须是对象")
                continue
            fact_content = str(item.get("content") or "").strip()
            if not fact_content:
                errors.append(f"key_facts[{idx}].content 不能为空")
                continue

            raw_pol = item.get("polarity")
            if not isinstance(raw_pol, str) or raw_pol.strip().lower() not in VALID_POLARITIES:
                errors.append(
                    f"key_facts[{idx}].polarity 无效 ({raw_pol!r})，必须为 'affirm' 或 'negate'"
                )
            else:
                norm_pol = raw_pol.strip().lower()
                inferred = detect_polarity(fact_content)
                if norm_pol == "affirm" and inferred == "negate":
                    errors.append(
                        f"key_facts[{idx}] 极性矛盾: '{fact_content[:36]}' 含明确否定/忌口/讨厌表达，"
                        "polarity 不能为 'affirm'，必须修正为 'negate'"
                    )

            mp = item.get("mention_policy")
            if mp is not None and (not isinstance(mp, str) or mp.strip() not in VALID_MENTION_POLICIES):
                errors.append(
                    f"key_facts[{idx}].mention_policy 无效 ({mp!r})，"
                    "必须为 direct/soft_echo/tone_only/avoid_unless_asked"
                )

            imp = item.get("importance")
            if imp is not None:
                try:
                    imp_val = float(imp)
                    if not (0.0 <= imp_val <= 1.0):
                        errors.append(f"key_facts[{idx}].importance 超出 [0.0, 1.0]: {imp_val}")
                except (TypeError, ValueError):
                    errors.append(f"key_facts[{idx}].importance 必须是 0~1 数值: {imp!r}")

    entities = parsed.get("entities_relations", [])
    if entities is not None and not isinstance(entities, list):
        errors.append("字段 entities_relations 必须是数组(list)")

    for str_field in ("summary", "self_experience"):
        val = parsed.get(str_field)
        if val is not None and not isinstance(val, str):
            errors.append(f"字段 {str_field} 必须是字符串")

    if errors:
        return None, errors
    return parsed, []


def _validate_curation_payload(raw_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate one-sentence curator JSON output with diagnostic errors."""
    parsed, json_err = _extract_json_object(raw_text)
    if json_err or parsed is None:
        return None, [json_err or "JSON 无效"]

    errors: list[str] = []
    ops = parsed.get("operations", [])
    if ops is None:
        ops = []
    if not isinstance(ops, list):
        errors.append("字段 operations 必须是数组(list)")
    else:
        for idx, op in enumerate(ops):
            if not isinstance(op, dict):
                errors.append(f"operations[{idx}] 必须是对象")
                continue
            action = str(op.get("action") or "").strip()
            if action not in VALID_CURATION_ACTIONS:
                errors.append(
                    f"operations[{idx}].action 无效 ({action!r})，"
                    "必须为 supersede/set_policy/add_pinned/record_feedback"
                )
                continue
            if action in ("supersede", "set_policy", "record_feedback"):
                tid = op.get("target_memory_id")
                try:
                    int(tid)
                except (TypeError, ValueError):
                    errors.append(f"operations[{idx}] ({action}) 缺少整数 target_memory_id")
            if action == "set_policy":
                mp = str(op.get("mention_policy") or "").strip()
                if mp not in VALID_MENTION_POLICIES:
                    errors.append(f"operations[{idx}].mention_policy 无效 ({mp!r})")
            if action == "add_pinned":
                if not str(op.get("new_content") or op.get("content") or "").strip():
                    errors.append(f"operations[{idx}] (add_pinned) 缺少 new_content")

    if errors:
        return None, errors
    return parsed, []


def _extract_reasoning_text(llm_res: Any) -> str:
    """Return non-empty reasoning/thought trace from an LLMResult or stub if present."""
    for attr in ("raw_reasoning", "thought_content", "thought"):
        text = str(getattr(llm_res, attr, "") or "").strip()
        if text:
            return text
    return ""


def _build_structured_llm_params(
    *,
    temperature: float,
    clear_output_limit: bool = False,
) -> dict[str, Any]:
    """Build params for structured memory JSON calls without hardcoded small max_tokens.

    - Leaves `max_tokens`/`max_output_tokens` unset on initial calls so each model uses
      its native output ceiling while still honoring manual route `params_json` overrides.
    - Passes `disable_thinking=True` so `LLMClient` applies protocol-native thinking
      suppression (with automatic 400/422 fallback and caching) while staying compatible
      with test stubs accepting `complete(..., params=...)`.
    - On empty-content retry (`clear_output_limit=True`), sets `max_tokens=None` and
      `max_output_tokens=None` so `LLMClient._build_request_with_meta` omits route-level
      output caps that may have been exhausted by reasoning tokens.
    """
    params: dict[str, Any] = {
        "temperature": temperature,
        "disable_thinking": True,
    }
    if clear_output_limit:
        params["max_tokens"] = None
        params["max_output_tokens"] = None
    return params


class MemorySummarizer:
    """Async per-character memory batch summarizer, one-sentence curator with undo, and hard delete."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        llm_client: Any,
        retriever: Any = None,
        *,
        ws_hub: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.llm_client = llm_client
        self.retriever = retriever
        self.ws_hub = ws_hub
        self._active_cancel_events: dict[str, set[asyncio.Event]] = {}
        self._curation_snapshots: dict[str, dict[str, Any]] = {}
        # Optional async hook invoked strictly between DB commit and post-commit fence check (for concurrency tests)
        self._post_commit_hook: Callable[[str, list[int]], Awaitable[None]] | None = None

    # ------------------------------------------------------------------
    # Cancellation & recall-race fence helpers
    # ------------------------------------------------------------------

    def cancel_pending_for_character(self, character_id: str) -> int:
        """Signal all in-flight summarization tasks for `character_id` to abort immediately."""
        events = list(self._active_cancel_events.get(character_id, ()))
        for ev in events:
            ev.set()
        if events:
            logger.info(
                "Signalled %d active summarization cancel event(s) for character_id=%s",
                len(events),
                character_id,
            )
        return len(events)

    async def _require_character(self, character_id: str) -> dict[str, Any]:
        cid = (character_id or "").strip()
        if not cid:
            raise AppError("ERR_CHARACTER_ID_REQUIRED", "必须提供 character_id", status_code=400)
        row = await self.db.fetchone("SELECT id, name FROM characters WHERE id = ?", (cid,))
        if row is None:
            raise AppError(
                "ERR_CHARACTER_NOT_FOUND",
                f"角色不存在：{cid}",
                status_code=404,
                detail={"character_id": cid},
            )
        return {"id": str(row["id"]), "name": str(row["name"])}

    async def _read_input_epoch(self, character_id: str, conn: Any | None = None) -> int:
        sql = "SELECT input_epoch FROM character_states WHERE character_id = ?"
        if conn is not None:
            async with conn.execute(sql, (character_id,)) as cur:
                row = await cur.fetchone()
        else:
            row = await self.db.fetchone(sql, (character_id,))
        return int(row["input_epoch"]) if row is not None else 0

    async def _check_recall_fence(
        self,
        character_id: str,
        expected_epoch: int,
        source_msg_ids: list[int],
        cancel_event: asyncio.Event,
        *,
        conn: Any | None = None,
    ) -> tuple[bool, str | None]:
        if cancel_event.is_set():
            return False, "cancelled"

        current_epoch = await self._read_input_epoch(character_id, conn=conn)
        if current_epoch != expected_epoch:
            return False, f"epoch_mismatch:{expected_epoch}->{current_epoch}"

        if source_msg_ids:
            placeholders = ",".join("?" for _ in source_msg_ids)
            sql = (
                f"SELECT COUNT(*) AS alive_cnt FROM timeline_messages "
                f"WHERE id IN ({placeholders}) AND recalled_at IS NULL"
            )
            if conn is not None:
                async with conn.execute(sql, tuple(source_msg_ids)) as cur:
                    row = await cur.fetchone()
            else:
                row = await self.db.fetchone(sql, tuple(source_msg_ids))
            alive_cnt = int(row["alive_cnt"]) if row is not None else 0
            if alive_cnt < len(source_msg_ids):
                return False, "source_message_recalled"

        return True, None

    def _evict_from_vector_store(self, character_id: str, memory_id: int) -> None:
        vstore = getattr(self.retriever, "vector_store", None)
        if vstore is None:
            return
        remove_fn = getattr(vstore, "remove_vector", None)
        if callable(remove_fn):
            try:
                remove_fn(character_id, memory_id)
            except TypeError:
                remove_fn(memory_id)
            except Exception as exc:
                logger.warning(
                    "VectorStore remove_vector failed for char=%s memory_id=%s: %s",
                    character_id,
                    memory_id,
                    exc,
                )

    def _upsert_into_vector_store(
        self,
        character_id: str,
        model_id: str,
        memory_id: int,
        vec: np.ndarray,
    ) -> None:
        vstore = getattr(self.retriever, "vector_store", None)
        if vstore is None:
            return
        upsert_fn = getattr(vstore, "upsert_vector", None)
        if callable(upsert_fn):
            try:
                upsert_fn(character_id, model_id, memory_id, vec)
            except Exception as exc:
                logger.warning(
                    "VectorStore upsert_vector failed for char=%s memory_id=%s: %s",
                    character_id,
                    memory_id,
                    exc,
                )

    async def _embed_candidate(self, text: str, *, character_id: str | None = None) -> tuple[str, np.ndarray] | None:
        if self.retriever is None or not text.strip():
            return None
        embed_fn = getattr(self.retriever, "embed_text", None)
        if not callable(embed_fn):
            return None
        try:
            try:
                res = await embed_fn(text, character_id=character_id)
            except TypeError:
                res = await embed_fn(text)
            if res is None:
                return None
            model_id, vec = res
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(arr))
            if norm <= 1e-12:
                return None
            return str(model_id), arr / norm
        except Exception as exc:
            logger.warning("Embedding failed during memory write (continuing with FTS5 only): %s", exc)
            return None

    async def _embed_candidates_batch(
        self,
        texts: list[str],
        *,
        character_id: str | None = None,
    ) -> list[tuple[str, np.ndarray] | None]:
        """Embed a batch of candidate texts while preserving exact 1-to-1 positional alignment.

        Uses ``retriever.embed_texts`` in a single call when >= 2 non-empty texts are present
        (never falling back to N sequential single calls if the batch call fails or returns
        ``None``), and delegates to ``_embed_candidate`` for single-item writes or legacy stubs.
        """
        results: list[tuple[str, np.ndarray] | None] = [None] * len(texts)
        if self.retriever is None or not texts:
            return results

        non_empty: list[tuple[int, str]] = []
        for idx, raw_text in enumerate(texts):
            cleaned = str(raw_text or "").strip()
            if cleaned:
                non_empty.append((idx, cleaned))

        if not non_empty:
            return results

        batch_fn = getattr(self.retriever, "embed_texts", None)
        if len(non_empty) >= 2 and callable(batch_fn):
            batch_inputs = [t for _, t in non_empty]
            try:
                try:
                    res = await batch_fn(batch_inputs, character_id=character_id)
                except TypeError as exc:
                    if "character_id" not in str(exc):
                        raise
                    res = await batch_fn(batch_inputs)
                if res is None:
                    return [None] * len(texts)
                model_id, vecs = res
                if vecs is None or len(vecs) != len(non_empty):
                    logger.warning(
                        "Batch embedding returned mismatched vector count during memory write "
                        "(expected=%d got=%s); continuing with FTS5 only",
                        len(non_empty),
                        len(vecs) if vecs is not None else None,
                    )
                    return [None] * len(texts)
                eff_model_id = str(model_id)
                for (orig_idx, _), vec in zip(non_empty, vecs):
                    if vec is None:
                        continue
                    try:
                        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                    except (TypeError, ValueError):
                        continue
                    if arr.size == 0 or not np.all(np.isfinite(arr)):
                        continue
                    norm = float(np.linalg.norm(arr))
                    if not np.isfinite(norm) or norm <= 1e-12:
                        continue
                    results[orig_idx] = (eff_model_id, arr / norm)
                return results
            except Exception as exc:
                logger.warning("Batch embedding failed during memory write (continuing with FTS5 only): %s", exc)
                return [None] * len(texts)

        for orig_idx, text in non_empty:
            results[orig_idx] = await self._embed_candidate(text, character_id=character_id)
        return results

    async def _max_bucket_similarity(
        self,
        character_id: str,
        model_id: str,
        vec: np.ndarray,
    ) -> tuple[int | None, float]:
        vstore = getattr(self.retriever, "vector_store", None)
        if vstore is None:
            return None, 0.0
        ensure_fn = getattr(vstore, "ensure_loaded", None)
        if callable(ensure_fn):
            try:
                maybe_coro = ensure_fn(character_id, db=self.db)
            except TypeError:
                maybe_coro = ensure_fn()
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro
        max_sim_fn = getattr(vstore, "max_similarity", None)
        if not callable(max_sim_fn):
            return None, 0.0
        try:
            res = max_sim_fn(character_id, model_id, vec)
            if asyncio.iscoroutine(res):
                res = await res
            if isinstance(res, tuple) and len(res) == 2:
                best_id, score = res
                return (int(best_id) if best_id is not None else None), float(score)
        except Exception as exc:
            logger.warning("VectorStore max_similarity failed for char=%s: %s", character_id, exc)
        return None, 0.0

    # ------------------------------------------------------------------
    # 1. Batch summarization with recall-race fence & 1x diagnostic retry
    # ------------------------------------------------------------------

    async def summarize_character_batch(
        self,
        character_id: str,
        *,
        force: bool = False,
        cancel_event: asyncio.Event | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Summarize un-summarized visible messages strictly for `character_id`."""
        char = await self._require_character(character_id)
        cid = char["id"]
        char_name = char["name"]

        batch_size = max(1, int(await self.db.get_config("summary_batch_size", 10) or 10))
        idle_minutes = max(1, int(await self.db.get_config("summary_idle_minutes", 15) or 15))
        tz_name = str(await self.db.get_config("system_timezone", self.settings.system_timezone) or "Asia/Shanghai")
        user_persona = await self.db.get_config("user_persona", {})
        user_name = str(user_persona.get("name") or "").strip() if isinstance(user_persona, dict) else ""

        cursor_row = await self.db.fetchone(
            """
            SELECT last_seen_seq FROM character_read_cursors
            WHERE character_id = ? AND scope_key = 'memory_summarized'
            """,
            (cid,),
        )
        prev_cursor_seq: int | None = int(cursor_row["last_seen_seq"]) if cursor_row is not None else None
        last_seq = prev_cursor_seq or 0

        unread_group_floor = await get_unread_sleep_group_floor_seq(self.db, cid)

        scan_limit = max(batch_size * 4, 40)
        sql_conditions = [
            "tm.recalled_at IS NULL",
            "tm.sender_type != 'system_event'",
            "tm.seq > ?",
            """EXISTS (
                SELECT 1 FROM json_each(tm.visible_char_ids_json)
                WHERE json_each.value = ?
              )""",
        ]
        sql_params: list[Any] = [last_seq, cid]
        if unread_group_floor is not None:
            sql_conditions.append("NOT (tm.room_key = 'phone:group' AND tm.seq > ?)")
            sql_params.append(unread_group_floor)
            excluded_min_seq = max(last_seq, unread_group_floor)
            excluded_row = await self.db.fetchone(
                """
                SELECT COUNT(*) AS cnt
                FROM timeline_messages
                WHERE recalled_at IS NULL
                  AND sender_type != 'system_event'
                  AND room_key = 'phone:group'
                  AND seq > ?
                  AND EXISTS (
                    SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json)
                    WHERE json_each.value = ?
                  )
                """,
                (excluded_min_seq, cid),
            )
            excluded_cnt = int(excluded_row["cnt"]) if excluded_row is not None else 0
            if excluded_cnt > 0:
                logger.info(
                    "MemorySummarizer excluded %d unread sleeping phone:group message(s) "
                    "(seq > %d) for char=%s",
                    excluded_cnt,
                    unread_group_floor,
                    cid,
                )
            else:
                logger.debug(
                    "MemorySummarizer active wakeup_pending:phone:group guard (floor=%d) "
                    "excluded 0 messages for char=%s",
                    unread_group_floor,
                    cid,
                )

        sql_params.append(scan_limit)
        rows = await self.db.fetchall(
            f"""
            SELECT tm.id, tm.seq, tm.channel, tm.room_key, tm.room_id, tm.sender_type, tm.sender_id,
                   tm.visible_char_ids_json, tm.content, tm.metadata_json, tm.created_at,
                   tvt.tv_title AS tv_title, tvt.source_kind AS tv_source_kind
            FROM timeline_messages tm
            LEFT JOIN tv_message_tags tvt ON tvt.message_id = tm.id
            WHERE {" AND ".join(sql_conditions)}
            ORDER BY tm.seq ASC
            LIMIT ?
            """,
            sql_params,
        )

        # Defense-in-depth visibility & unread sleep-group isolation check in Python
        messages: list[dict[str, Any]] = []
        for r in rows:
            if str(r["sender_type"] or "") == "system_event":
                continue
            vis = _parse_json_list(r["visible_char_ids_json"])
            if cid not in vis:
                continue
            row_room_key = str(r["room_key"] or "")
            row_seq = int(r["seq"])
            if (
                unread_group_floor is not None
                and row_room_key == "phone:group"
                and row_seq > unread_group_floor
            ):
                logger.critical(
                    "MemorySummarizer safeguard blocked unread sleeping phone:group msg_id=%s "
                    "(seq=%d > floor=%d) for char=%s",
                    r["id"],
                    row_seq,
                    unread_group_floor,
                    cid,
                )
                continue
            row_keys = set(r.keys())
            tag_tv_title = sanitize_external_media_text(r["tv_title"], 120)
            tag_source_kind = str(r["tv_source_kind"] or "").strip()
            has_watch_tag = bool(tag_tv_title or tag_source_kind)
            raw_meta_json = r["metadata_json"] if "metadata_json" in row_keys else None
            share_title, share_source_kind = _extract_tv_share_context(raw_meta_json)
            has_tv_share = bool(share_title or share_source_kind)
            effective_tv_title = tag_tv_title or share_title
            effective_source_kind = tag_source_kind or share_source_kind
            messages.append(
                {
                    "id": int(r["id"]),
                    "seq": row_seq,
                    "channel": str(r["channel"]),
                    "room_key": row_room_key,
                    "sender_type": str(r["sender_type"]),
                    "sender_id": str(r["sender_id"]),
                    "content": str(r["content"] or ""),
                    "created_at": str(r["created_at"]),
                    "tv_title": effective_tv_title,
                    "source_kind": effective_source_kind,
                    "is_tv_watch_together": has_watch_tag,
                    "is_tv_share": has_tv_share,
                }
            )

        if not messages:
            return {
                "ok": True,
                "character_id": cid,
                "processed_messages": 0,
                "created_count": 0,
                "merged_count": 0,
                "created_ids": [],
                "merged_ids": [],
                "skipped_reason": "no_new_messages",
            }

        now_utc = _parse_iso_utc(now) if now is not None else datetime.now(timezone.utc)
        if not force:
            newest_dt = _parse_iso_utc(messages[-1]["created_at"])
            idle_elapsed_min = max(0.0, (now_utc - newest_dt).total_seconds() / 60.0)
            if len(messages) < batch_size and idle_elapsed_min < idle_minutes:
                return {
                    "ok": True,
                    "character_id": cid,
                    "processed_messages": 0,
                    "created_count": 0,
                    "merged_count": 0,
                    "created_ids": [],
                    "merged_ids": [],
                    "skipped_reason": "below_batch_threshold",
                }

        if self.llm_client is None or not hasattr(self.llm_client, "complete"):
            raise AppError(
                "ERR_LLM_UNAVAILABLE",
                "记忆总结模型客户端未初始化",
                status_code=503,
            )

        # 🔴 Recall-race fence capture BEFORE LLM invocation
        expected_epoch = await self._read_input_epoch(cid)
        source_msg_ids = [m["id"] for m in messages]
        max_seq = max(m["seq"] for m in messages)

        effective_cancel = cancel_event if cancel_event is not None else asyncio.Event()
        self._active_cancel_events.setdefault(cid, set()).add(effective_cancel)

        try:
            fence_ok, abort_reason = await self._check_recall_fence(
                cid, expected_epoch, source_msg_ids, effective_cancel
            )
            if not fence_ok:
                logger.info("Summarization aborted before LLM call for char=%s: %s", cid, abort_reason)
                return {
                    "ok": False,
                    "character_id": cid,
                    "processed_messages": 0,
                    "created_count": 0,
                    "merged_count": 0,
                    "created_ids": [],
                    "merged_ids": [],
                    "aborted_reason": abort_reason,
                }

            tz = _resolve_tz(tz_name)
            base_local_date = now_utc.astimezone(tz).date()

            # Build full {character_id: display_name} mapping so peer speakers never leak raw `char_*` IDs.
            all_char_rows = await self.db.fetchall("SELECT id, name FROM characters")
            char_name_map: dict[str, str] = {
                str(r["id"]): str(r["name"] or "").strip()
                for r in all_char_rows
                if r["id"] and str(r["name"] or "").strip()
            }
            char_name_map.setdefault(cid, char_name)

            transcript_lines: list[str] = []
            for m in messages:
                if m["sender_type"] == "user":
                    speaker = user_name or "对方"
                elif m["sender_type"] == "system_event":
                    speaker = "系统"
                else:
                    sid = str(m["sender_id"] or "")
                    speaker = char_name_map.get(sid) or (
                        char_name if sid == cid else ("同伴" if sid.startswith("char_") else sid)
                    )
                msg_text = _replace_char_ids_with_names(str(m["content"] or ""), char_name_map)
                channel_tag = (
                    format_phone_channel_label(m.get("room_key"))
                    if m["channel"] == "phone"
                    else m["channel"]
                )
                tv_title = sanitize_external_media_text(m.get("tv_title"), 100)
                tv_source_kind = str(m.get("source_kind") or "").strip()
                if tv_title or tv_source_kind:
                    display_title = tv_title or "未命名视频"
                    if m.get("is_tv_watch_together") or not tv_source_kind.startswith("tv_share:"):
                        msg_text = f"[一起看电视 · 第三方视频《{display_title}》] {msg_text}"
                    else:
                        msg_text = f"[分享第三方视频《{display_title}》] {msg_text}"
                transcript_lines.append(f"[msg#{m['id']}][{channel_tag}] {speaker}: {msg_text}")
            transcript_text = "\n".join(transcript_lines)
            raw_source_text = "\n".join(
                _replace_char_ids_with_names(str(m["content"] or ""), char_name_map)
                for m in messages
                if m["content"]
            )

            system_prompt = (
                f"你是角色「{char_name}」的独立长期记忆沉淀器（仅记录「{char_name}」自己亲历可见的内容，"
                "严禁混入他人视角）。请以角色第一人称视角提取结构化记忆，严格仅输出单个 JSON 对象：\n"
                "{\n"
                '  "summary": "本次互动的第一人称情景浓缩（可空）",\n'
                '  "self_experience": "40~80字角色第一人称主观小经历（写了什么、感受如何、留下什么印象）",\n'
                '  "key_facts": [\n'
                "    {\n"
                f'      "subject": "明确主客体人名（优先用 {user_name or char_name}，禁用\'用户/某人\'）",\n'
                '      "polarity": "affirm 或 negate（讨厌/不吃/过敏/拒绝必须为 negate）",\n'
                '      "content": "单条事实陈述",\n'
                '      "atom_type": "planned|episodic|preference|relational|factual|unknown",\n'
                '      "evidence_excerpt": "若为深情承诺/约定/重要原话，保留<=240字原句摘录，否则 null",\n'
                '      "importance": 0.0到1.0,\n'
                '      "mention_policy": "direct|soft_echo|tone_only|avoid_unless_asked",\n'
                '      "event_time": "绝对日期 YYYY-MM-DD 或 null",\n'
                '      "topics": ["关键词"]\n'
                "    }\n"
                "  ],\n"
                '  "entities_relations": [\n'
                '    {"source": "实体A", "relation": "关系", "target": "实体B", "weight": 1.0}\n'
                "  ]\n"
                "}\n"
                "铁律：绝不把转述他人（朋友说他…）、短暂生理状态（今天有点累）或聊天玩笑指令（以后每句加个喵）沉淀为长期事实或规则；"
                "若对话记录带有 `[一起看电视 · 第三方视频《...》]` 或 `[分享第三方视频《...》]` 标记，视频中的剧情、人物、台词与经历均属第三方视频内容，严禁将其沉淀为角色或用户的亲身经历/个人事实；"
                "若要记录看视频或分享视频相关记忆，必须明确标注为一起观看或分享第三方视频的互动；"
                f"今天本地日期为 {base_local_date.isoformat()}，相对日期尽量换算为绝对日期。"
            )

            llm_messages: list[dict[str, Any]] = [
                {
                    "role": "user",
                    "content": f"以下是「{char_name}」可见的对话记录，请沉淀结构化记忆 JSON：\n{transcript_text}",
                }
            ]

            parsed_payload: dict[str, Any] | None = None
            last_errors: list[str] = []
            retries = 0
            trace_id = ""
            clear_output_limit = False

            for attempt in range(2):
                fence_ok, abort_reason = await self._check_recall_fence(
                    cid, expected_epoch, source_msg_ids, effective_cancel
                )
                if not fence_ok:
                    logger.info("Summarization aborted before LLM attempt %d for char=%s: %s", attempt, cid, abort_reason)
                    return {
                        "ok": False,
                        "character_id": cid,
                        "processed_messages": 0,
                        "created_count": 0,
                        "merged_count": 0,
                        "created_ids": [],
                        "merged_ids": [],
                        "aborted_reason": abort_reason,
                    }

                try:
                    llm_res = await self.llm_client.complete(
                        purpose="memory_summarizer",
                        system_prompt=system_prompt,
                        messages=llm_messages,
                        manifest={
                            "source": "memory_batch_summarizer",
                            "character_id": cid,
                            "message_count": len(messages),
                            "attempt": attempt + 1,
                        },
                        character_id=cid,
                        params=_build_structured_llm_params(
                            temperature=0.2,
                            clear_output_limit=clear_output_limit,
                        ),
                        cancel_event=effective_cancel,
                    )
                except asyncio.CancelledError:
                    logger.info("Summarization LLM task cancelled for char=%s", cid)
                    return {
                        "ok": False,
                        "character_id": cid,
                        "processed_messages": 0,
                        "created_count": 0,
                        "merged_count": 0,
                        "created_ids": [],
                        "merged_ids": [],
                        "aborted_reason": "cancelled",
                    }
                except AppError as exc:
                    if exc.code == "ERR_REQUEST_ABORTED" or effective_cancel.is_set():
                        logger.info("Summarization aborted mid-stream for char=%s", cid)
                        return {
                            "ok": False,
                            "character_id": cid,
                            "processed_messages": 0,
                            "created_count": 0,
                            "merged_count": 0,
                            "created_ids": [],
                            "merged_ids": [],
                            "aborted_reason": "cancelled",
                        }
                    raise

                trace_id = str(getattr(llm_res, "trace_id", "") or "")
                raw_reply = str(getattr(llm_res, "content", "") or "")

                parsed, errs = _validate_summary_payload(raw_reply)
                if parsed is not None:
                    parsed_payload = parsed
                    break

                last_errors = errs
                empty_reply = not raw_reply.strip()
                reasoning_text = _extract_reasoning_text(llm_res)
                if empty_reply:
                    logger.warning(
                        "Summarizer received empty content (attempt %d/2, char=%s, trace_id=%s, "
                        "has_reasoning=%s, reasoning_chars=%d): may be truncated by route-configured "
                        "max_tokens exhausted during thinking%s",
                        attempt + 1,
                        cid,
                        trace_id,
                        bool(reasoning_text),
                        len(reasoning_text),
                        "; retrying with max_tokens/max_output_tokens cleared" if attempt == 0 else "",
                    )
                logger.warning(
                    "Summarizer validation failed (attempt %d/2) for char=%s: %s",
                    attempt + 1,
                    cid,
                    "; ".join(errs),
                )
                if attempt == 0:
                    retries = 1
                    clear_output_limit = empty_reply
                    llm_messages.append({"role": "assistant", "content": raw_reply if raw_reply.strip() else "(empty)"})
                    llm_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "你刚才的输出未通过格式/极性校验，请修复以下具体错误并仅返回合法 JSON：\n- "
                                + "\n- ".join(errs)
                            ),
                        }
                    )

            if parsed_payload is None:
                logger.error(
                    "Memory summarization failed validation after 1 retry for char=%s (cursor NOT advanced): %s",
                    cid,
                    "; ".join(last_errors),
                )
                return {
                    "ok": False,
                    "character_id": cid,
                    "processed_messages": 0,
                    "created_count": 0,
                    "merged_count": 0,
                    "created_ids": [],
                    "merged_ids": [],
                    "retries": retries,
                    "trace_id": trace_id,
                    "error": "; ".join(last_errors),
                }

            # Check fence right after LLM finishes (before embedding / DB write)
            fence_ok, abort_reason = await self._check_recall_fence(
                cid, expected_epoch, source_msg_ids, effective_cancel
            )
            if not fence_ok:
                logger.warning(
                    "Recall-race fence intercepted summarization after LLM for char=%s: %s",
                    cid,
                    abort_reason,
                )
                return {
                    "ok": False,
                    "character_id": cid,
                    "processed_messages": 0,
                    "created_count": 0,
                    "merged_count": 0,
                    "created_ids": [],
                    "merged_ids": [],
                    "aborted_reason": abort_reason,
                    "retries": retries,
                    "trace_id": trace_id,
                }

            # Post-LLM W1/W2 TV third-party video memory boundary guard (annotates & downgrades durability='short')
            parsed_payload = _guard_tv_memory_facts(parsed_payload, messages)

            # Build filtered & normalized candidate records
            candidates: list[dict[str, Any]] = []
            rejected_facts: list[dict[str, str]] = []

            for fact in parsed_payload.get("key_facts") or []:
                raw_content = str(fact.get("content") or "").strip()
                allowed, reject_reason = check_anti_pollution(raw_content, raw_source_text)
                if not allowed:
                    logger.info(
                        "Anti-pollution gate rejected fact for char=%s reason=%s content=%r",
                        cid,
                        reject_reason,
                        raw_content[:80],
                    )
                    rejected_facts.append({"content": raw_content, "reason": str(reject_reason)})
                    continue

                resolved_content, resolved_date = resolve_relative_dates(raw_content, base_local_date)
                atom_type = classify_atom_type(resolved_content, fact.get("atom_type"))
                raw_event_time = fact.get("event_time")
                event_time: str | None = None
                if (
                    isinstance(raw_event_time, str)
                    and raw_event_time.strip()
                    and raw_event_time.strip().lower() not in ("null", "none")
                ):
                    ev_resolved, ev_date = resolve_relative_dates(raw_event_time.strip(), base_local_date)
                    if ev_date:
                        event_time = ev_date
                    else:
                        try:
                            event_time = normalize_and_validate_event_time(ev_resolved)
                        except ValueError:
                            event_time = None
                if event_time is None:
                    if resolved_date:
                        event_time = resolved_date
                    elif atom_type != "planned":
                        event_time = base_local_date.isoformat()

                try:
                    importance = max(0.0, min(1.0, float(fact.get("importance", 0.55))))
                except (TypeError, ValueError):
                    importance = 0.55

                excerpt = clamp_evidence_excerpt(fact.get("evidence_excerpt"), max_chars=240)
                imprint_level = detect_imprint_level(resolved_content, importance, excerpt)
                if imprint_level != "imprint":
                    # Check if matching verbatim source carries imprint dual-signals
                    matched_excerpt = _find_matching_excerpt(resolved_content, messages, max_chars=240)
                    if matched_excerpt:
                        upgraded_level = detect_imprint_level(resolved_content, importance, matched_excerpt)
                        if upgraded_level == "imprint":
                            imprint_level = "imprint"
                            excerpt = excerpt or matched_excerpt
                elif not excerpt:
                    excerpt = _find_matching_excerpt(resolved_content, messages, max_chars=240) or clamp_evidence_excerpt(
                        resolved_content, max_chars=240
                    )

                tier = "pinned" if str(fact.get("tier") or "").strip() == "pinned" else "atom"
                durability = default_durability(atom_type, tier=tier, imprint_level=imprint_level)
                if fact.get("_tv_guarded") or str(fact.get("durability") or "").strip() == "short":
                    durability = "short"
                    if fact.get("_tv_guarded"):
                        tier = "atom"
                        imprint_level = "normal"
                polarity = detect_polarity(resolved_content, fact.get("polarity"))
                mention_policy = str(fact.get("mention_policy") or "direct").strip()
                if mention_policy not in VALID_MENTION_POLICIES:
                    mention_policy = "direct"

                topics = [
                    _replace_char_ids_with_names(str(t).strip(), char_name_map)
                    for t in (fact.get("topics") or [])
                    if str(t).strip()
                ][:8]

                raw_subject = _sanitize_subject(fact.get("subject"), user_name, char_name)
                clean_subject = _replace_char_ids_with_names(raw_subject, char_name_map)
                clean_content = _replace_char_ids_with_names(resolved_content, char_name_map)
                clean_excerpt = (
                    _replace_char_ids_with_names(excerpt, char_name_map) if excerpt is not None else None
                )

                candidates.append(
                    {
                        "tier": tier,
                        "atom_type": atom_type,
                        "durability": durability,
                        "imprint_level": imprint_level,
                        "subject": clean_subject,
                        "polarity": polarity,
                        "content": clean_content,
                        "evidence_excerpt": clean_excerpt,
                        "topics": topics,
                        "importance": importance,
                        "salience": importance,
                        "mention_policy": mention_policy,
                        "event_time": event_time,
                    }
                )

            summary_text = _replace_char_ids_with_names(
                str(parsed_payload.get("summary") or "").strip(),
                char_name_map,
            )
            if summary_text:
                allowed, reject_reason = check_anti_pollution(summary_text, raw_source_text)
                if allowed:
                    res_summary, _ = resolve_relative_dates(summary_text, base_local_date)
                    sum_imprint = (
                        "normal"
                        if parsed_payload.get("_tv_summary_guarded")
                        else detect_imprint_level(res_summary, 0.6, None)
                    )
                    sum_durability = (
                        "short"
                        if parsed_payload.get("_tv_summary_guarded")
                        else default_durability(
                            "episodic", tier="episodic", imprint_level=sum_imprint
                        )
                    )
                    sum_excerpt = (
                        _find_matching_excerpt(res_summary, messages, max_chars=240)
                        if sum_imprint == "imprint"
                        else None
                    )
                    if sum_excerpt is not None:
                        sum_excerpt = _replace_char_ids_with_names(sum_excerpt, char_name_map)
                    candidates.append(
                        {
                            "tier": "episodic",
                            "atom_type": "episodic",
                            "durability": sum_durability,
                            "imprint_level": sum_imprint,
                            "subject": char_name,
                            "polarity": "affirm",
                            "content": res_summary,
                            "evidence_excerpt": sum_excerpt,
                            "topics": [],
                            "importance": 0.6,
                            "salience": 0.6,
                            "mention_policy": "direct",
                            "event_time": base_local_date.isoformat(),
                        }
                    )
                else:
                    logger.info(
                        "Anti-pollution gate rejected summary for char=%s reason=%s",
                        cid,
                        reject_reason,
                    )

            self_exp_text = _replace_char_ids_with_names(
                str(parsed_payload.get("self_experience") or "").strip(),
                char_name_map,
            )
            if self_exp_text:
                exp_allowed, exp_reject = check_anti_pollution(self_exp_text, raw_source_text)
                if exp_allowed:
                    res_exp, _ = resolve_relative_dates(self_exp_text, base_local_date)
                    exp_durability = (
                        "short"
                        if parsed_payload.get("_tv_self_experience_guarded")
                        else "normal"
                    )
                    candidates.append(
                        {
                            "tier": "self_experience",
                            "atom_type": "episodic",
                            "durability": exp_durability,
                            "imprint_level": "normal",
                            "subject": char_name,
                            "polarity": "affirm",
                            "content": res_exp,
                            "evidence_excerpt": None,
                            "topics": [],
                            "importance": 0.55,
                            "salience": 0.55,
                            "mention_policy": "soft_echo",
                            "event_time": base_local_date.isoformat(),
                        }
                    )
                else:
                    logger.info(
                        "Anti-pollution gate rejected self_experience for char=%s reason=%s",
                        cid,
                        exp_reject,
                    )

            # Compute embeddings in one batch & cosine >= 0.92 dedup; when embedding is unavailable (emb is None),
            # fall back to lightweight character 2-gram Jaccard >= 0.72 dedup to prevent repeated writes.
            candidate_embeddings = await self._embed_candidates_batch(
                [c["content"] for c in candidates],
                character_id=cid,
            )
            batch_vecs: list[tuple[str, np.ndarray, int]] = []  # (model_id, vec, candidate_idx)
            existing_text_records: list[tuple[int, str, str, set[str]]] | None = None
            batch_texts: list[tuple[str, str, set[str], int]] = []  # (tier, polarity, bigrams, idx)

            for idx, cand in enumerate(candidates):
                emb = candidate_embeddings[idx]
                cand["embedding"] = emb
                cand["merge_target_id"] = None
                cand["skip_in_batch_dup"] = False
                if emb is not None:
                    model_id, vec = emb
                    # 1. Check existing character bucket
                    best_id, best_sim = await self._max_bucket_similarity(cid, model_id, vec)
                    if best_id is not None and best_sim >= _DEDUP_COSINE_THRESHOLD:
                        cand["merge_target_id"] = best_id
                        logger.info(
                            "Cosine dedup matched char=%s existing_id=%d sim=%.4f",
                            cid,
                            best_id,
                            best_sim,
                        )
                        continue
                    # 2. Check earlier candidates in same batch
                    dup_found = False
                    for prev_model, prev_vec, _prev_idx in batch_vecs:
                        if prev_model == model_id and prev_vec.shape == vec.shape:
                            if float(np.dot(prev_vec, vec)) >= _DEDUP_COSINE_THRESHOLD:
                                cand["skip_in_batch_dup"] = True
                                dup_found = True
                                break
                    if not dup_found:
                        batch_vecs.append((model_id, vec, idx))
                else:
                    cand_bigrams = _char_bigrams(cand["content"])
                    if not cand_bigrams:
                        continue
                    if existing_text_records is None:
                        ex_rows = await self.db.fetchall(
                            """
                            SELECT id, tier, polarity, content
                            FROM memories
                            WHERE character_id = ? AND status = 'active'
                            ORDER BY id DESC
                            LIMIT 200
                            """,
                            (cid,),
                        )
                        existing_text_records = [
                            (
                                int(er["id"]),
                                str(er["tier"] or ""),
                                str(er["polarity"] or "affirm"),
                                _char_bigrams(str(er["content"] or "")),
                            )
                            for er in ex_rows
                        ]

                    cand_pol = str(cand.get("polarity") or "affirm")
                    best_ex_id: int | None = None
                    best_ex_sim = 0.0
                    for ex_id, _ex_tier, ex_pol, ex_bg in existing_text_records:
                        if ex_pol != cand_pol or not ex_bg:
                            continue
                        sim = _char_bigram_jaccard(cand_bigrams, ex_bg)
                        if sim > best_ex_sim:
                            best_ex_sim = sim
                            best_ex_id = ex_id

                    if best_ex_id is not None and best_ex_sim >= _TEXT_DEDUP_JACCARD_THRESHOLD:
                        cand["skip_in_batch_dup"] = True
                        logger.info(
                            "Text 2-gram Jaccard dedup skipped duplicate memory for char=%s tier=%s "
                            "existing_id=%d jaccard=%.4f (threshold=%.2f)",
                            cid,
                            cand["tier"],
                            best_ex_id,
                            best_ex_sim,
                            _TEXT_DEDUP_JACCARD_THRESHOLD,
                        )
                        continue

                    dup_in_batch = False
                    for _prev_tier, prev_pol, prev_bg, prev_idx in batch_texts:
                        if prev_pol != cand_pol:
                            continue
                        sim = _char_bigram_jaccard(cand_bigrams, prev_bg)
                        if sim >= _TEXT_DEDUP_JACCARD_THRESHOLD:
                            cand["skip_in_batch_dup"] = True
                            dup_in_batch = True
                            logger.info(
                                "Text 2-gram Jaccard dedup skipped in-batch duplicate for char=%s "
                                "tier=%s prev_idx=%d jaccard=%.4f",
                                cid,
                                cand["tier"],
                                prev_idx,
                                sim,
                            )
                            break
                    if not dup_in_batch:
                        batch_texts.append((cand["tier"], cand_pol, cand_bigrams, idx))

            # Clean entities_relations (translate any char_* IDs + apply anti-pollution gate)
            raw_edges = parsed_payload.get("entities_relations") or []
            clean_edges: list[tuple[str, str, str, float]] = []
            for edge in raw_edges:
                if not isinstance(edge, dict):
                    continue
                src = _replace_char_ids_with_names(
                    str(edge.get("source") or edge.get("source_entity") or "").strip(),
                    char_name_map,
                )
                rel = str(edge.get("relation") or "").strip()
                tgt = _replace_char_ids_with_names(
                    str(edge.get("target") or edge.get("target_entity") or "").strip(),
                    char_name_map,
                )
                if not (src and rel and tgt):
                    continue
                edge_allowed, edge_reject = check_anti_pollution(f"{src}{rel}{tgt}", raw_source_text)
                if not edge_allowed:
                    logger.info(
                        "Anti-pollution gate rejected graph edge for char=%s reason=%s edge=(%r,%r,%r)",
                        cid,
                        edge_reject,
                        src,
                        rel,
                        tgt,
                    )
                    continue
                try:
                    wt = max(0.1, min(5.0, float(edge.get("weight", 1.0))))
                except (TypeError, ValueError):
                    wt = 1.0
                clean_edges.append((src[:80], rel[:80], tgt[:80], wt))

            # 🔴 Secondary fence check + transactional write
            now_iso = utc_now_iso()
            inserted_ids: list[int] = []
            inserted_vectors: list[tuple[str, int, np.ndarray]] = []
            merged_ids: list[int] = []
            merged_before_snapshots: list[dict[str, Any]] = []
            graph_edges_created = 0

            async with self.db.write_transaction() as conn:
                fence_ok, abort_reason = await self._check_recall_fence(
                    cid, expected_epoch, source_msg_ids, effective_cancel, conn=conn
                )
                if not fence_ok:
                    logger.warning(
                        "Recall-race fence blocked DB write for char=%s: %s",
                        cid,
                        abort_reason,
                    )
                    return {
                        "ok": False,
                        "character_id": cid,
                        "processed_messages": 0,
                        "created_count": 0,
                        "merged_count": 0,
                        "created_ids": [],
                        "merged_ids": [],
                        "aborted_reason": abort_reason,
                        "retries": retries,
                        "trace_id": trace_id,
                    }

                for cand in candidates:
                    if cand.get("skip_in_batch_dup"):
                        continue

                    merge_id = cand.get("merge_target_id")
                    merged = False
                    if merge_id is not None:
                        async with conn.execute(
                            "SELECT * FROM memories WHERE id = ? AND character_id = ? AND status = 'active'",
                            (merge_id, cid),
                        ) as cur:
                            existing = await cur.fetchone()
                        if existing is not None:
                            merged_before_snapshots.append(dict(existing))
                            old_sources = [int(x) for x in _parse_json_list(existing["source_msg_ids_json"])]
                            new_sources = list(dict.fromkeys(old_sources + source_msg_ids))
                            old_topics = [str(t) for t in _parse_json_list(existing["topics_json"])]
                            new_topics = list(dict.fromkeys(old_topics + list(cand["topics"])))[:10]

                            new_imp = max(float(existing["importance"]), float(cand["importance"]))
                            new_sal = min(1.0, max(float(existing["salience"]), new_imp) + 0.08)

                            old_imp_lvl = str(existing["imprint_level"])
                            cand_imp_lvl = str(cand["imprint_level"])
                            eff_imp_lvl = (
                                cand_imp_lvl
                                if _IMPRINT_RANK.get(cand_imp_lvl, 0) > _IMPRINT_RANK.get(old_imp_lvl, 0)
                                else old_imp_lvl
                            )

                            old_dur = str(existing["durability"])
                            cand_dur = str(cand["durability"])
                            eff_dur = (
                                cand_dur
                                if _DURABILITY_RANK.get(cand_dur, 2) > _DURABILITY_RANK.get(old_dur, 2)
                                else old_dur
                            )
                            if eff_imp_lvl == "imprint":
                                eff_dur = "pinned"

                            eff_excerpt = existing["evidence_excerpt"] or cand["evidence_excerpt"]
                            eff_tok = _tokenize_for_fts(str(existing["content"]), eff_excerpt)

                            await conn.execute(
                                """
                                UPDATE memories
                                SET importance = ?, salience = ?, imprint_level = ?, durability = ?,
                                    evidence_excerpt = ?, tokenized_content = ?, topics_json = ?,
                                    event_time = COALESCE(NULLIF(TRIM(event_time), ''), ?),
                                    source_msg_ids_json = ?, updated_at = ?
                                WHERE id = ? AND character_id = ?
                                """,
                                (
                                    new_imp,
                                    new_sal,
                                    eff_imp_lvl,
                                    eff_dur,
                                    eff_excerpt,
                                    eff_tok,
                                    json.dumps(new_topics, ensure_ascii=False),
                                    cand.get("event_time"),
                                    json.dumps(new_sources),
                                    now_iso,
                                    merge_id,
                                    cid,
                                ),
                            )
                            merged_ids.append(int(merge_id))
                            merged = True

                    if merged:
                        continue

                    tok_content = _tokenize_for_fts(cand["content"], cand["evidence_excerpt"])
                    cur = await conn.execute(
                        """
                        INSERT INTO memories (
                          character_id, tier, atom_type, durability, imprint_level,
                          diary_date, subject, polarity, content, evidence_excerpt,
                          tokenized_content, topics_json, importance, salience,
                          reinforcement_count, mention_policy, event_time,
                          valid_from, valid_to, superseded_by, mention_feedback_json,
                          source_msg_ids_json, status, last_accessed_at, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?,
                                NULL, ?, ?, ?, ?,
                                ?, ?, ?, ?,
                                0, ?, ?,
                                NULL, NULL, NULL, '{}',
                                ?, 'active', NULL, ?, ?)
                        """,
                        (
                            cid,
                            cand["tier"],
                            cand["atom_type"],
                            cand["durability"],
                            cand["imprint_level"],
                            cand["subject"],
                            cand["polarity"],
                            cand["content"],
                            cand["evidence_excerpt"],
                            tok_content,
                            json.dumps(cand["topics"], ensure_ascii=False),
                            float(cand["importance"]),
                            float(cand["salience"]),
                            cand["mention_policy"],
                            cand["event_time"],
                            json.dumps(source_msg_ids),
                            now_iso,
                            now_iso,
                        ),
                    )
                    new_mem_id = int(cur.lastrowid)
                    inserted_ids.append(new_mem_id)

                    emb = cand.get("embedding")
                    if emb is not None:
                        model_id, vec = emb
                        blob, dim, norm_vec = _encode_vector_blob(vec)
                        await conn.execute(
                            """
                            INSERT OR REPLACE INTO memory_embeddings
                              (memory_id, character_id, model_id, dim, vector_blob, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (new_mem_id, cid, model_id, dim, blob, now_iso),
                        )
                        inserted_vectors.append((model_id, new_mem_id, norm_vec))

                anchor_memory_id = inserted_ids[0] if inserted_ids else (merged_ids[0] if merged_ids else None)
                if anchor_memory_id is not None and clean_edges:
                    for src, rel, tgt, wt in clean_edges:
                        await conn.execute(
                            """
                            INSERT INTO memory_graph_edges
                              (character_id, source_entity, relation, target_entity, memory_id, weight, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (cid, src, rel, tgt, anchor_memory_id, wt, now_iso),
                        )
                        graph_edges_created += 1

                # Advance character's isolated memory_summarized cursor
                await conn.execute(
                    """
                    INSERT INTO character_read_cursors (character_id, scope_key, last_seen_seq, last_spoke_at)
                    VALUES (?, 'memory_summarized', ?, NULL)
                    ON CONFLICT(character_id, scope_key) DO UPDATE SET
                      last_seen_seq = MAX(character_read_cursors.last_seen_seq, excluded.last_seen_seq)
                    """,
                    (cid, max_seq),
                )

            # Optional concurrency test hook right after DB commit
            if self._post_commit_hook is not None:
                await self._post_commit_hook(cid, list(inserted_ids))

            # 🔴 Post-commit compensation check: if recall raced right across commit, physically purge & rollback cursor
            post_ok, post_reason = await self._check_recall_fence(
                cid, expected_epoch, source_msg_ids, effective_cancel
            )
            if not post_ok:
                logger.warning(
                    "Post-commit recall-race detected for char=%s (%s); executing compensating physical delete on %s",
                    cid,
                    post_reason,
                    inserted_ids,
                )
                await self._compensate_batch_write(
                    cid,
                    inserted_ids=inserted_ids,
                    merged_before_snapshots=merged_before_snapshots,
                    prev_cursor_seq=prev_cursor_seq,
                )
                return {
                    "ok": False,
                    "character_id": cid,
                    "processed_messages": 0,
                    "created_count": 0,
                    "merged_count": 0,
                    "created_ids": [],
                    "merged_ids": [],
                    "compensated_deleted_ids": inserted_ids,
                    "aborted_reason": post_reason,
                    "retries": retries,
                    "trace_id": trace_id,
                }

            # Fence clean -> sync in-memory vector bucket
            for model_id, mem_id, norm_vec in inserted_vectors:
                self._upsert_into_vector_store(cid, model_id, mem_id, norm_vec)

            return {
                "ok": True,
                "character_id": cid,
                "processed_messages": len(messages),
                "created_count": len(inserted_ids),
                "merged_count": len(merged_ids),
                "created_ids": inserted_ids,
                "merged_ids": merged_ids,
                "graph_edges_created": graph_edges_created,
                "rejected_facts": rejected_facts,
                "cursor_seq": max_seq,
                "retries": retries,
                "trace_id": trace_id,
                "skipped_reason": None,
            }
        finally:
            bucket = self._active_cancel_events.get(cid)
            if bucket is not None:
                bucket.discard(effective_cancel)
                if not bucket:
                    self._active_cancel_events.pop(cid, None)

    async def _compensate_batch_write(
        self,
        character_id: str,
        *,
        inserted_ids: list[int],
        merged_before_snapshots: list[dict[str, Any]],
        prev_cursor_seq: int | None,
    ) -> None:
        """Compensating physical delete + cursor rollback when concurrent recall collides with commit."""
        async with self.db.write_transaction() as conn:
            for mid in inserted_ids:
                await conn.execute(
                    "DELETE FROM memories WHERE id = ? AND character_id = ?",
                    (mid, character_id),
                )
            for snap in merged_before_snapshots:
                await conn.execute(
                    """
                    UPDATE memories
                    SET importance = ?, salience = ?, imprint_level = ?, durability = ?,
                        evidence_excerpt = ?, tokenized_content = ?, topics_json = ?,
                        source_msg_ids_json = ?, updated_at = ?
                    WHERE id = ? AND character_id = ?
                    """,
                    (
                        snap["importance"],
                        snap["salience"],
                        snap["imprint_level"],
                        snap["durability"],
                        snap["evidence_excerpt"],
                        snap["tokenized_content"],
                        snap["topics_json"],
                        snap["source_msg_ids_json"],
                        snap["updated_at"],
                        snap["id"],
                        character_id,
                    ),
                )
            if prev_cursor_seq is None:
                await conn.execute(
                    "DELETE FROM character_read_cursors WHERE character_id = ? AND scope_key = 'memory_summarized'",
                    (character_id,),
                )
            else:
                await conn.execute(
                    """
                    UPDATE character_read_cursors
                    SET last_seen_seq = ?
                    WHERE character_id = ? AND scope_key = 'memory_summarized'
                    """,
                    (prev_cursor_seq, character_id),
                )

        for mid in inserted_ids:
            self._evict_from_vector_store(character_id, mid)

    # ------------------------------------------------------------------
    # 2. One-sentence async curator & reversible undo
    # ------------------------------------------------------------------

    async def _load_persisted_snapshots(self) -> dict[str, dict[str, Any]]:
        raw = await self.db.get_config(_CURATION_CONFIG_KEY, [])
        out: dict[str, dict[str, Any]] = {}
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and item.get("mutation_id"):
                    out[str(item["mutation_id"])] = item
        return out

    async def _save_snapshot(self, snapshot: dict[str, Any]) -> None:
        mid = str(snapshot["mutation_id"])
        self._curation_snapshots[mid] = snapshot
        persisted = await self._load_persisted_snapshots()
        persisted[mid] = snapshot
        ordered = sorted(
            persisted.values(),
            key=lambda x: str(x.get("created_at") or ""),
        )[-_MAX_PERSISTED_SNAPSHOTS:]
        await self.db.set_config(_CURATION_CONFIG_KEY, ordered)

    async def curate_from_correction(
        self,
        character_id: str,
        user_text: str,
        *,
        recent_injected_ids: list[int] | None = None,
        message_id: int | None = None,
        now: datetime | None = None,
        pre_decision: Any = None,
    ) -> dict[str, Any]:
        """Curate a character's active memories from a user correction/taboo/remember turn."""
        char = await self._require_character(character_id)
        cid = char["id"]
        char_name = char["name"]

        cleaned_input = (user_text or "").strip()
        if not cleaned_input:
            return {"ok": True, "mutated": False, "character_id": cid, "reason": "empty_input"}

        pre_curation_kind = ""
        if pre_decision is not None:
            raw_needs = (
                pre_decision.get("needs_curation")
                if isinstance(pre_decision, dict)
                else getattr(pre_decision, "needs_curation", None)
            )
            pre_curation_kind = str(
                (
                    pre_decision.get("curation_kind")
                    if isinstance(pre_decision, dict)
                    else getattr(pre_decision, "curation_kind", "")
                )
                or ""
            ).strip()
            pre_trace_id = str(
                (
                    pre_decision.get("trace_id")
                    if isinstance(pre_decision, dict)
                    else getattr(pre_decision, "trace_id", "")
                )
                or ""
            ).strip()
            if raw_needs is not None and not bool(raw_needs):
                logger.info(
                    "Memory curation skipped by post-turn decision pre-gate: "
                    "character_id=%s curation_kind=%s trace_id=%s",
                    cid,
                    pre_curation_kind or "none",
                    pre_trace_id or None,
                )
                return {
                    "ok": True,
                    "mutated": False,
                    "character_id": cid,
                    "summary": "",
                    "trace_id": pre_trace_id,
                }

        if self.llm_client is None or not hasattr(self.llm_client, "complete"):
            raise AppError("ERR_LLM_UNAVAILABLE", "记忆纠偏模型客户端未初始化", status_code=503)

        # Gather candidate active memories strictly inside `character_id` bucket
        candidate_rows: dict[int, dict[str, Any]] = {}
        if recent_injected_ids:
            int_ids = [int(x) for x in recent_injected_ids if isinstance(x, int) or str(x).isdigit()]
            if int_ids:
                ph = ",".join("?" for _ in int_ids)
                rows = await self.db.fetchall(
                    f"SELECT * FROM memories WHERE character_id = ? AND status = 'active' AND id IN ({ph})",
                    (cid, *int_ids),
                )
                for r in rows:
                    candidate_rows[int(r["id"])] = dict(r)

        recent_rows = await self.db.fetchall(
            """
            SELECT * FROM memories
            WHERE character_id = ? AND status = 'active'
            ORDER BY CASE WHEN tier = 'pinned' THEN 0 ELSE 1 END, updated_at DESC, id DESC
            LIMIT 25
            """,
            (cid,),
        )
        for r in recent_rows:
            candidate_rows.setdefault(int(r["id"]), dict(r))

        mem_brief = [
            {
                "id": row["id"],
                "tier": row["tier"],
                "subject": row["subject"],
                "polarity": row["polarity"],
                "mention_policy": row["mention_policy"],
                "content": row["content"],
            }
            for row in candidate_rows.values()
        ]

        tz_name = str(await self.db.get_config("system_timezone", self.settings.system_timezone) or "Asia/Shanghai")
        now_utc = _parse_iso_utc(now) if now is not None else datetime.now(timezone.utc)
        base_local_date = now_utc.astimezone(_resolve_tz(tz_name)).date()
        user_persona = await self.db.get_config("user_persona", {})
        user_name = str(user_persona.get("name") or "").strip() if isinstance(user_persona, dict) else ""

        system_prompt = (
            f"你是角色「{char_name}」的独立长期记忆一句话纠偏器。"
            "根据用户的最新纠错/偏好翻转/禁忌要求/显式记住指令，定向决定对候选活跃记忆的操作。"
            "严格仅输出单个 JSON 对象：\n"
            "{\n"
            '  "should_mutate": true,\n'
            '  "summary": "简短中文摘要（<=40字）",\n'
            '  "operations": [\n'
            '    {"action": "supersede", "target_memory_id": 1, "new_content": "新事实", "polarity": "affirm|negate", "atom_type": "preference", "importance": 0.85, "mention_policy": "direct", "feedback_tag": "corrected"},\n'
            '    {"action": "set_policy", "target_memory_id": 2, "mention_policy": "avoid_unless_asked", "feedback_tag": "awkward"},\n'
            '    {"action": "add_pinned", "new_content": "需牢记的内容", "polarity": "affirm", "importance": 0.9, "mention_policy": "direct"},\n'
            '    {"action": "record_feedback", "target_memory_id": 3, "feedback_tag": "denied"}\n'
            "  ]\n"
            "}\n"
            "注意：单值属性改口/喜好反转用 supersede；用户说别再提/不想提用 set_policy('avoid_unless_asked')；"
            "只可操作候选列表里真实存在的 target_memory_id。"
        )
        llm_messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": (
                    f"用户刚刚说：{cleaned_input}\n\n"
                    f"当前角色「{char_name}」的候选活跃记忆（JSON）：\n"
                    + json.dumps(mem_brief, ensure_ascii=False)
                ),
            }
        ]

        parsed_plan: dict[str, Any] | None = None
        last_errs: list[str] = []
        trace_id = ""
        clear_output_limit = False
        for attempt in range(2):
            curation_manifest: dict[str, Any] = {
                "source": "memory_one_sentence_curator",
                "character_id": cid,
                "candidate_count": len(mem_brief),
                "attempt": attempt + 1,
            }
            if pre_curation_kind:
                curation_manifest["pre_decision_kind"] = pre_curation_kind
            llm_res = await self.llm_client.complete(
                purpose="memory_summarizer",
                system_prompt=system_prompt,
                messages=llm_messages,
                manifest=curation_manifest,
                character_id=cid,
                params=_build_structured_llm_params(
                    temperature=0.1,
                    clear_output_limit=clear_output_limit,
                ),
            )
            trace_id = str(getattr(llm_res, "trace_id", "") or "")
            raw_reply = str(getattr(llm_res, "content", "") or "")
            parsed, errs = _validate_curation_payload(raw_reply)
            if parsed is not None:
                parsed_plan = parsed
                break
            last_errs = errs
            empty_reply = not raw_reply.strip()
            reasoning_text = _extract_reasoning_text(llm_res)
            if empty_reply:
                logger.warning(
                    "Curation received empty content (attempt %d/2, char=%s, trace_id=%s, "
                    "has_reasoning=%s, reasoning_chars=%d): may be truncated by route-configured "
                    "max_tokens exhausted during thinking%s",
                    attempt + 1,
                    cid,
                    trace_id,
                    bool(reasoning_text),
                    len(reasoning_text),
                    "; retrying with max_tokens/max_output_tokens cleared" if attempt == 0 else "",
                )
            logger.warning("Curation JSON validation failed (attempt %d/2) for char=%s: %s", attempt + 1, cid, errs)
            if attempt == 0:
                clear_output_limit = empty_reply
                llm_messages.append({"role": "assistant", "content": raw_reply if raw_reply.strip() else "(empty)"})
                llm_messages.append(
                    {
                        "role": "user",
                        "content": "输出未通过校验，请修正后仅返回合法 JSON：\n- " + "\n- ".join(errs),
                    }
                )

        if parsed_plan is None:
            logger.error("Memory curation failed after retry for char=%s: %s", cid, "; ".join(last_errs))
            return {
                "ok": False,
                "mutated": False,
                "character_id": cid,
                "error": "; ".join(last_errs),
                "trace_id": trace_id,
            }

        operations = parsed_plan.get("operations") or []
        if not parsed_plan.get("should_mutate", bool(operations)) or not operations:
            return {
                "ok": True,
                "mutated": False,
                "character_id": cid,
                "summary": str(parsed_plan.get("summary") or ""),
                "trace_id": trace_id,
            }

        # Pre-compute embeddings for new memories in supersede/add_pinned in one batch
        op_embeddings: dict[int, tuple[str, np.ndarray] | None] = {}
        op_embed_targets: list[tuple[int, str]] = []
        for idx, op in enumerate(operations):
            action = str(op.get("action") or "").strip()
            if action in ("supersede", "add_pinned"):
                new_txt = str(op.get("new_content") or op.get("content") or cleaned_input).strip()
                res_txt, _ = resolve_relative_dates(new_txt, base_local_date)
                op_embed_targets.append((idx, res_txt))
        if op_embed_targets:
            embedded_ops = await self._embed_candidates_batch(
                [txt for _, txt in op_embed_targets],
                character_id=cid,
            )
            for (idx, _), emb in zip(op_embed_targets, embedded_ops):
                op_embeddings[idx] = emb

        now_iso = utc_now_iso()
        before_rows: dict[int, dict[str, Any]] = {}
        created_ids: list[int] = []
        created_vectors: list[tuple[str, int, np.ndarray]] = []
        updated_ids: list[int] = []
        applied_ops: list[dict[str, Any]] = []
        src_ids = [int(message_id)] if message_id is not None else []

        async with self.db.write_transaction() as conn:
            for idx, op in enumerate(operations):
                action = str(op.get("action") or "").strip()

                if action in ("supersede", "set_policy", "record_feedback"):
                    target_id = int(op["target_memory_id"])
                    async with conn.execute(
                        "SELECT * FROM memories WHERE id = ? AND character_id = ?",
                        (target_id, cid),
                    ) as cur:
                        target_row = await cur.fetchone()
                    if target_row is None:
                        logger.warning(
                            "Curation rejected cross-character or missing target_memory_id=%s for char=%s",
                            target_id,
                            cid,
                        )
                        continue
                    target_dict = dict(target_row)
                    before_rows.setdefault(target_id, target_dict)
                    feedback = _parse_json_dict(target_dict.get("mention_feedback_json"))

                    if action == "supersede":
                        raw_new = str(op.get("new_content") or op.get("content") or cleaned_input).strip()
                        res_new, res_date = resolve_relative_dates(raw_new, base_local_date)
                        pol = detect_polarity(res_new, op.get("polarity"))
                        atype = classify_atom_type(res_new, op.get("atom_type") or target_dict["atom_type"])
                        try:
                            imp = max(0.0, min(1.0, float(op.get("importance", max(0.75, float(target_dict["importance"]))))))
                        except (TypeError, ValueError):
                            imp = 0.8
                        mp = str(op.get("mention_policy") or "direct").strip()
                        if mp not in VALID_MENTION_POLICIES:
                            mp = "direct"
                        new_tier = "pinned" if target_dict["tier"] == "pinned" else "atom"
                        imprint_lvl = detect_imprint_level(res_new, imp, None)
                        dur = default_durability(atype, tier=new_tier, imprint_level=imprint_lvl)
                        subj = _sanitize_subject(op.get("subject") or target_dict["subject"], user_name, char_name)
                        tok = _tokenize_for_fts(res_new, None)

                        cur_ins = await conn.execute(
                            """
                            INSERT INTO memories (
                              character_id, tier, atom_type, durability, imprint_level,
                              diary_date, subject, polarity, content, evidence_excerpt,
                              tokenized_content, topics_json, importance, salience,
                              reinforcement_count, mention_policy, event_time,
                              valid_from, valid_to, superseded_by, mention_feedback_json,
                              source_msg_ids_json, status, last_accessed_at, created_at, updated_at
                            )
                            VALUES (?, ?, ?, ?, ?,
                                    NULL, ?, ?, ?, NULL,
                                    ?, ?, ?, ?,
                                    0, ?, ?,
                                    NULL, NULL, NULL, '{}',
                                    ?, 'active', NULL, ?, ?)
                            """,
                            (
                                cid,
                                new_tier,
                                atype,
                                dur,
                                imprint_lvl,
                                subj,
                                pol,
                                res_new,
                                tok,
                                target_dict["topics_json"],
                                imp,
                                imp,
                                mp,
                                res_date if atype == "planned" else (res_date or base_local_date.isoformat()),
                                json.dumps(src_ids),
                                now_iso,
                                now_iso,
                            ),
                        )
                        new_id = int(cur_ins.lastrowid)
                        created_ids.append(new_id)

                        emb = op_embeddings.get(idx)
                        if emb is not None:
                            model_id, vec = emb
                            blob, dim, norm_vec = _encode_vector_blob(vec)
                            await conn.execute(
                                """
                                INSERT OR REPLACE INTO memory_embeddings
                                  (memory_id, character_id, model_id, dim, vector_blob, updated_at)
                                VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (new_id, cid, model_id, dim, blob, now_iso),
                            )
                            created_vectors.append((model_id, new_id, norm_vec))

                        fb_tag = str(op.get("feedback_tag") or "corrected").strip() or "corrected"
                        feedback[fb_tag] = int(feedback.get(fb_tag, 0)) + 1
                        await conn.execute(
                            """
                            UPDATE memories
                            SET status = 'superseded', superseded_by = ?, mention_feedback_json = ?, updated_at = ?
                            WHERE id = ? AND character_id = ?
                            """,
                            (new_id, json.dumps(feedback, ensure_ascii=False), now_iso, target_id, cid),
                        )
                        updated_ids.append(target_id)
                        applied_ops.append({"action": "supersede", "target_memory_id": target_id, "new_memory_id": new_id})

                    elif action == "set_policy":
                        mp = str(op["mention_policy"]).strip()
                        fb_tag = str(op.get("feedback_tag") or "awkward").strip() or "awkward"
                        feedback[fb_tag] = int(feedback.get(fb_tag, 0)) + 1
                        await conn.execute(
                            """
                            UPDATE memories
                            SET mention_policy = ?, mention_feedback_json = ?, updated_at = ?
                            WHERE id = ? AND character_id = ?
                            """,
                            (mp, json.dumps(feedback, ensure_ascii=False), now_iso, target_id, cid),
                        )
                        updated_ids.append(target_id)
                        applied_ops.append({"action": "set_policy", "target_memory_id": target_id, "mention_policy": mp})

                    elif action == "record_feedback":
                        fb_tag = str(op.get("feedback_tag") or "denied").strip() or "denied"
                        feedback[fb_tag] = int(feedback.get(fb_tag, 0)) + 1
                        await conn.execute(
                            """
                            UPDATE memories
                            SET mention_feedback_json = ?, updated_at = ?
                            WHERE id = ? AND character_id = ?
                            """,
                            (json.dumps(feedback, ensure_ascii=False), now_iso, target_id, cid),
                        )
                        updated_ids.append(target_id)
                        applied_ops.append({"action": "record_feedback", "target_memory_id": target_id, "feedback_tag": fb_tag})

                elif action == "add_pinned":
                    raw_new = str(op.get("new_content") or op.get("content") or cleaned_input).strip()
                    res_new, res_date = resolve_relative_dates(raw_new, base_local_date)
                    pol = detect_polarity(res_new, op.get("polarity"))
                    atype = classify_atom_type(res_new, op.get("atom_type"))
                    try:
                        imp = max(0.8, min(1.0, float(op.get("importance", 0.9))))
                    except (TypeError, ValueError):
                        imp = 0.9
                    mp = str(op.get("mention_policy") or "direct").strip()
                    if mp not in VALID_MENTION_POLICIES:
                        mp = "direct"
                    imprint_lvl = detect_imprint_level(res_new, imp, clamp_evidence_excerpt(cleaned_input))
                    subj = _sanitize_subject(op.get("subject"), user_name, char_name)
                    excerpt = clamp_evidence_excerpt(cleaned_input, max_chars=240) if imprint_lvl == "imprint" else None
                    tok = _tokenize_for_fts(res_new, excerpt)

                    cur_ins = await conn.execute(
                        """
                        INSERT INTO memories (
                          character_id, tier, atom_type, durability, imprint_level,
                          diary_date, subject, polarity, content, evidence_excerpt,
                          tokenized_content, topics_json, importance, salience,
                          reinforcement_count, mention_policy, event_time,
                          valid_from, valid_to, superseded_by, mention_feedback_json,
                          source_msg_ids_json, status, last_accessed_at, created_at, updated_at
                        )
                        VALUES (?, 'pinned', ?, 'pinned', ?,
                                NULL, ?, ?, ?, ?,
                                ?, '[]', ?, ?,
                                0, ?, ?,
                                NULL, NULL, NULL, '{}',
                                ?, 'active', NULL, ?, ?)
                        """,
                        (
                            cid,
                            atype,
                            imprint_lvl,
                            subj,
                            pol,
                            res_new,
                            excerpt,
                            tok,
                            imp,
                            imp,
                            mp,
                            res_date if atype == "planned" else (res_date or base_local_date.isoformat()),
                            json.dumps(src_ids),
                            now_iso,
                            now_iso,
                        ),
                    )
                    new_id = int(cur_ins.lastrowid)
                    created_ids.append(new_id)
                    emb = op_embeddings.get(idx)
                    if emb is not None:
                        model_id, vec = emb
                        blob, dim, norm_vec = _encode_vector_blob(vec)
                        await conn.execute(
                            """
                            INSERT OR REPLACE INTO memory_embeddings
                              (memory_id, character_id, model_id, dim, vector_blob, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (new_id, cid, model_id, dim, blob, now_iso),
                        )
                        created_vectors.append((model_id, new_id, norm_vec))
                    applied_ops.append({"action": "add_pinned", "new_memory_id": new_id})

        if not applied_ops:
            return {
                "ok": True,
                "mutated": False,
                "character_id": cid,
                "summary": "",
                "trace_id": trace_id,
            }

        for model_id, mem_id, norm_vec in created_vectors:
            self._upsert_into_vector_store(cid, model_id, mem_id, norm_vec)

        mutation_id = f"cur_{uuid.uuid4().hex[:16]}"
        summary = str(parsed_plan.get("summary") or "已根据你的反馈更正记忆").strip()
        snapshot = {
            "mutation_id": mutation_id,
            "character_id": cid,
            "message_id": message_id,
            "summary": summary,
            "user_text": cleaned_input,
            "created_ids": created_ids,
            "before_rows": list(before_rows.values()),
            "operations": applied_ops,
            "undone": False,
            "created_at": now_iso,
        }
        await self._save_snapshot(snapshot)

        # Best-effort real-time broadcast to frontend ChatRoomPage badge
        if self.ws_hub is not None:
            broadcast_fn = getattr(self.ws_hub, "broadcast", None)
            if callable(broadcast_fn):
                try:
                    await broadcast_fn(
                        "memory.curated",
                        {
                            "mutation_id": mutation_id,
                            "message_id": message_id,
                            "character_id": cid,
                            "summary": summary,
                        },
                    )
                except Exception as exc:
                    logger.warning("Failed broadcasting memory.curated WS event: %s", exc)

        return {
            "ok": True,
            "mutated": True,
            "mutation_id": mutation_id,
            "character_id": cid,
            "message_id": message_id,
            "summary": summary,
            "created_ids": created_ids,
            "updated_ids": updated_ids,
            "operations": applied_ops,
            "trace_id": trace_id,
        }

    async def undo_curation(self, mutation_id: str) -> dict[str, Any]:
        """Cleanly reverse a previous one-sentence curation mutation by `mutation_id`."""
        mid = (mutation_id or "").strip()
        snapshot = self._curation_snapshots.get(mid)
        if snapshot is None:
            persisted = await self._load_persisted_snapshots()
            snapshot = persisted.get(mid)
            if snapshot is not None:
                self._curation_snapshots[mid] = snapshot

        if snapshot is None:
            raise AppError(
                "ERR_MUTATION_NOT_FOUND",
                f"未找到可撤销的记忆更正记录：{mid}",
                status_code=404,
                detail={"mutation_id": mid},
            )

        if snapshot.get("undone"):
            return {
                "ok": True,
                "undone": True,
                "already_undone": True,
                "mutation_id": mid,
                "character_id": snapshot["character_id"],
                "summary": snapshot.get("summary", ""),
                "restored_ids": [],
                "deleted_ids": [],
            }

        cid = str(snapshot["character_id"])
        before_rows: list[dict[str, Any]] = list(snapshot.get("before_rows") or [])
        created_ids: list[int] = [int(x) for x in (snapshot.get("created_ids") or [])]

        async with self.db.write_transaction() as conn:
            # 1. Restore modified/superseded rows to exact pre-curation state
            for row in before_rows:
                await conn.execute(
                    """
                    UPDATE memories
                    SET tier = ?, atom_type = ?, durability = ?, imprint_level = ?,
                        subject = ?, polarity = ?, content = ?, evidence_excerpt = ?,
                        tokenized_content = ?, topics_json = ?, importance = ?, salience = ?,
                        mention_policy = ?, event_time = ?, valid_from = ?, valid_to = ?,
                        superseded_by = ?, mention_feedback_json = ?, status = ?, updated_at = ?
                    WHERE id = ? AND character_id = ?
                    """,
                    (
                        row["tier"],
                        row["atom_type"],
                        row["durability"],
                        row["imprint_level"],
                        row["subject"],
                        row["polarity"],
                        row["content"],
                        row["evidence_excerpt"],
                        row["tokenized_content"],
                        row["topics_json"],
                        row["importance"],
                        row["salience"],
                        row["mention_policy"],
                        row["event_time"],
                        row["valid_from"],
                        row["valid_to"],
                        row["superseded_by"],
                        row["mention_feedback_json"],
                        row["status"],
                        row["updated_at"],
                        int(row["id"]),
                        cid,
                    ),
                )

            # 2. Physically remove memories created by this curation (triggers clean FTS5; FK cascade cleans vectors/graph)
            for new_id in created_ids:
                await conn.execute(
                    "DELETE FROM memories WHERE id = ? AND character_id = ?",
                    (new_id, cid),
                )

        for new_id in created_ids:
            self._evict_from_vector_store(cid, new_id)

        snapshot["undone"] = True
        await self._save_snapshot(snapshot)

        logger.info(
            "Undid memory curation mutation_id=%s char=%s restored=%s deleted=%s",
            mid,
            cid,
            [int(r["id"]) for r in before_rows],
            created_ids,
        )
        return {
            "ok": True,
            "undone": True,
            "mutation_id": mid,
            "character_id": cid,
            "summary": snapshot.get("summary", ""),
            "restored_ids": [int(r["id"]) for r in before_rows],
            "deleted_ids": created_ids,
        }

    # ------------------------------------------------------------------
    # 3. Thorough physical delete (zero cross-restart residue)
    # ------------------------------------------------------------------

    async def hard_delete_memory(self, character_id: str, memory_id: int) -> bool:
        """Physically delete a memory owned by `character_id` and purge FTS5, vectors, and graph edges."""
        cid = (character_id or "").strip()
        if not cid:
            raise AppError("ERR_CHARACTER_ID_REQUIRED", "必须提供 character_id", status_code=400)

        deleted = False
        async with self.db.write_transaction() as conn:
            async with conn.execute(
                "SELECT id FROM memories WHERE id = ? AND character_id = ?",
                (int(memory_id), cid),
            ) as cur:
                existing = await cur.fetchone()
            if existing is None:
                return False

            # PRAGMA foreign_keys=ON cascades memory_embeddings & memory_graph_edges;
            # trg_memories_ad deletes from memories_fts.
            await conn.execute(
                "DELETE FROM memories WHERE id = ? AND character_id = ?",
                (int(memory_id), cid),
            )
            deleted = True

        if deleted:
            self._evict_from_vector_store(cid, int(memory_id))
            logger.info("Hard-deleted memory id=%d for char=%s", int(memory_id), cid)
        return deleted
