"""Danmaku denoising/clustering, sponsorship stripping, and subtitle parsing/validation."""

from __future__ import annotations

import html
import logging
import math
import re
import xml.etree.ElementTree as ET
import zlib
from collections import Counter, defaultdict
from urllib.parse import urlsplit

from app.tv.models import DanmakuPeak, TimelineCue

logger = logging.getLogger(__name__)

# Danmaku XML safety bounds
MAX_DANMAKU_COMPRESSED_BYTES = 5 * 1024 * 1024
MAX_DANMAKU_XML_BYTES = 8 * 1024 * 1024
MAX_DANMAKU_ENTRIES = 20_000
_XML_ILLEGAL_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_XML_DANGEROUS_DTD_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)

# Danmaku denoising & laughter normalization
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff\u2060]+")
_PURE_LAUGH_RE = re.compile(
    r"^(?:哈{2,}|[hH]{3,}|(?:ha){2,}|(?:he){3,}|233+|xswl)[!！~～.。…\s]*$",
    re.IGNORECASE,
)
_INLINE_LONG_LAUGH_RE = re.compile(r"哈{4,}")
_PURE_PUNCT_OR_DIGIT_RE = re.compile(r"^[\W_\d]+$", re.UNICODE)
_DANMAKU_NOISE_EXACT: frozenset[str] = frozenset(
    {
        "第一",
        "第二",
        "第三",
        "前排",
        "沙发",
        "板凳",
        "占楼",
        "打卡",
        "签到",
        "报到",
        "报道",
        "留名",
        "合影",
        "到此一游",
        "弹幕护体",
        "护体",
        "高能护体",
        "保护",
        "空降",
        "空降成功",
        "感谢空降",
        "指路",
        "感谢指路",
        "借楼",
        "冒泡",
        "路过",
        "有人吗",
        "在吗",
        "几点了",
        "已三连",
        "三连了",
        "下次一定",
        "白嫖",
        "来了",
        "来了来了",
        "测试",
        "test",
        "考古",
        "日常",
        "一血",
        "二血",
        "围观",
    }
)
_DANMAKU_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^20\d{2}[年.\-/]\d{1,2}(?:[月.\-/]\d{1,2}日?)?.*(?:打卡|签到|考古|报道|报到)?$"),
    re.compile(r"^(?:弹幕)?护体[!！]*$"),
    re.compile(r"^(?:感谢)?空降(?:成功|坐标|指路)?[!！]*$"),
    re.compile(r"^(?:第[一二三四五六七八九十\d]+|前排)(?:打卡|签到|报到|留名)?[!！]*$"),
)

# Commercial sponsorship / ad stripping
MAX_AD_SEGMENT_CHARS = 240
PURE_AD_RATIO_THRESHOLD = 0.65

_AD_TITLE_EXEMPT_KEYWORDS: tuple[str, ...] = (
    "广告",
    "营销",
    "测评",
    "评测",
    "开箱",
    "好物推荐",
    "种草",
    "带货",
    "商业分析",
    "恰饭",
)

_AD_STRONG_ANCHORS: tuple[str, ...] = (
    "本视频由",
    "本期视频由",
    "本期内容由",
    "本节目由",
    "感谢金主",
    "感谢爸爸",
    "感谢赞助",
    "赞助播出",
    "独家赞助",
    "特约赞助",
    "恰饭时间",
    "恰个饭",
    "商单",
    "推广合作",
    "商务合作",
    "点击评论区置顶",
    "评论区置顶链接",
    "置顶链接领券",
    "置顶蓝链",
    "点击下方小黄车",
    "小黄车下单",
    "点击左下角链接",
    "左下角小黄车",
    "蓝链下单",
    "领券下单",
    "专属优惠券",
    "专属福利价",
    "报我名字",
    "专属暗号",
    "官方旗舰店",
)

_AD_WEAK_ANCHORS: tuple[str, ...] = (
    "优惠",
    "折扣",
    "满减",
    "补贴",
    "下单",
    "链接",
    "置顶",
    "福利",
    "推荐一款",
    "安利一款",
    "性价比超高",
    "原价",
    "到手价",
    "活动价",
    "双十一",
    "618",
    "券后",
    "扫码",
    "限时立减",
    "限时活动",
    "买一送一",
    "暗号",
)

_SENTENCE_SPLIT_RE = re.compile(r"([^\n。！？!?；;]+[。！？!?；;]*|\n+)")
_CLAUSE_BOUNDARY_RE = re.compile(r"[，,、：:；;。！？!?\s]")

# Subtitle validation & SRT/VTT parsing
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ALNUM_OR_CJK_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9\u3040-\u30ff\uac00-\ud7af]")
_MOJIBAKE_SEQ_RE = re.compile(r"(?:Ã[\x80-\xbf]|Â[\x80-\xbf]|â€[\x80-\xbf]|ï¿½)")
_SRT_VTT_TIME_RE = re.compile(
    r"^\s*(?:(\d{1,3}):)?(\d{1,2}):(\d{2})[.,](\d{1,3})\s*-->\s*"
    r"(?:(\d{1,3}):)?(\d{1,2}):(\d{2})[.,](\d{1,3})(?:\s+.*)?$"
)
_INLINE_TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]+\}")


def _decompress_danmaku_if_needed(raw: bytes) -> bytes | None:
    if len(raw) > MAX_DANMAKU_COMPRESSED_BYTES:
        logger.warning(
            "Rejected danmaku payload exceeding compressed limit (%d > %d bytes)",
            len(raw),
            MAX_DANMAKU_COMPRESSED_BYTES,
        )
        return None

    stripped = raw.lstrip(b"\xef\xbb\xbf \t\r\n")
    if stripped.startswith(b"<"):
        if len(raw) > MAX_DANMAKU_XML_BYTES:
            logger.warning(
                "Rejected plain danmaku XML exceeding max size (%d > %d bytes)",
                len(raw),
                MAX_DANMAKU_XML_BYTES,
            )
            return None
        return raw

    # Bilibili /x/v1/dm/list.so uses raw RFC-1951 deflate (-15); also tolerate zlib/gzip.
    for wbits in (-zlib.MAX_WBITS, zlib.MAX_WBITS | 32, zlib.MAX_WBITS):
        try:
            decomp = zlib.decompressobj(wbits)
            out = decomp.decompress(raw, MAX_DANMAKU_XML_BYTES + 1)
            if len(out) > MAX_DANMAKU_XML_BYTES or decomp.unconsumed_tail:
                logger.warning(
                    "Rejected danmaku payload: decompressed size exceeds limit (%d bytes)",
                    MAX_DANMAKU_XML_BYTES,
                )
                return None
            out += decomp.flush(MAX_DANMAKU_XML_BYTES - len(out) + 1)
            if len(out) > MAX_DANMAKU_XML_BYTES:
                logger.warning(
                    "Rejected danmaku payload after flush: size exceeds limit (%d bytes)",
                    MAX_DANMAKU_XML_BYTES,
                )
                return None
            return out
        except zlib.error:
            continue

    logger.warning("Failed to decompress or recognize danmaku XML payload (%d bytes)", len(raw))
    return None


def parse_bilibili_danmaku_xml(xml_bytes: bytes) -> list[tuple[float, str]]:
    """Safely decompress and parse Bilibili ``<d p="time,...">text</d>`` XML danmaku."""
    if not isinstance(xml_bytes, (bytes, bytearray)) or not xml_bytes:
        return []

    raw = _decompress_danmaku_if_needed(bytes(xml_bytes))
    if not raw:
        return []

    if _XML_DANGEROUS_DTD_RE.search(raw):
        logger.warning("Rejected danmaku XML containing DOCTYPE/ENTITY declaration")
        return []

    try:
        xml_text = raw.decode("utf-8", errors="replace")
    except Exception as exc:
        logger.warning("Failed to decode danmaku XML text: %s", exc)
        return []

    xml_text = _XML_ILLEGAL_CTRL_RE.sub("", xml_text)
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning("Malformed danmaku XML ignored: %s", exc)
        return []

    entries: list[tuple[float, str]] = []
    skipped = 0
    for elem in root.iter("d"):
        if len(entries) >= MAX_DANMAKU_ENTRIES:
            logger.info("Truncated danmaku parsing at MAX_DANMAKU_ENTRIES=%d", MAX_DANMAKU_ENTRIES)
            break
        p_attr = elem.attrib.get("p", "")
        if not p_attr:
            skipped += 1
            continue
        first_field = p_attr.split(",", 1)[0].strip()
        try:
            at_sec = float(first_field)
        except ValueError:
            skipped += 1
            continue
        if not math.isfinite(at_sec) or at_sec < 0.0:
            skipped += 1
            continue

        text = _ZERO_WIDTH_RE.sub("", elem.text or "")
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            skipped += 1
            continue
        entries.append((at_sec, text))

    if skipped:
        logger.debug("Skipped %d invalid/empty danmaku XML nodes", skipped)

    entries.sort(key=lambda item: item[0])
    return entries


def _normalize_danmaku_text(raw_text: str) -> str | None:
    text = _ZERO_WIDTH_RE.sub("", raw_text or "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None

    # Normalize laughter BEFORE pure-digit noise check so "23333" becomes "哈哈哈"
    if _PURE_LAUGH_RE.match(text):
        return "哈哈哈"
    text = _INLINE_LONG_LAUGH_RE.sub("哈哈哈", text)

    lowered = text.lower()
    if lowered in _DANMAKU_NOISE_EXACT:
        return None
    for pat in _DANMAKU_NOISE_PATTERNS:
        if pat.match(text):
            return None

    if _PURE_PUNCT_OR_DIGIT_RE.match(text):
        return None

    # Drop single lone ASCII character fillers (e.g. "a", "x")
    if len(text) == 1 and ord(text[0]) < 128:
        return None

    return text


def _char_set_for_jaccard(text: str) -> frozenset[str]:
    chars = [ch for ch in text.lower() if ch.isalnum()]
    if chars:
        return frozenset(chars)
    return frozenset(ch for ch in text.lower() if not ch.isspace())


def _cluster_danmaku_texts(
    texts: list[str],
    *,
    jaccard_threshold: float = 0.6,
    max_short_len: int = 24,
    top_k: int = 5,
) -> list[tuple[str, int]]:
    """Cluster exact duplicates and short danmaku with character Jaccard >= 0.6."""
    if not texts:
        return []

    exact_counts = Counter(texts)
    # Sort deterministic: highest frequency first, then shorter representative, then lexical
    ordered = sorted(exact_counts.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))

    # Limit pairwise Jaccard scan to top 200 distinct variants for bounded latency
    clusters: list[dict[str, object]] = []
    for text, count in ordered[:200]:
        cset = _char_set_for_jaccard(text)
        is_short = len(text) <= max_short_len and len(cset) >= 2
        merged = False

        if is_short:
            for cluster in clusters:
                if not cluster["short"]:
                    continue
                rep_set: frozenset[str] = cluster["cset"]  # type: ignore[assignment]
                inter = len(cset & rep_set)
                if inter == 0:
                    continue
                union = len(cset | rep_set)
                if union > 0 and (inter / union) >= jaccard_threshold:
                    cluster["count"] = int(cluster["count"]) + count  # type: ignore[arg-type]
                    merged = True
                    break

        if not merged:
            clusters.append(
                {
                    "rep": text,
                    "count": count,
                    "cset": cset,
                    "short": is_short,
                }
            )

    clusters.sort(key=lambda c: (-int(c["count"]), len(str(c["rep"])), str(c["rep"])))  # type: ignore[arg-type]
    return [(str(c["rep"]), int(c["count"])) for c in clusters[:top_k]]  # type: ignore[arg-type]


def _format_cluster_label(text: str, count: int) -> str:
    return f"{text}×{count}" if count > 1 else text


def _format_mmss(sec: float) -> str:
    total = max(0, int(sec))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def filter_danmaku(
    entries: list[tuple[float, str]],
    *,
    max_chars: int = 600,
) -> tuple[list[DanmakuPeak], str]:
    """Filter noise danmaku, normalize laughter, cluster via Jaccard>=0.6, and find 30s peaks.

    Returns ``(top3_non_adjacent_peaks, truncated_summary)``.
    """
    if not entries:
        return [], ""

    cleaned: list[tuple[float, str]] = []
    dropped = 0
    for at_sec, raw_text in entries:
        if not math.isfinite(at_sec) or at_sec < 0.0:
            dropped += 1
            continue
        norm = _normalize_danmaku_text(raw_text)
        if norm is None:
            dropped += 1
            continue
        cleaned.append((float(at_sec), norm))

    if dropped:
        logger.debug(
            "filter_danmaku dropped %d/%d noise entries (%d retained)",
            dropped,
            len(entries),
            len(cleaned),
        )

    if not cleaned:
        return [], ""

    # Bucket into 30s windows and greedily select Top 3 non-adjacent windows
    window_sec = 30.0
    buckets: dict[int, list[str]] = defaultdict(list)
    for at_sec, text in cleaned:
        bucket_idx = int(at_sec // window_sec)
        buckets[bucket_idx].append(text)

    ranked_buckets = sorted(
        buckets.items(),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )

    chosen_indices: list[int] = []
    for bucket_idx, _bucket_texts in ranked_buckets:
        if len(chosen_indices) >= 3:
            break
        # Non-adjacent means bucket indices differ by at least 2 (no shared boundary)
        if any(abs(bucket_idx - prev_idx) < 2 for prev_idx in chosen_indices):
            continue
        chosen_indices.append(bucket_idx)

    chosen_indices.sort()
    peaks: list[DanmakuPeak] = []
    for idx in chosen_indices:
        bucket_texts = buckets[idx]
        clustered = _cluster_danmaku_texts(bucket_texts, top_k=4)
        highlights = [_format_cluster_label(rep, cnt) for rep, cnt in clustered]
        peaks.append(
            DanmakuPeak(
                start_sec=idx * window_sec,
                end_sec=(idx + 1) * window_sec,
                count=len(bucket_texts),
                highlights=highlights,
            )
        )

    # Full-video Top 5 high-frequency clustered themes
    all_texts = [text for _, text in cleaned]
    top_global = _cluster_danmaku_texts(all_texts, top_k=5)
    global_part = "全片高频：" + "、".join(_format_cluster_label(rep, cnt) for rep, cnt in top_global)

    if peaks:
        peak_chunks = [
            f"{_format_mmss(p.start_sec)}-{_format_mmss(p.end_sec)}({p.count}条: {'/'.join(p.highlights[:3])})"
            for p in peaks
        ]
        summary = f"{global_part}；高能时刻：" + "；".join(peak_chunks)
    else:
        summary = global_part

    if max_chars <= 0:
        return peaks, ""
    if len(summary) > max_chars:
        summary = summary[: max(0, max_chars - 1)] + "…"

    return peaks, summary


def _find_strong_anchor_pos(segment: str) -> int | None:
    lowered = segment.lower()
    best_pos: int | None = None
    for anchor in _AD_STRONG_ANCHORS:
        idx = lowered.find(anchor.lower())
        if idx != -1 and (best_pos is None or idx < best_pos):
            best_pos = idx
    return best_pos


def _count_distinct_weak_anchors(segment: str) -> int:
    lowered = segment.lower()
    return sum(1 for anchor in _AD_WEAK_ANCHORS if anchor.lower() in lowered)


def _strip_capped_span(segment: str, anchor_pos: int, budget: int) -> tuple[str, int]:
    """Remove at most ``budget`` characters from ``segment`` centered around ``anchor_pos``."""
    if budget <= 0:
        return segment, 0
    if len(segment) <= budget:
        return "", len(segment)

    # Walk backwards slightly to nearest clause boundary (up to 24 chars before anchor)
    start = max(0, anchor_pos - 24)
    if start > 0:
        boundary_matches = list(_CLAUSE_BOUNDARY_RE.finditer(segment[start:anchor_pos]))
        if boundary_matches:
            start = start + boundary_matches[-1].end()
        else:
            start = anchor_pos
    else:
        start = 0

    end = min(len(segment), start + budget)
    removed = end - start
    remaining = segment[:start] + segment[end:]
    return remaining, removed


def strip_ad_segments(text: str, *, title: str = "") -> tuple[str, bool]:
    """Strip commercial sponsorship blocks (<=240 chars per block) and flag pure ads (>=65%).

    Returns ``(cleaned_text, is_pure_ad)``.
    Exempts videos whose title explicitly concerns ads/marketing/product reviews.
    """
    if not isinstance(text, str) or not text.strip():
        return "", False

    norm_title = (title or "").strip()
    if norm_title and any(kw in norm_title for kw in _AD_TITLE_EXEMPT_KEYWORDS):
        logger.debug("strip_ad_segments exempted due to title=%r", norm_title)
        return text, False

    original_non_ws = len(re.sub(r"\s+", "", text))
    if original_non_ws == 0:
        return "", False

    tokens = _SENTENCE_SPLIT_RE.findall(text)
    if not tokens:
        tokens = [text]

    kept_parts: list[str] = []
    stripped_non_ws = 0
    in_ad_block = False
    block_stripped_chars = 0

    for tok in tokens:
        if not tok.strip():
            # Preserve paragraph/newline breaks and end an active ad continuation block
            in_ad_block = False
            block_stripped_chars = 0
            kept_parts.append(tok)
            continue

        strong_pos = _find_strong_anchor_pos(tok)
        weak_count = _count_distinct_weak_anchors(tok)

        if strong_pos is not None:
            # Each independent strong anchor starts its own 240-char bounded segment,
            # while subsequent weak-anchor continuations share this segment's cap.
            in_ad_block = True
            block_stripped_chars = 0
            budget = MAX_AD_SEGMENT_CHARS
            remainder, removed_len = _strip_capped_span(tok, strong_pos, budget)
            if removed_len > 0:
                removed_non_ws = len(re.sub(r"\s+", "", tok)) - len(re.sub(r"\s+", "", remainder))
                stripped_non_ws += max(0, removed_non_ws)
                block_stripped_chars += removed_len
            if remainder:
                kept_parts.append(remainder)
            continue

        if weak_count >= 2 or (in_ad_block and weak_count >= 1):
            if not in_ad_block:
                in_ad_block = True
                block_stripped_chars = 0
            budget = MAX_AD_SEGMENT_CHARS - block_stripped_chars
            if budget <= 0:
                kept_parts.append(tok)
                continue
            # Anchor at first weak keyword when capping an oversized sentence
            lowered_tok = tok.lower()
            first_weak_pos = min(
                (lowered_tok.find(w.lower()) for w in _AD_WEAK_ANCHORS if w.lower() in lowered_tok),
                default=0,
            )
            remainder, removed_len = _strip_capped_span(tok, first_weak_pos, budget)
            if removed_len > 0:
                removed_non_ws = len(re.sub(r"\s+", "", tok)) - len(re.sub(r"\s+", "", remainder))
                stripped_non_ws += max(0, removed_non_ws)
                block_stripped_chars += removed_len
            if remainder:
                kept_parts.append(remainder)
            continue

        # Normal content sentence
        in_ad_block = False
        block_stripped_chars = 0
        kept_parts.append(tok)

    cleaned = "".join(kept_parts)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    ratio = stripped_non_ws / max(1, original_non_ws)
    is_pure_ad = ratio >= PURE_AD_RATIO_THRESHOLD

    if stripped_non_ws > 0:
        logger.info(
            "strip_ad_segments removed %d/%d non-ws chars (%.1f%%, is_pure_ad=%s)",
            stripped_non_ws,
            original_non_ws,
            ratio * 100.0,
            is_pure_ad,
        )

    return cleaned, is_pure_ad


def _extract_cjk_bigrams(text: str) -> set[str]:
    bigrams: set[str] = set()
    for run in _CJK_RUN_RE.findall(text):
        if len(run) < 2:
            continue
        for i in range(len(run) - 1):
            bigrams.add(run[i : i + 2])
    return bigrams


def validate_bilibili_ai_subtitle(
    cues: list[TimelineCue],
    *,
    subtitle_url: str,
    aid: int | str,
    cid: int | str,
    title: str,
    duration_sec: float,
) -> tuple[bool, str]:
    """Validate Bilibili AI subtitle against CDN mismatch (串片), mojibake, and bad timing."""
    if not cues:
        logger.warning("Rejected Bilibili subtitle: empty cue list")
        return False, "字幕为空"

    # 1. /ai_subtitle/ aid+cid path prefix check
    aid_str = str(aid or "").strip()
    cid_str = str(cid or "").strip()
    parsed_path = urlsplit(subtitle_url or "").path
    lower_path = parsed_path.lower()
    if "/ai_subtitle/" in lower_path and aid_str and cid_str:
        after_marker = parsed_path[lower_path.index("/ai_subtitle/") + len("/ai_subtitle/") :]
        tail = after_marker.strip("/")
        if tail.lower().startswith("prod/"):
            tail = tail[5:]
        filename = tail.split("/")[-1] if tail else ""
        accepted_prefixes = (
            f"{aid_str}{cid_str}",
            f"{aid_str}_{cid_str}",
            f"{aid_str}-{cid_str}",
        )
        if not filename.startswith(accepted_prefixes):
            logger.warning(
                "Rejected Bilibili AI subtitle due to aid/cid mismatch: expected=%s+%s path=%s",
                aid_str,
                cid_str,
                parsed_path,
            )
            return False, f"AI 字幕路径与当前视频 aid/cid 不匹配（疑似串片）"

    # 2. Timing validity: non-negative, finite, monotonic, within duration
    prev_sec = -1.0
    max_allowed_sec = duration_sec + 5.0 if duration_sec > 0.0 else float("inf")
    for cue in cues:
        at = float(cue.at_sec)
        if not math.isfinite(at) or at < 0.0:
            logger.warning("Rejected Bilibili subtitle: negative or non-finite timestamp %r", at)
            return False, "字幕包含非法或负时间戳"
        if at < prev_sec:
            logger.warning(
                "Rejected Bilibili subtitle: non-monotonic timestamp %.2f < %.2f",
                at,
                prev_sec,
            )
            return False, "字幕时间戳非单调递增"
        if at > max_allowed_sec:
            logger.warning(
                "Rejected Bilibili subtitle: timestamp %.2fs exceeds duration %.2fs",
                at,
                duration_sec,
            )
            return False, "字幕时间戳超出视频总时长"
        prev_sec = at

    # 3. Garbled / mojibake ratio check
    joined = "".join(cue.text for cue in cues)
    non_ws = re.sub(r"\s+", "", joined)
    if not non_ws:
        logger.warning("Rejected Bilibili subtitle: whitespace-only content")
        return False, "字幕内容为空"

    garbled_count = 0
    for ch in non_ws:
        code = ord(ch)
        if (
            ch == "\ufffd"
            or code < 32
            or (0x7F <= code <= 0x9F)
            or (0xE000 <= code <= 0xF8FF)
        ):
            garbled_count += 1
    mojibake_hits = len(_MOJIBAKE_SEQ_RE.findall(non_ws))
    garbled_ratio = (garbled_count + mojibake_hits * 2) / max(1, len(non_ws))
    if garbled_ratio > 0.15:
        logger.warning(
            "Rejected Bilibili subtitle: garbled ratio %.2f%% exceeds threshold",
            garbled_ratio * 100.0,
        )
        return False, f"字幕乱码率过高 ({garbled_ratio:.0%})"

    # 4. Title CJK 2-gram overlap check (cross-language exempted)
    title_cjk_chars = _CJK_CHAR_RE.findall(title or "")
    sub_cjk_chars = _CJK_CHAR_RE.findall(non_ws)
    sub_alnum_cjk = _ALNUM_OR_CJK_RE.findall(non_ws)
    sub_cjk_ratio = len(sub_cjk_chars) / max(1, len(sub_alnum_cjk))

    if len(title_cjk_chars) < 4 or sub_cjk_ratio < 0.25 or len(sub_cjk_chars) < 12:
        logger.debug(
            "Cross-language/short subtitle exempted from CJK 2-gram check "
            "(title_cjk=%d sub_cjk=%d sub_cjk_ratio=%.2f)",
            len(title_cjk_chars),
            len(sub_cjk_chars),
            sub_cjk_ratio,
        )
        return True, "ok"

    title_bigrams = _extract_cjk_bigrams(title or "")
    sub_bigrams = _extract_cjk_bigrams(non_ws)
    if len(title_bigrams) >= 3:
        overlap_count = len(title_bigrams & sub_bigrams)
        overlap_ratio = overlap_count / len(title_bigrams)
        if overlap_count == 0 or (len(title_bigrams) >= 15 and overlap_ratio < 0.05):
            logger.warning(
                "Rejected Bilibili AI subtitle: low CJK 2-gram overlap with title "
                "(overlap=%d/%d, ratio=%.3f, title=%r)",
                overlap_count,
                len(title_bigrams),
                overlap_ratio,
                title,
            )
            return False, "AI 字幕与视频标题主题不匹配（疑似串片）"

    return True, "ok"


def _parse_timestamp_parts(
    hours: str | None,
    minutes: str,
    seconds: str,
    millis: str,
) -> float:
    h = int(hours) if hours is not None else 0
    m = int(minutes)
    s = int(seconds)
    # Pad fractional milliseconds (e.g. ".5" -> 500ms, ".05" -> 50ms)
    ms_str = millis.ljust(3, "0")[:3]
    ms = int(ms_str)
    return h * 3600.0 + m * 60.0 + s + ms / 1000.0


def parse_srt_or_vtt(raw_text: str, *, max_cues: int = 400) -> list[TimelineCue]:
    """Parse SRT or WebVTT subtitles into chronological ``TimelineCue`` entries."""
    if not isinstance(raw_text, str) or not raw_text.strip() or max_cues <= 0:
        return []

    normalized = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", normalized)

    cues: list[TimelineCue] = []
    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue

        first_upper = lines[0].upper()
        if (
            first_upper.startswith("WEBVTT")
            or first_upper.startswith("NOTE")
            or first_upper.startswith("STYLE")
            or first_upper.startswith("REGION")
        ):
            continue

        time_line_idx: int | None = None
        time_match: re.Match[str] | None = None
        for idx, line in enumerate(lines[:2]):
            m = _SRT_VTT_TIME_RE.match(line)
            if m is not None:
                time_line_idx = idx
                time_match = m
                break

        if time_line_idx is None or time_match is None:
            continue

        start_sec = _parse_timestamp_parts(
            time_match.group(1),
            time_match.group(2),
            time_match.group(3),
            time_match.group(4),
        )
        if start_sec < 0.0 or not math.isfinite(start_sec):
            continue

        text_lines = lines[time_line_idx + 1 :]
        if not text_lines:
            continue

        raw_cue_text = " ".join(text_lines)
        cleaned_text = _INLINE_TAG_RE.sub("", raw_cue_text)
        cleaned_text = html.unescape(cleaned_text)
        cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()
        if not cleaned_text:
            continue

        cues.append(
            TimelineCue(
                at_sec=round(start_sec, 3),
                text=cleaned_text,
                kind="subtitle",
            )
        )

    cues.sort(key=lambda c: c.at_sec)

    if len(cues) > max_cues:
        original_len = len(cues)
        if max_cues == 1:
            sampled = [cues[0]]
        else:
            indices = [
                int(round(i * (original_len - 1) / (max_cues - 1)))
                for i in range(max_cues)
            ]
            sampled = [cues[i] for i in indices]
        logger.info(
            "parse_srt_or_vtt downsampled %d cues evenly to max_cues=%d",
            original_len,
            max_cues,
        )
        return sampled

    return cues


__all__ = [
    "filter_danmaku",
    "parse_bilibili_danmaku_xml",
    "parse_srt_or_vtt",
    "strip_ad_segments",
    "validate_bilibili_ai_subtitle",
]
