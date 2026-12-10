"""TTS base abstractions, audio format helpers, and Fish Audio emotion tag adaptation."""

from __future__ import annotations

import logging
import math
import re
import shutil
import struct
import subprocess
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import AppError

logger = logging.getLogger(__name__)

DEFAULT_TTS_PROVIDER = "fish_audio"
DEFAULT_TTS_BASE_URL = "https://api.fish.audio"
DEFAULT_TTS_PROXY_URL = "socks5h://127.0.0.1:1080"
DEFAULT_TTS_MODEL = "s2.1-pro"
DEFAULT_TTS_FORMAT = "ogg"
DEFAULT_TTS_SPEED = 1.0
DEFAULT_TTS_VOLUME = 0.0
DEFAULT_AUDIO_CACHE_MAX_BYTES = 500 * 1024 * 1024  # 500 MB hard LRU ceiling

VOICE_MIN_SECONDS = 3
VOICE_MAX_SECONDS_DEFAULT = 60
VOICE_MAX_CHARS_DEFAULT = 360

_DRAMA3_CHARS_PER_SEC = 4.2
_TARGET_SPEED_MIN_RATIO = 0.85
_TARGET_SPEED_MAX_RATIO = 1.20
_TARGET_SPEED_ABS_MIN = 0.70
_TARGET_SPEED_ABS_MAX = 1.40
_FFPROBE_TIMEOUT_SECONDS = 3.0

SUPPORTED_TTS_PROVIDERS: frozenset[str] = frozenset({"fish_audio"})
SUPPORTED_AUDIO_FORMATS: frozenset[str] = frozenset({"ogg", "mp3", "wav"})
FISH_AUDIO_SUPPORTED_MODELS: tuple[str, ...] = (
    "s2.1-pro",
    "s2-pro",
    "drama-3",
    "speech-1.6",
)

AUDIO_MEDIA_TYPES: dict[str, str] = {
    "ogg": "audio/ogg",
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
}

_FORMAT_ALIASES: dict[str, str] = {
    "ogg": "ogg",
    "opus": "ogg",
    "ogg/opus": "ogg",
    "mp3": "mp3",
    "wav": "wav",
}

# Match parenthesized emotion/stage tags such as (whispering), (laughing), (sigh), (soft tone).
# Require at least 2 chars starting with ASCII letter and not preceded by ASCII identifier chars
# so function calls like func(arg) or list markers like (a) are not mangled.
_PAREN_EMOTION_TAG_RE = re.compile(
    r"(?<![A-Za-z0-9_])\(([A-Za-z][A-Za-z0-9 _-]{0,46}[A-Za-z0-9])\)"
)
_BRACKET_EMOTION_TAG_RE = re.compile(
    r"(?<![A-Za-z0-9_])\[([A-Za-z][A-Za-z0-9 _-]{0,46}[A-Za-z0-9])\]"
)

MAX_CUSTOM_REGEXES = 10
MAX_CUSTOM_REGEX_LENGTH = 200

DEFAULT_TTS_TEXT_FILTER: dict[str, Any] = {
    "enabled": True,
    "strip_cn_parens": True,       # （...） 全角圆括号（支持简单嵌套迭代清除）
    "strip_en_parens": True,       # (...) 半角圆括号（保护 Fish Audio 英文情绪标签）
    "strip_cn_quotes": True,       # “...” 中文双引号（单行非贪婪防吞整段）
    "strip_en_quotes": False,      # "..." 英文双引号（可选）
    "strip_angle_brackets": True,  # <...> 与 ＜...＞ 尖括号
    "strip_square_cn": True,       # 【...】 方头括号（如角色心理活动或系统提示）
    "strip_asterisks": False,      # *...* 星号动作（可选）
    "preserve_emotion_tags": True, # 保留 Fish Audio 英文情绪标签 (whispering) 等
    "custom_regexes": [],          # 自定义正则字符串列表（最多 10 条，单条 <= 200 字）
}

_TTS_FILTER_BOOL_KEYS: tuple[str, ...] = (
    "enabled",
    "strip_cn_parens",
    "strip_en_parens",
    "strip_cn_quotes",
    "strip_en_quotes",
    "strip_angle_brackets",
    "strip_square_cn",
    "strip_asterisks",
    "preserve_emotion_tags",
)

# Built-in media / control blocks stripped unconditionally before TTS synthesis.
# Note: <voice ...> / </voice> only strips the XML shell so spoken dialogue inside stays speakable.
_VOICE_TAG_SHELL_RE = re.compile(r"</?voice\b[^>]*>", re.IGNORECASE)
_BUILTIN_MEDIA_CONTROL_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"<image\b[^>]*>[\s\S]*?</image>|<image\b[^>]*/>", re.IGNORECASE),
    re.compile(r"<draw\b[^>]*>[\s\S]*?</draw>|<draw\b[^>]*/>", re.IGNORECASE),
    re.compile(r"<thought\b[^>]*>[\s\S]*?</thought>", re.IGNORECASE),
    re.compile(r"<think\b[^>]*>[\s\S]*?</think>", re.IGNORECASE),
    _VOICE_TAG_SHELL_RE,
    re.compile(r"\[(?:IMG|IMAGE):[^\]]*\]", re.IGNORECASE),
    re.compile(r"\[SILENT\]", re.IGNORECASE),
    re.compile(r"!\[[^\]]*\]\([^)]*\)"),
)

# Configurable RP narration/markup strip regexes.
_CN_PARENS_INNER_RE = re.compile(r"（[^（）]*）")
_EN_PARENS_INNER_RE = re.compile(r"\([^()]*\)")
_EN_ANGLE_INNER_RE = re.compile(r"<[^<>\n]*>")
_CN_ANGLE_INNER_RE = re.compile(r"＜[^＜＞\n]*＞")
_CN_SQUARE_INNER_RE = re.compile(r"【[^【】]*】")
_CN_QUOTES_RE = re.compile(r"“[^”\n]*”")
_EN_QUOTES_RE = re.compile(r'"[^"\n]*"')
_ASTERISKS_RE = re.compile(r"\*\*[^*\n]+\*\*|\*[^*\n]+\*")

# Whitespace & orphaned punctuation cleanup helpers.
_HORIZ_WS_RE = re.compile(r"[ \t\u3000]+")
_LEADING_ORPHAN_PUNCT_RE = re.compile(r"^[，,、。；;：:]+\s*")
_LEADING_TAG_THEN_ORPHAN_PUNCT_RE = re.compile(
    r"^((?:(?:\[[A-Za-z][A-Za-z0-9 _-]{0,46}[A-Za-z0-9]\]|\([A-Za-z][A-Za-z0-9 _-]{0,46}[A-Za-z0-9]\))\s*)+)[，,、。；;：:]+\s*"
)
_EXCLAIM_Q_TRAILING_PUNCT_RE = re.compile(r"([！？!?])[，,、。；;：:]+")
_DUP_CLAUSE_PUNCT_RE = re.compile(r"([，,、；;：:])\s*[，,、；;：:]+")
_CLAUSE_BEFORE_END_PUNCT_RE = re.compile(r"[，,、；;：:]\s*([。！？!?])")
_DUP_CN_PERIOD_RE = re.compile(r"。{2,}")


def normalize_audio_format(fmt: str | None) -> str:
    """Validate and normalize an audio format to one of: ogg, mp3, wav."""
    if fmt is None or not str(fmt).strip():
        return DEFAULT_TTS_FORMAT
    key = str(fmt).strip().lower()
    normalized = _FORMAT_ALIASES.get(key)
    if normalized is None or normalized not in SUPPORTED_AUDIO_FORMATS:
        raise AppError(
            "ERR_TTS_INVALID_FORMAT",
            f"不支持的音频格式：{fmt}",
            status_code=400,
            detail={"supported_formats": sorted(SUPPORTED_AUDIO_FORMATS)},
        )
    return normalized


def media_type_for_format(fmt: str) -> str:
    """Return the HTTP Content-Type for a normalized audio format."""
    return AUDIO_MEDIA_TYPES[normalize_audio_format(fmt)]


def is_s2_model(model_id: str | None) -> bool:
    """Return True for Fish Audio S2 family models (s2, s2-pro, s2.1-pro, etc.)."""
    if not model_id:
        return False
    return model_id.strip().lower().startswith("s2")


def supports_bracket_emotion_tags(model_id: str | None) -> bool:
    """Return True for Fish Audio models supporting [bracket] emotion tags (S2 family & drama-3)."""
    if not model_id:
        return False
    normalized = model_id.strip().lower()
    return is_s2_model(normalized) or normalized.startswith("drama-3")


def _find_fenced_close(text: str, pos: int, fence_char: str, min_len: int) -> int | None:
    """Locate the start index of a closing fence run of at least ``min_len`` chars."""
    n = len(text)
    i = pos
    while i < n:
        if text[i] == fence_char:
            j = i
            while j < n and text[j] == fence_char:
                j += 1
            if (j - i) >= min_len:
                return i
            i = j
        else:
            i += 1
    return None


def _find_inline_code_close(text: str, pos: int, tick_len: int) -> int | None:
    """Locate the start index of an exact-length backtick closing delimiter."""
    n = len(text)
    i = pos
    while i < n:
        if text[i] == "`":
            j = i
            while j < n and text[j] == "`":
                j += 1
            if (j - i) == tick_len:
                return i
            i = j
        else:
            i += 1
    return None


def _split_markdown_code_segments(text: str) -> list[tuple[bool, str]]:
    """Split text into ``(is_code, segment)`` pairs protecting fenced & inline code."""
    segments: list[tuple[bool, str]] = []
    plain_buf: list[str] = []
    n = len(text)
    i = 0

    def _flush_plain() -> None:
        if plain_buf:
            segments.append((False, "".join(plain_buf)))
            plain_buf.clear()

    while i < n:
        ch = text[i]
        at_line_start = i == 0 or text[i - 1] == "\n"

        if ch == "`":
            j = i
            while j < n and text[j] == "`":
                j += 1
            tick_len = j - i

            if tick_len >= 3:
                close_start = _find_fenced_close(text, j, "`", tick_len)
                _flush_plain()
                if close_start is not None:
                    close_end = close_start
                    while close_end < n and text[close_end] == "`":
                        close_end += 1
                    segments.append((True, text[i:close_end]))
                    i = close_end
                else:
                    segments.append((True, text[i:]))
                    i = n
                continue

            close_idx = _find_inline_code_close(text, j, tick_len)
            if close_idx is not None:
                _flush_plain()
                segments.append((True, text[i : close_idx + tick_len]))
                i = close_idx + tick_len
                continue

            plain_buf.append(text[i:j])
            i = j
            continue

        if ch == "~" and at_line_start:
            j = i
            while j < n and text[j] == "~":
                j += 1
            tilde_len = j - i
            if tilde_len >= 3:
                close_start = _find_fenced_close(text, j, "~", tilde_len)
                _flush_plain()
                if close_start is not None:
                    close_end = close_start
                    while close_end < n and text[close_end] == "~":
                        close_end += 1
                    segments.append((True, text[i:close_end]))
                    i = close_end
                else:
                    segments.append((True, text[i:]))
                    i = n
                continue
            plain_buf.append(text[i:j])
            i = j
            continue

        plain_buf.append(ch)
        i += 1

    _flush_plain()
    return segments


def adapt_tags(text: str, model_id: str) -> str:
    """Adapt parenthesized emotion tags to square brackets for S2 family and drama-3 models.

    Strictly preserves inline backtick code spans (e.g. `` `(keep)` ``) and
    fenced code blocks (```` ```...``` ```` / ``~~~...~~~``) byte-for-byte.
    Models without bracket emotion tag support receive the original text unchanged.
    """
    if not text or not supports_bracket_emotion_tags(model_id):
        return text

    out: list[str] = []
    for is_code, segment in _split_markdown_code_segments(text):
        if is_code:
            out.append(segment)
        else:
            out.append(_PAREN_EMOTION_TAG_RE.sub(r"[\1]", segment))
    return "".join(out)


def default_tts_text_filter() -> dict[str, Any]:
    """Return a fresh copy of ``DEFAULT_TTS_TEXT_FILTER`` (no shared mutable list)."""
    copied = dict(DEFAULT_TTS_TEXT_FILTER)
    copied["custom_regexes"] = []
    return copied


def normalize_tts_text_filter(raw: Any) -> dict[str, Any]:
    """Validate and normalize a TTS text-filter config dict; raises Chinese ``ValueError`` on error."""
    if raw is None:
        return default_tts_text_filter()
    if not isinstance(raw, dict):
        raise ValueError("朗读正文过滤配置必须为 JSON 对象")

    normalized = default_tts_text_filter()
    for key in _TTS_FILTER_BOOL_KEYS:
        if key in raw and raw[key] is not None:
            val = raw[key]
            if not isinstance(val, bool):
                raise ValueError(f"过滤开关 {key} 必须为布尔值")
            normalized[key] = val

    if "custom_regexes" in raw and raw["custom_regexes"] is not None:
        raw_regexes = raw["custom_regexes"]
        if not isinstance(raw_regexes, list):
            raise ValueError("自定义正则列表（custom_regexes）必须为字符串数组")

        cleaned_regexes: list[str] = []
        dropped_empty = 0
        for idx, item in enumerate(raw_regexes, start=1):
            if not isinstance(item, str):
                raise ValueError(f"第 {idx} 条自定义正则必须为字符串")
            if not item.strip():
                dropped_empty += 1
                continue
            if len(item) > MAX_CUSTOM_REGEX_LENGTH:
                raise ValueError(
                    f"第 {idx} 条自定义正则长度超过上限（最多 {MAX_CUSTOM_REGEX_LENGTH} 字符）"
                )
            try:
                re.compile(item)
            except re.error as exc:
                raise ValueError(f"第 {idx} 条自定义正则语法无效（{item}）：{exc}") from exc
            cleaned_regexes.append(item)

        if len(cleaned_regexes) > MAX_CUSTOM_REGEXES:
            raise ValueError(
                f"自定义正则最多支持 {MAX_CUSTOM_REGEXES} 条（当前 {len(cleaned_regexes)} 条）"
            )
        if dropped_empty:
            logger.debug("Skipped %d empty line(s) while normalizing custom_regexes", dropped_empty)
        normalized["custom_regexes"] = cleaned_regexes

    return normalized


def _make_sentinel_prefix(text: str, tag: str) -> str:
    prefix = f"\uE000{tag}"
    while prefix in text:
        prefix += "_"
    return prefix


def _strip_nested(pattern: re.Pattern[str], text: str, max_passes: int = 16) -> str:
    current = text
    for _ in range(max_passes):
        updated = pattern.sub("", current)
        if updated == current:
            break
        current = updated
    return current


def _has_emotion_tag(text: str) -> bool:
    return bool(_PAREN_EMOTION_TAG_RE.search(text) or _BRACKET_EMOTION_TAG_RE.search(text))


def has_speakable_content(text: str) -> bool:
    """Return True if ``text`` contains substantive speakable letters/ideographs/digits beyond emotion tags."""
    if not text:
        return False

    non_tag_parts: list[str] = []
    for is_code, segment in _split_markdown_code_segments(text):
        if is_code:
            non_tag_parts.append(segment)
        else:
            cleaned = _BRACKET_EMOTION_TAG_RE.sub("", segment)
            cleaned = _PAREN_EMOTION_TAG_RE.sub("", cleaned)
            non_tag_parts.append(cleaned)

    remaining = "".join(non_tag_parts)
    for ch in remaining:
        cat = unicodedata.category(ch)
        if cat and cat[0] in ("L", "N"):
            return True
    return False


def _strip_builtin_media_and_control(text: str) -> tuple[str, bool]:
    current = text
    for pattern in _BUILTIN_MEDIA_CONTROL_RES:
        current = pattern.sub("", current)
    return current, (current != text)


def _apply_filter_to_plain_segment(
    segment: str,
    cfg: dict[str, Any],
    compiled_custom: list[re.Pattern[str]],
) -> str:
    if not segment:
        return segment

    stashed: list[tuple[str, str]] = []
    work = segment

    if cfg["preserve_emotion_tags"]:
        emo_prefix = _make_sentinel_prefix(work, "TTSEMO")

        def _stash_match(match: re.Match[str]) -> str:
            token = f"{emo_prefix}{len(stashed)}\uE001"
            stashed.append((token, match.group(0)))
            return token

        work = _PAREN_EMOTION_TAG_RE.sub(_stash_match, work)
        work = _BRACKET_EMOTION_TAG_RE.sub(_stash_match, work)

    if cfg["strip_cn_parens"]:
        work = _strip_nested(_CN_PARENS_INNER_RE, work)
    if cfg["strip_en_parens"]:
        work = _strip_nested(_EN_PARENS_INNER_RE, work)
    if cfg["strip_angle_brackets"]:
        work = _strip_nested(_EN_ANGLE_INNER_RE, work)
        work = _strip_nested(_CN_ANGLE_INNER_RE, work)
    if cfg["strip_square_cn"]:
        work = _strip_nested(_CN_SQUARE_INNER_RE, work)
    if cfg["strip_cn_quotes"]:
        work = _CN_QUOTES_RE.sub("", work)
    if cfg["strip_en_quotes"]:
        work = _EN_QUOTES_RE.sub("", work)
    if cfg["strip_asterisks"]:
        work = _ASTERISKS_RE.sub("", work)

    for custom_re in compiled_custom:
        work = custom_re.sub("", work)

    for token, original in reversed(stashed):
        work = work.replace(token, original)

    return work


def _cleanup_tts_lines(text: str, *, clean_punctuation: bool) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines: list[str] = []

    for raw_line in normalized.split("\n"):
        line = _HORIZ_WS_RE.sub(" ", raw_line).strip()
        if not line:
            continue

        if clean_punctuation:
            line = _LEADING_ORPHAN_PUNCT_RE.sub("", line)
            line = _LEADING_TAG_THEN_ORPHAN_PUNCT_RE.sub(r"\1", line)
            line = _EXCLAIM_Q_TRAILING_PUNCT_RE.sub(r"\1", line)
            line = _DUP_CLAUSE_PUNCT_RE.sub(r"\1", line)
            line = _CLAUSE_BEFORE_END_PUNCT_RE.sub(r"\1", line)
            line = _DUP_CN_PERIOD_RE.sub("。", line)
            line = _HORIZ_WS_RE.sub(" ", line).strip()
            if not line:
                continue
            if not has_speakable_content(line) and not _has_emotion_tag(line):
                continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def preprocess_tts_text(
    text: str,
    model_id: str,
    text_filter: dict[str, Any] | None = None,
) -> str:
    """Unified TTS text preprocessing pipeline:

    1. Unconditionally strip built-in media/control tags (``<image>``, ``<draw>``,
       ``<thought>``, ``<think>``, ``[IMG:...]``, ``[IMAGE:...]``, ``[SILENT]``, Markdown images).
    2. When ``text_filter['enabled']`` is True, strip configured RP narration/brackets/quotes
       and ``custom_regexes`` on non-code segments while optionally preserving Fish Audio
       English emotion tags, then apply ``adapt_tags(..., model_id)``.
    3. Clean residual whitespace & orphaned punctuation outside code segments; return ``""``
       if no substantive speakable text remains beyond emotion tags.
    """
    if not text:
        return ""

    cfg = normalize_tts_text_filter(text_filter)
    after_media, stripped_media = _strip_builtin_media_and_control(text)
    if not after_media or not after_media.strip():
        return ""

    segments = _split_markdown_code_segments(after_media)
    code_prefix = _make_sentinel_prefix(after_media, "TTSCODE")
    stashed_code: list[tuple[str, str]] = []

    compiled_custom = (
        [re.compile(pat) for pat in cfg["custom_regexes"]]
        if cfg["enabled"] and cfg["custom_regexes"]
        else []
    )
    use_brackets = supports_bracket_emotion_tags(model_id)

    assembled_parts: list[str] = []
    for is_code, segment in segments:
        if is_code:
            token = f"{code_prefix}{len(stashed_code)}\uE003"
            stashed_code.append((token, segment))
            assembled_parts.append(token)
        else:
            processed = (
                _apply_filter_to_plain_segment(segment, cfg, compiled_custom)
                if cfg["enabled"]
                else segment
            )
            if use_brackets:
                processed = _PAREN_EMOTION_TAG_RE.sub(r"[\1]", processed)
            assembled_parts.append(processed)

    combined = "".join(assembled_parts)
    cleaned = _cleanup_tts_lines(
        combined,
        clean_punctuation=bool(cfg["enabled"] or stripped_media),
    )

    for token, original in reversed(stashed_code):
        cleaned = cleaned.replace(token, original)

    if not has_speakable_content(cleaned):
        return ""

    return cleaned


# ---------------------------------------------------------------------------
# Voice length clamping, speech duration estimation & single-shot speed align
# ---------------------------------------------------------------------------

_ANY_EMOTION_TAG_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\[[A-Za-z][A-Za-z0-9 _-]{0,46}[A-Za-z0-9]\]|\([A-Za-z][A-Za-z0-9 _-]{0,46}[A-Za-z0-9]\))"
)
_SENTENCE_END_CHARS: frozenset[str] = frozenset("。！？!?\n…")
_CLAUSE_SEP_CHARS: frozenset[str] = frozenset("，,；;：:、")

_SPEECH_TOKEN_RE = re.compile(
    r"(?P<ellipsis>…+|\.{3,})"
    r"|(?P<dash>——|—)"
    r"|(?P<sent>[。！？!?]+|\r?\n+)"
    r"|(?P<clause>[，,、；;：:])"
    r"|(?P<word>[A-Za-z\u00C0-\u024F]+(?:'[A-Za-z\u00C0-\u024F]+)*)"
    r"|(?P<num>\d+(?:\.\d+)?)"
    r"|(?P<cjk>[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\u3040-\u30FF\uAC00-\uD7AF])"
)


def _strip_emotion_tags_only(text: str) -> str:
    return _ANY_EMOTION_TAG_RE.sub("", text)


def clamp_voice_text(text: str, max_chars: int) -> str:
    """Safely clamp spoken voice text to at most ``max_chars`` non-tag characters.

    Fish Audio emotion tags (e.g. ``[whispering]``, ``(laughing)``) do not count
    toward ``max_chars`` and are never split mid-tag. Prefers natural sentence
    boundaries, then clause boundaries, then ASCII word boundaries.
    """
    if not text or max_chars <= 0:
        return ""

    if len(_strip_emotion_tags_only(text).strip()) <= max_chars:
        return text

    units: list[tuple[bool, str]] = []
    cursor = 0
    for match in _ANY_EMOTION_TAG_RE.finditer(text):
        start, end = match.span()
        if start > cursor:
            for ch in text[cursor:start]:
                units.append((False, ch))
        units.append((True, match.group(0)))
        cursor = end
    if cursor < len(text):
        for ch in text[cursor:]:
            units.append((False, ch))

    min_natural = max(1, int(max_chars * 0.5))
    min_word_cut = max(1, int(max_chars * 0.6))

    used_chars = 0
    budget_end_idx = 0
    last_sentence_cut: int | None = None
    last_clause_cut: int | None = None
    last_space_cut: int | None = None
    seen_non_ws = False

    for idx, (is_tag, chunk) in enumerate(units):
        if is_tag:
            budget_end_idx = idx + 1
            continue

        is_leading_ws = not seen_non_ws and chunk.isspace()
        if not is_leading_ws:
            seen_non_ws = True
            if used_chars + 1 > max_chars:
                break
            used_chars += 1

        budget_end_idx = idx + 1

        if used_chars >= min_natural:
            if chunk in _SENTENCE_END_CHARS:
                last_sentence_cut = idx + 1
            elif chunk in _CLAUSE_SEP_CHARS:
                last_clause_cut = idx

        if used_chars >= min_word_cut and chunk == " ":
            prev_is_ascii_word = (
                idx > 0
                and not units[idx - 1][0]
                and units[idx - 1][1].isascii()
                and units[idx - 1][1].isalnum()
            )
            if prev_is_ascii_word:
                last_space_cut = idx

    if last_sentence_cut is not None:
        cut_idx = last_sentence_cut
    elif last_clause_cut is not None:
        cut_idx = last_clause_cut
    elif last_space_cut is not None:
        cut_idx = last_space_cut
    else:
        cut_idx = budget_end_idx

    selected = units[:cut_idx]
    while selected:
        is_tag, chunk = selected[-1]
        if is_tag or chunk.isspace():
            selected.pop()
        else:
            break

    while len(selected) > 1 and not selected[-1][0] and selected[-1][1] in _CLAUSE_SEP_CHARS:
        selected.pop()

    return "".join(chunk for _, chunk in selected).strip()


def estimate_speech_duration_sec(text: str, speed: float = DEFAULT_TTS_SPEED) -> float:
    """Estimate spoken duration in seconds calibrated for Fish Audio ``drama-3``.

    Strips emotion tags (``[whispering]``, ``(laughing)``) and ``<voice>`` shells
    before counting (~4.2 Chinese-equivalent chars/sec, English words scaled by
    word/character length, and natural pauses for ellipsis/commas/periods).
    """
    if not text or not text.strip():
        return 0.0

    cleaned = _VOICE_TAG_SHELL_RE.sub("", text)
    cleaned = _strip_emotion_tags_only(cleaned)
    if not cleaned.strip():
        return 0.0

    eq_chars = 0.0
    pauses: list[tuple[int, float, bool]] = []  # (end_pos, pause_sec, is_ellipsis)
    last_spoken_end = -1

    for match in _SPEECH_TOKEN_RE.finditer(cleaned):
        kind = match.lastgroup
        tok = match.group(0)
        if kind == "cjk":
            eq_chars += 1.0
            last_spoken_end = match.end()
        elif kind == "word":
            eq_chars += max(1.0, len(tok) / 3.0)
            last_spoken_end = match.end()
        elif kind == "num":
            eq_chars += sum(1.0 if ch.isdigit() else 0.8 for ch in tok)
            last_spoken_end = match.end()
        elif kind == "ellipsis":
            pauses.append((match.end(), 0.45, True))
        elif kind == "dash":
            pauses.append((match.end(), 0.22, False))
        elif kind == "sent":
            pauses.append((match.end(), 0.30, False))
        elif kind == "clause":
            pauses.append((match.end(), 0.18, False))

    if eq_chars <= 0.0:
        return 0.0

    pause_sec = 0.0
    for end_pos, sec, is_ellipsis in pauses:
        if end_pos < last_spoken_end:
            pause_sec += sec
        elif is_ellipsis and last_spoken_end >= 0:
            pause_sec += 0.15

    eff_speed = (
        float(speed)
        if (
            isinstance(speed, (int, float))
            and not isinstance(speed, bool)
            and math.isfinite(speed)
            and speed > 0
        )
        else DEFAULT_TTS_SPEED
    )
    eff_speed = max(0.25, min(4.0, eff_speed))
    base_sec = (eq_chars / _DRAMA3_CHARS_PER_SEC) + pause_sec
    return round(base_sec / eff_speed, 3)


def compute_target_speed_for_duration(
    text: str,
    target_sec: float,
    base_speed: float = DEFAULT_TTS_SPEED,
) -> float:
    """Compute a single-shot pre-adjusted TTS speed to align speech with ``target_sec``.

    Clamps the adjustment ratio relative to ``base_speed`` within ``[0.85, 1.20]``
    and clamps the absolute speed strictly within ``[0.70, 1.40]`` (2 decimals).
    """
    safe_base = (
        float(base_speed)
        if (
            isinstance(base_speed, (int, float))
            and not isinstance(base_speed, bool)
            and math.isfinite(base_speed)
            and base_speed > 0
        )
        else DEFAULT_TTS_SPEED
    )
    fallback = round(max(_TARGET_SPEED_ABS_MIN, min(_TARGET_SPEED_ABS_MAX, safe_base)), 2)

    if (
        isinstance(target_sec, bool)
        or not isinstance(target_sec, (int, float))
        or not math.isfinite(target_sec)
        or target_sec <= 0
    ):
        return fallback

    est_at_base = estimate_speech_duration_sec(text, speed=safe_base)
    if est_at_base <= 0.0:
        return fallback

    ratio = est_at_base / float(target_sec)
    clamped_ratio = max(_TARGET_SPEED_MIN_RATIO, min(_TARGET_SPEED_MAX_RATIO, ratio))
    candidate = safe_base * clamped_ratio
    clamped_abs = max(_TARGET_SPEED_ABS_MIN, min(_TARGET_SPEED_ABS_MAX, candidate))
    return round(clamped_abs, 2)


# ---------------------------------------------------------------------------
# Audio duration probing (ffprobe primary + pure-Python WAV/MP3/Ogg fallback)
# ---------------------------------------------------------------------------

_MP3_BITRATES_KBPS: dict[tuple[str, int], tuple[int, ...]] = {
    ("1", 1): (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),
    ("1", 2): (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),
    ("1", 3): (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
    ("2", 1): (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
    ("2", 2): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    ("2", 3): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
}
_MP3_SAMPLE_RATES: dict[str, tuple[int, int, int]] = {
    "1": (44100, 48000, 32000),
    "2": (22050, 24000, 16000),
    "2.5": (11025, 12000, 8000),
}


def _probe_duration_via_ffprobe(
    audio_bytes: bytes,
    file_path: Path | None = None,
) -> int | None:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None

    use_file = file_path is not None and file_path.is_file()
    if not use_file and not audio_bytes:
        return None

    target = str(file_path) if use_file else "pipe:0"
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        target,
    ]
    try:
        completed = subprocess.run(
            cmd,
            input=None if use_file else audio_bytes,
            capture_output=True,
            timeout=_FFPROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
        logger.debug("ffprobe duration probe failed (%s); falling back to pure Python parser", exc)
        return None

    if completed.returncode != 0:
        return None

    stdout = completed.stdout.decode("utf-8", errors="ignore")
    for raw_line in stdout.splitlines():
        token = raw_line.strip()
        if not token or token.upper() == "N/A":
            continue
        try:
            seconds = float(token)
        except ValueError:
            continue
        if math.isfinite(seconds) and seconds > 0:
            return max(1, int(round(seconds * 1000.0)))
    return None


def _probe_wav_duration_ms(data: bytes) -> int | None:
    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None

    byte_rate = 0
    sample_rate = 0
    fact_samples = 0
    data_bytes = 0
    pos = 12
    total_len = len(data)

    while pos + 8 <= total_len:
        chunk_id = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        chunk_data_start = pos + 8
        avail = total_len - chunk_data_start

        if chunk_id == b"fmt " and avail >= 16:
            audio_fmt, num_channels, sr, br, _block_align, bits_per_sample = struct.unpack_from(
                "<HHIIHH", data, chunk_data_start
            )
            sample_rate = sr
            byte_rate = br
            if byte_rate == 0 and audio_fmt in (1, 3) and sr > 0 and num_channels > 0 and bits_per_sample > 0:
                byte_rate = sr * num_channels * (bits_per_sample // 8)
        elif chunk_id == b"fact" and avail >= 4:
            fact_samples = struct.unpack_from("<I", data, chunk_data_start)[0]
        elif chunk_id == b"data":
            data_bytes = avail if (chunk_size == 0xFFFFFFFF or chunk_size > avail) else chunk_size
            if byte_rate > 0:
                break

        if chunk_size == 0xFFFFFFFF:
            break
        step = chunk_size + (chunk_size & 1)
        next_pos = chunk_data_start + step
        if next_pos <= pos:
            break
        pos = next_pos

    if byte_rate > 0 and data_bytes > 0:
        return max(1, int(round((data_bytes / byte_rate) * 1000.0)))
    if fact_samples > 0 and sample_rate > 0:
        return max(1, int(round((fact_samples / sample_rate) * 1000.0)))
    return None


def _parse_mp3_frame_header(
    data: bytes,
    pos: int,
    end: int,
) -> tuple[str, int, int, int, int, int, bool] | None:
    """Parse 4-byte MPEG frame header -> (version, layer, sample_rate, spf, frame_len, channel_mode, has_crc)."""
    if pos < 0 or pos + 4 > end:
        return None
    b0, b1, b2, b3 = data[pos], data[pos + 1], data[pos + 2], data[pos + 3]
    if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
        return None

    version_bits = (b1 >> 3) & 0x03
    if version_bits == 3:
        version = "1"
    elif version_bits == 2:
        version = "2"
    elif version_bits == 0:
        version = "2.5"
    else:
        return None

    layer_bits = (b1 >> 1) & 0x03
    if layer_bits == 1:
        layer = 3
    elif layer_bits == 2:
        layer = 2
    elif layer_bits == 3:
        layer = 1
    else:
        return None

    bitrate_idx = (b2 >> 4) & 0x0F
    if bitrate_idx == 0 or bitrate_idx == 15:
        return None

    sr_idx = (b2 >> 2) & 0x03
    if sr_idx == 3:
        return None

    has_crc = (b1 & 0x01) == 0
    padding = (b2 >> 1) & 0x01
    channel_mode = (b3 >> 6) & 0x03

    table_version = "1" if version == "1" else "2"
    bitrate_bps = _MP3_BITRATES_KBPS[(table_version, layer)][bitrate_idx] * 1000
    sample_rate = _MP3_SAMPLE_RATES[version][sr_idx]

    if layer == 1:
        samples_per_frame = 384
        frame_len = ((12 * bitrate_bps) // sample_rate + padding) * 4
    elif layer == 2:
        samples_per_frame = 1152
        frame_len = (144 * bitrate_bps) // sample_rate + padding
    else:
        samples_per_frame = 1152 if version == "1" else 576
        coeff = 144 if version == "1" else 72
        frame_len = (coeff * bitrate_bps) // sample_rate + padding

    if frame_len < 4:
        return None
    return version, layer, sample_rate, samples_per_frame, frame_len, channel_mode, has_crc


def _probe_mp3_xing_or_vbri_ms(
    data: bytes,
    frame_pos: int,
    version: str,
    sample_rate: int,
    samples_per_frame: int,
    frame_len: int,
    channel_mode: int,
    has_crc: bool,
) -> int | None:
    frame_end = frame_pos + frame_len
    if version == "1":
        side_info_size = 17 if channel_mode == 3 else 32
    else:
        side_info_size = 9 if channel_mode == 3 else 17

    xing_offsets = [frame_pos + 4 + (2 if has_crc else 0) + side_info_size]
    if has_crc:
        xing_offsets.append(frame_pos + 4 + side_info_size)

    for xing_pos in xing_offsets:
        if xing_pos + 12 <= frame_end and data[xing_pos : xing_pos + 4] in (b"Xing", b"Info"):
            flags = struct.unpack_from(">I", data, xing_pos + 4)[0]
            if flags & 0x0001:
                total_frames = struct.unpack_from(">I", data, xing_pos + 8)[0]
                if total_frames > 0:
                    return max(1, int(round(((total_frames * samples_per_frame) / sample_rate) * 1000.0)))

    vbri_pos = frame_pos + 36
    if vbri_pos + 18 <= frame_end and data[vbri_pos : vbri_pos + 4] == b"VBRI":
        total_frames = struct.unpack_from(">I", data, vbri_pos + 14)[0]
        if total_frames > 0:
            return max(1, int(round(((total_frames * samples_per_frame) / sample_rate) * 1000.0)))

    return None


def _probe_mp3_duration_ms(data: bytes) -> int | None:
    end = len(data)
    if end < 4:
        return None

    offset = 0
    while offset + 10 <= end and data[offset : offset + 3] == b"ID3":
        flags = data[offset + 5]
        tag_size = (
            ((data[offset + 6] & 0x7F) << 21)
            | ((data[offset + 7] & 0x7F) << 14)
            | ((data[offset + 8] & 0x7F) << 7)
            | (data[offset + 9] & 0x7F)
        )
        footer_size = 10 if (flags & 0x10) else 0
        offset += 10 + tag_size + footer_size
        if offset >= end:
            return None

    if end - offset >= 128 and data[end - 128 : end - 125] == b"TAG":
        end -= 128

    scan_limit = min(end - 3, offset + 65536)
    first_pos: int | None = None
    first_hdr: tuple[str, int, int, int, int, int, bool] | None = None
    pos = offset
    while pos < scan_limit:
        sync_pos = data.find(b"\xff", pos, scan_limit)
        if sync_pos == -1:
            break
        hdr = _parse_mp3_frame_header(data, sync_pos, end)
        if hdr is not None:
            version, layer, sample_rate, spf, frame_len, ch_mode, has_crc = hdr
            if sync_pos + frame_len <= end:
                vbr_ms = _probe_mp3_xing_or_vbri_ms(
                    data, sync_pos, version, sample_rate, spf, frame_len, ch_mode, has_crc
                )
                if vbr_ms is not None:
                    return vbr_ms

                if sync_pos + frame_len == end:
                    first_pos = sync_pos
                    first_hdr = hdr
                    break

                next_hdr = _parse_mp3_frame_header(data, sync_pos + frame_len, end)
                if next_hdr is not None and next_hdr[0] == version and next_hdr[1] == layer:
                    first_pos = sync_pos
                    first_hdr = hdr
                    break
        pos = sync_pos + 1

    if first_pos is None or first_hdr is None:
        return None

    total_sec = 0.0
    frame_count = 0
    pos = first_pos
    while pos + 4 <= end:
        hdr = _parse_mp3_frame_header(data, pos, end)
        if hdr is None:
            break
        _version, _layer, sample_rate, spf, frame_len, _ch_mode, _has_crc = hdr
        if pos + frame_len > end:
            break
        total_sec += spf / sample_rate
        frame_count += 1
        pos += frame_len

    if frame_count <= 0 or total_sec <= 0.0:
        return None
    return max(1, int(round(total_sec * 1000.0)))


def _probe_ogg_opus_duration_ms(data: bytes) -> int | None:
    total_len = len(data)
    if total_len < 27 or data[0:4] != b"OggS":
        return None

    pos = 0
    target_serial: int | None = None
    sample_rate = 0
    pre_skip = 0
    max_granule = -1

    while pos + 27 <= total_len:
        if data[pos : pos + 4] != b"OggS":
            break
        if data[pos + 4] != 0:
            break
        granule_pos = struct.unpack_from("<q", data, pos + 6)[0]
        serial = struct.unpack_from("<I", data, pos + 14)[0]
        num_segments = data[pos + 26]
        seg_table_end = pos + 27 + num_segments
        if seg_table_end > total_len:
            break
        payload_size = sum(data[pos + 27 : seg_table_end])
        page_end = seg_table_end + payload_size
        if page_end > total_len:
            break

        payload = data[seg_table_end:page_end]
        if target_serial is None:
            if payload.startswith(b"OpusHead") and len(payload) >= 19:
                target_serial = serial
                sample_rate = 48000  # RFC 7845: Opus granule position clock is always 48 kHz
                pre_skip = struct.unpack_from("<H", payload, 10)[0]
            elif payload.startswith(b"\x01vorbis") and len(payload) >= 16:
                sr = struct.unpack_from("<I", payload, 12)[0]
                if sr > 0:
                    target_serial = serial
                    sample_rate = sr
                    pre_skip = 0

        if target_serial is not None and serial == target_serial and granule_pos >= 0:
            if granule_pos > max_granule:
                max_granule = granule_pos

        pos = page_end

    if target_serial is None or sample_rate <= 0 or max_granule <= 0:
        return None

    effective_samples = max_granule - pre_skip if max_granule > pre_skip else max_granule
    if effective_samples <= 0:
        return None
    return max(1, int(round((effective_samples / sample_rate) * 1000.0)))


def probe_audio_duration_ms(
    audio_bytes: bytes,
    fmt: str,
    file_path: Path | None = None,
) -> int | None:
    """Probe real audio duration in milliseconds.

    Tries ``ffprobe`` first (3s timeout, supports ``file_path`` or stdin) and falls
    back cleanly to pure-Python WAV / MP3 / Ogg Opus parsers. Never raises.
    """
    try:
        ffprobe_ms = _probe_duration_via_ffprobe(audio_bytes, file_path)
        if ffprobe_ms is not None:
            return ffprobe_ms

        raw = audio_bytes
        if not raw and file_path is not None and file_path.is_file():
            try:
                raw = file_path.read_bytes()
            except OSError:
                return None
        if not raw:
            return None

        key = _FORMAT_ALIASES.get((fmt or "").strip().lower(), (fmt or "").strip().lower())
        parsers: list[Callable[[bytes], int | None]]
        if key == "wav":
            parsers = [_probe_wav_duration_ms, _probe_ogg_opus_duration_ms, _probe_mp3_duration_ms]
        elif key == "mp3":
            parsers = [_probe_mp3_duration_ms, _probe_wav_duration_ms, _probe_ogg_opus_duration_ms]
        elif key == "ogg":
            parsers = [_probe_ogg_opus_duration_ms, _probe_wav_duration_ms, _probe_mp3_duration_ms]
        else:
            parsers = [_probe_wav_duration_ms, _probe_ogg_opus_duration_ms, _probe_mp3_duration_ms]

        for parser in parsers:
            ms = parser(raw)
            if ms is not None and ms > 0:
                return ms
        return None
    except Exception as exc:
        logger.debug("Audio duration probe failed safely: %r", exc)
        return None


@dataclass(slots=True)
class TTSRequest:
    """Normalized request passed to a ``TTSProvider``."""

    text: str
    voice_id: str | None = None
    model_id: str = DEFAULT_TTS_MODEL
    format: str = DEFAULT_TTS_FORMAT
    speed: float = DEFAULT_TTS_SPEED
    volume: float = DEFAULT_TTS_VOLUME


@dataclass(slots=True)
class TTSResult:
    """Audio synthesis result returned by a ``TTSProvider``."""

    audio_bytes: bytes
    format: str
    provider: str
    model_id: str
    voice_id: str | None = None
    duration_ms: int | None = None
    adapted_text: str = ""
    attempts: int = 1


class TTSProvider(ABC):
    """Abstract base class for TTS synthesis backends."""

    provider_name: str = ""

    @abstractmethod
    async def synthesize(self, req: TTSRequest) -> TTSResult:
        """Synthesize speech audio bytes for ``req``."""

    async def aclose(self) -> None:
        """Optional hook to release underlying HTTP/transport resources."""
