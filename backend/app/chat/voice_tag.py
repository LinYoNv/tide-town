"""Zero-latency voice intent detection and streaming <voice> tag splitter."""

from __future__ import annotations

import re
from dataclasses import dataclass

VOICE_MIN_SECONDS, VOICE_MAX_SECONDS_DEFAULT, VOICE_MAX_CHARS_DEFAULT = 3, 60, 360
VOICE_UNSPECIFIED_MIN_CHARS, VOICE_UNSPECIFIED_MAX_CHARS = 20, 60
VOICE_CHARS_PER_SEC_LOW, VOICE_CHARS_PER_SEC_HIGH = 3.8, 4.6
VOICE_META_CONFIG_KEY = "voice_message_meta"

_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "俩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_NEGATION_VOICE_RE = re.compile(
    r"(?:(?:别|不要|不用|别再|千万别|不想|不方便|拒绝|禁止|先别|算了别|少)"
    r"(?:再|给我|跟我|帮我|向我|用|发|录|说|讲|来|听|回|回复|带){0,3}(?:一?[个条段]|一段|一条|点|什么)?"
    r"(?:(?:[0-9]+(?:\.[0-9]+)?|[一二两三四五六七八九十百半]+)(?:秒钟?|分钟|s|sec)的?)?语音"
    r"|语音(?:就)?(?:别|不要|不用|算了|免了|停|关))",
    re.I,
)
_SELF_SEND_VOICE_RE = re.compile(r"我(?:刚刚|刚才|已经|等会儿?|待会|马上|一会|先|准备|要|来)?(?:给你|向你)(?:发|录)(?:了)?(?:一?[个条段]|一段|一条)?语音")
_EXPLICIT_VOICE_RES = (
    re.compile(
        r"(?:给我|帮我|跟我|朝我|向我|快给我|再给我|能给我|可以给我)?(?:发|录|来|说|讲|念|读|回|回复|整|送)"
        r"(?:我|给我|过来|一下|下)?(?:一段|一条|一?[个条段句声])?(?:大概|大约|约|差不多|至少|最多|刚好|整整|足足)?"
        r"(?:[0-9]+(?:\.[0-9]+)?|[一二两三四五六七八九十百半]+)?(?:分(?:钟)?半|分钟|秒钟?|seconds?|secs?|s)?(?:左右|上下|多|来)?的?语音",
        re.I,
    ),
    re.compile(r"(?:用)?语音(?:给?我|跟?我|来)?(?:告诉|说|讲|回|回复|念|读|唱|哄|聊|发过来|发给我)", re.I),
    re.compile(r"(?:想听|要听|听听)(?:你)?(?:发|录|说)?的?(?:一段|一条|一?[个条段])?语音", re.I),
)

_NO_OFF = r"(?!(?:以|之)?[前后]|内)"
_DUR_PATTERNS = (
    (re.compile(rf"([0-9]+|[一二两三四五六七八九十]+)分(?:钟)?半{_NO_OFF}"), "min_half"),
    (re.compile(rf"([0-9]+|[一二两三四五六七八九十]+)分(?:钟)?([0-9]+|[一二两三四五六七八九十]+)秒{_NO_OFF}"), "min_sec"),
    (re.compile(rf"(半|[0-9]+(?:\.[0-9]+)?|[一二两三四五六七八九十百零〇]+)\s*(?:分钟|(?:min(?:ute)?s?)(?![a-zA-Z])){_NO_OFF}", re.I), "min"),
    (re.compile(rf"([0-9]+(?:\.[0-9]+)?|[一二两三四五六七八九十百零〇]+)\s*(?:多|来)?\s*(?:秒钟?|(?<![a-zA-Z])(?:seconds?|secs?|s)(?![a-zA-Z])){_NO_OFF}", re.I), "sec"),
)
_OPEN_VOICE_TAG_RE = re.compile(r"^<voice(?:\s+([^>]*?))?\s*(/?)>", re.I)
_CLOSE_VOICE_TAG_RE = re.compile(r"^</voice\s*>", re.I)
_SEC_ATTR_RE = re.compile(r"""(?:^|\s)(?:sec|seconds|duration)\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s"'/>]+))""", re.I)
_EMOTION_BRACKET_RE = re.compile(r"(?<![A-Za-z0-9_])\[[A-Za-z][A-Za-z0-9 _-]{0,46}[A-Za-z0-9]\]")
_CLAUSE_BREAK_RE, _SENT_BREAK_RE = re.compile(r"[，,。！？!?；;\n]"), re.compile(r"[。！？!?\n]")
_MULTI_BLANK_LINE_RE, _HORIZ_SPACE_RE = re.compile(r"\n{3,}"), re.compile(r"[ \t]{2,}")


@dataclass(frozen=True)
class ExplicitVoiceRequest:
    requested: bool
    target_seconds: int | None = None
    target_min_chars: int = 0
    target_max_chars: int = 0
    matched_phrase: str = ""


@dataclass(frozen=True)
class ExtractedVoice:
    text: str
    target_sec: float | None = None


@dataclass(frozen=True)
class VoiceParseResult:
    display_text: str
    voice: ExtractedVoice | None
    voice_only: bool
    raw_visible_text: str
    voice_segments: tuple[ExtractedVoice, ...] = ()


def _parse_number(raw: str) -> float | None:
    if not (s := raw.strip()):
        return None
    if s == "半":
        return 0.5
    try:
        return val if (val := float(s)) >= 0 else None
    except ValueError:
        total, cur, seen = 0, 0, False
        for ch in s:
            if ch in _CN_DIGITS:
                cur, seen = _CN_DIGITS[ch], True
            elif ch in ("十", "百"):
                total, cur, seen = total + (cur or 1) * (10 if ch == "十" else 100), 0, True
            else:
                return None
        return float(total + cur) if seen else None


def _extract_duration_seconds(text: str) -> float | None:
    for pat, kind in _DUR_PATTERNS:
        if not (m := pat.search(text)):
            continue
        first = _parse_number(m.group(1))
        if kind == "min_sec":
            second = _parse_number(m.group(2))
            if first is not None and second is not None:
                return first * 60.0 + second
        elif first and first > 0:
            if kind == "min_half":
                return first * 60.0 + 30.0
            return first * 60.0 if kind == "min" else first
    return None


def is_voice_prohibited_request(user_text: str) -> bool:
    """Return True when the user explicitly asks NOT to receive voice messages this turn."""
    return isinstance(user_text, str) and "语音" in user_text and bool(_NEGATION_VOICE_RE.search(user_text))


def _extract_nearby_duration_seconds(user_text: str, match: re.Match[str]) -> float | None:
    """Extract duration inside `match`, its containing clause, or a short (<=15 char) trailing phrase."""
    if (sec := _extract_duration_seconds(match.group(0))) is not None:
        return sec
    lo, hi = max(0, match.start() - 15), min(len(user_text), match.end() + 15)
    for cm in _CLAUSE_BREAK_RE.finditer(user_text, lo, match.start()):
        lo = cm.end()
    clause_hi = rm.start() if (rm := _CLAUSE_BREAK_RE.search(user_text, match.end(), hi)) else hi
    if (sec := _extract_duration_seconds(user_text[lo:clause_hi])) is not None:
        return sec
    trail_hi = sm.start() if (sm := _SENT_BREAK_RE.search(user_text, match.end(), hi)) else hi
    return _extract_duration_seconds(user_text[match.end():trail_hi])


def detect_explicit_voice_request(
    user_text: str,
    max_seconds: int = VOICE_MAX_SECONDS_DEFAULT,
    max_chars: int = VOICE_MAX_CHARS_DEFAULT,
) -> ExplicitVoiceRequest:
    """0ms heuristic detecting explicit user requests for a voice message and optional duration."""
    if not isinstance(user_text, str) or "语音" not in user_text or is_voice_prohibited_request(user_text):
        return ExplicitVoiceRequest(requested=False)
    self_spans = [m.span() for m in _SELF_SEND_VOICE_RE.finditer(user_text)]
    match = next(
        (m for pat in _EXPLICIT_VOICE_RES for m in pat.finditer(user_text)
         if not any(s0 <= m.start() and m.end() <= s1 for s0, s1 in self_spans)),
        None,
    )
    if match is None:
        return ExplicitVoiceRequest(requested=False)
    matched, safe_max_sec, safe_max_chars = match.group(0), max(VOICE_MIN_SECONDS, int(max_seconds)), max(16, int(max_chars))
    if (raw_sec := _extract_nearby_duration_seconds(user_text, match)) is not None:
        target_sec = max(VOICE_MIN_SECONDS, min(safe_max_sec, int(round(raw_sec))))
        max_c = min(safe_max_chars, max(12, int(round(target_sec * VOICE_CHARS_PER_SEC_HIGH))))
        min_c = min(max_c, max(8, int(round(target_sec * VOICE_CHARS_PER_SEC_LOW))))
        if min_c == max_c and max_c >= 20:
            min_c = max(8, int(round(max_c * 0.85)))
        return ExplicitVoiceRequest(True, target_sec, min_c, max_c, matched)
    max_c = min(VOICE_UNSPECIFIED_MAX_CHARS, safe_max_chars)
    return ExplicitVoiceRequest(True, None, min(VOICE_UNSPECIFIED_MIN_CHARS, max_c), max_c, matched)


def clean_voice_transcript(text: str) -> str:
    """Strip Fish Audio [emotion] tags for readable display/history while keeping spoken words intact."""
    if not text:
        return ""
    return re.sub(r"[ \t]*\n[ \t]*", "\n", _HORIZ_SPACE_RE.sub(" ", _EMOTION_BRACKET_RE.sub("", text))).strip() or text.strip()


def _parse_sec_attr(attrs: str) -> float | None:
    if not (attrs and (m := _SEC_ATTR_RE.search(f" {attrs}"))):
        return None
    raw = re.sub(r"(?:seconds?|secs?|s|秒钟?)$", "", (m.group(1) or m.group(2) or m.group(3) or "").strip(), flags=re.I)
    return val if ((val := _parse_number(raw)) is not None and val > 0) else None


def _is_close_prefix(tail_l: str) -> bool:
    return "</voice".startswith(tail_l) or (tail_l.startswith("</voice") and ">" not in tail_l and tail_l[7:].strip() == "" and len(tail_l) <= 20)


def _is_open_or_close_prefix(tail_l: str) -> bool:
    return "<voice".startswith(tail_l) or _is_close_prefix(tail_l) or (
        tail_l.startswith("<voice") and len(tail_l) > 6 and tail_l[6] in (" ", "\t", "\r", "/")
        and ">" not in tail_l and "\n" not in tail_l and "<" not in tail_l[1:] and len(tail_l) <= 96
    )


class StreamingVoiceTagSplitter:
    """Incremental parser hiding <voice ...>...</voice> from streamed visible text."""

    def __init__(self) -> None:
        self._in_voice, self._pending, self._saw_voice_tag, self._trailing_visible = False, "", False, ""
        self._visible_parts: list[str] = []
        self._voice_parts: list[str] = []
        self._target_sec: float | None = None
        self._segments: list[ExtractedVoice] = []

    @property
    def trailing_visible(self) -> str:
        return self._trailing_visible

    def _commit_voice(self) -> None:
        if text := "".join(self._voice_parts).strip():
            self._segments.append(ExtractedVoice(text=text, target_sec=self._target_sec))
        self._voice_parts, self._target_sec = [], None

    def feed(self, delta: str) -> str:
        """Consume one streamed chunk and return only safe visible text."""
        if not delta:
            return ""
        buf, self._pending, emitted, i, n = self._pending + delta, "", [], 0, len(self._pending) + len(delta)

        def _put(chunk: str) -> None:
            if self._in_voice:
                self._voice_parts.append(chunk)
            else:
                emitted.append(chunk)
                self._visible_parts.append(chunk)

        while i < n:
            lt = buf.find("<", i)
            if lt == -1:
                _put(buf[i:])
                break
            if lt > i:
                _put(buf[i:lt])
            tail = buf[lt:]
            if not self._in_voice and (m_open := _OPEN_VOICE_TAG_RE.match(tail)):
                self._saw_voice_tag = True
                if not m_open.group(2):
                    self._in_voice, self._voice_parts = True, []
                    self._target_sec = _parse_sec_attr(m_open.group(1) or "")
                i = lt + m_open.end()
            elif m_close := _CLOSE_VOICE_TAG_RE.match(tail):
                if self._in_voice:
                    self._commit_voice()
                    self._in_voice = False
                else:
                    self._saw_voice_tag = True
                i = lt + m_close.end()
            elif (_is_close_prefix if self._in_voice else _is_open_or_close_prefix)(tail.lower()):
                self._pending = tail
                break
            else:
                _put("<")
                i = lt + 1
        return "".join(emitted)

    def finish(self) -> VoiceParseResult:
        """Finalize stream, close any unclosed voice block, and produce clean display_text."""
        self._trailing_visible = ""
        if self._in_voice:
            if self._pending and not _is_close_prefix(self._pending.lower()):
                self._voice_parts.append(self._pending)
            self._pending, self._in_voice = "", False
            self._commit_voice()
        elif self._pending:
            if not self._pending.lower().startswith(("<voice", "</voice")):
                self._visible_parts.append(self._pending)
                self._trailing_visible = self._pending
            self._pending = ""

        raw_visible = "".join(self._visible_parts)
        voice = ExtractedVoice(
            " ".join(s.text for s in self._segments),
            next((s.target_sec for s in self._segments if s.target_sec is not None), None),
        ) if self._segments else None
        if not self._saw_voice_tag:
            return VoiceParseResult(raw_visible, None, False, raw_visible, ())
        cleaned = _MULTI_BLANK_LINE_RE.sub("\n\n", raw_visible).strip()
        if cleaned:
            return VoiceParseResult(cleaned, voice, False, raw_visible, tuple(self._segments))
        if voice is not None:
            return VoiceParseResult(clean_voice_transcript(voice.text), voice, True, raw_visible, tuple(self._segments))
        return VoiceParseResult("", None, False, raw_visible, ())


def parse_voice_tags(text: str) -> VoiceParseResult:
    """Parse a complete reply string using StreamingVoiceTagSplitter."""
    sp = StreamingVoiceTagSplitter()
    if text:
        sp.feed(text)
    return sp.finish()


def strip_voice_tags_for_display(text: str) -> tuple[str, ExtractedVoice | None]:
    """Non-streaming helper returning `(display_text, extracted_voice)`."""
    res = parse_voice_tags(text)
    return res.display_text, res.voice
