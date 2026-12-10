from __future__ import annotations

import codecs
import json
import re
from typing import Any, Mapping

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_EN_WORD_RE = re.compile(r"[A-Za-z]{2,}")

_ENGLISH_COT_PREFIX_RE = re.compile(
    r"^(?:[-*•]\s+|\d+[.)]\s+)?"
    r"(?:"
    r"\*{1,2}(?:Reviewing|Analyzing|Analysing|Thinking|Considering|Planning|Drafting|"
    r"Evaluating|Reflecting|Checking|Understanding|Assessing|Formulating|Responding|"
    r"Determining|Addressing|Processing|Examining|Identifying|Reading|Recalling|"
    r"Crafting|Maintaining|Staying|Setting|Observing|Noting|Finalizing|Refining|"
    r"Adjusting|Context|Thought|Reasoning|Step|Goal|Tone|Character|Scene)\b"
    r"|(?:Thinking\s+Process|Thought\s+Process|Reasoning\s+Process|Internal\s+Monologue|"
    r"Analysis|Reasoning|Context\s+Analysis|Response\s+Plan|Drafting\s+Response|"
    r"Character\s+Check|Tone\s+Check|Scene\s+Check|Goal|Context|Constraint|Constraints|"
    r"Step\s+\d+)\s*:"
    r"|(?:The\s+user(?:\s+is|\s+has|\s+just|\s+wants|\s+asked|\s+said|\s+mentioned|'s)\b"
    r"|User(?:\s+is|\s+wants|\s+asked|'s)\b"
    r"|I\s+(?:need\s+to|should|will|must|'m\s+going\s+to|am\s+going\s+to)\b"
    r"|Let\s+me\b|Let's\b"
    r"|Okay,\s+(?:the\s+user|so|let's|let\s+me|I)\b"
    r"|First,\s+(?:let's|let\s+me|I|the\s+user)\b"
    r"|Next,\s+(?:I|let's|let\s+me)\b"
    r"|Finally,\s+(?:I|let's|let\s+me)\b)"
    r")",
    re.IGNORECASE,
)

_BOLD_ENGLISH_HEADER_RE = re.compile(r"^\*{2}[A-Za-z0-9][^*\n]{2,120}\*{2}$")

_BARE_429_BODY_MARKERS = (
    "resource_exhausted",
    "content_filter",
    "fingerprint",
    "prohibited_content",
    "rate_limit_exceeded",
    "too many requests",
    "quota",
)

_PSEUDO_PREFIX_START_CHARS = frozenset({"{", "<", "["})
_LONG_PREFIX_ERROR_START_RE = re.compile(
    r'^(?:\{\s*"error"(?:\s*:|\s*$)|<!doctype\s+html\b|<html\b)',
    re.IGNORECASE,
)

_PSEUDO_ERROR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ProviderAPIError",
        re.compile(r"(?m)^\s*(?:\[[^\]]+\]\s*)?ProviderAPIError\s*:"),
    ),
    (
        "Python Traceback",
        re.compile(r"(?m)^\s*Traceback \(most recent call last\):"),
    ),
    (
        "SDK APIStatusError",
        re.compile(
            r"(?m)^\s*(?:APIStatusError|APIConnectionError|RateLimitError|"
            r"InternalServerError|BadRequestError|AuthenticationError)\s*:"
        ),
    ),
    (
        "SDK Error code",
        re.compile(r"(?m)^\s*Error code:\s*(?:400|401|403|429|500|502|503|504)\b"),
    ),
    (
        "上游错误模板",
        re.compile(
            r"(?im)^\s*(?:\[(?:上游错误|API\s*错误|代理错误|安全拦截|内容风控|Error|API\s*Error|Proxy\s*Error)\]"
            r"|(?:upstream|proxy|gateway|provider)\s+error\s*:)"
        ),
    ),
    (
        "RESOURCE_EXHAUSTED",
        re.compile(r"\bRESOURCE_EXHAUSTED\b"),
    ),
    (
        "上游网关错误页",
        re.compile(
            r"(?is)^\s*(?:<!doctype\s+html|<html)\b.*?"
            r"(?:429\s+too\s+many|502\s+bad\s+gateway|503\s+service|504\s+gateway|cloudflare)"
        ),
    ),
    (
        "上游风控拦截",
        re.compile(
            r"(?m)^\s*(?:FinishReason\.)?(?:PROHIBITED_CONTENT|BLOCKLIST|RECITATION)\b"
        ),
    ),
)


class IncrementalUTF8Decoder:
    """Stateful incremental UTF-8 decoder preventing U+FFFD across chunk boundaries."""

    def __init__(self, errors: str = "replace") -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors)

    def decode(self, chunk: bytes, final: bool = False) -> str:
        if not chunk and not final:
            return ""
        return self._decoder.decode(chunk, final=final)

    def reset(self) -> None:
        self._decoder.reset()


def _char_counts(text: str) -> tuple[int, int]:
    return len(_CJK_RE.findall(text)), len(_LATIN_RE.findall(text))


def _is_english_cot_line(line: str, *, in_cot_context: bool = False) -> bool:
    stripped = line.strip()
    if not stripped:
        return False

    cjk, latin = _char_counts(stripped)
    if latin == 0:
        return False

    total = cjk + latin
    latin_ratio = latin / total

    if _ENGLISH_COT_PREFIX_RE.match(stripped):
        return latin >= 6 and latin_ratio >= 0.55

    if _BOLD_ENGLISH_HEADER_RE.match(stripped) and cjk == 0 and latin >= 6:
        return True

    en_words = len(_EN_WORD_RE.findall(stripped))
    if in_cot_context and latin >= 6 and latin_ratio >= 0.70:
        return True

    if cjk == 0 and latin >= 12 and en_words >= 3:
        return True

    if latin >= 20 and latin_ratio >= 0.85 and cjk <= 4:
        return True

    return False


def split_english_cot(thought_text: str, enabled: bool = True) -> tuple[str, str]:
    """Separate English native CoT reasoning from Chinese first-person inner monologue.

    Returns ``(display_thought, raw_reasoning)``.
    When ``enabled`` is False or no English CoT segment is detected, returns
    ``(thought_text, "")`` verbatim.
    """
    if not thought_text:
        return ("", "")
    if not enabled:
        return (thought_text, "")

    paragraphs = re.split(r"\n{2,}", thought_text)
    display_paragraphs: list[str] = []
    raw_paragraphs: list[str] = []
    found_cot = False

    for para in paragraphs:
        if not para.strip():
            continue

        lines = para.splitlines()
        display_lines: list[str] = []
        raw_lines: list[str] = []
        in_cot = False

        for line in lines:
            if not line.strip():
                if in_cot and raw_lines:
                    raw_lines.append("")
                elif display_lines:
                    display_lines.append("")
                continue

            if _is_english_cot_line(line, in_cot_context=in_cot):
                raw_lines.append(line)
                in_cot = True
                found_cot = True
            else:
                display_lines.append(line)
                in_cot = False

        if raw_lines:
            raw_paragraphs.append("\n".join(raw_lines).strip())
        if display_lines:
            display_paragraphs.append("\n".join(display_lines).strip())

    if not found_cot:
        return (thought_text, "")

    display_thought = "\n\n".join(p for p in display_paragraphs if p)
    raw_reasoning = "\n\n".join(p for p in raw_paragraphs if p)
    return (display_thought, raw_reasoning)


def is_bare_429(
    status_code: int,
    headers: Mapping[str, str],
    elapsed_s: float,
    body_text: str,
) -> bool:
    """Detect bare HTTP 429 / fast content-fingerprint rejections that must NOT be retried."""
    if status_code != 429:
        return False

    has_retry_after = any(
        k.lower() == "retry-after" and str(v).strip() != ""
        for k, v in headers.items()
    )
    if not has_retry_after:
        return True

    if elapsed_s < 5.0:
        lowered = (body_text or "").lower()
        if any(marker in lowered for marker in _BARE_429_BODY_MARKERS):
            return True

    return False


def _extract_json_error_reason(stripped: str) -> str | None:
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        parsed: Any = json.loads(stripped)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    err = parsed.get("error")
    if not err:
        return None
    if isinstance(err, dict):
        msg = err.get("message") or err.get("msg") or err.get("status") or err.get("type")
        code = err.get("code")
        summary = f"{code}: {msg}" if code and msg else str(msg or err)
        return f"检测到上游伪成功 JSON 错误响应: {summary[:200]}"
    return f"检测到上游伪成功 JSON 错误响应: {str(err)[:200]}"


def detect_pseudo_success_error(content: str) -> str | None:
    """High-confidence sniffer for HTTP 200 pseudo-success error payloads.

    Returns a human-readable error description if matched, otherwise ``None``.
    Designed to avoid false positives on normal Chinese RP dialogue.
    """
    if not content:
        return None
    stripped = content.strip()
    if not stripped:
        return None

    json_reason = _extract_json_error_reason(stripped)
    if json_reason is not None:
        return json_reason

    for label, pattern in _PSEUDO_ERROR_PATTERNS:
        match = pattern.search(stripped)
        if not match:
            continue
        # For patterns that could theoretically be quoted mid-story, ensure the match
        # is either near the start or the payload is predominantly an error snippet.
        if label in ("RESOURCE_EXHAUSTED", "ProviderAPIError", "SDK APIStatusError", "SDK Error code"):
            preview = stripped[match.start() : match.start() + 200].replace("\n", " ").strip()
            return f"检测到上游伪成功错误响应 ({label}): {preview}"
        if match.start() <= 64:
            preview = stripped[match.start() : match.start() + 200].replace("\n", " ").strip()
            return f"检测到上游伪成功错误响应 ({label}): {preview}"

    return None


def could_be_pseudo_success_prefix(text: str, *, max_chars: int = 96) -> bool:
    """Return True if leading streamed content should be briefly micro-buffered to catch HTTP 200 pseudo-errors.

    Normal Chinese replies (starting with CJK characters or CJK punctuation) return False immediately
    for 0ms latency. Suspicious ASCII/{/</[ single-line prefixes under `max_chars` are held briefly
    until non-error text arrives or the stream finishes.
    """
    if not text:
        return True
    stripped = text.lstrip()
    if not stripped:
        return len(text) < max_chars

    if _LONG_PREFIX_ERROR_START_RE.match(stripped):
        return len(stripped) < 512

    if stripped.startswith("{") and len(stripped) < min(32, max_chars):
        after_brace = stripped[1:].lstrip()
        if not after_brace or '"error"'.startswith(after_brace.lower()):
            return True

    if "\n" in stripped or "\r" in stripped or len(stripped) >= max_chars:
        return False

    first = stripped[0]
    if first in _PSEUDO_PREFIX_START_CHARS:
        return True
    if ("A" <= first <= "Z") or ("a" <= first <= "z") or ("0" <= first <= "9"):
        if _CJK_RE.search(stripped):
            return False
        return True
    return False
