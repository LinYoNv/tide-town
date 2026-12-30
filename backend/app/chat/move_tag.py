"""Zero-latency streaming <move> tag splitter and display cleaner.

Parses invisible character movement directives embedded in main-model chat replies:
    - ``<move room="home_living" />``
    - ``<move room="home_living" together="true" />``
    - ``<move room="user" />``
    - ``<move to='home_kitchen' />``
    - ``<move room="home_living"></move>``

Design guarantees:
- Streaming-safe across arbitrary chunk boundaries (including 1-char-at-a-time splits like
  ``"<m"`` + ``"ove room=\\"user\\"/>"``), with zero partial-tag character leaks.
- Strictly preserves ordinary ``<`` characters (e.g. ``a < b``) and all non-``<move>`` XML tags
  (e.g. ``<voice>``, ``<div>``, ``<movement>``) so it composes cleanly upstream of
  ``StreamingVoiceTagSplitter``.
- Never silently drops malformed or redundant ``<move>`` tags without structured logging.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_MAX_MOVE_TAG_LEN = 160
_MAX_CLOSE_MOVE_TAG_LEN = 20
_OPEN_MOVE_TAG_RE = re.compile(r"^<move(?:\s+([^<>]*?))?\s*(/?)>", re.I)
_CLOSE_MOVE_TAG_RE = re.compile(r"^</move\s*>", re.I)
_ROOM_ATTR_RE = re.compile(
    r"""(?:^|\s)(?:room|to)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'/>]+))""",
    re.I,
)
_TOGETHER_ATTR_RE = re.compile(
    r"""(?:^|\s)(?:together|with_user|joint|escort)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'/>]+))""",
    re.I,
)
_TRUE_ATTR_VALUES = frozenset({"true", "1", "yes"})
_FALSE_ATTR_VALUES = frozenset({"false", "0", "no"})
_TRAILING_LINE_SPACE_RE = re.compile(r"[ \t]+(?=\n|$)")
_MULTI_BLANK_LINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class MoveTagIntent:
    target_room: str
    raw_tag: str
    together: bool = False


@dataclass(frozen=True)
class MoveParseResult:
    display_text: str
    move: MoveTagIntent | None
    raw_visible_text: str


def _parse_room_attr(attrs: str) -> str:
    """Extract stripped `room` or `to` attribute value from `<move ...>` attributes."""
    if not attrs:
        return ""
    match = _ROOM_ATTR_RE.search(f" {attrs}")
    if match is None:
        return ""
    raw = match.group(1) if match.group(1) is not None else (
        match.group(2) if match.group(2) is not None else (match.group(3) or "")
    )
    return raw.strip()


def _parse_together_attr(attrs: str) -> bool:
    """Extract boolean `together`/`with_user`/`joint`/`escort` flag from `<move ...>` attributes."""
    if not attrs:
        return False
    match = _TOGETHER_ATTR_RE.search(f" {attrs}")
    if match is None:
        return False
    raw = match.group(1) if match.group(1) is not None else (
        match.group(2) if match.group(2) is not None else (match.group(3) or "")
    )
    norm = raw.strip().lower()
    if norm in _TRUE_ATTR_VALUES:
        return True
    if norm in _FALSE_ATTR_VALUES or not norm:
        return False
    logger.info("Ignoring unrecognized boolean value for <move> together attribute: raw=%r", raw)
    return False


def _is_open_prefix(tail_l: str) -> bool:
    if not tail_l or tail_l[0] != "<":
        return False
    if len(tail_l) <= 5:
        return "<move".startswith(tail_l)
    if not tail_l.startswith("<move"):
        return False
    if ">" in tail_l or "<" in tail_l[1:]:
        return False
    return tail_l[5].isspace() or tail_l == "<move/"


def _is_close_prefix(tail_l: str) -> bool:
    if not tail_l or tail_l[0] != "<":
        return False
    if len(tail_l) <= 6:
        return "</move".startswith(tail_l)
    if not tail_l.startswith("</move"):
        return False
    if ">" in tail_l or "<" in tail_l[1:]:
        return False
    return all(ch.isspace() for ch in tail_l[6:])


def _is_open_or_close_prefix(tail_l: str) -> bool:
    return (
        (_is_open_prefix(tail_l) and len(tail_l) <= _MAX_MOVE_TAG_LEN)
        or (_is_close_prefix(tail_l) and len(tail_l) <= _MAX_CLOSE_MOVE_TAG_LEN)
    )


def _is_oversized_open_prefix(tail_l: str) -> bool:
    return len(tail_l) > _MAX_MOVE_TAG_LEN and _is_open_prefix(tail_l[:_MAX_MOVE_TAG_LEN])


def _is_oversized_close_prefix(tail_l: str) -> bool:
    return len(tail_l) > _MAX_CLOSE_MOVE_TAG_LEN and _is_close_prefix(tail_l[:_MAX_CLOSE_MOVE_TAG_LEN])


def _is_truncated_move_tag_at_eof(pending_l: str) -> bool:
    if pending_l.startswith("</move"):
        return all(ch.isspace() for ch in pending_l[6:])
    if pending_l == "<move":
        return True
    return (
        pending_l.startswith("<move")
        and len(pending_l) > 5
        and (pending_l[5].isspace() or pending_l == "<move/")
    )


def _clean_visible_after_move_strip(raw_visible: str) -> str:
    """Remove leftover trailing spaces and extra blank lines introduced by stripping <move> tags."""
    cleaned = _TRAILING_LINE_SPACE_RE.sub("", raw_visible)
    cleaned = _MULTI_BLANK_LINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


class StreamingMoveTagSplitter:
    """Incremental parser hiding `<move ... />` and `<move ...></move>` from streamed visible text."""

    def __init__(self) -> None:
        self._pending: str = ""
        self._discarding_oversized_tag: bool = False
        self._saw_move_tag: bool = False
        self._trailing_visible: str = ""
        self._visible_parts: list[str] = []
        self._intents: list[MoveTagIntent] = []
        self._awaiting_close_intent_idx: int | None = None
        self._between_open_and_close_ws: list[str] = []

    @property
    def trailing_visible(self) -> str:
        return self._trailing_visible

    @property
    def move(self) -> MoveTagIntent | None:
        return self._intents[-1] if self._intents else None

    def _emit_visible(self, chunk: str, emitted: list[str]) -> None:
        if not chunk:
            return
        if self._awaiting_close_intent_idx is not None:
            if chunk.strip() == "":
                self._between_open_and_close_ws.append(chunk)
            else:
                self._awaiting_close_intent_idx = None
                self._between_open_and_close_ws.clear()
        emitted.append(chunk)
        self._visible_parts.append(chunk)

    def feed(self, delta: str) -> str:
        """Consume one streamed chunk and return only safe visible text."""
        if not delta:
            return ""
        buf = self._pending + delta
        self._pending = ""
        emitted: list[str] = []
        i, n = 0, len(buf)

        while i < n:
            if self._discarding_oversized_tag:
                term_idx = -1
                term_ch = ""
                for pos in range(i, n):
                    ch = buf[pos]
                    if ch in (">", "\n", "<"):
                        term_idx = pos
                        term_ch = ch
                        break
                if term_idx == -1:
                    break
                self._discarding_oversized_tag = False
                # Consume closing '>'; stop BEFORE '\n' or '<' so subsequent content/tags survive intact.
                i = term_idx + 1 if term_ch == ">" else term_idx
                continue

            lt = buf.find("<", i)
            if lt == -1:
                self._emit_visible(buf[i:], emitted)
                break
            if lt > i:
                self._emit_visible(buf[i:lt], emitted)
            tail = buf[lt:]
            tail_l = tail.lower()
            m_open = _OPEN_MOVE_TAG_RE.match(tail)
            if m_open is not None and m_open.end() <= _MAX_MOVE_TAG_LEN:
                self._saw_move_tag = True
                raw_tag = m_open.group(0)
                attrs_text = m_open.group(1) or ""
                target_room = _parse_room_attr(attrs_text)
                together = _parse_together_attr(attrs_text)
                is_self_closing = bool(m_open.group(2))
                if target_room:
                    if self._intents:
                        logger.info(
                            "Multiple <move> tags detected in reply; updating target_room %r -> %r "
                            "(together=%s, raw_tag=%r)",
                            self._intents[-1].target_room,
                            target_room,
                            together,
                            raw_tag,
                        )
                    self._intents.append(
                        MoveTagIntent(target_room=target_room, raw_tag=raw_tag, together=together)
                    )
                    if not is_self_closing:
                        self._awaiting_close_intent_idx = len(self._intents) - 1
                        self._between_open_and_close_ws.clear()
                    else:
                        self._awaiting_close_intent_idx = None
                        self._between_open_and_close_ws.clear()
                else:
                    logger.info("Ignoring <move> tag without valid room/to attribute: raw_tag=%r", raw_tag)
                    self._awaiting_close_intent_idx = None
                    self._between_open_and_close_ws.clear()
                i = lt + m_open.end()
            elif (m_close := _CLOSE_MOVE_TAG_RE.match(tail)) is not None and m_close.end() <= _MAX_CLOSE_MOVE_TAG_LEN:
                self._saw_move_tag = True
                close_raw = m_close.group(0)
                if self._awaiting_close_intent_idx is not None and 0 <= self._awaiting_close_intent_idx < len(self._intents):
                    prev = self._intents[self._awaiting_close_intent_idx]
                    gap_ws = "".join(self._between_open_and_close_ws)
                    self._intents[self._awaiting_close_intent_idx] = MoveTagIntent(
                        target_room=prev.target_room,
                        raw_tag=f"{prev.raw_tag}{gap_ws}{close_raw}",
                        together=prev.together,
                    )
                self._awaiting_close_intent_idx = None
                self._between_open_and_close_ws.clear()
                i = lt + m_close.end()
            elif _is_oversized_open_prefix(tail_l):
                self._saw_move_tag = True
                self._discarding_oversized_tag = True
                self._awaiting_close_intent_idx = None
                self._between_open_and_close_ws.clear()
                logger.warning(
                    "Discarding oversized malformed <move> tag (>%d chars before close): prefix=%r",
                    _MAX_MOVE_TAG_LEN,
                    tail[:40],
                )
                i = lt + _MAX_MOVE_TAG_LEN
            elif _is_oversized_close_prefix(tail_l):
                self._saw_move_tag = True
                self._discarding_oversized_tag = True
                self._awaiting_close_intent_idx = None
                self._between_open_and_close_ws.clear()
                logger.warning(
                    "Discarding oversized malformed </move> tag (>%d chars before close): prefix=%r",
                    _MAX_CLOSE_MOVE_TAG_LEN,
                    tail[:32],
                )
                i = lt + _MAX_CLOSE_MOVE_TAG_LEN
            elif _is_open_or_close_prefix(tail_l):
                self._pending = tail
                break
            else:
                self._emit_visible("<", emitted)
                i = lt + 1
        return "".join(emitted)

    def finalize(self) -> MoveParseResult:
        """Finalize stream, flush safe trailing characters, and return parsed MoveParseResult."""
        self._trailing_visible = ""
        if self._discarding_oversized_tag:
            self._discarding_oversized_tag = False
            logger.info("Finalized stream while discarding oversized malformed <move> tag")
        if self._pending:
            pending = self._pending
            self._pending = ""
            if _is_truncated_move_tag_at_eof(pending.lower()):
                self._saw_move_tag = True
                logger.info("Dropping truncated incomplete <move> tag at EOF: pending=%r", pending)
            else:
                self._visible_parts.append(pending)
                self._trailing_visible = pending

        raw_visible = "".join(self._visible_parts)
        move = self._intents[-1] if self._intents else None
        if not self._saw_move_tag:
            return MoveParseResult(display_text=raw_visible, move=None, raw_visible_text=raw_visible)
        display_text = _clean_visible_after_move_strip(raw_visible)
        return MoveParseResult(display_text=display_text, move=move, raw_visible_text=raw_visible)

    def finish(self) -> MoveParseResult:
        """Compatibility alias for ``finalize()`` mirroring ``StreamingVoiceTagSplitter.finish()``."""
        return self.finalize()


def parse_move_tags(text: str) -> MoveParseResult:
    """Parse a complete reply string using ``StreamingMoveTagSplitter``."""
    splitter = StreamingMoveTagSplitter()
    if text:
        splitter.feed(text)
    return splitter.finalize()


def strip_move_tags_for_display(text: str) -> str:
    """Strip `<move ...>` tags from text for clean UI display or history normalization."""
    if not isinstance(text, str) or not text:
        return ""
    return parse_move_tags(text).display_text
