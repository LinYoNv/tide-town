"""Zero-latency streaming phone multi-bubble (`|||`) burst splitter.

Parses natural 1~3 short-bubble phone replies separated by ``|||``:
    - ``"我刚回屋|||膜到了"`` -> ``["我刚回屋", "膜到了"]``
    - ``"a|||b|||c|||d"`` -> ``["a", "b", "c\\nd"]`` (hard-capped at 3 bubbles, zero text loss)

Design guarantees:
- Composes cleanly downstream of ``StreamingMoveTagSplitter`` and ``StreamingVoiceTagSplitter``.
- Zero added TTFT for bubble #1: visible deltas stream through immediately while buffering at most
  2 trailing ``|`` characters across chunk boundaries so partial ``|||`` separators never leak.
- Once ``|||`` is detected, streaming emission to bubble #1 stops immediately while the full text
  is buffered until ``finalize()`` returns the capped bubble list.
- ``reset()`` restores clean initial state for upstream LLM fallback retries (``evt_type == "reset"``).
"""

from __future__ import annotations

from dataclasses import dataclass

BURST_SEPARATOR: str = "|||"
MAX_BURST_BUBBLES: int = 3


@dataclass(frozen=True)
class BurstParseResult:
    """Result returned by ``StreamingBurstSplitter.finalize()``."""

    bubbles: list[str]
    trailing_first_bubble: str
    saw_separator: bool


def split_burst_bubbles(
    text: str,
    *,
    max_bubbles: int = MAX_BURST_BUBBLES,
) -> list[str]:
    """Split a reply into up to ``max_bubbles`` non-empty stripped bubbles on ``|||``.

    Whitespace and newlines surrounding ``|||`` are trimmed and empty segments are ignored.
    If more than ``max_bubbles`` segments are present, segments from index ``max_bubbles - 1``
    onward are joined with ``"\\n"`` into the final bubble so no characters are ever dropped.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    cap = max(1, int(max_bubbles))
    parts = [segment.strip() for segment in text.split(BURST_SEPARATOR) if segment.strip()]
    if not parts:
        return []
    if len(parts) <= cap:
        return parts
    head = parts[: cap - 1]
    tail = "\n".join(parts[cap - 1 :])
    return [*head, tail]


def compute_burst_delay_seconds(
    bubble_text: str,
    *,
    min_s: float = 0.7,
    max_s: float = 1.5,
) -> float:
    """Compute a deterministic, human-like typing pause before emitting a follow-up burst bubble."""
    lo = max(0.0, float(min_s))
    hi = max(lo, float(max_s))
    char_count = len((bubble_text or "").strip())
    return lo + min(hi - lo, char_count * 0.028)


class StreamingBurstSplitter:
    """Incremental parser streaming bubble #1 with 0ms delay and buffering subsequent ``|||`` bubbles."""

    def __init__(self, *, max_bubbles: int = MAX_BURST_BUBBLES) -> None:
        self._max_bubbles: int = max(1, int(max_bubbles))
        self._all_parts: list[str] = []
        self._pending_pipes: str = ""
        self._split_triggered: bool = False
        self._trailing_first_bubble: str = ""

    @property
    def saw_separator(self) -> bool:
        return self._split_triggered

    @property
    def trailing_first_bubble(self) -> str:
        return self._trailing_first_bubble

    def reset(self) -> None:
        """Reset all streaming buffers (for upstream model fallback ``reset`` events)."""
        self._all_parts.clear()
        self._pending_pipes = ""
        self._split_triggered = False
        self._trailing_first_bubble = ""

    def feed(self, delta: str) -> str:
        """Consume one visible text chunk and return safe incremental text for bubble #1."""
        if not delta:
            return ""
        self._all_parts.append(delta)
        if self._split_triggered:
            return ""

        buf = self._pending_pipes + delta
        self._pending_pipes = ""

        sep_idx = buf.find(BURST_SEPARATOR)
        if sep_idx != -1:
            self._split_triggered = True
            return buf[:sep_idx]

        # No `|||` in buf, so at most 2 trailing `|` characters can exist.
        if buf.endswith("||"):
            self._pending_pipes = "||"
            return buf[:-2]
        if buf.endswith("|"):
            self._pending_pipes = "|"
            return buf[:-1]
        return buf

    def finalize(self) -> BurstParseResult:
        """Finalize stream, flush any non-separator trailing pipes, and return capped bubbles."""
        if not self._split_triggered and self._pending_pipes:
            trailing = self._pending_pipes
        else:
            trailing = ""
        self._pending_pipes = ""
        self._trailing_first_bubble = trailing

        full_text = "".join(self._all_parts)
        bubbles = split_burst_bubbles(full_text, max_bubbles=self._max_bubbles)
        return BurstParseResult(
            bubbles=bubbles,
            trailing_first_bubble=trailing,
            saw_separator=self._split_triggered,
        )

    def finish(self) -> BurstParseResult:
        """Compatibility alias for ``finalize()``."""
        return self.finalize()
