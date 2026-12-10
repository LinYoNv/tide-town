"""Prompt templates, relay-compatible dynamic-block helpers, and text utilities."""

from __future__ import annotations

import re

# Matches native dynamic live system blocks separated from the static role profile.
AETHER_LIVE_BLOCK_RE = re.compile(
    r"^\s*(?:"
    r"<(?:live_state|current_state|relevant_memories|system_note|memory_briefing)>"
    r"|\[(?:当前状态|相关回忆)\]"
    r"|\[SYSTEM NOTE:"
    r")",
    re.IGNORECASE,
)

# Canonical mapping from dynamic_tail prompt_slots.slot_key -> native dynamic XML tag.
DYNAMIC_SLOT_TAGS: dict[str, str] = {
    "live_state": "live_state",
    "wb_dynamic": "system_note",
    "memory_briefing": "memory_briefing",
    "relevant_memories": "relevant_memories",
    "current_state_peer": "current_state",
}


def escape_angle_brackets(text: str) -> str:
    """Escape '<' and '>' to prevent prompt injection and accidental XML tag breaks."""
    return text.replace("<", "&lt;").replace(">", "&gt;")


def substitute_template_vars(text: str, *, user_name: str, char_name: str) -> str:
    """Explicitly substitute {{user}} and {{char}} without stripping or altering surrounding bytes."""
    return text.replace("{{user}}", user_name).replace("{{char}}", char_name)


def flatten_dynamic_block(tag: str, body: str) -> str:
    """Wrap a dynamic block in a cache-safe <tag>...</tag> block with zero internal blank lines.

    Rules:
    1. Normalize CRLF/CR to LF.
    2. Escape any accidental internal <tag> or </tag> markers (case-insensitive).
    3. Flatten all consecutive blank / whitespace-only lines so re.split(r"\\n{2,}", ...)
       in upstream prompt-splitting relays can never split the block in half and leak tail text into <Role_Profile>.
    4. Return "" if the cleaned body has no non-whitespace content.
    """
    if not body:
        return ""

    normalized = re.sub(r"\r\n?", "\n", body)

    # Escape any accidental internal opening/closing tag matching this block's tag.
    tag_pattern = re.compile(rf"<(\s*/?\s*{re.escape(tag)}\s*)>", re.IGNORECASE)
    escaped = tag_pattern.sub(r"&lt;\1&gt;", normalized)

    # Drop blank or whitespace-only lines, then collapse any residual multi-newlines.
    non_empty_lines = [line for line in escaped.split("\n") if line.strip() != ""]
    cleaned = re.sub(r"\n{2,}", "\n", "\n".join(non_empty_lines))

    if cleaned.strip() == "":
        return ""

    return f"<{tag}>\n{cleaned}\n</{tag}>"


def split_system_like_aether_8320(system_prompt: str) -> tuple[str, list[str]]:
    """Simulate relay paragraph splitting on system_prompt to separate static profile from live blocks.

    Splits by double-or-more newlines (`re.split(r"\\n{2,}", system_prompt)`).
    Paragraphs matching `AETHER_LIVE_BLOCK_RE` are extracted into `live_blocks`;
    all remaining paragraphs are joined back with `\\n\\n` into `static_profile`.
    """
    if not system_prompt:
        return "", []

    parts = re.split(r"\n{2,}", system_prompt)
    static_parts: list[str] = []
    live_blocks: list[str] = []

    for part in parts:
        if part and AETHER_LIVE_BLOCK_RE.match(part):
            live_blocks.append(part)
        else:
            static_parts.append(part)

    static_profile = "\n\n".join(static_parts)
    return static_profile, live_blocks


def estimate_tokens(text: str) -> int:
    """Lightweight deterministic token estimator for PromptManifest telemetry."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk * 0.75 + other / 3.8 + 0.5))
