"""OneBot v11 message segment parsing, outbound segment construction, and command helpers."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_CQ_TAG_RE = re.compile(r"\[CQ:([a-zA-Z0-9._-]+)((?:,[^,\[\]=]+=[^,\[\]]*)*)\]")
_CQ_PARAM_UNESCAPE_RE = re.compile(r"&amp;|&#91;|&#93;|&#44;")
_CQ_TEXT_UNESCAPE_RE = re.compile(r"&amp;|&#91;|&#93;")
_DATA_URI_B64_RE = re.compile(r"^data:[^;]+;base64,", re.IGNORECASE)

_CQ_ENTITY_MAP: dict[str, str] = {
    "&amp;": "&",
    "&#91;": "[",
    "&#93;": "]",
    "&#44;": ",",
}

_LIST_COMMANDS = frozenset({"/列表", "/角色", "/list"})
_STATUS_COMMANDS = frozenset({"/状态", "/status"})
_SWITCH_COMMANDS = frozenset({"/切", "/切换", "/use"})


@dataclass
class ParsedInboundMessage:
    """Normalized representation of an inbound OneBot v11 message."""

    text: str
    image_urls: list[str] = field(default_factory=list)
    image_files: list[str] = field(default_factory=list)
    reply_qq_msg_id: str | None = None
    at_qq_ids: list[str] = field(default_factory=list)
    is_at_self: bool = False
    raw_segments: list[dict[str, Any]] = field(default_factory=list)


def _unescape_cq_param(value: str) -> str:
    return _CQ_PARAM_UNESCAPE_RE.sub(lambda m: _CQ_ENTITY_MAP[m.group(0)], value)


def _unescape_cq_text(value: str) -> str:
    return _CQ_TEXT_UNESCAPE_RE.sub(lambda m: _CQ_ENTITY_MAP[m.group(0)], value)


def _parse_cq_string_to_segments(raw_text: str) -> list[dict[str, Any]]:
    """Convert an OneBot v11 CQ-code string into canonical array segments."""
    segments: list[dict[str, Any]] = []
    pos = 0
    for match in _CQ_TAG_RE.finditer(raw_text):
        if match.start() > pos:
            plain = _unescape_cq_text(raw_text[pos : match.start()])
            if plain:
                segments.append({"type": "text", "data": {"text": plain}})

        seg_type = match.group(1)
        raw_params = match.group(2)
        data: dict[str, str] = {}
        if raw_params:
            for item in raw_params[1:].split(","):
                if not item:
                    continue
                key, sep, val = item.partition("=")
                if sep:
                    data[key] = _unescape_cq_param(val)
        segments.append({"type": seg_type, "data": data})
        pos = match.end()

    if pos < len(raw_text):
        tail = _unescape_cq_text(raw_text[pos:])
        if tail:
            segments.append({"type": "text", "data": {"text": tail}})

    return segments


def _normalize_raw_segments(raw_message: Any) -> list[dict[str, Any]]:
    if isinstance(raw_message, str):
        return _parse_cq_string_to_segments(raw_message)
    if isinstance(raw_message, dict):
        if "type" in raw_message:
            raw_data = raw_message.get("data")
            return [
                {
                    "type": str(raw_message.get("type") or ""),
                    "data": dict(raw_data) if isinstance(raw_data, dict) else {},
                }
            ]
        return []
    if isinstance(raw_message, list):
        out: list[dict[str, Any]] = []
        for seg in raw_message:
            if not isinstance(seg, dict):
                continue
            seg_type = str(seg.get("type") or "")
            raw_data = seg.get("data")
            out.append(
                {
                    "type": seg_type,
                    "data": dict(raw_data) if isinstance(raw_data, dict) else {},
                }
            )
        return out
    return []


def parse_onebot_message(
    raw_message: Any,
    *,
    self_id: str = "",
    bot_qq_to_char_name: dict[str, str] | None = None,
) -> ParsedInboundMessage:
    """Parse OneBot v11 array segments or CQ-code string into ParsedInboundMessage.

    Preserves user-authored whitespace in pure text while trimming only residual
    leading/trailing whitespace introduced around removed non-text CQ segments.
    """
    segments = _normalize_raw_segments(raw_message)
    self_id_s = str(self_id or "").strip()
    name_map = {
        str(k).strip(): str(v).strip()
        for k, v in (bot_qq_to_char_name or {}).items()
        if str(k).strip() and str(v).strip()
    }

    text_parts: list[str] = []
    image_urls: list[str] = []
    image_files: list[str] = []
    reply_qq_msg_id: str | None = None
    at_qq_ids: list[str] = []
    is_at_self = False

    # Track whether non-rendered segments appeared before first rendered content
    # or after last rendered content so we only trim CQ-induced boundary spaces.
    saw_rendered_content = False
    had_leading_omitted = False
    had_trailing_omitted = False
    strip_next_cq_space = False

    for seg in segments:
        seg_type = seg["type"]
        data = seg["data"]

        if seg_type == "text":
            chunk = str(data.get("text") or "")
            if not chunk:
                continue
            if strip_next_cq_space and chunk.startswith(" "):
                chunk = chunk[1:]
            if chunk:
                text_parts.append(chunk)
                saw_rendered_content = True
                had_trailing_omitted = False
            strip_next_cq_space = False
            continue

        if seg_type == "image":
            url = str(data.get("url") or "").strip()
            file_val = str(data.get("file") or "").strip()
            if url and url not in image_urls:
                image_urls.append(url)
            elif not url and file_val.startswith(("http://", "https://")) and file_val not in image_urls:
                image_urls.append(file_val)
            if file_val and file_val not in image_files:
                image_files.append(file_val)
            if not saw_rendered_content:
                had_leading_omitted = True
            else:
                had_trailing_omitted = True
            strip_next_cq_space = bool(text_parts and text_parts[-1].endswith(" "))
            continue

        if seg_type == "reply":
            rid = str(data.get("id") or "").strip()
            if rid and reply_qq_msg_id is None:
                reply_qq_msg_id = rid
            if not saw_rendered_content:
                had_leading_omitted = True
            else:
                had_trailing_omitted = True
            strip_next_cq_space = bool(text_parts and text_parts[-1].endswith(" "))
            continue

        if seg_type == "at":
            qq = str(data.get("qq") or "").strip()
            if qq:
                if qq not in at_qq_ids:
                    at_qq_ids.append(qq)
                if self_id_s and qq == self_id_s:
                    is_at_self = True
                char_name = name_map.get(qq)
                if char_name:
                    text_parts.append(f"@{char_name} ")
                    saw_rendered_content = True
                    had_trailing_omitted = False
                    strip_next_cq_space = True
                    continue
            if not saw_rendered_content:
                had_leading_omitted = True
            else:
                had_trailing_omitted = True
            strip_next_cq_space = bool(text_parts and text_parts[-1].endswith(" "))
            continue

        if seg_type == "face":
            text_parts.append("[表情]")
            saw_rendered_content = True
            had_trailing_omitted = False
            strip_next_cq_space = False
            continue

        # Unknown segment type: preserve in raw_segments, mark omitted boundary
        logger.debug("Preserving unhandled OneBot segment type=%r in raw_segments", seg_type)
        if not saw_rendered_content:
            had_leading_omitted = True
        else:
            had_trailing_omitted = True
        strip_next_cq_space = bool(text_parts and text_parts[-1].endswith(" "))

    combined = "".join(text_parts)
    if had_leading_omitted:
        combined = combined.lstrip(" \t\r\n")
    if had_trailing_omitted:
        combined = combined.rstrip(" \t\r\n")

    return ParsedInboundMessage(
        text=combined,
        image_urls=image_urls,
        image_files=image_files,
        reply_qq_msg_id=reply_qq_msg_id,
        at_qq_ids=at_qq_ids,
        is_at_self=is_at_self,
        raw_segments=segments,
    )


def _strip_base64_prefix(base64_data: str) -> str:
    cleaned = str(base64_data or "").strip()
    if cleaned.startswith("base64://"):
        cleaned = cleaned[len("base64://") :].strip()
    else:
        cleaned = _DATA_URI_B64_RE.sub("", cleaned).strip()
    if not cleaned:
        raise ValueError("base64_data must not be empty")
    return cleaned


def build_text_segments(
    text: str,
    *,
    reply_qq_msg_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build OneBot v11 array segments for a text message with optional quote reply."""
    segments: list[dict[str, Any]] = []
    rid = str(reply_qq_msg_id or "").strip()
    if rid:
        segments.append({"type": "reply", "data": {"id": rid}})
    if text:
        segments.append({"type": "text", "data": {"text": text}})
    return segments


def build_image_segments(
    base64_data: str,
    *,
    caption: str = "",
    reply_qq_msg_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build OneBot v11 array segments for a base64 image with optional reply and caption."""
    clean_b64 = _strip_base64_prefix(base64_data)
    segments: list[dict[str, Any]] = []
    rid = str(reply_qq_msg_id or "").strip()
    if rid:
        segments.append({"type": "reply", "data": {"id": rid}})
    segments.append({"type": "image", "data": {"file": f"base64://{clean_b64}"}})
    if caption:
        segments.append({"type": "text", "data": {"text": caption}})
    return segments


def build_record_segments(base64_data: str) -> list[dict[str, Any]]:
    """Build OneBot v11 array segment for a standalone voice message."""
    clean_b64 = _strip_base64_prefix(base64_data)
    return [{"type": "record", "data": {"file": f"base64://{clean_b64}"}}]


def format_character_text(
    text: str,
    *,
    character_name: str,
    add_prefix: bool,
    tv_share: dict[str, Any] | None = None,
) -> str:
    """Format outbound character text with optional TV video share footer and name prefix."""
    body = str(text or "")

    if isinstance(tv_share, dict) and tv_share:
        tv_title = str(tv_share.get("title") or "").strip()
        tv_bvid = str(tv_share.get("bvid") or "").strip()
        tv_url = str(tv_share.get("url") or tv_share.get("source_url") or "").strip()
        if not tv_url and tv_bvid:
            tv_url = f"https://www.bilibili.com/video/{tv_bvid}"

        share_lines: list[str] = []
        if tv_title:
            share_lines.append(f"📺 {tv_title}")
        if tv_url:
            share_lines.append(tv_url if tv_title else f"📺 {tv_url}")
        if share_lines:
            share_block = "\n".join(share_lines)
            body = f"{body}\n{share_block}" if body else share_block

    clean_name = str(character_name or "").strip()
    if add_prefix and clean_name and body:
        prefix = f"【{clean_name}】"
        if not body.startswith(prefix):
            if "\n" in body:
                return f"{prefix}\n{body}"
            return f"{prefix}{body}"
    return body


def parse_single_bot_command(text: str) -> tuple[str, str] | None:
    """Parse single-bot private-chat slash commands for listing, status, and switching."""
    cleaned = str(text or "").strip()
    if not cleaned.startswith("/"):
        return None

    parts = cleaned.split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in _LIST_COMMANDS:
        return ("list", "") if not arg else None
    if cmd in _STATUS_COMMANDS:
        return ("status", "") if not arg else None
    if cmd in _SWITCH_COMMANDS:
        return ("switch", arg) if arg else None
    return None
