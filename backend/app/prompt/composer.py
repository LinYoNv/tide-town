"""Transparent static/dynamic layered PromptComposer with KV-Cache friendly dynamic blocks."""

from __future__ import annotations

import base64
import hashlib
import inspect
import io
import json
import logging
import math
import re
import sqlite3
import struct
import time
import zlib
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

from app.chat.move_tag import strip_move_tags_for_display
from app.chat.timeline_service import (
    TimelineService,
    format_phone_channel_label,
    get_unread_sleep_group_floor_seq,
    resolve_upload_file,
)
from app.chat.vision_preprocess import (
    DEFAULT_VISION_MAX_BYTES,
    DEFAULT_VISION_MAX_SIDE,
    PreprocessedVisionImage,
    preprocess_image_for_llm_async,
)
from app.chat.voice_tag import (
    VOICE_META_CONFIG_KEY,
    ExplicitVoiceRequest,
    clean_voice_transcript,
    strip_voice_tags_for_display,
)
from app.config import AppError, Settings
from app.db.database import Database
from app.db.migrations import BUILTIN_TIDE_TOWN_META, BUILTIN_TIDE_TOWN_WORLD_ID
from app.prompt.templates import (
    DYNAMIC_SLOT_TAGS,
    escape_angle_brackets,
    estimate_tokens,
    flatten_dynamic_block,
    split_system_like_aether_8320,
    substitute_template_vars,
)
from app.world import wardrobe_store
from app.world.map_service import get_active_world_id
from app.world.rest_gate import is_sleep_gate_enabled, parse_bool_config

logger = logging.getLogger(__name__)

_WEEKDAY_CN = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
IDLE_GAP_THRESHOLD_SECONDS: float = 3600.0
_HISTORY_REPLY_EXCERPT_MAX_CHARS: int = 80
_LEADING_TIME_CHANNEL_PREFIX_RE = re.compile(
    r"^\s*\[(?:(?:\d{2,4}-)?\d{2}-\d{2}\s+)?\d{1,2}:\d{2}\s*[·•]\s*[^\]]{1,32}\]\s*"
)
_CARE_ENERGY_CONTEXT_RE = re.compile(
    r"(?:累不累|累了吗|累不|好累|太累|别太累|累坏|疲惫|疲劳|精力|精神"
    r"|困不困|困了吗|犯困|打瞌睡|熬夜|没睡好|睡得好|睡得香|睡够"
    r"|休息|歇一会|歇一会儿|歇歇|早点睡|辛苦|状态|身体怎么样|身体还好|舒不舒服|不舒服)"
)
_FRIDGE_NOTES_CONFIG_KEY = "fridge_notes_json"
_FRIDGE_NOTES_MAX_ITEMS = 3
_FRIDGE_NOTE_MAX_CHARS = 120
_IMAGE_FILENAME_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
_USER_ENTRY_WINDOW_SECONDS = 180

# Pure-static <voice> tool spec placed in static_prefix (never changes across turns -> preserves KV-Cache).
VOICE_TOOL_STATIC_SPEC: str = (
    "【语音工具】如需发送语音，可在回复中使用 `<voice sec=\"秒数\">口语台词</voice>`（或省略 sec 属性）：\n"
    "- 标签内只写要开口朗读的自然口语，不要写括号动作/旁白描写，也不要重复外部文字。\n"
    "- 可在台词中自然使用英文方括号情绪标签（如 `[whispering]`、`[laughing]`、`[sigh]`）。\n"
    "- 是否发送语音及目标时长以本轮实时状态中的语音提示为准；未触发时正常纯文字回复即可。"
)

# Pure-static <move> tool spec placed in static_prefix (never changes across turns -> preserves KV-Cache).
_STATIC_MOVE_TOOL_SPEC: str = (
    "【移动工具】当本轮对话发生立刻生效的房间移动时，在回复最末尾附一个隐形标签（标签不会展示给用户，正常写出自然回复并在最末尾附标签即可；不需要立刻移动时绝不要输出）：\n"
    "- 独自立刻前往：当你当下真的答应并准备立刻独自前往另一个房间（尤其是用户在手机上叫你现在过去、或你们刚约好马上见面）时，附 `<move room=\"目标房间ID\" />`（去用户当前所在房间可直接写 `<move room=\"user\" />`）。\n"
    "- 同房同行移动：当你与用户当前已在同一房间面对面相处，且用户此刻正明确带着、牵着、抱着、拉着你或与你并肩立刻一同前往另一房间（不限表述方式），而你接受同行、没有拒绝时，附 `<move room=\"目标房间ID\" together=\"true\" />`。\n"
    "- 严禁误触发：若只是口头商量或提议稍后去、犹豫拖延、撒娇赖着不走、正在睡觉赖床，或你拒绝被带走，绝不要输出任何 `<move>` 标签。"
)
MOVE_TOOL_STATIC_SPEC: str = _STATIC_MOVE_TOOL_SPEC

# Dynamic-tail only: NEVER place in static_prefix (preserves KV-Cache across phone / in_person turns).
PHONE_CASUAL_MODE_DIRECTIVE: str = (
    "【手机/QQ真人打字模式】此刻你在用手机打字发消息，只发真人会在聊天框里打出来的话：\n"
    "- 暂停角色卡中要求附带的（动作）、*动作*、【心理】等舞台描写与旁白（仅在当面相处时恢复）。\n"
    "- 保持你原本的性格、语气和称呼，像熟人发微信/QQ一样自然口语化：允许极短句（几个字到一两句）、允许自然省略句末句号，不要每轮都写成小作文，也不要习惯性在句尾硬加礼貌反问（如“你呢？/要不要…？/忙完没？”）。\n"
    "- 多气泡连发：若自然有 2~3 个念头或追问，可用 ||| 分隔拆成最多 3 条短消息依次发出（如“我刚回屋|||快递到了”）；一句话能自然说完直接发 1 条即可，不要为了拆而硬拆，纯语音 <voice> 回复里绝不要使用 |||。"
)


def format_voice_directive(
    *,
    explicit_req: ExplicitVoiceRequest | dict[str, Any] | None = None,
    proactive_allowed: bool = False,
    in_cooldown: bool = False,
    enabled: bool = True,
) -> str:
    """Format the per-turn dynamic_tail voice directive (strictly outside static_prefix)."""
    if not enabled:
        return "语音提示：本轮仅用纯文字回复，不要使用 <voice> 标签。"

    requested = False
    target_sec: int | None = None
    min_chars = 20
    max_chars = 60
    if isinstance(explicit_req, ExplicitVoiceRequest):
        requested = explicit_req.requested
        target_sec = explicit_req.target_seconds
        min_chars = explicit_req.target_min_chars or 20
        max_chars = explicit_req.target_max_chars or 60
    elif isinstance(explicit_req, dict):
        requested = bool(explicit_req.get("requested", False))
        raw_sec = explicit_req.get("target_seconds")
        target_sec = int(raw_sec) if raw_sec is not None else None
        min_chars = int(explicit_req.get("target_min_chars") or 20)
        max_chars = int(explicit_req.get("target_max_chars") or 60)

    if requested:
        if target_sec is not None:
            return (
                f"语音指令：用户明确要求约 {target_sec} 秒的语音。本轮必须在回复中使用 "
                f'<voice sec="{target_sec}">口语台词</voice>，标签内写约 {min_chars}–{max_chars} 字自然口语'
                "（可用 [whispering] 等情绪标签，不要写括号动作描写）。"
            )
        return (
            "语音指令：用户明确要求发送语音。本轮必须在回复中使用 "
            f"<voice>口语台词</voice>，标签内写约 {min_chars}–{max_chars} 字自然口语"
            "（可用 [whispering] 等情绪标签，不要写括号动作描写）。"
        )

    if proactive_allowed and not in_cooldown:
        return (
            "语音提示：若此刻情绪浓烈、撒娇、道晚安、安慰或说悄悄话，可偶尔主动附带一条 5–15 秒的 "
            '<voice sec="秒数">口语台词</voice>；日常闲聊保持纯文字即可，不要每轮都发。'
        )

    return "语音提示：本轮仅用纯文字回复，不要使用 <voice> 标签。"


def _resolve_voice_directive(voice_directive: str | dict[str, Any] | None) -> str:
    if voice_directive is None:
        return ""
    if isinstance(voice_directive, str):
        return voice_directive.strip()
    if isinstance(voice_directive, dict):
        return format_voice_directive(
            explicit_req=voice_directive.get("explicit_req"),
            proactive_allowed=bool(voice_directive.get("proactive_allowed", False)),
            in_cooldown=bool(voice_directive.get("in_cooldown", False)),
            enabled=bool(voice_directive.get("enabled", True)),
        )
    return ""


def _parse_message_metadata(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except (TypeError, ValueError):
            pass
    return {}


_TV_SHARE_TITLE_MAX_CHARS: int = 80
_TV_SHARE_AUTHOR_MAX_CHARS: int = 32
_TV_SHARE_ANGLE_TAG_RE = re.compile(r"<[^>]*>")
_TV_SHARE_UNCLOSED_CONTROL_TAG_RE = re.compile(
    r"</?(?:move|voice|thought|think|system\w*|live_state|current_state|memory_briefing|"
    r"relevant_memories|image|draw)\b.*$",
    re.IGNORECASE | re.DOTALL,
)
_TV_SHARE_RESIDUAL_UNSAFE_RE = re.compile(r"[<>\x00-\x1f\x7f]")


def _sanitize_untrusted_tv_share_field(raw: Any, *, max_chars: int, field_name: str) -> str:
    """Strip angle-bracket / control tags, fold whitespace, and clamp length on third-party TV metadata."""
    raw_str = str(raw or "")
    if not raw_str.strip():
        return ""
    cleaned = _TV_SHARE_ANGLE_TAG_RE.sub(" ", raw_str)
    cleaned = _TV_SHARE_UNCLOSED_CONTROL_TAG_RE.sub(" ", cleaned)
    cleaned = _TV_SHARE_RESIDUAL_UNSAFE_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    truncated = False
    if max_chars > 0 and len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip("，、；：,. -") + "…"
        truncated = True
    raw_folded = " ".join(raw_str.split()).strip()
    if cleaned != raw_folded:
        logger.info(
            "Sanitized untrusted tv_share.%s metadata for history prompt (orig_len=%d cleaned_len=%d truncated=%s)",
            field_name,
            len(raw_folded),
            len(cleaned),
            truncated,
        )
    return cleaned


def _append_tv_share_history_footnote(text: str, meta: dict[str, Any]) -> str:
    """Append a clearly bounded third-party metadata footnote when history carries `metadata.tv_share`."""
    tv_share = meta.get("tv_share")
    if not isinstance(tv_share, dict):
        return text
    raw_title = str(tv_share.get("title") or "").strip()
    if not raw_title:
        return text
    safe_title = _sanitize_untrusted_tv_share_field(
        raw_title,
        max_chars=_TV_SHARE_TITLE_MAX_CHARS,
        field_name="title",
    )
    safe_author = _sanitize_untrusted_tv_share_field(
        tv_share.get("author"),
        max_chars=_TV_SHARE_AUTHOR_MAX_CHARS,
        field_name="author",
    )
    if not safe_title:
        note = (
            f"（[第三方分享视频信息] B站视频 - {safe_author}）"
            if safe_author
            else "（[第三方分享视频信息] B站视频）"
        )
    elif safe_title in text:
        note = (
            f"（[第三方分享视频信息] B站视频 - {safe_author}）"
            if (safe_author and safe_author not in text)
            else "（[第三方分享视频信息] B站视频）"
        )
    else:
        note = (
            f"（[第三方分享视频信息] B站《{safe_title}》- {safe_author}）"
            if safe_author
            else f"（[第三方分享视频信息] B站《{safe_title}》）"
        )
    return f"{text}{note}" if text else note


def _format_history_voice_content(
    raw_content: str,
    msg: dict[str, Any],
    voice_meta_by_msg_id: dict[str, dict[str, Any]] | None,
    audio_duration_by_asset_id: dict[str, int] | None,
) -> str:
    """Annotate history messages (strip residual <move>/<voice> tags, append voice & tv_share notes)."""
    text = raw_content
    if text and ("<move" in text.lower() or "</move" in text.lower()):
        text = strip_move_tags_for_display(text)

    inline_extracted_sec: float | None = None
    inline_extracted_text = ""
    if text and ("<voice" in text.lower() or "</voice" in text.lower()):
        cleaned_text, extracted = strip_voice_tags_for_display(text)
        text = cleaned_text
        if extracted is not None:
            inline_extracted_text = clean_voice_transcript(extracted.text)
            inline_extracted_sec = extracted.target_sec

    meta = _parse_message_metadata(msg.get("metadata_json"))
    if isinstance(msg.get("metadata"), dict):
        meta.update(msg["metadata"])
    msg_id = msg.get("id")
    if voice_meta_by_msg_id and msg_id is not None:
        persisted = voice_meta_by_msg_id.get(str(msg_id))
        if isinstance(persisted, dict):
            meta = {**persisted, **meta}

    audio_asset_id = str(msg.get("audio_asset_id") or "").strip()
    has_voice_meta = bool(meta.get("voice_text") or meta.get("voice_source") or meta.get("voice_only"))
    if not audio_asset_id and not has_voice_meta and not inline_extracted_text:
        return _append_tv_share_history_footnote(text, meta)

    duration_sec: int | None = None
    raw_dur_ms = msg.get("audio_duration_ms")
    if raw_dur_ms is None and audio_asset_id and audio_duration_by_asset_id:
        raw_dur_ms = audio_duration_by_asset_id.get(audio_asset_id)
    if raw_dur_ms is None:
        raw_dur_ms = meta.get("duration_ms")
    if isinstance(raw_dur_ms, (int, float)) and raw_dur_ms > 0:
        duration_sec = max(1, int(round(float(raw_dur_ms) / 1000.0)))
    else:
        raw_target = meta.get("voice_target_sec", meta.get("duration_sec", inline_extracted_sec))
        if isinstance(raw_target, (int, float)) and raw_target > 0:
            duration_sec = max(1, int(round(float(raw_target))))

    dur_label = f"{duration_sec}秒" if duration_sec is not None else ""
    meta_voice_text = clean_voice_transcript(str(meta.get("voice_text") or inline_extracted_text or ""))
    voice_only = bool(meta.get("voice_only", False))

    if voice_only:
        if text:
            result_text = f"{text}（语音{dur_label}）"
        else:
            result_text = f"（语音{dur_label}：{meta_voice_text}）" if meta_voice_text else f"（语音{dur_label}）"
    elif meta_voice_text and meta_voice_text not in text:
        if text:
            result_text = f"{text}\n（附带语音{dur_label}：{meta_voice_text}）"
        else:
            result_text = f"（语音{dur_label}：{meta_voice_text}）"
    elif text:
        result_text = f"{text}（已附语音{dur_label}）"
    else:
        result_text = f"（语音{dur_label}）"
    return _append_tv_share_history_footnote(result_text, meta)


def _format_reply_quote_line(
    reply_to: dict[str, Any] | None,
    *,
    max_excerpt_chars: int = _HISTORY_REPLY_EXCERPT_MAX_CHARS,
) -> str:
    """Render a deterministic inline quote prefix for history messages (never modifies static_prefix)."""
    if not isinstance(reply_to, dict) or reply_to.get("recalled"):
        return ""

    sender_name = " ".join(
        str(reply_to.get("sender_name") or reply_to.get("sender_id") or "").split()
    ) or "对方"
    raw_excerpt = " ".join(str(reply_to.get("excerpt") or "").split())
    if max_excerpt_chars > 0 and len(raw_excerpt) > max_excerpt_chars:
        excerpt = raw_excerpt[: max_excerpt_chars - 1].rstrip() + "…"
    else:
        excerpt = raw_excerpt

    raw_att_count = reply_to.get("attachment_count")
    try:
        att_count = int(raw_att_count) if raw_att_count is not None else 0
    except (TypeError, ValueError):
        att_count = 0
    has_attachments = bool(reply_to.get("has_attachments")) or att_count > 0

    if excerpt:
        suffix = "[含图片]" if has_attachments else ""
        return f"[回复 {sender_name}「{excerpt}」]{suffix}"
    if has_attachments:
        return f"[回复 {sender_name}「[含图片]」]"
    return ""


def _is_reply_visible_to_character(
    msg: dict[str, Any],
    reply_to: Any,
    character_id: str,
    blocked_reply_ids: set[int] | None = None,
) -> bool:
    """Verify quoted target is non-recalled and strictly within the same character visibility domain."""
    if not isinstance(reply_to, dict) or reply_to.get("recalled"):
        return False

    raw_rid = reply_to.get("id")
    if blocked_reply_ids and raw_rid is not None:
        try:
            if int(raw_rid) in blocked_reply_ids:
                logger.warning(
                    "Blocked invisible/recalled reply_to id=%s from entering prompt of character_id=%s",
                    raw_rid,
                    character_id,
                )
                return False
        except (TypeError, ValueError):
            pass

    if "visible_char_ids" in reply_to and reply_to["visible_char_ids"] is not None:
        rt_vis = reply_to["visible_char_ids"]
        if isinstance(rt_vis, (list, tuple, set)) and character_id not in rt_vis:
            logger.critical(
                "Isolation safeguard blocked reply_to id=%s (visible=%r) for character_id=%s",
                raw_rid,
                rt_vis,
                character_id,
            )
            return False

    rt_room = reply_to.get("room_key")
    msg_room = msg.get("room_key")
    if rt_room and msg_room and str(rt_room) != str(msg_room):
        logger.critical(
            "Isolation safeguard blocked cross-room reply_to id=%s (target_room=%s msg_room=%s) for character_id=%s",
            raw_rid,
            rt_room,
            msg_room,
            character_id,
        )
        return False

    return True


@dataclass
class ComposedPrompt:
    system_prompt: str
    messages: list[dict[str, Any]]
    manifest: dict[str, Any]
    _budget_state: dict[str, Any] | None = field(default=None, repr=False, compare=False)


def _parse_iso_utc_optional(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _parse_iso_utc(value: str | None) -> datetime:
    parsed = _parse_iso_utc_optional(value)
    return parsed if parsed is not None else datetime.now(timezone.utc)


def _format_local_hhmm(
    iso_utc: str | None,
    tz: ZoneInfo,
    *,
    reference_local_date: date | None = None,
) -> str:
    """Format timestamps in midnight-stable `MM-DD HH:MM` to avoid prefix cache invalidation at 00:00."""
    _ = reference_local_date  # kept for backward-compatible signature
    local_dt = _parse_iso_utc(iso_utc).astimezone(tz)
    return local_dt.strftime("%m-%d %H:%M")


def format_idle_gap_hint(
    delta_seconds: float,
    *,
    for_live_state: bool = False,
) -> str:
    """Format a concise Chinese idle-gap hint when silence is >= 1 hour (3600s).

    Returns ``""`` when ``delta_seconds < 3600`` or not a finite number.
    - Default (history divider): ``[距上条对话已过 3 小时，以上为历史消息]``
    - ``for_live_state=True``: ``时间间隔提示：距上次对话已过 3 小时，以上对话均为历史消息。``
    """
    try:
        delta = float(delta_seconds)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(delta) or delta < IDLE_GAP_THRESHOLD_SECONDS:
        return ""

    if delta >= 86400.0:
        days = int(delta // 86400.0)
        duration = f"{days} 天"
    else:
        hours = int(delta // 3600.0)
        duration = f"{hours} 小时"

    if for_live_state:
        return f"时间间隔提示：距上次对话已过 {duration}，以上对话均为历史消息。"
    return f"[距上条对话已过 {duration}，以上为历史消息]"


def _truncate_text(text: str, max_chars: int | None) -> tuple[str, bool]:
    if max_chars is None or max_chars <= 0 or len(text) <= max_chars:
        return text, False
    return text[:max_chars], True


def _dedupe_int_ids(ids: list[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for item in ids:
        try:
            val = int(item)
        except (TypeError, ValueError):
            continue
        if val > 0 and val not in seen:
            seen.add(val)
            result.append(val)
    return result


def _join_non_empty(*parts: str) -> str:
    cleaned = [p for p in parts if isinstance(p, str) and p.strip() != ""]
    return "\n".join(cleaned)


def _parse_outfit_json(raw_json: Any) -> dict[str, Any] | None:
    if isinstance(raw_json, dict):
        return raw_json if raw_json else None
    if not raw_json or not isinstance(raw_json, str):
        return None
    try:
        parsed = json.loads(raw_json)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) and parsed else None


def _should_include_care_context(route_layer: str | None, user_text: str) -> bool:
    """Enable qualitative energy/fatigue rendering on current_state_guard or care/fatigue cues."""
    if str(route_layer or "").strip() == "current_state_guard":
        return True
    if user_text and _CARE_ENERGY_CONTEXT_RE.search(user_text):
        return True
    return False


def _format_transit_place(
    place_name: Any,
    room_name: Any,
    *,
    omit_place: bool = False,
) -> str:
    p = str(place_name or "").strip()
    r = str(room_name or "").strip()
    if omit_place and r:
        return r
    if p and r:
        return r if p in r else f"{p}·{r}"
    return r or p or "房间"


def _is_transit_dressing(transit: dict[str, Any] | None) -> bool:
    if not isinstance(transit, dict):
        return False
    return str(transit.get("phase") or "").strip().lower() == "dressing"


def _format_dressing_action(raw_label: Any, *, include_ongoing: bool) -> str:
    """Format transit dress_label cleanly without duplicating '正在'."""
    label = str(raw_label or "").strip()
    if include_ongoing:
        if not label:
            return "正在整理衣衫"
        return label if label.startswith("正在") else f"正在{label}"
    if not label:
        return "整理衣衫"
    return label[2:].strip() if label.startswith("正在") and len(label) > 2 else label


def _format_today_important_events(
    cal_ctx: dict[str, Any],
    configured_dates: list[Any] | None = None,
) -> list[str]:
    """Extract concise matched anniversary/important-date labels (with optional note) from calendar context."""
    note_by_title: dict[str, str] = {}
    if isinstance(configured_dates, list):
        for cfg_item in configured_dates:
            if not isinstance(cfg_item, dict):
                continue
            cfg_note = " ".join(str(cfg_item.get("note") or "").split()).strip()
            if not cfg_note:
                continue
            for key in ("title", "name"):
                t_val = str(cfg_item.get(key) or "").strip()
                if t_val and t_val not in note_by_title:
                    note_by_title[t_val] = cfg_note

    details = cal_ctx.get("important_event_details")
    raw_items = (
        details
        if isinstance(details, list) and details
        else cal_ctx.get("important_events")
    )
    if not isinstance(raw_items, list) or not raw_items:
        return []

    formatted: list[str] = []
    seen_titles: set[str] = set()
    for item in raw_items:
        title = ""
        note = ""
        if isinstance(item, dict):
            title = " ".join(str(item.get("title") or item.get("name") or "").split()).strip()
            note = " ".join(str(item.get("note") or "").split()).strip()
        elif isinstance(item, str):
            title = " ".join(item.split()).strip()
        if not title or title in seen_titles:
            continue
        seen_titles.add(title)
        if not note:
            note = note_by_title.get(title, "")
        if note:
            if len(note) > 60:
                note = note[:59].rstrip() + "…"
            formatted.append(f"{title}（{note}）")
        else:
            formatted.append(title)
    return formatted


def _is_image_attachment(att: dict[str, Any]) -> bool:
    mime = str(att.get("mime") or att.get("mime_type") or "").strip().lower()
    if mime:
        return mime.startswith("image/")
    source = str(att.get("source") or "").strip().lower()
    mode = str(att.get("mode") or "").strip().lower()
    kind = str(att.get("kind") or "").strip().lower()
    if source == "generated" or mode in ("selfie", "scene") or any(
        tok in kind for tok in ("selfie", "scene", "image", "photo")
    ):
        return True
    for key in ("filename", "url", "path"):
        val = str(att.get(key) or "").strip().lower().split("?", 1)[0]
        if val.endswith(_IMAGE_FILENAME_EXTS) or "/image-gen/assets/" in val or "/chat/uploads/" in val:
            return True
    return bool(att.get("asset_id") or att.get("id"))


def _classify_character_image_kind(att: dict[str, Any]) -> str:
    meta = att.get("metadata") if isinstance(att.get("metadata"), dict) else {}
    mode_val = str(att.get("mode") or meta.get("mode") or "").strip().lower()
    kind_val = str(att.get("kind") or meta.get("kind") or "").strip().lower()
    if mode_val == "selfie" or "selfie" in kind_val:
        return "自拍"
    if mode_val == "scene" or "scene" in kind_val:
        return "场景图"
    return "图片"


def _format_character_image_footnote(attachments: Any) -> str:
    """Return a brief non-intrusive Chinese footnote for character messages that carry image attachment(s)."""
    if not isinstance(attachments, list) or not attachments:
        return ""
    labels: list[str] = []
    for att in attachments:
        if isinstance(att, dict) and _is_image_attachment(att):
            labels.append(_classify_character_image_kind(att))
    if not labels:
        return ""
    if len(labels) == 1:
        return f"（附了一张{labels[0]}）"
    unique_labels = set(labels)
    if len(unique_labels) == 1:
        return f"（附了{len(labels)}张{labels[0]}）"
    return f"（附了{len(labels)}张图片）"


def _is_animated_or_gif_attachment(att: dict[str, Any]) -> bool:
    """Return True if an attachment is explicitly animated or a GIF by MIME/filename/path."""
    if bool(att.get("is_animated")):
        return True
    mime = str(att.get("mime") or att.get("mime_type") or "").strip().lower()
    if mime == "image/gif" or mime.endswith("/gif"):
        return True
    for key in ("filename", "path", "url"):
        val = str(att.get(key) or "").strip().lower().split("?", 1)[0]
        if val.endswith(".gif"):
            return True
    return False


def _attachment_degraded_placeholder(att: dict[str, Any]) -> str:
    return "[动图]" if _is_animated_or_gif_attachment(att) else "[图片]"


def _validate_png_chunks_strict(raw_bytes: bytes) -> tuple[bool, str]:
    """Strictly verify PNG signature, per-chunk framing & CRC32, IHDR/IDAT, non-EXIF, and exact terminal IEND."""
    total_len = len(raw_bytes)
    if total_len < 8 or raw_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        return False, "invalid PNG signature"

    offset = 8
    chunk_index = 0
    seen_ihdr = False
    seen_idat = False
    seen_iend = False

    while offset < total_len:
        if offset + 12 > total_len:
            return (
                False,
                f"truncated PNG chunk at offset={offset} (remaining={total_len - offset} < 12)",
            )
        length = struct.unpack_from(">I", raw_bytes, offset)[0]
        if length > 0x7FFFFFFF:
            return False, f"invalid PNG chunk length={length} at offset={offset}"
        chunk_end = offset + 12 + length
        if chunk_end > total_len:
            return (
                False,
                f"truncated PNG chunk body/CRC at offset={offset} "
                f"(need={12 + length}, remaining={total_len - offset})",
            )

        chunk_type = raw_bytes[offset + 4 : offset + 8]
        if not all((65 <= b <= 90) or (97 <= b <= 122) for b in chunk_type):
            return False, f"invalid PNG chunk type={chunk_type!r} at offset={offset}"

        chunk_data = raw_bytes[offset + 8 : offset + 8 + length]
        stored_crc = struct.unpack_from(">I", raw_bytes, offset + 8 + length)[0]
        calc_crc = zlib.crc32(chunk_data, zlib.crc32(chunk_type)) & 0xFFFFFFFF
        if calc_crc != stored_crc:
            return (
                False,
                f"CRC32 mismatch in chunk {chunk_type.decode('ascii')} at offset={offset} "
                f"(expected=0x{calc_crc:08x}, stored=0x{stored_crc:08x})",
            )

        if chunk_index == 0:
            if chunk_type != b"IHDR" or length != 13:
                return False, f"first PNG chunk must be 13-byte IHDR (got {chunk_type!r} len={length})"
            seen_ihdr = True
        elif chunk_type == b"IHDR":
            return False, "duplicate IHDR chunk"
        elif chunk_type == b"eXIf":
            return False, "eXIf metadata chunk present"
        elif chunk_type == b"IDAT":
            seen_idat = True

        offset = chunk_end
        chunk_index += 1

        if chunk_type == b"IEND":
            if length != 0:
                return False, f"IEND chunk must have 0 data bytes (got {length})"
            if offset != total_len:
                return False, f"trailing {total_len - offset} byte(s) after IEND chunk"
            seen_iend = True
            break

    if not seen_ihdr:
        return False, "missing IHDR chunk"
    if not seen_idat:
        return False, "missing IDAT chunk"
    if not seen_iend:
        return False, "missing terminal IEND chunk"
    if offset != total_len:
        return False, f"unexpected trailing bytes (offset={offset} != len={total_len})"
    return True, ""


def _should_keep_tiny_original_png(
    raw_bytes: bytes,
    processed: PreprocessedVisionImage,
) -> bool:
    """Keep compact static non-EXIF PNG originals when JPEG re-encoding would only inflate bytes."""
    if processed.is_animated or processed.degraded_text:
        return False
    if processed.original_mime != "image/png" or processed.mime == "image/png":
        return False
    if processed.original_bytes > DEFAULT_VISION_MAX_BYTES:
        return False
    if processed.processed_bytes < processed.original_bytes:
        return False
    if len(raw_bytes) < 24 or raw_bytes[:8] != b"\x89PNG\r\n\x1a\n" or raw_bytes[12:16] != b"IHDR":
        return False
    orig_w, orig_h = struct.unpack(">II", raw_bytes[16:24])
    if not (0 < orig_w <= DEFAULT_VISION_MAX_SIDE and 0 < orig_h <= DEFAULT_VISION_MAX_SIDE):
        return False
    chunks_ok, chunk_err = _validate_png_chunks_strict(raw_bytes)
    if not chunks_ok:
        logger.warning(
            "Rejected tiny original PNG pass-through after strict PNG chunk verify failed: %s",
            chunk_err,
        )
        return False
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.format != "PNG":
                logger.warning(
                    "Rejected tiny original PNG pass-through: unexpected Pillow format=%r",
                    img.format,
                )
                return False
            img.verify()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Rejected tiny original PNG pass-through after PNG verify() failed: %s",
            exc,
        )
        return False
    return True


def _estimate_ephemeral_image_tokens(data_uri: str) -> int:
    """Estimate vision token cost for an ephemeral TV frame data URI without mutating it."""
    default_tokens = 256
    cleaned = str(data_uri or "").strip()
    if not cleaned:
        return 0
    if cleaned.startswith("data:") and ";base64," in cleaned:
        b64_payload = cleaned.split(";base64,", 1)[1].strip()
        try:
            raw = base64.b64decode(b64_payload, validate=False)
            if raw:
                from PIL import Image

                with Image.open(io.BytesIO(raw)) as img:
                    w, h = img.size
                if w > 0 and h > 0:
                    tiles_64 = math.ceil(w / 64) * math.ceil(h / 64)
                    return max(128, min(512, int(128 + round(tiles_64 * 0.68))))
        except Exception:  # noqa: BLE001
            return default_tokens
    return default_tokens


_WIRE_TURN_SEPARATOR = "\n---\n"
_MERGEABLE_WIRE_ROLES = frozenset({"user", "assistant"})


def _merge_wire_content_for_estimate(
    prev_content: str | list[dict[str, Any]],
    curr_content: str | list[dict[str, Any]],
) -> str | list[dict[str, Any]]:
    """Mirror `llm.client._merge_wire_content` so token estimates include wire turn separators."""
    if isinstance(prev_content, str) and isinstance(curr_content, str):
        if not prev_content:
            return curr_content
        if not curr_content:
            return prev_content
        return f"{prev_content}{_WIRE_TURN_SEPARATOR}{curr_content}"

    prev_parts = (
        ([{"type": "text", "text": prev_content}] if prev_content else [])
        if isinstance(prev_content, str)
        else list(prev_content)
    )
    curr_parts = (
        ([{"type": "text", "text": curr_content}] if curr_content else [])
        if isinstance(curr_content, str)
        else list(curr_content)
    )
    if not prev_parts:
        return curr_parts
    if not curr_parts:
        return prev_parts
    return prev_parts + [{"type": "text", "text": _WIRE_TURN_SEPARATOR}] + curr_parts


def _measure_messages_text_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate text tokens across chat messages after wire-equivalent adjacent same-role merging."""
    merged: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        raw_role = str(m.get("role") or "user")
        role = "assistant" if raw_role == "model" else raw_role
        raw_content = m.get("content")
        if raw_content is None and isinstance(m.get("parts"), list):
            raw_content = m.get("parts")

        if isinstance(raw_content, list):
            parts: list[dict[str, Any]] = []
            for part in raw_content:
                if not isinstance(part, dict):
                    parts.append({"type": "text", "text": str(part)})
                    continue
                ptype = part.get("type")
                if ptype in ("text", "input_text", "output_text"):
                    parts.append({"type": "text", "text": str(part.get("text") or "")})
                elif ptype is None and "text" in part:
                    parts.append({"type": "text", "text": str(part.get("text") or "")})
                else:
                    parts.append(part)
            norm_content: str | list[dict[str, Any]] = parts
        else:
            norm_content = "" if raw_content is None else str(raw_content)

        if merged and merged[-1]["role"] == role and role in _MERGEABLE_WIRE_ROLES:
            merged[-1]["content"] = _merge_wire_content_for_estimate(
                merged[-1]["content"],
                norm_content,
            )
        else:
            merged.append({"role": role, "content": norm_content})

    chunks: list[str] = []
    for m in merged:
        content = m["content"]
        if isinstance(content, str):
            if content:
                chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    txt = str(part.get("text") or "")
                    if txt:
                        chunks.append(txt)
    if not chunks:
        return 0
    return estimate_tokens("\n".join(chunks))


def _iter_msg_metadata_dicts(
    msg: dict[str, Any],
    *,
    authoritative_db: bool = False,
) -> list[dict[str, Any]]:
    """Collect parsed metadata dicts from a message or authoritative DB row."""
    raw_sources: tuple[Any, ...] = (
        (msg.get("metadata_json"),)
        if (authoritative_db and "metadata_json" in msg)
        else (msg.get("metadata_json"), msg.get("metadata"))
    )
    dicts: list[dict[str, Any]] = []
    for raw in raw_sources:
        if raw is None:
            continue
        meta = _parse_message_metadata(raw)
        if meta:
            dicts.append(meta)
    return dicts


def _extract_msg_world_ids(
    msg: dict[str, Any],
    *,
    authoritative_db: bool = False,
) -> list[str]:
    """Extract non-empty `world_id` strings from a message's `metadata` / `metadata_json`."""
    found: list[str] = []
    for meta in _iter_msg_metadata_dicts(msg, authoritative_db=authoritative_db):
        raw_wid = meta.get("world_id")
        if raw_wid is not None and not isinstance(raw_wid, bool):
            wid = str(raw_wid).strip()
            if wid and wid not in found:
                found.append(wid)
    return found


def _extract_msg_world_created_ats(
    msg: dict[str, Any],
    *,
    authoritative_db: bool = False,
) -> list[str]:
    """Extract non-empty `world_created_at` strings from a message's `metadata` / `metadata_json`."""
    found: list[str] = []
    for meta in _iter_msg_metadata_dicts(msg, authoritative_db=authoritative_db):
        raw_created = meta.get("world_created_at")
        if raw_created is not None and not isinstance(raw_created, bool):
            created = str(raw_created).strip()
            if created and created not in found:
                found.append(created)
    return found


def _extract_msg_directed_scene_ids(
    msg: dict[str, Any],
    *,
    authoritative_db: bool = False,
) -> tuple[list[str], bool]:
    """Return `(candidate_scene_ids, is_scene_scoped)` from metadata or `phone:peer:{scene_id}` room_key."""
    found: list[str] = []
    for meta in _iter_msg_metadata_dicts(msg, authoritative_db=authoritative_db):
        raw_sid = meta.get("directed_scene_id")
        if raw_sid is not None and not isinstance(raw_sid, bool):
            sid = str(raw_sid).strip()
            if sid and sid not in found:
                found.append(sid)

    raw_rk = str(msg.get("room_key") or "").strip()
    is_peer_key = raw_rk.startswith("phone:peer:")
    if is_peer_key:
        peer_sid = raw_rk[len("phone:peer:") :].strip()
        if peer_sid and peer_sid not in found:
            found.append(peer_sid)
    return found, (bool(found) or is_peer_key)


def _extract_msg_authoritative_room_id(msg: dict[str, Any]) -> str:
    """Return non-empty `room_id` FK only (NEVER parses mutable `room_key` slugs)."""
    raw_rid = msg.get("room_id")
    if raw_rid is None or isinstance(raw_rid, bool):
        return ""
    return str(raw_rid).strip()


async def _load_world_created_at(db: Database, world_id: str) -> str | None:
    """Load `worlds.created_at` for `world_id` (returns None if world is absent or table unavailable)."""
    wid = str(world_id or "").strip()
    if not wid:
        return None
    try:
        row = await db.fetchone(
            "SELECT created_at FROM worlds WHERE id = ?",
            (wid,),
        )
    except sqlite3.OperationalError:
        return None
    if row is None:
        return None
    val = str(row["created_at"] or "").strip()
    return val or None


async def _load_room_world_map(
    db: Database,
    room_ids: Sequence[str] | set[str],
) -> dict[str, str]:
    """Batch-resolve authoritative `room_id -> world_id` via `rooms JOIN town_places`."""
    sorted_rids = sorted({str(r).strip() for r in room_ids if r and str(r).strip()})
    if not sorted_rids:
        return {}
    ph = ",".join("?" for _ in sorted_rids)
    try:
        r_rows = await db.fetchall(
            f"""
            SELECT r.id AS room_id, tp.world_id AS world_id
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE r.id IN ({ph})
            """,
            tuple(sorted_rids),
        )
    except sqlite3.OperationalError:
        try:
            r_rows = await db.fetchall(
                f"SELECT id AS room_id, world_id FROM rooms WHERE id IN ({ph})",
                tuple(sorted_rids),
            )
        except sqlite3.OperationalError:
            r_rows = []
    room_world_map: dict[str, str] = {}
    for rrow in r_rows:
        rid = str(rrow["room_id"] or "").strip()
        wid = str(rrow["world_id"] or "").strip()
        if rid and wid:
            room_world_map[rid] = wid
    return room_world_map


async def _load_directed_scene_world_map(
    db: Database,
    scene_ids: Sequence[str] | set[str],
) -> dict[str, str]:
    """Batch-resolve `scene_id -> world_id` via `directed_scenes`."""
    sorted_sids = sorted({str(s).strip() for s in scene_ids if s and str(s).strip()})
    if not sorted_sids:
        return {}
    ph = ",".join("?" for _ in sorted_sids)
    try:
        s_rows = await db.fetchall(
            f"SELECT scene_id, world_id FROM directed_scenes WHERE scene_id IN ({ph})",
            tuple(sorted_sids),
        )
    except sqlite3.OperationalError:
        s_rows = []
    scene_world_map: dict[str, str] = {}
    for srow in s_rows:
        sid = str(srow["scene_id"] or "").strip()
        wid = str(srow["world_id"] or "").strip()
        if sid and wid:
            scene_world_map[sid] = wid
    return scene_world_map


def _is_shared_phone_room_key(room_key: Any) -> bool:
    """Return True iff `room_key` is a shared phone DM (`phone:dm:<id>`) or group (`phone:group`)."""
    rk = str(room_key or "").strip()
    if rk == "phone:group":
        return True
    if rk.startswith("phone:dm:"):
        return bool(rk[len("phone:dm:") :].strip())
    return False


def is_ordinary_shared_phone_message(
    msg: dict[str, Any] | None = None,
    *,
    channel: Any = None,
    room_key: Any = None,
    metadata: Any = None,
    authoritative_db: bool = False,
) -> bool:
    """Return True iff the message is an ordinary shared phone DM/group message.

    Ordinary shared phone messages (`phone:dm:*` or `phone:group`, NOT `phone:peer:*`,
    NOT `in_person`/`backstage`) carry NO non-empty `world_id` and NO non-empty
    `directed_scene_id` in metadata. Their incidental `room_id` (e.g. character location
    when sending a proactive DM) MUST NOT confer world ownership.
    """
    if isinstance(msg, dict):
        raw_ch = msg.get("channel") if channel is None else channel
        raw_rk = msg.get("room_key") if room_key is None else room_key
        ch = str(raw_ch or "").strip()
        rk = str(raw_rk or "").strip()
        target_msg = msg
    else:
        ch = str(channel or "").strip()
        rk = str(room_key or "").strip()
        target_msg = {"metadata_json": metadata} if authoritative_db else {"metadata": metadata}

    if ch in ("in_person", "backstage"):
        return False
    if not _is_shared_phone_room_key(rk):
        return False
    if _extract_msg_world_ids(target_msg, authoritative_db=authoritative_db):
        return False
    _scene_ids, is_scene_scoped = _extract_msg_directed_scene_ids(
        target_msg,
        authoritative_db=authoritative_db,
    )
    if is_scene_scoped:
        return False
    return True


async def resolve_active_world_context(db: Any) -> tuple[str, str | None]:
    """Resolve current `(active_world_id, active_world_created_at)` safely."""
    if db is None:
        return "", None
    try:
        active_world_id = str(await get_active_world_id(db) or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed resolving active_world_id for world ownership check: err_type=%s",
            type(exc).__name__,
        )
        return "", None
    if not active_world_id:
        return "", None
    active_world_created_at = await _load_world_created_at(db, active_world_id)
    return active_world_id, active_world_created_at


def _check_msg_world_ownership(
    msg: dict[str, Any],
    *,
    target_world_id: str,
    target_world_created_at: str | None,
    room_world_map: dict[str, str],
    scene_world_map: dict[str, str],
    authoritative_db: bool = False,
) -> tuple[bool, str]:
    """Fail-closed world provenance check shared across history, unread peer dynamics, reply targets, and secondary contexts.

    Rules:
    1. If `metadata.world_id` is declared, strictly require `== target_world_id`.
    2. If `metadata.world_created_at` is declared and `target_world_created_at` is known,
       strictly require equality (blocks stale records after world delete + same-ID recreation).
    3. If `metadata.directed_scene_id` or `phone:peer:{scene_id}` is declared, check
       `directed_scenes.world_id`: reject cross-world; fail-closed reject deleted/orphan scenes
       when no matching `metadata.world_id` proves provenance.
    4. Shared phone channels (`phone:dm:*` / `phone:group`, not `in_person`/`backstage`):
       world provenance comes solely from Rules 1–3 (`metadata.world_id`, `metadata.world_created_at`,
       `metadata.directed_scene_id`). Incidental `room_id` (e.g. proactive DM sender location)
       NEVER infers or denies world ownership, so ordinary shared phone messages pass across worlds.
    5. For world-scoped room/backstage messages (`channel in ("in_person", "backstage")`,
       `room_key.startswith(("room:", "backstage:"))`, or non-empty `room_id` outside shared phone):
       - When `room_id` is non-empty, check `rooms -> town_places.world_id` (reject cross-world
         or deleted/unknown room without matching `metadata.world_id`).
       - When `room_id` is empty/NULL without matching `metadata.world_id`, NEVER parse mutable
         `room_key` slugs (`room:*` / `backstage:*`) against `rooms`; fail-closed reject
         (`orphan_null_room_id`).
    """
    target = str(target_world_id or "").strip()
    if not target:
        return True, ""
    target_created_at = str(target_world_created_at or "").strip()

    meta_world_ids = _extract_msg_world_ids(msg, authoritative_db=authoritative_db)
    for mwid in meta_world_ids:
        if mwid != target:
            return False, f"metadata.world_id={mwid!r}!=active_world_id={target!r}"

    if target_created_at:
        meta_created_ats = _extract_msg_world_created_ats(
            msg,
            authoritative_db=authoritative_db,
        )
        for m_created in meta_created_ats:
            if m_created != target_created_at:
                return (
                    False,
                    f"metadata.world_created_at={m_created!r}"
                    f"!=active_world_created_at={target_created_at!r}",
                )

    has_matching_meta_world = bool(meta_world_ids)

    scene_ids, is_scene_scoped = _extract_msg_directed_scene_ids(
        msg,
        authoritative_db=authoritative_db,
    )
    if is_scene_scoped:
        matched_target_scene = False
        for sid in scene_ids:
            scene_wid = scene_world_map.get(sid)
            if scene_wid is not None:
                if scene_wid != target:
                    return (
                        False,
                        f"directed_scene:{sid}.world_id={scene_wid!r}"
                        f"!=active_world_id={target!r}",
                    )
                matched_target_scene = True
        if not matched_target_scene and not has_matching_meta_world:
            sid_label = scene_ids[0] if scene_ids else str(msg.get("room_key") or "")
            return False, f"orphan directed_scene:{sid_label} without metadata.world_id"

    ch = str(msg.get("channel") or "").strip()
    rk = str(msg.get("room_key") or "").strip()

    # Shared phone channels (phone:dm:* / phone:group): NEVER infer world ownership from incidental room_id.
    # Ordinary shared phone messages pass here directly; tagged/directed reports were already validated above.
    if _is_shared_phone_room_key(rk) and ch not in ("in_person", "backstage"):
        return True, ""

    rid = _extract_msg_authoritative_room_id(msg)
    has_room_id_key = authoritative_db or ("room_id" in msg)
    is_backstage = (ch == "backstage") or rk.startswith("backstage:")
    is_room_key = rk.startswith("room:")

    if rid:
        room_wid = room_world_map.get(rid)
        if room_wid is not None:
            if room_wid != target:
                return False, f"room:{rid}.world_id={room_wid!r}!=active_world_id={target!r}"
        elif not has_matching_meta_world:
            return (
                False,
                f"orphan room message (room_key={msg.get('room_key')!r}, "
                f"room_id={msg.get('room_id')!r}) without metadata.world_id",
            )
    else:
        is_null_room_world_scoped = bool(
            is_backstage
            or is_room_key
            or (ch == "in_person" and has_room_id_key)
        )
        if is_null_room_world_scoped and not has_matching_meta_world:
            return (
                False,
                f"orphan_null_room_id: orphan room message "
                f"(channel={ch!r}, room_key={msg.get('room_key')!r}, "
                f"room_id={msg.get('room_id')!r}) without metadata.world_id",
            )

    return True, ""


check_msg_world_ownership = _check_msg_world_ownership
load_room_world_map = _load_room_world_map
load_directed_scene_world_map = _load_directed_scene_world_map
extract_msg_authoritative_room_id = _extract_msg_authoritative_room_id
extract_msg_directed_scene_ids = _extract_msg_directed_scene_ids


async def filter_messages_by_active_world(
    db: Any,
    messages: list[dict[str, Any]],
    *,
    active_world_id: str | None = None,
    active_world_created_at: str | None = None,
    context_label: str = "secondary_context",
) -> list[dict[str, Any]]:
    """Filter a list of message dicts against the current active world `(world_id, created_at)`."""
    if not messages or db is None:
        return list(messages)
    resolved_wid = str(active_world_id or "").strip()
    resolved_wca = (
        str(active_world_created_at).strip()
        if isinstance(active_world_created_at, str) and active_world_created_at.strip()
        else None
    )
    if not resolved_wid:
        resolved_wid, resolved_wca = await resolve_active_world_context(db)
    elif resolved_wca is None:
        resolved_wca = await _load_world_created_at(db, resolved_wid)
    if not resolved_wid:
        return list(messages)
    kept, _ = await _filter_caller_history_by_world(
        db,
        list(messages),
        target_world_id=resolved_wid,
        character_id=context_label,
        target_world_created_at=resolved_wca,
    )
    return kept


async def _filter_caller_history_by_world(
    db: Database,
    messages: list[dict[str, Any]],
    *,
    target_world_id: str,
    character_id: str,
    target_world_created_at: str | None = None,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Filter cross-world and fail-closed orphan room/backstage/scene messages out of caller-supplied history.

    Never resolves mutable `room_key` slugs (`room:*` / `backstage:*`) to resurrect `room_id IS NULL`
    orphan messages after room deletion + same-ID recreation in another world.
    """
    target = str(target_world_id or "").strip()
    if not messages or not target:
        return list(messages), set()

    resolved_world_created_at = (
        str(target_world_created_at).strip()
        if isinstance(target_world_created_at, str) and target_world_created_at.strip()
        else await _load_world_created_at(db, target)
    )

    # Batch-load authoritative DB rows for any message IDs that exist in timeline_messages
    # so stale caller snapshots cannot spoof room_id or strip NULL room_id / metadata_json.
    candidate_msg_ids: set[int] = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        raw_mid = msg.get("id")
        if raw_mid is not None and not isinstance(raw_mid, bool):
            try:
                mid_int = int(raw_mid)
            except (TypeError, ValueError):
                continue
            if mid_int > 0:
                candidate_msg_ids.add(mid_int)

    db_rows_by_id: dict[int, dict[str, Any]] = {}
    if candidate_msg_ids:
        sorted_mids = sorted(candidate_msg_ids)
        ph = ",".join("?" for _ in sorted_mids)
        try:
            db_rows = await db.fetchall(
                f"""
                SELECT id, channel, room_id, room_key, metadata_json
                FROM timeline_messages
                WHERE id IN ({ph})
                """,
                tuple(sorted_mids),
            )
            for row in db_rows:
                db_rows_by_id[int(row["id"])] = {
                    "id": int(row["id"]),
                    "channel": row["channel"],
                    "room_id": row["room_id"],
                    "room_key": row["room_key"],
                    "metadata_json": row["metadata_json"],
                }
        except sqlite3.OperationalError:
            db_rows_by_id = {}

    all_room_ids: set[str] = set()
    all_scene_ids: set[str] = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if not (
            _is_shared_phone_room_key(msg.get("room_key"))
            and str(msg.get("channel") or "").strip() not in ("in_person", "backstage")
        ):
            rid = _extract_msg_authoritative_room_id(msg)
            if rid:
                all_room_ids.add(rid)
        sids, _ = _extract_msg_directed_scene_ids(msg, authoritative_db=False)
        all_scene_ids.update(sids)
    for db_row in db_rows_by_id.values():
        if not (
            _is_shared_phone_room_key(db_row.get("room_key"))
            and str(db_row.get("channel") or "").strip() not in ("in_person", "backstage")
        ):
            rid = _extract_msg_authoritative_room_id(db_row)
            if rid:
                all_room_ids.add(rid)
        sids, _ = _extract_msg_directed_scene_ids(db_row, authoritative_db=True)
        all_scene_ids.update(sids)

    room_world_map = await _load_room_world_map(db, all_room_ids)
    scene_world_map = await _load_directed_scene_world_map(db, all_scene_ids)

    kept: list[dict[str, Any]] = []
    dropped_ids: set[int] = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue

        drop_reason = ""
        db_row_dict: dict[str, Any] | None = None
        raw_mid = msg.get("id")
        if raw_mid is not None and not isinstance(raw_mid, bool):
            try:
                db_row_dict = db_rows_by_id.get(int(raw_mid))
            except (TypeError, ValueError):
                db_row_dict = None

        if db_row_dict is not None:
            ok_db, reason_db = _check_msg_world_ownership(
                db_row_dict,
                target_world_id=target,
                target_world_created_at=resolved_world_created_at,
                room_world_map=room_world_map,
                scene_world_map=scene_world_map,
                authoritative_db=True,
            )
            if not ok_db:
                drop_reason = f"db_authoritative:{reason_db}"
            else:
                # Also reject if caller explicitly attached conflicting cross-world metadata.
                for mwid in _extract_msg_world_ids(msg, authoritative_db=False):
                    if mwid != target:
                        drop_reason = f"metadata.world_id={mwid!r}!=active_world_id={target!r}"
                        break
                if not drop_reason and resolved_world_created_at:
                    for m_created in _extract_msg_world_created_ats(msg, authoritative_db=False):
                        if m_created != resolved_world_created_at:
                            drop_reason = (
                                f"metadata.world_created_at={m_created!r}"
                                f"!=active_world_created_at={resolved_world_created_at!r}"
                            )
                            break
        else:
            ok_msg, reason_msg = _check_msg_world_ownership(
                msg,
                target_world_id=target,
                target_world_created_at=resolved_world_created_at,
                room_world_map=room_world_map,
                scene_world_map=scene_world_map,
                authoritative_db=False,
            )
            if not ok_msg:
                drop_reason = reason_msg

        if drop_reason:
            logger.info(
                "Excluded cross-world/orphan caller-supplied history message id=%r seq=%r "
                "for character_id=%s (%s)",
                msg.get("id"),
                msg.get("seq"),
                character_id,
                drop_reason,
            )
            if msg.get("id") is not None and not isinstance(msg.get("id"), bool):
                try:
                    dropped_ids.add(int(msg["id"]))
                except (TypeError, ValueError):
                    pass
            continue

        kept.append(msg)

    return kept, dropped_ids


async def _sanitize_history_reply_targets(
    db: Database,
    hist_rows: list[dict[str, Any]],
    *,
    character_id: str,
    target_world_id: str,
    target_world_created_at: str | None,
    hidden_reply_ids: set[int],
    effective_room_key: str = "",
    unread_group_floor: int | None = None,
    unread_group_floor_loaded: bool = False,
) -> tuple[list[dict[str, Any]], int | None, bool]:
    """Authoritatively validate every surviving `reply_to` target against `timeline_messages`.

    Enforces existence, non-recall, character visibility, same-room boundary, unread sleep-group
    floor, and strict active-world provenance (including fail-closed rejection on orphan rooms,
    deleted directed scenes without `metadata.world_id`, and `world_created_at` mismatch).
    Any failed `reply_to` is added to `hidden_reply_ids` (for target-level failures) and stripped
    to `None` on a shallow copy of the message so neither excerpt nor `[含图片]` can leak.
    """
    if not hist_rows:
        return hist_rows, unread_group_floor, unread_group_floor_loaded

    check_ids: set[int] = set()
    row_reply_ids: dict[int, int | None] = {}
    pre_strip_reasons: dict[int, str] = {}

    for idx, m in enumerate(hist_rows):
        if not isinstance(m, dict):
            continue
        rt = m.get("reply_to")
        if not isinstance(rt, dict) or rt.get("recalled"):
            continue
        raw_rid = rt.get("id")
        if raw_rid is None:
            raw_rid = m.get("reply_to_message_id")
        if raw_rid is None or isinstance(raw_rid, bool):
            pre_strip_reasons[idx] = "reply_to missing authoritative integer id"
            continue
        try:
            rid = int(raw_rid)
        except (TypeError, ValueError):
            pre_strip_reasons[idx] = f"reply_to invalid id={raw_rid!r}"
            continue
        if rid <= 0:
            pre_strip_reasons[idx] = f"reply_to non-positive id={rid}"
            continue
        row_reply_ids[idx] = rid
        if rid in hidden_reply_ids:
            pre_strip_reasons[idx] = f"reply_to id={rid} already blocked in hidden_reply_ids"
            continue
        check_ids.add(rid)

    if not check_ids and not pre_strip_reasons:
        return hist_rows, unread_group_floor, unread_group_floor_loaded

    rt_by_id: dict[int, dict[str, Any]] = {}
    if check_ids:
        sorted_ids = sorted(check_ids)
        placeholders = ",".join("?" for _ in sorted_ids)
        try:
            rt_rows = await db.fetchall(
                f"""
                SELECT id, seq, channel, room_id, room_key, metadata_json,
                       recalled_at, visible_char_ids_json
                FROM timeline_messages
                WHERE id IN ({placeholders})
                """,
                tuple(sorted_ids),
            )
        except sqlite3.OperationalError as exc:
            logger.warning(
                "Failed loading reply_to targets from timeline_messages (fail-closed) "
                "for character_id=%s: %s",
                character_id,
                exc,
            )
            rt_rows = []
        for rrow in rt_rows:
            rt_by_id[int(rrow["id"])] = {
                "id": int(rrow["id"]),
                "seq": rrow["seq"],
                "channel": rrow["channel"],
                "room_id": rrow["room_id"],
                "room_key": rrow["room_key"],
                "metadata_json": rrow["metadata_json"],
                "recalled_at": rrow["recalled_at"],
                "visible_char_ids_json": rrow["visible_char_ids_json"],
            }

    if (
        not unread_group_floor_loaded
        and effective_room_key != "phone:group"
        and any(str(r.get("room_key") or "").strip() == "phone:group" for r in rt_by_id.values())
    ):
        unread_group_floor = await get_unread_sleep_group_floor_seq(db, character_id)
        unread_group_floor_loaded = True

    all_room_ids: set[str] = set()
    all_scene_ids: set[str] = set()
    for rrow in rt_by_id.values():
        if not (
            _is_shared_phone_room_key(rrow.get("room_key"))
            and str(rrow.get("channel") or "").strip() not in ("in_person", "backstage")
        ):
            rid_str = _extract_msg_authoritative_room_id(rrow)
            if rid_str:
                all_room_ids.add(rid_str)
        sids, _ = _extract_msg_directed_scene_ids(rrow, authoritative_db=True)
        all_scene_ids.update(sids)

    room_world_map = await _load_room_world_map(db, all_room_ids)
    scene_world_map = await _load_directed_scene_world_map(db, all_scene_ids)

    target_fail_reason: dict[int, str] = {}
    for rid in check_ids:
        rrow = rt_by_id.get(rid)
        if rrow is None:
            target_fail_reason[rid] = f"reply_to target id={rid} not found in timeline_messages"
            hidden_reply_ids.add(rid)
            continue
        if rrow["recalled_at"] is not None:
            target_fail_reason[rid] = f"reply_to target id={rid} is recalled"
            hidden_reply_ids.add(rid)
            continue
        try:
            rt_vis = json.loads(rrow["visible_char_ids_json"] or "[]")
        except (TypeError, ValueError):
            rt_vis = []
        if not isinstance(rt_vis, list) or character_id not in rt_vis:
            target_fail_reason[rid] = (
                f"reply_to target id={rid} not visible to character_id={character_id}"
            )
            hidden_reply_ids.add(rid)
            continue
        if (
            unread_group_floor is not None
            and str(rrow.get("room_key") or "").strip() == "phone:group"
            and rrow.get("seq") is not None
            and int(rrow["seq"]) > unread_group_floor
        ):
            target_fail_reason[rid] = (
                f"reply_to target id={rid} (seq={rrow['seq']}) exceeds unread_group_floor={unread_group_floor}"
            )
            hidden_reply_ids.add(rid)
            continue

        ok_world, world_reason = _check_msg_world_ownership(
            rrow,
            target_world_id=target_world_id,
            target_world_created_at=target_world_created_at,
            room_world_map=room_world_map,
            scene_world_map=scene_world_map,
            authoritative_db=True,
        )
        if not ok_world:
            target_fail_reason[rid] = f"cross-world/orphan reply_to target id={rid} ({world_reason})"
            hidden_reply_ids.add(rid)

    sanitized_rows: list[dict[str, Any]] = []
    for idx, m in enumerate(hist_rows):
        if not isinstance(m, dict):
            sanitized_rows.append(m)
            continue

        strip_reason = pre_strip_reasons.get(idx, "")
        rid = row_reply_ids.get(idx)
        if not strip_reason and rid is not None:
            if rid in target_fail_reason:
                strip_reason = target_fail_reason[rid]
            else:
                rrow = rt_by_id.get(rid)
                msg_rk = str(m.get("room_key") or "").strip()
                target_rk = str(rrow.get("room_key") or "").strip() if rrow is not None else ""
                if msg_rk and target_rk and msg_rk != target_rk:
                    strip_reason = (
                        f"cross-room reply_to id={rid} (target_room={target_rk!r}!=msg_room={msg_rk!r})"
                    )

        if strip_reason:
            logger.info(
                "Stripped blocked/cross-world reply_to on message id=%r seq=%r reply_to_id=%r "
                "for character_id=%s active_world_id=%s (%s)",
                m.get("id"),
                m.get("seq"),
                rid,
                character_id,
                target_world_id,
                strip_reason,
            )
            cleaned_msg = dict(m)
            cleaned_msg["reply_to"] = None
            sanitized_rows.append(cleaned_msg)
        else:
            sanitized_rows.append(m)

    return sanitized_rows, unread_group_floor, unread_group_floor_loaded


def _rebuild_history_summary_from_messages(
    messages: list[dict[str, Any]],
    image_part_meta: dict[int, dict[str, Any]],
) -> str:
    """Rebuild manifest history summary text deterministically from the live `messages` list."""
    lines: list[str] = []
    for m in messages:
        role = str(m.get("role") or "user")
        content = m.get("content")
        if isinstance(content, str):
            lines.append(f"{role}: {content}")
        elif isinstance(content, list):
            text_parts: list[str] = []
            img_tags: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    txt = str(part.get("text") or "")
                    if txt:
                        text_parts.append(txt)
                elif ptype == "image_url":
                    meta = image_part_meta.get(id(part), {})
                    if meta.get("source") == "ephemeral":
                        img_tags.append("[电视画面]")
                    else:
                        att_id = meta.get("att_id") or "unknown"
                        img_tags.append(f"[图片:{att_id}]")
            joined_text = "\n".join(text_parts)
            if img_tags:
                lines.append(f"{role}: {joined_text} {' '.join(img_tags)}".strip())
            else:
                lines.append(f"{role}: {joined_text}")
    return "\n".join(lines)


_STAGE4_DYNAMIC_TRIM_ORDER: tuple[str, ...] = (
    "window_bridge_summary",
    "relevant_memories",
    "memory_briefing",
    "wb_dynamic",
    "current_state_peer",
)
_STAGE4_PROTECTED_DYNAMIC_KEYS: frozenset[str] = frozenset(
    {
        "live_state",
        "fallback_phone_casual",
        "fallback_voice_directive",
    }
)


def _rebuild_system_prompt(
    static_text: str,
    dynamic_block_entries: list[dict[str, Any]],
) -> str:
    """Reassemble `system_prompt` from byte-stable `static_text` and surviving `dynamic_block_entries`."""
    dynamic_text = "\n\n".join(
        str(entry["text"])
        for entry in dynamic_block_entries
        if isinstance(entry, dict) and str(entry.get("text") or "")
    )
    if static_text and dynamic_text:
        return f"{static_text}\n\n{dynamic_text}"
    return static_text or dynamic_text


def _infer_dynamic_entries_from_system_prompt(
    system_prompt: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Fallback parser when enforcing budget on a `ComposedPrompt` built without `_budget_state`."""
    static_text, live_blocks = split_system_like_aether_8320(system_prompt)
    entries: list[dict[str, Any]] = []
    for blk in live_blocks:
        stripped = blk.lstrip()
        lower = stripped.lower()
        if "<recent_bridge>" in blk:
            entries.append({"key": "window_bridge_summary", "slot_key": None, "text": blk})
        elif lower.startswith("<relevant_memories>"):
            entries.append({"key": "relevant_memories", "slot_key": "relevant_memories", "text": blk})
        elif lower.startswith("<memory_briefing>"):
            entries.append({"key": "memory_briefing", "slot_key": "memory_briefing", "text": blk})
        elif lower.startswith("<current_state>"):
            entries.append({"key": "current_state_peer", "slot_key": "current_state_peer", "text": blk})
        elif lower.startswith("<live_state>"):
            entries.append({"key": "live_state", "slot_key": "live_state", "text": blk})
        elif lower.startswith("<system_note>"):
            if PHONE_CASUAL_MODE_DIRECTIVE in blk:
                entries.append({"key": "fallback_phone_casual", "slot_key": None, "text": blk})
            elif "语音提示：" in blk or "语音指令：" in blk:
                entries.append({"key": "fallback_voice_directive", "slot_key": None, "text": blk})
            else:
                entries.append({"key": "wb_dynamic", "slot_key": "wb_dynamic", "text": blk})
        else:
            entries.append({"key": "live_state", "slot_key": None, "text": blk})
    return static_text, entries


def _recompute_vision_stats_from_messages(
    messages: list[dict[str, Any]],
    image_part_meta: dict[int, dict[str, Any]],
    vision_stats: dict[str, Any],
) -> int:
    """Recompute live vision telemetry strictly from surviving `image_url` parts in `messages`."""
    attached_history = 0
    animated_grid_count = 0
    compressed_image_count = 0
    total_processed_image_bytes = 0
    history_vision_tokens = 0
    ephemeral_tv_images = 0
    ephemeral_vision_tokens = 0

    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            meta = image_part_meta.get(id(part))
            if meta is None:
                url = str((part.get("image_url") or {}).get("url") or "")
                est_tok = _estimate_ephemeral_image_tokens(url) if url else 256
                attached_history += 1
                history_vision_tokens += est_tok
                continue
            est_tok = max(0, int(meta.get("estimated_tokens", 256)))
            if meta.get("source") == "ephemeral":
                ephemeral_tv_images += 1
                ephemeral_vision_tokens += est_tok
            else:
                attached_history += 1
                history_vision_tokens += est_tok
                total_processed_image_bytes += max(0, int(meta.get("processed_bytes", 0)))
                if meta.get("is_animated"):
                    animated_grid_count += 1
                if meta.get("is_compressed"):
                    compressed_image_count += 1

    total_vision_tokens = history_vision_tokens + ephemeral_vision_tokens
    vision_stats["attached_image_count"] = attached_history
    vision_stats["animated_grid_count"] = animated_grid_count
    vision_stats["compressed_image_count"] = compressed_image_count
    vision_stats["total_processed_image_bytes"] = total_processed_image_bytes
    vision_stats["vision_estimated_tokens"] = total_vision_tokens
    if (
        ephemeral_tv_images > 0
        or "ephemeral_tv_images" in vision_stats
        or "ephemeral_vision_tokens" in vision_stats
    ):
        vision_stats["ephemeral_tv_images"] = ephemeral_tv_images
        vision_stats["ephemeral_vision_tokens"] = ephemeral_vision_tokens
    return total_vision_tokens


def _degrade_image_part_in_message(
    msg: dict[str, Any],
    part_idx: int,
    placeholder: str,
    *,
    annotation_part_id: int | None = None,
    annotation_text: str = "",
    ephemeral_cue_part_id: int | None = None,
    image_part_meta: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Replace `msg['content'][part_idx]` (`image_url`) with text placeholder & strip its bound annotation."""
    content = msg.get("content")
    if not isinstance(content, list) or not (0 <= part_idx < len(content)):
        return msg

    meta_map = image_part_meta or {}
    strip_part_ids: set[int] = set()
    if annotation_part_id is not None:
        strip_part_ids.add(annotation_part_id)

    # Identify annotation / cue text parts still owned by OTHER surviving image parts in this message.
    protected_text_ids: set[int] = set()
    other_shares_ephemeral_cue = False
    for idx, part in enumerate(content):
        if idx == part_idx:
            continue
        if isinstance(part, dict) and part.get("type") == "image_url":
            other_meta = meta_map.get(id(part), {})
            other_annot_id = other_meta.get("annotation_part_id")
            if other_annot_id is not None:
                protected_text_ids.add(int(other_annot_id))
            other_cue_id = other_meta.get("ephemeral_cue_part_id")
            if other_cue_id is not None:
                protected_text_ids.add(int(other_cue_id))
                if ephemeral_cue_part_id is not None and int(other_cue_id) == ephemeral_cue_part_id:
                    other_shares_ephemeral_cue = True

    if ephemeral_cue_part_id is not None and not other_shares_ephemeral_cue:
        strip_part_ids.add(ephemeral_cue_part_id)

    new_parts: list[dict[str, Any]] = []
    inserted_placeholder = False
    stripped_inline_annotation = False
    for idx, part in enumerate(content):
        if id(part) in strip_part_ids:
            continue
        if idx == part_idx:
            # Attach placeholder to the nearest preceding non-annotation text part when available.
            for rev_idx in range(len(new_parts) - 1, -1, -1):
                cand = new_parts[rev_idx]
                if (
                    isinstance(cand, dict)
                    and cand.get("type") == "text"
                    and id(cand) not in protected_text_ids
                ):
                    prev_text = str(cand.get("text") or "")
                    if annotation_part_id is None and annotation_text and not stripped_inline_annotation:
                        if annotation_text in prev_text:
                            prev_text = " ".join(prev_text.replace(annotation_text, "", 1).split()).strip()
                            stripped_inline_annotation = True
                    merged_text = f"{prev_text} {placeholder}".strip() if prev_text else placeholder
                    new_parts[rev_idx] = {"type": "text", "text": merged_text}
                    inserted_placeholder = True
                    break
            if not inserted_placeholder:
                new_parts.append({"type": "text", "text": placeholder})
                inserted_placeholder = True
        else:
            new_parts.append(part)

    has_remaining_images = any(
        isinstance(p, dict) and p.get("type") == "image_url" for p in new_parts
    )
    updated = dict(msg)
    if has_remaining_images:
        updated["content"] = new_parts
    else:
        text_chunks = [
            str(p.get("text") or "")
            for p in new_parts
            if isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "")
        ]
        updated["content"] = "\n".join(text_chunks)
    return updated


def _enforce_input_token_budget(
    *,
    static_text: str,
    dynamic_block_entries: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    history_summary_text: str,
    vision_stats: dict[str, Any],
    image_part_meta: dict[int, dict[str, Any]],
    slot_manifests: list[dict[str, Any]],
    window_bridge_meta: dict[str, Any],
    dropped_items: list[dict[str, Any]],
    context_max_input_tokens: int,
    character_id: str,
    dry_run: bool = False,
    prior_budget_meta: dict[str, Any] | None = None,
    force_refresh_history_summary: bool = False,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], str, int, dict[str, Any]]:
    """Enforce hard input token budget across Stages 1-4 (never touching `static_prefix`) + Final Gate.

    - Stage 1: Degrade older history multimodal images (preserving latest `user` message images first).
    - Stage 2: Trim oldest history messages on `role == "user"` boundaries down to last 1 `user` turn.
    - Stage 3: Degrade remaining history images, then ephemeral TV images (stripping bound annotations).
    - Stage 4: Trim optional `dynamic_tail` blocks in low-to-high priority order (never `static_prefix`).
    - Final Gate: Mark `budget_exceeded = True` if still over cap; raise `ERR_CONTEXT_BUDGET_EXCEEDED`
      when `dry_run=False`, or return diagnostic manifest when `dry_run=True`.
    """
    work_dynamic: list[dict[str, Any]] = [dict(e) for e in dynamic_block_entries]
    work_messages: list[dict[str, Any]] = [
        {
            **m,
            "content": list(m["content"]) if isinstance(m.get("content"), list) else m.get("content"),
        }
        for m in messages
    ]

    prev_trimmed_images = int((prior_budget_meta or {}).get("budget_trimmed_images", 0))
    prev_trimmed_messages = int((prior_budget_meta or {}).get("budget_trimmed_messages", 0))
    prev_trimmed_dynamic = int((prior_budget_meta or {}).get("budget_trimmed_dynamic_blocks", 0))

    system_prompt = _rebuild_system_prompt(static_text, work_dynamic)
    system_tokens = estimate_tokens(system_prompt)
    vision_tokens_total = _recompute_vision_stats_from_messages(
        work_messages,
        image_part_meta,
        vision_stats,
    )
    initial_tokens = system_tokens + _measure_messages_text_tokens(work_messages) + vision_tokens_total

    budget_trimmed_images = 0
    budget_trimmed_history_images = 0
    budget_trimmed_messages = 0
    budget_trimmed_dynamic_blocks = 0

    def _sync_history_slot(*, mark_truncated: bool) -> None:
        for sm in slot_manifests:
            if sm.get("slot_key") == "history":
                sm["chars"] = len(history_summary_text)
                sm["message_count"] = len(work_messages)
                sm["vision"] = vision_stats
                sm["rendered_text"] = history_summary_text
                if mark_truncated:
                    sm["truncated"] = True
                break

    if context_max_input_tokens <= 0 or initial_tokens <= context_max_input_tokens:
        if force_refresh_history_summary:
            history_summary_text = _rebuild_history_summary_from_messages(
                work_messages,
                image_part_meta,
            )
            _sync_history_slot(mark_truncated=False)
        return (
            system_prompt,
            work_dynamic,
            work_messages,
            history_summary_text,
            initial_tokens,
            {
                "max_input_tokens": context_max_input_tokens,
                "estimated_input_tokens": initial_tokens,
                "budget_trimmed_images": prev_trimmed_images,
                "budget_trimmed_messages": prev_trimmed_messages,
                "budget_trimmed_dynamic_blocks": prev_trimmed_dynamic,
                "budget_exceeded": False,
            },
        )

    def _current_total() -> int:
        return system_tokens + _measure_messages_text_tokens(work_messages) + vision_tokens_total

    def _degrade_images_in_indices(
        target_indices: list[int],
        *,
        allowed_sources: set[str],
    ) -> None:
        nonlocal vision_tokens_total, budget_trimmed_images, budget_trimmed_history_images
        for msg_idx in target_indices:
            if not (0 <= msg_idx < len(work_messages)):
                continue
            while _current_total() > context_max_input_tokens:
                content = work_messages[msg_idx].get("content")
                if not isinstance(content, list):
                    break
                found_part_idx: int | None = None
                found_part: dict[str, Any] | None = None
                found_source = "history"
                for p_idx, part in enumerate(content):
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        meta = image_part_meta.get(id(part), {})
                        src = str(meta.get("source") or "history")
                        if src in allowed_sources:
                            found_part_idx = p_idx
                            found_part = part
                            found_source = src
                            break
                if found_part_idx is None or found_part is None:
                    break

                meta = image_part_meta.get(id(found_part), {})
                placeholder = str(
                    meta.get("placeholder")
                    or ("[电视画面]" if found_source == "ephemeral" else "[图片]")
                )
                img_msg_id = meta.get("msg_id")

                work_messages[msg_idx] = _degrade_image_part_in_message(
                    work_messages[msg_idx],
                    found_part_idx,
                    placeholder,
                    annotation_part_id=meta.get("annotation_part_id"),
                    annotation_text=str(meta.get("annotation_text") or ""),
                    ephemeral_cue_part_id=meta.get("ephemeral_cue_part_id"),
                    image_part_meta=image_part_meta,
                )
                vision_tokens_total = _recompute_vision_stats_from_messages(
                    work_messages,
                    image_part_meta,
                    vision_stats,
                )
                vision_stats["degraded_image_count"] = int(
                    vision_stats.get("degraded_image_count", 0)
                ) + 1
                if img_msg_id is not None:
                    degraded_ids = vision_stats.setdefault("degraded_message_ids", [])
                    if int(img_msg_id) not in degraded_ids:
                        degraded_ids.append(int(img_msg_id))
                budget_trimmed_images += 1
                if found_source == "history":
                    budget_trimmed_history_images += 1
                    drop_source = "history:image"
                else:
                    drop_source = "ephemeral:image"
                dropped_items.append(
                    {
                        "source": drop_source,
                        "reason": "context_token_budget_image_degraded",
                    }
                )
            if _current_total() <= context_max_input_tokens:
                break

    # Stage 1: Degrade older history images first, preserving the latest user message's images when possible.
    last_user_idx = max(
        (i for i, m in enumerate(work_messages) if m.get("role") == "user"),
        default=-1,
    )
    older_indices = [i for i in range(len(work_messages)) if i != last_user_idx]
    _degrade_images_in_indices(older_indices, allowed_sources={"history"})

    # Stage 2: Trim oldest history messages on `role == "user"` boundaries down to last 1 `user` turn.
    while _current_total() > context_max_input_tokens and len(work_messages) > 1:
        next_user_cut: int | None = None
        for cand_idx in range(1, len(work_messages)):
            if work_messages[cand_idx].get("role") == "user":
                next_user_cut = cand_idx
                break
        if next_user_cut is None:
            break

        work_messages = work_messages[next_user_cut:]
        budget_trimmed_messages += next_user_cut
        vision_tokens_total = _recompute_vision_stats_from_messages(
            work_messages,
            image_part_meta,
            vision_stats,
        )

    # Stage 3: Degrade any remaining history images (e.g. on latest user turn), then ephemeral TV images.
    if _current_total() > context_max_input_tokens:
        _degrade_images_in_indices(list(range(len(work_messages))), allowed_sources={"history"})
    if _current_total() > context_max_input_tokens:
        _degrade_images_in_indices(list(range(len(work_messages))), allowed_sources={"ephemeral"})

    # Stage 4: Trim optional `dynamic_tail` blocks in low-to-high priority order (NEVER touch `static_prefix`).
    if _current_total() > context_max_input_tokens and work_dynamic:
        def _drop_dynamic_at(idx: int) -> None:
            nonlocal system_prompt, system_tokens, budget_trimmed_dynamic_blocks
            removed = work_dynamic.pop(idx)
            removed_key = str(removed.get("key") or "dynamic")
            removed_slot_key = removed.get("slot_key")
            budget_trimmed_dynamic_blocks += 1
            dropped_items.append(
                {
                    "source": removed_key,
                    "reason": "context_token_budget_dynamic_trimmed",
                }
            )
            if removed_key == "window_bridge_summary":
                window_bridge_meta["injected"] = False
                window_bridge_meta["upto_seq"] = None
                window_bridge_meta["chars"] = 0
            if removed_slot_key:
                for sm in slot_manifests:
                    if sm.get("slot_key") == removed_slot_key:
                        sm["chars"] = 0
                        sm["rendered_text"] = ""
                        sm["truncated"] = True
                        if "recalled_ids" in sm:
                            sm["recalled_ids"] = []
                        break
            system_prompt = _rebuild_system_prompt(static_text, work_dynamic)
            system_tokens = estimate_tokens(system_prompt)

        for target_key in _STAGE4_DYNAMIC_TRIM_ORDER:
            while _current_total() > context_max_input_tokens:
                match_idx = next(
                    (i for i, e in enumerate(work_dynamic) if e.get("key") == target_key),
                    None,
                )
                if match_idx is None:
                    break
                _drop_dynamic_at(match_idx)
            if _current_total() <= context_max_input_tokens:
                break

        # Also trim any remaining custom optional dynamic blocks outside protected live_state directives.
        while _current_total() > context_max_input_tokens:
            custom_idx = next(
                (
                    i
                    for i in range(len(work_dynamic) - 1, -1, -1)
                    if str(work_dynamic[i].get("key") or "") not in _STAGE4_PROTECTED_DYNAMIC_KEYS
                ),
                None,
            )
            if custom_idx is None:
                break
            _drop_dynamic_at(custom_idx)

    if budget_trimmed_messages > 0:
        dropped_items.append(
            {
                "source": "history",
                "reason": "context_token_budget_trimmed",
                "trimmed_messages": budget_trimmed_messages,
            }
        )

    vision_tokens_total = _recompute_vision_stats_from_messages(
        work_messages,
        image_part_meta,
        vision_stats,
    )

    if (
        budget_trimmed_images > 0
        or budget_trimmed_messages > 0
        or force_refresh_history_summary
    ):
        history_summary_text = _rebuild_history_summary_from_messages(
            work_messages,
            image_part_meta,
        )
        _sync_history_slot(
            mark_truncated=(budget_trimmed_history_images > 0 or budget_trimmed_messages > 0)
        )

    final_tokens = _current_total()
    budget_exceeded = bool(context_max_input_tokens > 0 and final_tokens > context_max_input_tokens)
    context_budget_meta = {
        "max_input_tokens": context_max_input_tokens,
        "estimated_input_tokens": final_tokens,
        "budget_trimmed_images": prev_trimmed_images + budget_trimmed_images,
        "budget_trimmed_messages": prev_trimmed_messages + budget_trimmed_messages,
        "budget_trimmed_dynamic_blocks": prev_trimmed_dynamic + budget_trimmed_dynamic_blocks,
        "budget_exceeded": budget_exceeded,
    }

    if budget_exceeded:
        logger.warning(
            "Prompt input token budget EXCEEDED after Stages 1-4 for character_id=%s: "
            "max=%d before=%d after=%d degraded_images=%d trimmed_messages=%d "
            "trimmed_dynamic=%d remaining_messages=%d dry_run=%s",
            character_id,
            context_max_input_tokens,
            initial_tokens,
            final_tokens,
            budget_trimmed_images,
            budget_trimmed_messages,
            budget_trimmed_dynamic_blocks,
            len(work_messages),
            dry_run,
        )
    elif (
        budget_trimmed_images > 0
        or budget_trimmed_messages > 0
        or budget_trimmed_dynamic_blocks > 0
    ):
        logger.warning(
            "Prompt input token budget enforced for character_id=%s: max=%d before=%d after=%d "
            "degraded_images=%d trimmed_messages=%d trimmed_dynamic=%d remaining_messages=%d",
            character_id,
            context_max_input_tokens,
            initial_tokens,
            final_tokens,
            budget_trimmed_images,
            budget_trimmed_messages,
            budget_trimmed_dynamic_blocks,
            len(work_messages),
        )

    return (
        system_prompt,
        work_dynamic,
        work_messages,
        history_summary_text,
        final_tokens,
        context_budget_meta,
    )


def enforce_final_context_budget(
    composed: ComposedPrompt,
    *,
    max_input_tokens: int | None = None,
    character_id: str | None = None,
    dry_run: bool = False,
) -> ComposedPrompt:
    """Re-verify & enforce hard token budget after post-compose mutations (e.g. TV/encounter cues)."""
    manifest = composed.manifest if isinstance(composed.manifest, dict) else {}
    state = composed._budget_state if isinstance(composed._budget_state, dict) else None

    if max_input_tokens is not None:
        resolved_max_tokens = max(0, int(max_input_tokens))
    elif state is not None and state.get("context_max_input_tokens") is not None:
        resolved_max_tokens = max(0, int(state["context_max_input_tokens"]))
    else:
        prior_cb = manifest.get("context_budget")
        if isinstance(prior_cb, dict) and prior_cb.get("max_input_tokens") is not None:
            resolved_max_tokens = max(0, int(prior_cb["max_input_tokens"]))
        else:
            resolved_max_tokens = 0

    resolved_char_id = str(
        character_id
        or (state.get("character_id") if state else "")
        or manifest.get("character_id")
        or "unknown"
    )

    if state is not None:
        static_text = str(state.get("static_text") or "")
        dynamic_entries = list(state.get("dynamic_block_entries") or [])
        image_part_meta: dict[int, dict[str, Any]] = state.get("image_part_meta") or {}
        history_summary_text = str(state.get("history_summary_text") or "")
    else:
        static_text, dynamic_entries = _infer_dynamic_entries_from_system_prompt(
            composed.system_prompt
        )
        image_part_meta = {}
        history_summary_text = ""

    vision_stats = manifest.get("vision")
    if not isinstance(vision_stats, dict):
        vision_stats = {
            "recent_turns": 0,
            "attached_image_count": 0,
            "degraded_image_count": 0,
            "degraded_message_ids": [],
            "vision_estimated_tokens": 0,
            "total_original_image_bytes": 0,
            "total_processed_image_bytes": 0,
            "animated_grid_count": 0,
            "compressed_image_count": 0,
        }
        manifest["vision"] = vision_stats

    slot_manifests = manifest.get("slots")
    if not isinstance(slot_manifests, list):
        slot_manifests = []

    window_bridge_meta = manifest.get("window_bridge_summary")
    if not isinstance(window_bridge_meta, dict):
        window_bridge_meta = {"injected": False, "upto_seq": None, "chars": 0}

    dropped_items = manifest.get("dropped_items")
    if not isinstance(dropped_items, list):
        dropped_items = []
        manifest["dropped_items"] = dropped_items

    prior_budget_meta = (
        manifest.get("context_budget")
        if isinstance(manifest.get("context_budget"), dict)
        else None
    )

    (
        new_system_prompt,
        new_dynamic_entries,
        new_messages,
        new_history_summary_text,
        final_tokens,
        context_budget_meta,
    ) = _enforce_input_token_budget(
        static_text=static_text,
        dynamic_block_entries=dynamic_entries,
        messages=composed.messages,
        history_summary_text=history_summary_text,
        vision_stats=vision_stats,
        image_part_meta=image_part_meta,
        slot_manifests=slot_manifests,
        window_bridge_meta=window_bridge_meta,
        dropped_items=dropped_items,
        context_max_input_tokens=resolved_max_tokens,
        character_id=resolved_char_id,
        dry_run=dry_run,
        prior_budget_meta=prior_budget_meta,
        force_refresh_history_summary=True,
    )

    composed.system_prompt = new_system_prompt
    composed.messages = new_messages
    manifest["total_chars"] = len(new_system_prompt) + len(new_history_summary_text)
    manifest["estimated_tokens"] = final_tokens
    manifest["context_budget"] = context_budget_meta
    manifest["vision"] = vision_stats
    if "window_bridge_summary" in manifest:
        manifest["window_bridge_summary"] = window_bridge_meta

    if slot_manifests and context_budget_meta["budget_trimmed_dynamic_blocks"] > 0:
        recomputed_mem_ids: list[int] = []
        for sm in slot_manifests:
            if sm.get("slot_key") in ("relevant_memories", "memory_briefing"):
                recomputed_mem_ids.extend(sm.get("recalled_ids") or [])
        if "recalled_memory_ids" in manifest:
            manifest["recalled_memory_ids"] = _dedupe_int_ids(recomputed_mem_ids)

    composed._budget_state = {
        "static_text": static_text,
        "dynamic_block_entries": new_dynamic_entries,
        "image_part_meta": image_part_meta,
        "context_max_input_tokens": resolved_max_tokens,
        "character_id": resolved_char_id,
        "history_summary_text": new_history_summary_text,
        "dry_run": dry_run,
    }

    if context_budget_meta["budget_exceeded"] and not dry_run:
        raise AppError(
            "ERR_CONTEXT_BUDGET_EXCEEDED",
            f"当前上下文估算 {final_tokens} tokens 超出上限 {resolved_max_tokens}，"
            "请调高「单次输入 Token 硬上限」或精简人设/世界书",
            status_code=400,
            detail=dict(context_budget_meta),
        )

    return composed


class PromptComposer:
    """Builds transparent, cache-friendly, layered system prompt + messages + manifest."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        timeline_service: TimelineService | None = None,
        calendar_service: Any = None,
        state_service: Any = None,
        schedule_service: Any = None,
        worldbook_engine: Any = None,
        memory_retriever: Any = None,
        wardrobe_service: Any = None,
        tv_service: Any = None,
        transit_service: Any = None,
        map_service: Any = None,
        window_bridge_summary_service: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.timeline_service = timeline_service or TimelineService(db, settings)
        self.calendar_service = calendar_service
        self.state_service = state_service
        self.schedule_service = schedule_service
        self.worldbook_engine = worldbook_engine
        self.memory_retriever = memory_retriever
        self.wardrobe_service = wardrobe_service
        self.tv_service = tv_service
        self.transit_service = transit_service
        self.map_service = map_service
        self.window_bridge_summary_service = window_bridge_summary_service
        self._last_schedule_fp_by_char: dict[str, str] = {}

    def enforce_final_context_budget(
        self,
        composed: ComposedPrompt,
        *,
        max_input_tokens: int | None = None,
        character_id: str | None = None,
        dry_run: bool = False,
    ) -> ComposedPrompt:
        """Re-run Stages 1-4 and final over-budget gate on a `ComposedPrompt` after post-compose cues."""
        return enforce_final_context_budget(
            composed,
            max_input_tokens=max_input_tokens,
            character_id=character_id,
            dry_run=dry_run,
        )

    async def build(
        self,
        *,
        character_id: str,
        channel: str = "in_person",
        room_id: str | None = None,
        room_key: str | None = None,
        extra_dynamic: dict[str, str] | None = None,
        extra_manifest_meta: dict[str, dict[str, Any]] | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        current_user_message: dict[str, Any] | None = None,
        now_utc: datetime | None = None,
        voice_directive: str | dict[str, Any] | None = None,
        group_members: Sequence[str | dict[str, Any]] | None = None,
        ephemeral_images: list[dict[str, str]] | None = None,
        dry_run: bool = False,
        defer_budget_enforcement: bool = False,
        expected_world_id: str | None = None,
        expected_world_created_at: str | None = None,
    ) -> ComposedPrompt:
        char_row = await self.db.fetchone(
            "SELECT * FROM characters WHERE id = ?",
            (character_id,),
        )
        if char_row is None:
            raise AppError(
                "ERR_CHARACTER_NOT_FOUND",
                f"角色不存在：{character_id}",
                status_code=404,
                detail={"character_id": character_id},
            )

        char_name: str = char_row["name"]
        persona_raw: str = char_row["persona_text"]

        state_row = await self.db.fetchone(
            "SELECT * FROM character_states WHERE character_id = ?",
            (character_id,),
        )

        # Load global configuration
        tz_name = str(await self.db.get_config("system_timezone", self.settings.system_timezone))
        try:
            local_tz = ZoneInfo(tz_name)
        except Exception:
            logger.warning("Invalid system_timezone=%r; falling back to UTC", tz_name)
            local_tz = ZoneInfo("UTC")

        effective_now_utc = now_utc or datetime.now(timezone.utc)
        today_local_date = effective_now_utc.astimezone(local_tz).date()

        user_persona_cfg = await self.db.get_config("user_persona", {"name": "你", "description": ""})
        if isinstance(user_persona_cfg, dict):
            user_name = str(user_persona_cfg.get("name") or "你")
            user_desc = str(user_persona_cfg.get("description") or "")
        else:
            user_name = "你"
            user_desc = str(user_persona_cfg or "")

        raw_world_prompt = await self.db.get_config("town_world_prompt", None)
        exp_wid = str(expected_world_id or "").strip()
        exp_wca = (
            str(expected_world_created_at).strip()
            if isinstance(expected_world_created_at, str) and expected_world_created_at.strip()
            else None
        )
        live_active_world_id = (
            str(await get_active_world_id(self.db) or "").strip()
            or BUILTIN_TIDE_TOWN_WORLD_ID
        )
        if exp_wid:
            if not dry_run and live_active_world_id != exp_wid:
                logger.info(
                    "Aborted PromptComposer.build (active world switched): "
                    "character_id=%s channel=%s room_key=%s expected=(%s, %s) live_active_world_id=%s",
                    character_id,
                    channel,
                    room_key,
                    exp_wid,
                    exp_wca,
                    live_active_world_id,
                )
                raise AppError(
                    "ERR_STALE_WORLD_INCARNATION",
                    "原世界已切换或变更，已中止本次提示词构建",
                    status_code=409,
                    detail={
                        "character_id": character_id,
                        "room_key": room_key,
                        "expected_world_id": exp_wid,
                        "expected_world_created_at": exp_wca,
                        "active_world_id": live_active_world_id,
                        "reason": "active_world_switched",
                    },
                )
            active_world_id = exp_wid
        else:
            active_world_id = live_active_world_id

        active_world_created_at: str | None = None
        world_name = str(BUILTIN_TIDE_TOWN_META.get("name") or "潮汐小镇")
        world_row_prompt = ""
        wrow: Any = None
        try:
            try:
                wrow = await self.db.fetchone(
                    "SELECT id, name, world_prompt, created_at FROM worlds WHERE id = ?",
                    (active_world_id,),
                )
            except sqlite3.OperationalError:
                wrow = await self.db.fetchone(
                    "SELECT id, name, world_prompt FROM worlds WHERE id = ?",
                    (active_world_id,),
                )
        except Exception:  # noqa: BLE001
            wrow = None

        if exp_wid:
            db_wca: str | None = None
            if wrow is not None and "created_at" in wrow.keys():
                raw_created = str(wrow["created_at"] or "").strip()
                if raw_created:
                    db_wca = raw_created
            if not dry_run:
                if wrow is None:
                    logger.info(
                        "Aborted PromptComposer.build (expected world missing/deleted): "
                        "character_id=%s channel=%s room_key=%s expected=(%s, %s)",
                        character_id,
                        channel,
                        room_key,
                        exp_wid,
                        exp_wca,
                    )
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "原世界已删除或变更，已中止本次提示词构建",
                        status_code=409,
                        detail={
                            "character_id": character_id,
                            "room_key": room_key,
                            "expected_world_id": exp_wid,
                            "expected_world_created_at": exp_wca,
                            "reason": "world_deleted",
                        },
                    )
                if exp_wca and db_wca != exp_wca:
                    logger.info(
                        "Aborted PromptComposer.build (world incarnation created_at mismatch): "
                        "character_id=%s channel=%s room_key=%s expected=(%s, %s) actual_created_at=%s",
                        character_id,
                        channel,
                        room_key,
                        exp_wid,
                        exp_wca,
                        db_wca,
                    )
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "原世界化身已变更，已中止本次提示词构建",
                        status_code=409,
                        detail={
                            "character_id": character_id,
                            "room_key": room_key,
                            "expected_world_id": exp_wid,
                            "expected_world_created_at": exp_wca,
                            "actual_world_created_at": db_wca,
                            "reason": "world_incarnation_mismatch",
                        },
                    )
            active_world_created_at = exp_wca or db_wca
            if wrow is not None:
                if wrow["name"] and str(wrow["name"]).strip():
                    world_name = str(wrow["name"]).strip()
                world_row_prompt = str(wrow["world_prompt"] or "")
        else:
            try:
                if wrow is not None:
                    if "created_at" in wrow.keys():
                        raw_created = str(wrow["created_at"] or "").strip()
                        if raw_created:
                            active_world_created_at = raw_created
                elif active_world_id != BUILTIN_TIDE_TOWN_WORLD_ID:
                    wrow = await self.db.fetchone(
                        "SELECT id, name, world_prompt FROM worlds WHERE id = ?",
                        (BUILTIN_TIDE_TOWN_WORLD_ID,),
                    )
                if wrow is not None:
                    if wrow["name"] and str(wrow["name"]).strip():
                        world_name = str(wrow["name"]).strip()
                    world_row_prompt = str(wrow["world_prompt"] or "")
            except Exception:  # noqa: BLE001
                pass

        town_world_prompt = str(raw_world_prompt) if raw_world_prompt is not None else world_row_prompt
        user_room_id = await self.db.get_config("user_room_id", None)
        history_max_turns = int(await self.db.get_config("history_max_turns", 24))
        history_max_chars = int(await self.db.get_config("history_max_chars", 18000))
        vision_recent_turns = int(await self.db.get_config("vision_recent_turns", 3))
        context_bridge_summary_enabled = parse_bool_config(
            await self.db.get_config("context_bridge_summary_enabled", True),
            default=True,
        )
        raw_max_input_tokens = await self.db.get_config("context_max_input_tokens", 32000)
        try:
            if isinstance(raw_max_input_tokens, bool) or raw_max_input_tokens is None:
                context_max_input_tokens = 32000
            else:
                context_max_input_tokens = max(0, int(raw_max_input_tokens))
        except (TypeError, ValueError):
            logger.warning(
                "Invalid context_max_input_tokens=%r; falling back to 32000",
                raw_max_input_tokens,
            )
            context_max_input_tokens = 32000
        phone_casual_mode_cfg = parse_bool_config(
            await self.db.get_config("phone_casual_mode", True),
            default=True,
        )
        phone_casual_active = bool(phone_casual_mode_cfg) if channel == "phone" else False

        # Resolve character room & user room metadata strictly within active world
        char_room_id = state_row["room_id"] if state_row is not None else None
        active_room_id = room_id or char_room_id

        char_loc = await self._load_room_context(char_room_id, world_id=active_world_id)
        active_loc = await self._load_room_context(active_room_id, world_id=active_world_id)
        user_loc = await self._load_room_context(user_room_id, world_id=active_world_id)

        scope_place_id = active_loc["place_id"] if active_loc else None
        scope_room_id = active_loc["room_id"] if active_loc else None

        effective_room_key = str(room_key or "").strip()
        if not effective_room_key and current_user_message is not None:
            effective_room_key = str(current_user_message.get("room_key") or "").strip()
        if not effective_room_key and channel == "in_person" and active_room_id:
            effective_room_key = f"room:{active_room_id}"

        slots = await self.db.fetchall("SELECT * FROM prompt_slots ORDER BY sort_order ASC, id ASC")
        slot_by_key = {str(s["slot_key"]): s for s in slots}

        # Pre-load visible history once so worldbook & memory recall share exact visibility-scoped inputs
        history_slot = slot_by_key.get("history")
        history_slot_max = history_slot["max_chars"] if history_slot is not None else None
        effective_history_max_chars = (
            int(history_slot_max)
            if (history_slot_max is not None and int(history_slot_max) > 0)
            else history_max_chars
        )
        hidden_reply_ids: set[int] = set()
        unread_group_floor: int | None = None
        unread_group_floor_loaded = False
        if history_messages is None:
            hist_kwargs: dict[str, Any] = {
                "max_turns": history_max_turns,
                "max_chars": effective_history_max_chars,
                "current_room_key": effective_room_key or None,
            }
            try:
                hist_sig = inspect.signature(
                    self.timeline_service.get_visible_history_for_character
                )
                hist_params = hist_sig.parameters
                hist_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in hist_params.values()
                )
                if hist_var_kw or "dry_run" in hist_params:
                    hist_kwargs["dry_run"] = dry_run
                if hist_var_kw or "active_world_id" in hist_params:
                    hist_kwargs["active_world_id"] = active_world_id
                if hist_var_kw or "active_world_created_at" in hist_params:
                    hist_kwargs["active_world_created_at"] = active_world_created_at
            except (TypeError, ValueError):
                pass
            raw_hist_rows = await self.timeline_service.get_visible_history_for_character(
                character_id,
                **hist_kwargs,
            )
        else:
            # Enforce character visibility, unread sleep-group, and active-world isolation on caller-supplied history
            if effective_room_key != "phone:group":
                unread_group_floor = await get_unread_sleep_group_floor_seq(self.db, character_id)
                unread_group_floor_loaded = True
            excluded_sleep_group = 0
            visible_hist_rows: list[dict[str, Any]] = []
            for m in history_messages:
                if character_id not in (m.get("visible_char_ids") or []):
                    if m.get("id") is not None:
                        try:
                            hidden_reply_ids.add(int(m["id"]))
                        except (TypeError, ValueError):
                            pass
                    continue
                if (
                    unread_group_floor is not None
                    and str(m.get("room_key") or "").strip() == "phone:group"
                    and m.get("seq") is not None
                    and int(m["seq"]) > unread_group_floor
                ):
                    excluded_sleep_group += 1
                    if m.get("id") is not None:
                        try:
                            hidden_reply_ids.add(int(m["id"]))
                        except (TypeError, ValueError):
                            pass
                    continue
                visible_hist_rows.append(m)
            if excluded_sleep_group > 0:
                logger.info(
                    "Excluded %d unread sleeping phone:group message(s) (seq > %d) from caller-supplied history "
                    "for character_id=%s (current_room_key=%r)",
                    excluded_sleep_group,
                    unread_group_floor,
                    character_id,
                    effective_room_key or None,
                )
            raw_hist_rows, world_dropped_ids = await _filter_caller_history_by_world(
                self.db,
                visible_hist_rows,
                target_world_id=active_world_id,
                character_id=character_id,
                target_world_created_at=active_world_created_at,
            )
            hidden_reply_ids.update(world_dropped_ids)

        if current_user_message is not None:
            raw_hist_rows = [*raw_hist_rows, current_user_message]

        # Authoritative DB verification of ALL surviving nested reply_to targets (both timeline-loaded
        # and caller-supplied / current_user_message): enforces existence, non-recall, visibility,
        # same-room, unread sleep-group floor, and active-world provenance (fail-closed on orphans).
        (
            raw_hist_rows,
            unread_group_floor,
            unread_group_floor_loaded,
        ) = await _sanitize_history_reply_targets(
            self.db,
            raw_hist_rows,
            character_id=character_id,
            target_world_id=active_world_id,
            target_world_created_at=active_world_created_at,
            hidden_reply_ids=hidden_reply_ids,
            effective_room_key=effective_room_key,
            unread_group_floor=unread_group_floor,
            unread_group_floor_loaded=unread_group_floor_loaded,
        )

        # Extract the raw latest & previous human utterances (without [MM-DD HH:MM ...] prefixes or peer replies)
        latest_user_text = ""
        prev_user_text = ""
        for msg_row in reversed(raw_hist_rows):
            if msg_row.get("sender_type") == "user":
                txt = str(msg_row.get("content") or "")
                if not latest_user_text:
                    latest_user_text = txt
                elif txt.strip() and txt.strip() != latest_user_text.strip():
                    prev_user_text = txt
                    break

        # Locate latest valid visible history timestamp for >=1h idle-gap detection in <live_state>
        last_history_dt: datetime | None = None
        for msg_row in reversed(raw_hist_rows):
            if (
                msg_row.get("sender_type") == "system_event"
                and msg_row.get("sender_id") == "directed_scene"
            ):
                continue
            parsed_dt = _parse_iso_utc_optional(msg_row.get("created_at"))
            if parsed_dt is not None:
                last_history_dt = parsed_dt
                break

        # Evaluate Worldbook once (strict 3-level scope + recursion + budget attribution)
        wb_static_slot = slot_by_key.get("wb_static")
        wb_dynamic_slot = slot_by_key.get("wb_dynamic")
        wb_static_enabled = bool(wb_static_slot["enabled"]) if wb_static_slot is not None else False
        wb_dynamic_enabled = bool(wb_dynamic_slot["enabled"]) if wb_dynamic_slot is not None else False

        wb_result: Any = None
        wb_static_matched: list[dict[str, Any]] = []
        wb_dynamic_matched: list[dict[str, Any]] = []
        wb_static_dropped: list[dict[str, Any]] = []
        wb_dynamic_dropped: list[dict[str, Any]] = []
        if self.worldbook_engine is not None and (wb_static_enabled or wb_dynamic_enabled):
            wb_eval_kwargs: dict[str, Any] = {
                "character_id": character_id,
                "place_id": scope_place_id,
                "room_id": scope_room_id,
            }
            try:
                wb_sig = inspect.signature(self.worldbook_engine.evaluate)
                if "world_id" in wb_sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in wb_sig.parameters.values()
                ):
                    wb_eval_kwargs["world_id"] = active_world_id
            except (TypeError, ValueError):
                pass
            wb_result = await self.worldbook_engine.evaluate(
                raw_hist_rows,
                **wb_eval_kwargs,
            )
            wb_static_matched = [
                e for e in (wb_result.matched_entries or []) if e.get("insertion_slot") == "static_prefix"
            ]
            wb_dynamic_matched = [
                e for e in (wb_result.matched_entries or []) if e.get("insertion_slot") != "static_prefix"
            ]
            wb_static_dropped = [
                d for d in (wb_result.dropped_items or []) if d.get("insertion_slot") == "static_prefix"
            ]
            wb_dynamic_dropped = [
                d for d in (wb_result.dropped_items or []) if d.get("insertion_slot") != "static_prefix"
            ]

        # Evaluate character-isolated Long-Term Memory recall once (strictly read-only!)
        memory_recall: Any = None
        if self.memory_retriever is not None:
            rel_slot = slot_by_key.get("relevant_memories")
            brief_slot = slot_by_key.get("memory_briefing")
            rel_slot_max = rel_slot["max_chars"] if rel_slot is not None else None
            if rel_slot_max is not None and int(rel_slot_max) > 0:
                mem_max_chars = int(rel_slot_max)
            else:
                mem_max_chars = int(await self.db.get_config("memory_max_chars", 1800) or 1800)
            brief_enabled = bool(brief_slot["enabled"]) if brief_slot is not None else True
            recall_kwargs: dict[str, Any] = {
                "now": now_utc,
                "max_chars": mem_max_chars,
                "include_briefing": brief_enabled,
            }
            try:
                recall_sig = inspect.signature(self.memory_retriever.recall)
                if "prev_user_text" in recall_sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in recall_sig.parameters.values()
                ):
                    recall_kwargs["prev_user_text"] = prev_user_text or None
            except (TypeError, ValueError):
                pass
            memory_recall = await self.memory_retriever.recall(
                character_id,
                latest_user_text,
                **recall_kwargs,
            )

        static_blocks: list[str] = []
        dynamic_block_entries: list[dict[str, Any]] = []
        messages: list[dict[str, Any]] = []
        slot_manifests: list[dict[str, Any]] = []
        dropped_items: list[dict[str, Any]] = []
        final_recalled_memory_ids: list[int] = []

        extra_dyn = dict(extra_dynamic or {})
        extra_meta = extra_manifest_meta or {}
        formatted_voice_directive = _resolve_voice_directive(voice_directive)
        voice_directive_injected = False
        phone_casual_directive = PHONE_CASUAL_MODE_DIRECTIVE if phone_casual_active else ""
        phone_casual_directive_injected = False

        # Batch-load voice metadata & audio durations once if history is non-empty (0 extra queries otherwise)
        voice_meta_by_msg_id: dict[str, dict[str, Any]] = {}
        audio_duration_by_asset_id: dict[str, int] = {}
        if raw_hist_rows:
            raw_voice_meta = await self.db.get_config(VOICE_META_CONFIG_KEY, {})
            if isinstance(raw_voice_meta, dict):
                voice_meta_by_msg_id = {
                    str(k): v for k, v in raw_voice_meta.items() if isinstance(v, dict)
                }
            asset_ids = sorted(
                {
                    str(m["audio_asset_id"]).strip()
                    for m in raw_hist_rows
                    if m.get("audio_asset_id") and m.get("audio_duration_ms") is None
                }
            )
            if asset_ids:
                ph = ",".join("?" for _ in asset_ids)
                try:
                    dur_rows = await self.db.fetchall(
                        f"SELECT id, duration_ms FROM audio_assets WHERE id IN ({ph})",
                        asset_ids,
                    )
                    for drow in dur_rows:
                        if drow["duration_ms"] is not None:
                            audio_duration_by_asset_id[str(drow["id"])] = int(drow["duration_ms"])
                except Exception as exc:
                    logger.warning("Failed batch-loading audio_assets durations for prompt history: %s", exc)

        vision_stats: dict[str, Any] = {
            "recent_turns": max(0, int(vision_recent_turns)),
            "attached_image_count": 0,
            "degraded_image_count": 0,
            "degraded_message_ids": [],
            "vision_estimated_tokens": 0,
            "total_original_image_bytes": 0,
            "total_processed_image_bytes": 0,
            "animated_grid_count": 0,
            "compressed_image_count": 0,
        }
        image_part_meta: dict[int, dict[str, Any]] = {}
        history_summary_text = ""
        on_demand_timeline_text = ""

        for order_idx, slot in enumerate(slots, start=1):
            slot_key: str = slot["slot_key"]
            display_name: str = slot["display_name"]
            section: str = slot["section"]
            enabled = bool(slot["enabled"])
            max_chars = slot["max_chars"]

            entry_meta: dict[str, Any] = {
                "order": order_idx,
                "sort_order": int(slot["sort_order"]),
                "slot_key": slot_key,
                "display_name": display_name,
                "section": section,
                "enabled": enabled,
                "chars": 0,
                "truncated": False,
                "rendered_text": "",
            }
            if slot_key in extra_meta and isinstance(extra_meta[slot_key], dict):
                entry_meta.update(extra_meta[slot_key])

            if slot_key == "relevant_memories" and memory_recall is not None:
                entry_meta["route_layer"] = memory_recall.route_layer
                entry_meta["recalled_ids"] = []
                entry_meta["blocked_candidates"] = list(memory_recall.blocked_candidates or [])
                entry_meta["degraded_to_fts"] = bool(memory_recall.degraded_to_fts)

            if not enabled:
                slot_manifests.append(entry_meta)
                continue

            if section == "static_prefix":
                rendered, truncated, slot_dropped = await self._render_static_slot(
                    slot_key=slot_key,
                    slot_row=slot,
                    character_id=character_id,
                    char_name=char_name,
                    persona_raw=persona_raw,
                    user_name=user_name,
                    user_desc=user_desc,
                    town_world_prompt=town_world_prompt,
                    scope_place_id=scope_place_id,
                    scope_room_id=scope_room_id,
                    active_world_id=active_world_id,
                    max_chars=max_chars,
                    wb_result=wb_result,
                    wb_static_dropped=wb_static_dropped,
                    memory_recall=memory_recall,
                )
                dropped_items.extend(slot_dropped)
                if slot_key == "wb_static" and wb_result is not None:
                    entry_meta["matched_entries"] = wb_static_matched
                if rendered != "":
                    static_blocks.append(rendered)
                    entry_meta["chars"] = len(rendered)
                    entry_meta["truncated"] = truncated
                    entry_meta["rendered_text"] = rendered
                slot_manifests.append(entry_meta)

            elif section == "history":
                (
                    built_msgs,
                    hist_summary,
                    v_stats,
                    hist_dropped,
                    hist_image_part_meta,
                ) = await self._build_history_messages(
                    character_id=character_id,
                    hist_rows=raw_hist_rows,
                    local_tz=local_tz,
                    vision_recent_turns=vision_recent_turns,
                    current_room_key=effective_room_key or None,
                    reference_local_date=today_local_date,
                    blocked_reply_ids=hidden_reply_ids,
                    voice_meta_by_msg_id=voice_meta_by_msg_id,
                    audio_duration_by_asset_id=audio_duration_by_asset_id,
                    character_name=char_name,
                )
                messages = built_msgs
                vision_stats = v_stats
                image_part_meta.update(hist_image_part_meta)
                dropped_items.extend(hist_dropped)
                history_summary_text = hist_summary

                entry_meta["chars"] = len(history_summary_text)
                entry_meta["message_count"] = len(messages)
                entry_meta["vision"] = vision_stats
                entry_meta["rendered_text"] = hist_summary
                slot_manifests.append(entry_meta)

            elif section == "dynamic_tail":
                tag = DYNAMIC_SLOT_TAGS.get(slot_key, "system_note")
                if slot_key == "live_state":
                    raw_body, on_demand_tl = await self._render_live_state_body(
                        character_id=character_id,
                        char_name=char_name,
                        user_name=user_name,
                        channel=channel,
                        state_row=state_row,
                        char_loc=char_loc,
                        active_loc=active_loc,
                        user_loc=user_loc,
                        local_tz=local_tz,
                        now_utc=now_utc,
                        extra_text=extra_dyn.get("live_state", ""),
                        latest_user_text=latest_user_text,
                        last_history_dt=last_history_dt,
                        effective_now_utc=effective_now_utc,
                        room_key=effective_room_key or None,
                        group_members=group_members,
                        world_name=world_name,
                        active_world_id=active_world_id,
                        memory_route_layer=(
                            getattr(memory_recall, "route_layer", None)
                            if memory_recall is not None
                            else None
                        ),
                        raw_hist_rows=raw_hist_rows,
                        current_user_message=current_user_message,
                        phone_casual_mode=phone_casual_mode_cfg,
                        dry_run=dry_run,
                    )
                    if on_demand_tl:
                        on_demand_timeline_text = on_demand_tl
                elif slot_key == "wb_dynamic":
                    if wb_result is not None:
                        entry_meta["matched_entries"] = wb_dynamic_matched
                        dropped_items.extend(wb_dynamic_dropped)
                        raw_body = _join_non_empty(
                            str(wb_result.dynamic_text or ""),
                            extra_dyn.get("wb_dynamic", ""),
                        )
                    else:
                        raw_body = extra_dyn.get("wb_dynamic", "")
                elif slot_key == "memory_briefing":
                    mem_brief = (
                        str(memory_recall.memory_briefing_text or "")
                        if memory_recall is not None
                        else ""
                    )
                    raw_body = _join_non_empty(mem_brief, extra_dyn.get("memory_briefing", ""))
                elif slot_key == "relevant_memories":
                    mem_text = (
                        str(memory_recall.relevant_memories_text or "")
                        if memory_recall is not None
                        else ""
                    )
                    if memory_recall is not None:
                        for blocked in memory_recall.blocked_candidates or []:
                            if blocked.get("reason") == "budget_truncated":
                                dropped_items.append(
                                    {
                                        "source": f"memory:{blocked.get('id')}",
                                        "reason": "budget_truncated",
                                    }
                                )
                    raw_body = _join_non_empty(mem_text, extra_dyn.get("relevant_memories", ""))
                elif slot_key == "current_state_peer":
                    unread_peer_text = await self._render_unread_peer_dynamics(
                        character_id=character_id,
                        room_key=room_key,
                        active_room_id=active_room_id,
                        local_tz=local_tz,
                        reference_local_date=today_local_date,
                        active_world_id=active_world_id,
                        active_world_created_at=active_world_created_at,
                    )
                    wardrobe_catalog_text = ""
                    if latest_user_text and wardrobe_store.needs_wardrobe_prompt_context(latest_user_text):
                        try:
                            catalog = await wardrobe_store.build_compact_wardrobe_catalog(
                                self.db,
                                character_id,
                                limit=24,
                            )
                            if catalog and catalog.strip():
                                cleaned_catalog = catalog.strip()
                                if cleaned_catalog.startswith(("衣橱", "你的衣橱", "个人衣橱", "【衣橱", "【你的衣橱")):
                                    wardrobe_catalog_text = cleaned_catalog
                                else:
                                    wardrobe_catalog_text = f"你的衣橱目录（按需参考）：\n{cleaned_catalog}"
                        except Exception as exc:
                            logger.warning("On-demand wardrobe catalog failed for %s: %s", character_id, exc)
                    raw_body = _join_non_empty(
                        unread_peer_text,
                        on_demand_timeline_text,
                        wardrobe_catalog_text,
                        extra_dyn.get("current_state_peer", ""),
                    )
                else:
                    raw_body = extra_dyn.get(slot_key, "")

                if raw_body:
                    raw_body = substitute_template_vars(
                        raw_body,
                        user_name=user_name,
                        char_name=char_name,
                    )
                    if slot_key == "live_state" and (phone_casual_directive or formatted_voice_directive):
                        reserved_parts: list[str] = []
                        if phone_casual_directive:
                            reserved_parts.append(phone_casual_directive)
                        if formatted_voice_directive:
                            reserved_parts.append(formatted_voice_directive)
                        reserved_suffix = "\n".join(reserved_parts)
                        # Reserve budget for dynamic directives (phone casual mode + voice) so long live_state never truncates them.
                        if max_chars is not None and max_chars > 0:
                            reserved = len(reserved_suffix) + 1
                            base_budget = int(max_chars) - reserved
                            if base_budget > 0:
                                truncated_base, truncated = _truncate_text(raw_body, base_budget)
                            else:
                                truncated_base, truncated = "", bool(raw_body)
                            truncated_body = (
                                f"{truncated_base}\n{reserved_suffix}"
                                if truncated_base
                                else reserved_suffix
                            )
                        else:
                            truncated_body = f"{raw_body}\n{reserved_suffix}"
                            truncated = False
                        if phone_casual_directive:
                            phone_casual_directive_injected = True
                        if formatted_voice_directive:
                            voice_directive_injected = True
                    else:
                        truncated_body, truncated = _truncate_text(raw_body, max_chars)
                    if truncated:
                        dropped_items.append(
                            {"source": slot_key, "reason": "slot_max_chars_exceeded"}
                        )
                    wrapped = flatten_dynamic_block(tag, truncated_body)
                    if wrapped:
                        dynamic_block_entries.append(
                            {
                                "key": slot_key,
                                "slot_key": slot_key,
                                "text": wrapped,
                            }
                        )
                        entry_meta["chars"] = len(wrapped)
                        entry_meta["truncated"] = truncated
                        entry_meta["rendered_text"] = wrapped

                        # Record actually injected memory IDs ONLY when slot rendered non-empty!
                        if slot_key == "relevant_memories" and memory_recall is not None:
                            if str(memory_recall.relevant_memories_text or "").strip():
                                recalled_items = memory_recall.recalled or []
                                if recalled_items:
                                    rel_ids = _dedupe_int_ids(
                                        [
                                            int(r["id"])
                                            for r in recalled_items
                                            if r.get("injected_into", "relevant_memories") == "relevant_memories"
                                        ]
                                    )
                                else:
                                    rel_ids = _dedupe_int_ids(list(memory_recall.recalled_ids or []))
                                entry_meta["recalled_ids"] = rel_ids
                                final_recalled_memory_ids.extend(rel_ids)
                        elif slot_key == "memory_briefing" and memory_recall is not None:
                            if str(memory_recall.memory_briefing_text or "").strip():
                                brief_ids = _dedupe_int_ids(
                                    [
                                        int(r["id"])
                                        for r in (memory_recall.recalled or [])
                                        if r.get("injected_into") == "memory_briefing"
                                    ]
                                )
                                if brief_ids:
                                    entry_meta["recalled_ids"] = brief_ids
                                    final_recalled_memory_ids.extend(brief_ids)
                slot_manifests.append(entry_meta)

        final_recalled_memory_ids = _dedupe_int_ids(final_recalled_memory_ids)

        # Inject KV-cache-safe stepped-window bridge summary strictly into dynamic_tail (never static_prefix).
        window_bridge_meta: dict[str, Any] = {
            "injected": False,
            "upto_seq": None,
            "chars": 0,
        }
        if (
            self.window_bridge_summary_service is not None
            and context_bridge_summary_enabled
            and raw_hist_rows
        ):
            positive_seqs = [
                int(m["seq"])
                for m in raw_hist_rows
                if m.get("seq") is not None
                and not isinstance(m.get("seq"), bool)
                and int(m["seq"]) > 0
            ]
            current_window_first_seq = min(positive_seqs) if positive_seqs else None
            if effective_room_key != "phone:group" and not unread_group_floor_loaded:
                unread_group_floor = await get_unread_sleep_group_floor_seq(
                    self.db,
                    character_id,
                )
                unread_group_floor_loaded = True
            bridge_summary: Any = None
            try:
                get_valid_fn = getattr(self.window_bridge_summary_service, "get_valid_summary", None)
                if callable(get_valid_fn):
                    bridge_kwargs: dict[str, Any] = {
                        "active_world_id": active_world_id,
                        "current_window_first_seq": current_window_first_seq,
                    }
                    try:
                        bridge_sig = inspect.signature(get_valid_fn)
                        bridge_params = bridge_sig.parameters
                        bridge_var_kw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD
                            for p in bridge_params.values()
                        )
                        if bridge_var_kw or "current_room_key" in bridge_params:
                            bridge_kwargs["current_room_key"] = effective_room_key or None
                        if bridge_var_kw or "unread_group_floor" in bridge_params:
                            bridge_kwargs["unread_group_floor"] = unread_group_floor
                    except (TypeError, ValueError):
                        pass
                    res = get_valid_fn(character_id, **bridge_kwargs)
                    bridge_summary = await res if inspect.isawaitable(res) else res
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Window bridge summary lookup failed for character_id=%s: %r",
                    character_id,
                    exc,
                )
                bridge_summary = None

            raw_bridge_text = str(getattr(bridge_summary, "summary", "") or "").strip()
            if bridge_summary is not None and raw_bridge_text:
                safe_bridge_text = escape_angle_brackets(raw_bridge_text)
                bridge_inner = (
                    "<recent_bridge>\n"
                    "前情交接摘要（更早滑出窗口的对话衔接）：\n"
                    f"{safe_bridge_text}\n"
                    "</recent_bridge>"
                )
                # Envelope inside Aether-native <system_note> so relay/KV-cache splitters always
                # keep the block in dynamic_tail and never leak it into static_prefix.
                bridge_block = flatten_dynamic_block("system_note", bridge_inner)
                if bridge_block:
                    dynamic_block_entries.append(
                        {
                            "key": "window_bridge_summary",
                            "slot_key": None,
                            "text": bridge_block,
                        }
                    )
                    raw_upto = getattr(bridge_summary, "upto_seq", None)
                    window_bridge_meta = {
                        "injected": True,
                        "upto_seq": int(raw_upto) if raw_upto is not None else None,
                        "chars": len(raw_bridge_text),
                    }

        # Attach transient TV live frame(s) strictly in memory (NEVER persisted to DB or static_prefix).
        if ephemeral_images:
            ephemeral_parts: list[dict[str, Any]] = []
            ephemeral_vision_tokens = 0
            first_caption = ""
            for raw_img in ephemeral_images:
                if not isinstance(raw_img, dict):
                    continue
                data_uri = str(raw_img.get("data_uri") or raw_img.get("url") or "").strip()
                if not data_uri:
                    continue
                if not first_caption:
                    first_caption = str(raw_img.get("caption") or "").strip()
                eph_tokens = _estimate_ephemeral_image_tokens(data_uri)
                ephemeral_vision_tokens += eph_tokens
                eph_part: dict[str, Any] = {
                    "type": "image_url",
                    "image_url": {"url": data_uri},
                }
                image_part_meta[id(eph_part)] = {
                    "source": "ephemeral",
                    "estimated_tokens": eph_tokens,
                    "placeholder": "[电视画面]",
                    "annotation_text": "",
                    "annotation_part_id": None,
                    "ephemeral_cue_part_id": None,
                    "msg_id": None,
                    "att_id": "ephemeral_tv",
                    "original_bytes": 0,
                    "processed_bytes": 0,
                    "is_animated": False,
                    "is_compressed": False,
                }
                ephemeral_parts.append(eph_part)
            if ephemeral_parts:
                if messages and messages[-1].get("role") == "user":
                    last_msg = dict(messages[-1])
                    last_content = last_msg.get("content", "")
                    if isinstance(last_content, list):
                        last_msg["content"] = [*last_content, *ephemeral_parts]
                    else:
                        parts: list[dict[str, Any]] = []
                        if str(last_content or ""):
                            parts.append({"type": "text", "text": str(last_content)})
                        parts.extend(ephemeral_parts)
                        last_msg["content"] = parts
                    messages[-1] = last_msg
                else:
                    cue_text = (
                        first_caption
                        if (first_caption and "电视" in first_caption)
                        else (f"[电视实时画面] {first_caption}" if first_caption else "[电视实时画面]")
                    )
                    cue_part: dict[str, Any] = {"type": "text", "text": cue_text}
                    for eph_part in ephemeral_parts:
                        image_part_meta[id(eph_part)]["ephemeral_cue_part_id"] = id(cue_part)
                    messages.append(
                        {
                            "role": "user",
                            "content": [cue_part, *ephemeral_parts],
                        }
                    )
                vision_stats["ephemeral_tv_images"] = len(ephemeral_parts)
                vision_stats["ephemeral_vision_tokens"] = ephemeral_vision_tokens
                vision_stats["vision_estimated_tokens"] = (
                    int(vision_stats.get("vision_estimated_tokens", 0)) + ephemeral_vision_tokens
                )

        # Append constant <voice> and <move> tool specs to static_prefix tail (byte-stable across turns for KV-Cache).
        static_blocks.append(VOICE_TOOL_STATIC_SPEC)
        static_blocks.append(_STATIC_MOVE_TOOL_SPEC)

        # Fallback if live_state slot was disabled in prompt_slots while dynamic directives are active.
        if phone_casual_directive and not phone_casual_directive_injected:
            fallback_phone_casual_block = flatten_dynamic_block("system_note", phone_casual_directive)
            if fallback_phone_casual_block:
                dynamic_block_entries.append(
                    {
                        "key": "fallback_phone_casual",
                        "slot_key": None,
                        "text": fallback_phone_casual_block,
                    }
                )

        if formatted_voice_directive and not voice_directive_injected:
            fallback_voice_block = flatten_dynamic_block("system_note", formatted_voice_directive)
            if fallback_voice_block:
                dynamic_block_entries.append(
                    {
                        "key": "fallback_voice_directive",
                        "slot_key": None,
                        "text": fallback_voice_block,
                    }
                )

        static_text = "\n\n".join(static_blocks)
        system_prompt = _rebuild_system_prompt(static_text, dynamic_block_entries)

        if defer_budget_enforcement:
            live_vision_tokens = _recompute_vision_stats_from_messages(
                messages,
                image_part_meta,
                vision_stats,
            )
            total_estimated_tokens = (
                estimate_tokens(system_prompt)
                + _measure_messages_text_tokens(messages)
                + live_vision_tokens
            )
            context_budget_meta = {
                "max_input_tokens": context_max_input_tokens,
                "estimated_input_tokens": total_estimated_tokens,
                "budget_trimmed_images": 0,
                "budget_trimmed_messages": 0,
                "budget_trimmed_dynamic_blocks": 0,
                "budget_exceeded": False,
            }
        else:
            (
                system_prompt,
                dynamic_block_entries,
                messages,
                history_summary_text,
                total_estimated_tokens,
                context_budget_meta,
            ) = _enforce_input_token_budget(
                static_text=static_text,
                dynamic_block_entries=dynamic_block_entries,
                messages=messages,
                history_summary_text=history_summary_text,
                vision_stats=vision_stats,
                image_part_meta=image_part_meta,
                slot_manifests=slot_manifests,
                window_bridge_meta=window_bridge_meta,
                dropped_items=dropped_items,
                context_max_input_tokens=context_max_input_tokens,
                character_id=character_id,
                dry_run=dry_run,
            )
            if context_budget_meta["budget_trimmed_dynamic_blocks"] > 0:
                recomputed_mem_ids: list[int] = []
                for sm in slot_manifests:
                    if sm.get("slot_key") in ("relevant_memories", "memory_briefing"):
                        recomputed_mem_ids.extend(sm.get("recalled_ids") or [])
                final_recalled_memory_ids = _dedupe_int_ids(recomputed_mem_ids)

        total_chars = len(system_prompt) + len(history_summary_text)
        manifest: dict[str, Any] = {
            "channel": channel,
            "character_id": character_id,
            "room_id": active_room_id,
            "room_key": room_key,
            "total_chars": total_chars,
            "estimated_tokens": total_estimated_tokens,
            "route_layer": memory_recall.route_layer if memory_recall is not None else None,
            "recalled_memory_ids": final_recalled_memory_ids,
            "should_curate": bool(memory_recall.should_curate) if memory_recall is not None else False,
            "degraded_to_fts": bool(memory_recall.degraded_to_fts) if memory_recall is not None else False,
            "blocked_candidates": (
                list(memory_recall.blocked_candidates or []) if memory_recall is not None else []
            ),
            "slots": slot_manifests,
            "dropped_items": dropped_items,
            "vision": vision_stats,
            "window_bridge_summary": window_bridge_meta,
            "context_budget": context_budget_meta,
            "voice_directive": formatted_voice_directive or None,
            "phone_casual_mode": phone_casual_active,
        }

        if not defer_budget_enforcement and context_budget_meta["budget_exceeded"] and not dry_run:
            raise AppError(
                "ERR_CONTEXT_BUDGET_EXCEEDED",
                f"当前上下文估算 {total_estimated_tokens} tokens 超出上限 {context_max_input_tokens}，"
                "请调高「单次输入 Token 硬上限」或精简人设/世界书",
                status_code=400,
                detail=dict(context_budget_meta),
            )

        return ComposedPrompt(
            system_prompt=system_prompt,
            messages=messages,
            manifest=manifest,
            _budget_state={
                "static_text": static_text,
                "dynamic_block_entries": dynamic_block_entries,
                "image_part_meta": image_part_meta,
                "context_max_input_tokens": context_max_input_tokens,
                "character_id": character_id,
                "history_summary_text": history_summary_text,
                "dry_run": dry_run,
            },
        )

    async def _render_static_slot(
        self,
        *,
        slot_key: str,
        slot_row: Any,
        character_id: str,
        char_name: str,
        persona_raw: str,
        user_name: str,
        user_desc: str,
        town_world_prompt: str,
        scope_place_id: str | None,
        scope_room_id: str | None,
        max_chars: int | None,
        active_world_id: str | None = None,
        wb_result: Any = None,
        wb_static_dropped: list[dict[str, Any]] | None = None,
        memory_recall: Any = None,
    ) -> tuple[str, bool, list[dict[str, Any]]]:
        dropped: list[dict[str, Any]] = []

        if slot_key == "persona":
            # Byte-for-byte faithful: NEVER strip() and NEVER wrap!
            rendered = substitute_template_vars(
                persona_raw,
                user_name=user_name,
                char_name=char_name,
            )
            rendered, truncated = _truncate_text(rendered, max_chars)
            return rendered, truncated, dropped

        if slot_key == "user_persona":
            name_clean = user_name.strip()
            desc_clean = user_desc.strip()
            if not desc_clean and name_clean in ("", "你"):
                return "", False, dropped
            lines = ["【用户资料】"]
            if name_clean:
                lines.append(f"称呼：{name_clean}")
            if desc_clean:
                lines.append(desc_clean)
            rendered = substitute_template_vars(
                "\n".join(lines),
                user_name=user_name,
                char_name=char_name,
            )
            rendered, truncated = _truncate_text(rendered, max_chars)
            if truncated:
                dropped.append({"source": "user_persona", "reason": "slot_max_chars_exceeded"})
            return rendered, truncated, dropped

        if slot_key == "char_core_card":
            budget = max_chars if (max_chars is not None and max_chars > 0) else 600
            if memory_recall is not None:
                cards_list = list(getattr(memory_recall, "core_cards", None) or [])
                if cards_list:
                    return self._format_core_cards(
                        cards_list,
                        user_name=user_name,
                        char_name=char_name,
                        budget=budget,
                    )
                raw_cc_text = str(getattr(memory_recall, "core_cards_text", "") or "")
                if not raw_cc_text.strip():
                    return "", False, dropped
                safe_cc = escape_angle_brackets(
                    substitute_template_vars(raw_cc_text, user_name=user_name, char_name=char_name)
                )
                if not safe_cc.startswith("【核心人物卡】"):
                    safe_cc = f"【核心人物卡】\n{safe_cc}"
                rendered, truncated = _truncate_text(safe_cc, budget)
                if truncated:
                    dropped.append({"source": "char_core_card", "reason": "slot_max_chars_exceeded"})
                return rendered, truncated, dropped

            cards = await self.db.fetchall(
                """
                SELECT id, label, kind, content, priority
                FROM character_core_cards
                WHERE character_id = ? AND enabled = 1
                ORDER BY priority DESC, id ASC
                """,
                (character_id,),
            )
            if not cards:
                return "", False, dropped
            return self._format_core_cards(
                cards,
                user_name=user_name,
                char_name=char_name,
                budget=budget,
            )

        if slot_key == "town_world":
            if not town_world_prompt or town_world_prompt.strip() == "":
                return "", False, dropped
            rendered = substitute_template_vars(
                town_world_prompt,
                user_name=user_name,
                char_name=char_name,
            )
            rendered, truncated = _truncate_text(rendered, max_chars)
            if truncated:
                dropped.append({"source": "town_world", "reason": "slot_max_chars_exceeded"})
            return rendered, truncated, dropped

        if slot_key == "wb_static":
            if wb_result is not None:
                if wb_static_dropped:
                    dropped.extend(wb_static_dropped)
                raw_static = str(wb_result.static_text or "")
                if not raw_static.strip():
                    return "", False, dropped
                rendered = substitute_template_vars(
                    raw_static,
                    user_name=user_name,
                    char_name=char_name,
                )
                rendered, truncated = _truncate_text(rendered, max_chars)
                if truncated:
                    dropped.append({"source": "wb_static", "reason": "slot_max_chars_exceeded"})
                return rendered, truncated, dropped

            resolved_wid = active_world_id or await get_active_world_id(self.db)
            entries = await self.db.fetchall(
                """
                SELECT wb.id, wb.name, wb.content, wb.priority
                FROM worldbook_entries wb
                LEFT JOIN town_places tp_p ON tp_p.id = wb.scope_place_id
                LEFT JOIN rooms r_s ON r_s.id = wb.scope_room_id
                LEFT JOIN town_places tp_r ON tp_r.id = r_s.place_id
                WHERE wb.enabled = 1
                  AND wb.trigger_mode = 'constant'
                  AND wb.insertion_slot = 'static_prefix'
                  AND (wb.scope_world_id IS NULL OR TRIM(wb.scope_world_id) = '' OR wb.scope_world_id = ?)
                  AND (wb.scope_character_id IS NULL OR wb.scope_character_id = ?)
                  AND (wb.scope_place_id IS NULL OR (wb.scope_place_id = ? AND tp_p.world_id = ?))
                  AND (wb.scope_room_id IS NULL OR (wb.scope_room_id = ? AND tp_r.world_id = ?))
                ORDER BY wb.priority ASC, wb.id ASC
                """,
                (resolved_wid, character_id, scope_place_id, resolved_wid, scope_room_id, resolved_wid),
            )
            if not entries:
                return "", False, dropped

            parts = []
            used = 0
            truncated = False
            for entry in entries:
                piece = substitute_template_vars(
                    str(entry["content"]),
                    user_name=user_name,
                    char_name=char_name,
                )
                if not piece.strip():
                    continue
                sep = 1 if parts else 0
                if max_chars is not None and max_chars > 0 and (used + sep + len(piece) > max_chars):
                    truncated = True
                    dropped.append(
                        {"source": f"wb_static:{entry['id']}", "reason": "slot_max_chars_exceeded"}
                    )
                    continue
                parts.append(piece)
                used += sep + len(piece)

            return "\n".join(parts), truncated, dropped

        if slot_key == "custom_text":
            tpl = slot_row["template_text"] or ""
            if tpl.strip() == "":
                return "", False, dropped
            rendered = substitute_template_vars(
                tpl,
                user_name=user_name,
                char_name=char_name,
            )
            rendered, truncated = _truncate_text(rendered, max_chars)
            if truncated:
                dropped.append({"source": "custom_text", "reason": "slot_max_chars_exceeded"})
            return rendered, truncated, dropped

        # Fallback for any future static slot with template_text
        tpl = slot_row["template_text"] or ""
        if tpl.strip() == "":
            return "", False, dropped
        rendered = substitute_template_vars(tpl, user_name=user_name, char_name=char_name)
        rendered, truncated = _truncate_text(rendered, max_chars)
        return rendered, truncated, dropped

    @staticmethod
    def _format_core_cards(
        cards: Any,
        *,
        user_name: str,
        char_name: str,
        budget: int,
    ) -> tuple[str, bool, list[dict[str, Any]]]:
        """Render character core cards cleanly into static_prefix with angle-bracket escaping."""
        dropped: list[dict[str, Any]] = []
        parts: list[str] = ["【核心人物卡】"]
        used = len(parts[0])
        truncated = False

        for card in cards:
            safe_label = escape_angle_brackets(
                substitute_template_vars(str(card["label"]), user_name=user_name, char_name=char_name)
            )
            safe_content = escape_angle_brackets(
                substitute_template_vars(str(card["content"]), user_name=user_name, char_name=char_name)
            )
            line = f"- {safe_label}：{safe_content}"
            if used + 1 + len(line) > budget:
                remaining = budget - used - 1
                if len(parts) == 1 and remaining > 0:
                    parts.append(line[:remaining])
                truncated = True
                dropped.append(
                    {
                        "source": f"core_card:{card['id']}:{card['label']}",
                        "reason": "slot_max_chars_exceeded",
                    }
                )
                continue
            parts.append(line)
            used += 1 + len(line)

        if len(parts) == 1:
            return "", truncated, dropped
        return "\n".join(parts), truncated, dropped

    async def _render_unread_peer_dynamics(
        self,
        *,
        character_id: str,
        room_key: str | None,
        active_room_id: str | None,
        local_tz: ZoneInfo,
        reference_local_date: date | None = None,
        active_world_id: str | None = None,
        active_world_created_at: str | None = None,
    ) -> str:
        """Load up to 10 unread visible active-world peer/backstage records for <current_state>."""
        resolved_world_id = (
            str(active_world_id).strip()
            if isinstance(active_world_id, str) and active_world_id.strip()
            else await get_active_world_id(self.db)
        )
        resolved_world_created_at = (
            str(active_world_created_at).strip()
            if isinstance(active_world_created_at, str) and active_world_created_at.strip()
            else await _load_world_created_at(self.db, resolved_world_id)
        )

        if room_key:
            cursor_row = await self.db.fetchone(
                """
                SELECT MAX(last_seen_seq) AS seq
                FROM character_read_cursors
                WHERE character_id = ? AND scope_key IN (?, 'global')
                """,
                (character_id, room_key),
            )
        else:
            cursor_row = await self.db.fetchone(
                """
                SELECT MAX(last_seen_seq) AS seq
                FROM character_read_cursors
                WHERE character_id = ? AND scope_key = 'global'
                """,
                (character_id,),
            )
        last_seen_seq = int(cursor_row["seq"]) if (cursor_row is not None and cursor_row["seq"] is not None) else 0

        target_limit = 10
        page_size = 50
        cursor_before_seq: int | None = None
        kept_desc: list[Any] = []
        world_prefilter_clause = (
            """
                  AND (
                    tp.world_id = ?
                    OR tp.world_id IS NULL
                    OR (
                      COALESCE(tm.channel, '') NOT IN ('in_person', 'backstage')
                      AND (tm.room_key = 'phone:group' OR tm.room_key LIKE 'phone:dm:%')
                    )
                  )
            """
            if resolved_world_id
            else ""
        )

        # Unbounded cursor pagination over (last_seen_seq, cursor_before_seq) with SQL room-world
        # pre-filtering: skips cross-world live rooms directly in SQL and scans until `target_limit`
        # valid active-world/shared records are collected or the unread interval is exhausted.
        while True:
            seq_clause = "AND tm.seq < ?" if cursor_before_seq is not None else ""
            params: list[Any] = [last_seen_seq]
            if cursor_before_seq is not None:
                params.append(cursor_before_seq)
            params.extend(
                [
                    character_id,
                    character_id,
                    room_key,
                    room_key,
                    active_room_id,
                    active_room_id,
                ]
            )
            if resolved_world_id:
                params.append(resolved_world_id)
            params.append(page_size)
            rows = await self.db.fetchall(
                f"""
                SELECT tm.id, tm.seq, tm.channel, tm.room_key, tm.room_id,
                       tm.sender_type, tm.sender_id, tm.visible_char_ids_json,
                       tm.content, tm.metadata_json, tm.created_at,
                       c.name AS sender_name,
                       r.name AS room_name,
                       tp.name AS place_name,
                       tp.world_id AS room_world_id
                FROM timeline_messages tm
                LEFT JOIN characters c ON c.id = tm.sender_id AND tm.sender_type = 'character'
                LEFT JOIN rooms r ON r.id = tm.room_id
                LEFT JOIN town_places tp ON tp.id = r.place_id
                WHERE tm.recalled_at IS NULL
                  AND tm.seq > ?
                  {seq_clause}
                  AND tm.sender_type = 'character'
                  AND EXISTS (
                    SELECT 1 FROM json_each(tm.visible_char_ids_json)
                    WHERE json_each.value = ?
                  )
                  AND (
                    tm.channel = 'backstage'
                    OR (
                      tm.sender_id != ?
                      AND (
                        (? IS NOT NULL AND tm.room_key = ?)
                        OR (? IS NOT NULL AND tm.room_id = ?)
                      )
                    )
                  )
                  {world_prefilter_clause}
                ORDER BY tm.seq DESC
                LIMIT ?
                """,
                tuple(params),
            )
            if not rows:
                break

            room_world_map: dict[str, str] = {}
            missing_room_ids: set[str] = set()
            scene_ids: set[str] = set()
            for row in rows:
                if not (
                    _is_shared_phone_room_key(row["room_key"])
                    and str(row["channel"] or "").strip() not in ("in_person", "backstage")
                ):
                    row_rid = (
                        str(row["room_id"]).strip()
                        if (row["room_id"] is not None and not isinstance(row["room_id"], bool))
                        else ""
                    )
                    row_rwid = str(row["room_world_id"] or "").strip()
                    if row_rid:
                        if row_rwid:
                            room_world_map[row_rid] = row_rwid
                        else:
                            missing_room_ids.add(row_rid)
                sids, _ = _extract_msg_directed_scene_ids(
                    {"room_key": row["room_key"], "metadata_json": row["metadata_json"]},
                    authoritative_db=True,
                )
                scene_ids.update(sids)

            if missing_room_ids:
                room_world_map.update(await _load_room_world_map(self.db, missing_room_ids))
            scene_world_map = await _load_directed_scene_world_map(self.db, scene_ids)

            for row in rows:
                try:
                    vis = json.loads(row["visible_char_ids_json"] or "[]")
                except (TypeError, ValueError):
                    vis = []
                if character_id not in vis:
                    continue

                row_dict = {
                    "id": row["id"],
                    "seq": row["seq"],
                    "channel": row["channel"],
                    "room_key": row["room_key"],
                    "room_id": row["room_id"],
                    "metadata_json": row["metadata_json"],
                }
                ok_world, world_reason = _check_msg_world_ownership(
                    row_dict,
                    target_world_id=resolved_world_id,
                    target_world_created_at=resolved_world_created_at,
                    room_world_map=room_world_map,
                    scene_world_map=scene_world_map,
                    authoritative_db=True,
                )
                if not ok_world:
                    logger.info(
                        "Excluded cross-world/orphan unread peer dynamic id=%r seq=%r "
                        "channel=%r room_key=%r for character_id=%s active_world_id=%s (%s)",
                        row["id"],
                        row["seq"],
                        row["channel"],
                        row["room_key"],
                        character_id,
                        resolved_world_id,
                        world_reason,
                    )
                    continue

                raw_text = " ".join(str(row["content"] or "").split())
                if not raw_text:
                    continue
                kept_desc.append((row, raw_text))
                if len(kept_desc) >= target_limit:
                    break

            if len(kept_desc) >= target_limit or len(rows) < page_size:
                break
            oldest_seq = int(rows[-1]["seq"])
            if oldest_seq <= last_seen_seq:
                break
            if cursor_before_seq is not None and oldest_seq >= cursor_before_seq:
                break
            cursor_before_seq = oldest_seq

        if not kept_desc:
            return ""

        # Render chronologically (seq ASC)
        lines: list[str] = []
        for row, raw_text in reversed(kept_desc):
            hhmm = _format_local_hhmm(
                row["created_at"],
                local_tz,
                reference_local_date=reference_local_date,
            )
            is_self_sender = str(row["sender_id"] or "") == character_id
            peer_name = "我" if is_self_sender else str(row["sender_name"] or row["sender_id"])
            if row["channel"] == "backstage":
                place_name = str(row["place_name"] or "")
                room_name = str(row["room_name"] or "")
                loc_label = f"{place_name}·{room_name}" if (place_name and room_name) else (room_name or place_name or "房间")
                lines.append(f"[{hhmm} · 幕后·{loc_label} · {peer_name}] {raw_text}")
            elif row["channel"] == "phone":
                phone_label = format_phone_channel_label(row["room_key"])
                lines.append(f"[{hhmm} · {phone_label} · {peer_name}] {raw_text}")
            else:
                lines.append(f"[{hhmm} · 同房同伴 · {peer_name}] {raw_text}")

        if not lines:
            return ""
        return "未读同伴动态：\n" + "\n".join(lines)

    async def _load_phone_group_peers(
        self,
        *,
        character_id: str,
        group_members: Sequence[str | dict[str, Any]] | None = None,
    ) -> list[dict[str, str]]:
        """Load other group members (id, name, sleep_state) for phone:group <live_state>."""
        if group_members is not None:
            ordered_ids: list[str] = []
            seen: set[str] = set()
            provided_meta: dict[str, dict[str, str]] = {}
            for item in group_members:
                if isinstance(item, dict):
                    cid = str(item.get("id") or item.get("character_id") or "").strip()
                    if not cid or cid == character_id or cid in seen:
                        continue
                    seen.add(cid)
                    ordered_ids.append(cid)
                    provided_meta[cid] = {
                        "name": str(item.get("name") or "").strip(),
                        "sleep_state": str(item.get("sleep_state") or "").strip(),
                    }
                else:
                    cid = str(item or "").strip()
                    if not cid or cid == character_id or cid in seen:
                        continue
                    seen.add(cid)
                    ordered_ids.append(cid)

            if not ordered_ids:
                return []

            placeholders = ",".join("?" for _ in ordered_ids)
            rows = await self.db.fetchall(
                f"""
                SELECT c.id, c.name, COALESCE(cs.sleep_state, 'awake') AS sleep_state
                FROM characters c
                LEFT JOIN character_states cs ON cs.character_id = c.id
                WHERE c.id IN ({placeholders}) AND c.enabled = 1
                ORDER BY c.sort_order ASC, c.id ASC
                """,
                ordered_ids,
            )
            by_id = {str(r["id"]): r for r in rows}
            peers: list[dict[str, str]] = []
            for r in rows:
                cid = str(r["id"])
                meta = provided_meta.get(cid, {})
                peers.append(
                    {
                        "id": cid,
                        "name": meta.get("name") or str(r["name"] or cid),
                        "sleep_state": meta.get("sleep_state") or str(r["sleep_state"] or "awake").strip(),
                    }
                )
            for cid in ordered_ids:
                if cid not in by_id and cid in provided_meta and provided_meta[cid].get("name"):
                    peers.append(
                        {
                            "id": cid,
                            "name": provided_meta[cid]["name"],
                            "sleep_state": provided_meta[cid].get("sleep_state") or "awake",
                        }
                    )
            return peers

        rows = await self.db.fetchall(
            """
            SELECT c.id, c.name, COALESCE(cs.sleep_state, 'awake') AS sleep_state
            FROM characters c
            LEFT JOIN character_states cs ON cs.character_id = c.id
            WHERE c.enabled = 1 AND c.id != ?
            ORDER BY c.sort_order ASC, c.id ASC
            """,
            (character_id,),
        )
        return [
            {
                "id": str(r["id"]),
                "name": str(r["name"] or r["id"]),
                "sleep_state": str(r["sleep_state"] or "awake").strip(),
            }
            for r in rows
        ]

    async def _load_active_fridge_notes(self, now_utc: datetime) -> list[str]:
        """Load up to 3 non-expired fridge notes from system_config.fridge_notes_json."""
        try:
            raw = await self.db.get_config(_FRIDGE_NOTES_CONFIG_KEY, None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed loading system_config.%s: %s", _FRIDGE_NOTES_CONFIG_KEY, exc)
            return []
        if raw is None:
            return []
        parsed = raw
        if isinstance(raw, str):
            cleaned = raw.strip()
            if not cleaned:
                return []
            try:
                parsed = json.loads(cleaned)
            except (TypeError, ValueError) as exc:
                logger.warning("Corrupted JSON in system_config.%s: %s", _FRIDGE_NOTES_CONFIG_KEY, exc)
                return []
        if not isinstance(parsed, list):
            logger.warning(
                "Expected JSON list in system_config.%s, got %s; ignoring",
                _FRIDGE_NOTES_CONFIG_KEY,
                type(parsed).__name__,
            )
            return []

        now_aware = (
            now_utc.astimezone(timezone.utc)
            if now_utc.tzinfo is not None
            else now_utc.replace(tzinfo=timezone.utc)
        )
        notes: list[str] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            exp_dt = _parse_iso_utc_optional(item.get("expires_at"))
            if exp_dt is None:
                logger.debug("Skipping fridge note with missing/invalid expires_at: %r", item.get("id"))
                continue
            if exp_dt <= now_aware:
                continue
            text = " ".join(str(item.get("text") or "").split()).strip()
            if not text:
                continue
            if len(text) > _FRIDGE_NOTE_MAX_CHARS:
                text = text[: _FRIDGE_NOTE_MAX_CHARS - 1].rstrip() + "…"
            notes.append(text)
            if len(notes) >= _FRIDGE_NOTES_MAX_ITEMS:
                break
        return notes

    async def _has_room_activity_after_entry(
        self,
        room_id: str,
        entry_ts: float,
        *,
        raw_hist_rows: list[dict[str, Any]] | None = None,
        current_user_message: dict[str, Any] | None = None,
    ) -> bool:
        """Return True if the room already has an earlier in-person message newer than the user's room entry."""
        if entry_ts >= 1_000_000_000.0:
            entry_utc_ts = float(entry_ts)
        else:
            # Support custom stubs returning time.monotonic() values
            entry_utc_ts = time.time() - max(0.0, time.monotonic() - float(entry_ts))

        room_key = f"room:{room_id}"
        try:
            rows = await self.db.fetchall(
                """
                SELECT id, sender_type, created_at
                FROM timeline_messages
                WHERE recalled_at IS NULL
                  AND channel = 'in_person'
                  AND (room_id = ? OR room_key = ?)
                ORDER BY seq DESC
                LIMIT 6
                """,
                (room_id, room_key),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed checking recent room activity for room_id=%s: %s", room_id, exc)
            return True

        current_msg_id = (
            current_user_message.get("id")
            if isinstance(current_user_message, dict) and current_user_message.get("id") is not None
            else None
        )
        newer_rows: list[Any] = []
        for row in rows:
            if current_msg_id is not None and int(row["id"]) == int(current_msg_id):
                continue
            dt = _parse_iso_utc_optional(row["created_at"])
            if dt is not None and dt.timestamp() >= entry_utc_ts:
                newer_rows.append(row)

        if not newer_rows:
            return False

        # When caller passes current_user_message separately, any saved DB message newer than entry_ts counts.
        if current_user_message is not None:
            return True

        # In real TurnOrchestrator flow, the user's opening message is persisted right before build().
        # Treat it as the opening turn ONLY when there is no character/system message after entry_ts
        # and the single newer user message is the trailing message currently being answered.
        if any(str(r["sender_type"] or "") != "user" for r in newer_rows):
            return True
        if len(newer_rows) == 1 and raw_hist_rows:
            last_hist = raw_hist_rows[-1]
            if (
                last_hist.get("sender_type") == "user"
                and last_hist.get("id") is not None
                and int(last_hist["id"]) == int(newer_rows[0]["id"])
            ):
                return False
        return True

    async def _resolve_heading_peer_names(
        self,
        heading_ids: list[str],
    ) -> list[str]:
        """Resolve enabled character display names for characters currently walking toward a room."""
        clean_ids = [cid for cid in dict.fromkeys(heading_ids) if cid]
        if not clean_ids:
            return []
        name_by_id: dict[str, str] = {}
        try:
            ph = ",".join("?" for _ in clean_ids)
            rows = await self.db.fetchall(
                f"SELECT id, name FROM characters WHERE enabled = 1 AND id IN ({ph})",
                tuple(clean_ids),
            )
            for row in rows:
                name_by_id[str(row["id"])] = str(row["name"] or row["id"]).strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed resolving heading character names: %s", exc)

        resolved: list[str] = []
        for cid in clean_ids:
            name = name_by_id.get(cid)
            if not name and self.transit_service is not None:
                get_tr = getattr(self.transit_service, "get_transit", None)
                if callable(get_tr):
                    try:
                        tr = get_tr(cid)
                        if isinstance(tr, dict) and tr.get("character_name"):
                            name = str(tr["character_name"]).strip()
                    except Exception:  # noqa: BLE001
                        pass
            if name:
                resolved.append(name)
        return resolved

    async def _render_live_state_body(
        self,
        *,
        character_id: str,
        char_name: str,
        user_name: str,
        channel: str,
        state_row: Any,
        char_loc: dict[str, Any] | None,
        active_loc: dict[str, Any] | None,
        user_loc: dict[str, Any] | None,
        local_tz: ZoneInfo,
        now_utc: datetime | None,
        extra_text: str,
        latest_user_text: str = "",
        last_history_dt: datetime | None = None,
        effective_now_utc: datetime | None = None,
        room_key: str | None = None,
        group_members: Sequence[str | dict[str, Any]] | None = None,
        world_name: str = "潮汐小镇",
        active_world_id: str | None = None,
        memory_route_layer: str | None = None,
        raw_hist_rows: list[dict[str, Any]] | None = None,
        current_user_message: dict[str, Any] | None = None,
        phone_casual_mode: bool | None = None,
        dry_run: bool = False,
    ) -> tuple[str, str]:
        resolved_now_utc = effective_now_utc or now_utc or datetime.now(timezone.utc)
        current_dt = resolved_now_utc.astimezone(local_tz)
        local_date_str = current_dt.strftime("%Y-%m-%d")
        weekday = _WEEKDAY_CN[current_dt.weekday()]
        lines: list[str] = [
            f"当前时间：{current_dt.strftime('%Y-%m-%d %H:%M')}（{weekday}）"
        ]
        sleep_gate_on = await is_sleep_gate_enabled(self.db)
        is_phone_in_transit = False

        if channel == "in_person":
            loc = active_loc or char_loc or user_loc
            place_name = loc["place_name"] if loc else world_name
            room_name = loc["room_name"] if loc else "房间"
            target_room_id = loc["room_id"] if loc else None
            just_entered_clause = ""
            if target_room_id and self.map_service is not None:
                get_entry_fn = getattr(self.map_service, "get_recent_user_entry", None)
                if callable(get_entry_fn):
                    try:
                        entry_ts = get_entry_fn(target_room_id, window_seconds=_USER_ENTRY_WINDOW_SECONDS)
                    except TypeError:
                        entry_ts = get_entry_fn(target_room_id, _USER_ENTRY_WINDOW_SECONDS)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("MapService.get_recent_user_entry failed: %s", exc)
                        entry_ts = None
                    if entry_ts is not None:
                        has_newer = await self._has_room_activity_after_entry(
                            target_room_id,
                            float(entry_ts),
                            raw_hist_rows=raw_hist_rows,
                            current_user_message=current_user_message,
                        )
                        if not has_newer:
                            just_entered_clause = f"，{user_name}刚刚推门走进房间"
            lines.append(
                f"此刻你与{user_name}正面对面同处「{place_name} · {room_name}」{just_entered_clause}。"
            )

            if loc and loc["place_description"]:
                lines.append(f"地点环境：{loc['place_description']}")
            if loc and loc["room_description"]:
                lines.append(f"房间环境：{loc['room_description']}")

            # Layer 3: who else is in the same room (with sleep_state & brief current outfit when available)
            peers: list[Any] = []
            if loc and loc["room_id"]:
                peers = await self.db.fetchall(
                    """
                    SELECT c.id, c.name, cs.activity_text, cs.current_outfit_json, cs.sleep_state
                    FROM character_states cs
                    JOIN characters c ON c.id = cs.character_id
                    WHERE cs.room_id = ? AND c.enabled = 1 AND c.id != ?
                    ORDER BY c.sort_order ASC, c.id ASC
                    """,
                    (loc["room_id"], character_id),
                )
            if peers:
                peer_entries: list[str] = []
                has_asleep_peer = False
                for p in peers:
                    activity_label = p["activity_text"] or "在场"
                    peer_sleep = str(p["sleep_state"] or "awake").strip()
                    if sleep_gate_on and peer_sleep == "asleep":
                        has_asleep_peer = True
                        sleep_badge = "（正在熟睡）"
                    elif peer_sleep == "drowsy":
                        sleep_badge = "（迷糊犯困）"
                    else:
                        sleep_badge = ""
                        if not sleep_gate_on and peer_sleep == "asleep" and activity_label in (
                            "睡觉",
                            "熟睡",
                            "正在熟睡",
                            "在卧室熟睡",
                        ):
                            activity_label = "在场"
                    peer_outfit_line = ""
                    try:
                        parsed_peer_outfit = _parse_outfit_json(p["current_outfit_json"])
                        if parsed_peer_outfit is not None:
                            peer_outfit_line = wardrobe_store.format_outfit_one_line(
                                parsed_peer_outfit,
                                max_chars=48,
                            )
                        if not peer_outfit_line:
                            fallback_peer_outfit = await wardrobe_store.get_current_outfit(
                                self.db,
                                str(p["id"]),
                                local_date=local_date_str,
                            )
                            if fallback_peer_outfit is not None:
                                peer_outfit_line = wardrobe_store.format_outfit_one_line(
                                    fallback_peer_outfit,
                                    max_chars=48,
                                )
                    except Exception as exc:
                        logger.warning("Peer outfit lookup failed for %s: %s", p["id"], exc)

                    if sleep_badge:
                        if peer_outfit_line:
                            peer_entries.append(
                                f"{p['name']}{sleep_badge}（{activity_label} · 身穿：{peer_outfit_line}）"
                            )
                        elif activity_label in ("在场", "睡觉", "熟睡", "正在熟睡", "迷糊犯困"):
                            peer_entries.append(f"{p['name']}{sleep_badge}")
                        else:
                            peer_entries.append(f"{p['name']}{sleep_badge}（{activity_label}）")
                    elif peer_outfit_line:
                        peer_entries.append(f"{p['name']}（{activity_label} · 身穿：{peer_outfit_line}）")
                    else:
                        peer_entries.append(f"{p['name']}（{activity_label}）")
                peer_desc = "、".join(peer_entries)
                if has_asleep_peer:
                    lines.append(
                        f"同房在场人：除你和{user_name}外，还有 {peer_desc}（熟睡中的同伴听不见你们说话）。"
                    )
                else:
                    lines.append(f"同房在场人：除你和{user_name}外，还有 {peer_desc}。")
            else:
                lines.append(f"同房在场人：只有你和{user_name}。")

            if target_room_id and self.transit_service is not None:
                heading_fn = getattr(self.transit_service, "get_characters_heading_to", None)
                get_transit_fn = getattr(self.transit_service, "get_transit", None)
                if callable(heading_fn):
                    try:
                        raw_heading = heading_fn(target_room_id) or []
                        other_heading_ids = [
                            str(cid).strip()
                            for cid in raw_heading
                            if str(cid or "").strip() and str(cid).strip() != character_id
                        ]
                        dressing_heading_ids: list[str] = []
                        walking_heading_ids: list[str] = []
                        for cid in other_heading_ids:
                            tr_item: Any = None
                            if callable(get_transit_fn):
                                try:
                                    tr_item = get_transit_fn(cid)
                                except Exception:  # noqa: BLE001
                                    tr_item = None
                            if _is_transit_dressing(tr_item):
                                dressing_heading_ids.append(cid)
                            else:
                                walking_heading_ids.append(cid)
                        dressing_names = await self._resolve_heading_peer_names(dressing_heading_ids)
                        walking_names = await self._resolve_heading_peer_names(walking_heading_ids)
                        if dressing_names:
                            lines.append(f"{'、'.join(dressing_names)}正在整理穿衣，马上朝这边走来。")
                        if walking_names:
                            lines.append(f"{'、'.join(walking_names)}正朝这边走来，很快进门。")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Transit heading lookup failed for room=%s: %s",
                            target_room_id,
                            exc,
                        )
                if callable(get_transit_fn):
                    try:
                        self_transit = get_transit_fn(character_id)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Self transit lookup failed for char=%s: %s",
                            character_id,
                            exc,
                        )
                        self_transit = None
                    if (
                        isinstance(self_transit, dict)
                        and _is_transit_dressing(self_transit)
                        and (self_transit.get("to_room_name") or self_transit.get("to_place_name"))
                    ):
                        from_rid = str(self_transit.get("from_room_id") or "").strip()
                        if not from_rid or not target_room_id or from_rid == target_room_id:
                            same_place = bool(
                                self_transit.get("from_place_id")
                                and self_transit.get("from_place_id") == self_transit.get("to_place_id")
                            )
                            to_label = _format_transit_place(
                                self_transit.get("to_place_name"),
                                self_transit.get("to_room_name"),
                                omit_place=same_place,
                            )
                            dress_action = _format_dressing_action(
                                self_transit.get("dress_label"),
                                include_ongoing=False,
                            )
                            lines.append(f"你此刻正在{dress_action}，准备前往{to_label}。")
        else:
            if phone_casual_mode is None:
                resolved_phone_casual = parse_bool_config(
                    await self.db.get_config("phone_casual_mode", True),
                    default=True,
                )
            else:
                resolved_phone_casual = bool(phone_casual_mode)
            phone_casual_active = (channel == "phone") and resolved_phone_casual
            phone_cross_room_suffix = (
                "（勿描写跨房间直接肢体接触）。"
                if phone_casual_active
                else "（请保持自然的文字回复与你这头环境的描写，勿描写跨房间直接肢体接触）。"
            )
            phone_walking_suffix = (
                "（勿描写跨房间直接肢体接触）。"
                if phone_casual_active
                else "（请保持自然的文字回复与步行途中的状态，勿描写跨房间直接肢体接触）。"
            )
            phone_same_room_suffix = (
                "。"
                if phone_casual_active
                else "（请保持自然的文字回复与你这头环境的描写）。"
            )

            u_place = user_loc["place_name"] if user_loc else world_name
            u_room = user_loc["room_name"] if user_loc else "另一处房间"

            active_transit: dict[str, Any] | None = None
            if self.transit_service is not None:
                get_transit_fn = getattr(self.transit_service, "get_transit", None)
                if callable(get_transit_fn):
                    try:
                        cand_transit = get_transit_fn(character_id)
                        if isinstance(cand_transit, dict) and (
                            cand_transit.get("to_room_name") or cand_transit.get("to_place_name")
                        ):
                            active_transit = cand_transit
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Transit lookup failed for char=%s: %s", character_id, exc)

            if active_transit is not None:
                same_place = bool(
                    active_transit.get("from_place_id")
                    and active_transit.get("from_place_id") == active_transit.get("to_place_id")
                )
                from_label = _format_transit_place(
                    active_transit.get("from_place_name"),
                    active_transit.get("from_room_name"),
                    omit_place=same_place,
                )
                to_label = _format_transit_place(
                    active_transit.get("to_place_name"),
                    active_transit.get("to_room_name"),
                    omit_place=same_place,
                )
                if _is_transit_dressing(active_transit):
                    dress_action = _format_dressing_action(
                        active_transit.get("dress_label"),
                        include_ongoing=True,
                    )
                    from_room_id = str(
                        active_transit.get("from_room_id")
                        or (char_loc["room_id"] if char_loc else "")
                        or ""
                    ).strip()
                    user_room_id_val = str(user_loc["room_id"] if user_loc else "").strip()
                    same_room_as_user = bool(
                        from_room_id and user_room_id_val and from_room_id == user_room_id_val
                    )
                    if same_room_as_user:
                        lines.append(
                            f"你此刻仍在{from_label}，{dress_action}，收拾好后就会前往{to_label}。"
                            f"{user_name}此刻也正在同一房间，你们通过手机发消息联系"
                            f"{phone_same_room_suffix}"
                        )
                    else:
                        lines.append(
                            f"你此刻仍在{from_label}，{dress_action}，收拾好后就会前往{to_label}。"
                            f"{user_name}位于「{u_place} · {u_room}」，"
                            "你们不在同一个房间，正在通过手机发消息联系"
                            f"{phone_cross_room_suffix}"
                        )
                else:
                    is_phone_in_transit = True
                    lines.append(
                        f"你正从{from_label}步行前往{to_label}途中（马上就到），"
                        f"{user_name}位于「{u_place} · {u_room}」，"
                        "你们不在同一个房间，正在通过手机发消息联系"
                        f"{phone_walking_suffix}"
                    )
            else:
                c_place = char_loc["place_name"] if char_loc else world_name
                c_room = char_loc["room_name"] if char_loc else "自己的位置"
                lines.append(
                    f"此刻你位于「{c_place} · {c_room}」，{user_name}位于「{u_place} · {u_room}」，"
                    "你们不在同一个房间，正在通过手机发消息联系"
                    f"{phone_cross_room_suffix}"
                )

            if not is_phone_in_transit:
                if char_loc and char_loc["place_description"]:
                    lines.append(f"你所在地点环境：{char_loc['place_description']}")
                if char_loc and char_loc["room_description"]:
                    lines.append(f"你所在房间环境：{char_loc['room_description']}")

                # Strictly report only peers physically sharing THIS character's own room (zero cross-room leak).
                if char_loc and char_loc["room_id"]:
                    phone_room_peers = await self.db.fetchall(
                        """
                        SELECT c.id, c.name, cs.activity_text, cs.sleep_state
                        FROM character_states cs
                        JOIN characters c ON c.id = cs.character_id
                        WHERE cs.room_id = ? AND c.enabled = 1 AND c.id != ?
                        ORDER BY c.sort_order ASC, c.id ASC
                        """,
                        (char_loc["room_id"], character_id),
                    )
                    if phone_room_peers:
                        room_peer_entries: list[str] = []
                        for p in phone_room_peers:
                            peer_sleep = str(p["sleep_state"] or "awake").strip()
                            activity_label = str(p["activity_text"] or "").strip() or "在场"
                            if sleep_gate_on and peer_sleep == "asleep":
                                room_peer_entries.append(f"{p['name']}（正在熟睡）")
                            elif peer_sleep == "drowsy":
                                if activity_label in ("在场", "睡觉", "熟睡", "正在熟睡", "迷糊犯困"):
                                    room_peer_entries.append(f"{p['name']}（迷糊犯困）")
                                else:
                                    room_peer_entries.append(f"{p['name']}（迷糊犯困·{activity_label}）")
                            else:
                                if not sleep_gate_on and peer_sleep == "asleep" and activity_label in (
                                    "睡觉",
                                    "熟睡",
                                    "正在熟睡",
                                    "在卧室熟睡",
                                ):
                                    activity_label = "在场"
                                room_peer_entries.append(f"{p['name']}（{activity_label}）")
                        if room_peer_entries:
                            lines.append(f"此刻同房同伴：{'、'.join(room_peer_entries)}。")

            normalized_rk = str(room_key or "").strip()
            has_other_group_members = bool(
                group_members
                and any(
                    (
                        str(m.get("id") or m.get("character_id") or "").strip()
                        if isinstance(m, dict)
                        else str(m or "").strip()
                    )
                    not in ("", character_id)
                    for m in group_members
                )
            )
            if normalized_rk.startswith("phone:dm:"):
                if has_other_group_members:
                    logger.warning(
                        "Ignored group_members passed to phone DM room_key=%s for character=%s",
                        normalized_rk,
                        character_id,
                    )
            elif normalized_rk == "phone:group" or has_other_group_members:
                group_peers = await self._load_phone_group_peers(
                    character_id=character_id,
                    group_members=group_members,
                )
                if group_peers:
                    peer_entries: list[str] = []
                    has_asleep_peer = False
                    for peer in group_peers:
                        peer_sleep = peer["sleep_state"]
                        if sleep_gate_on and peer_sleep == "asleep":
                            has_asleep_peer = True
                            peer_entries.append(f"{peer['name']}（正在熟睡）")
                        elif peer_sleep == "drowsy":
                            peer_entries.append(f"{peer['name']}（在线·迷糊犯困）")
                        else:
                            peer_entries.append(f"{peer['name']}（在线）")
                    peer_desc = "、".join(peer_entries)
                    if has_asleep_peer:
                        lines.append(
                            f"当前群聊成员：除你和{user_name}外，还有 {peer_desc}（熟睡中的同伴暂未看手机）。"
                        )
                    else:
                        lines.append(f"当前群聊成员：除你和{user_name}外，还有 {peer_desc}。")
                else:
                    lines.append(f"当前群聊成员：只有你和{user_name}。")

        on_demand_timeline = ""
        if self.calendar_service is not None:
            cal_insert_idx = 1
            try:
                split_tag = getattr(self.calendar_service, "get_live_calendar_and_weather", None)
                if callable(split_tag):
                    cal_tag, weather_line = await split_tag(now_utc=now_utc)
                else:
                    cal_tag = await self.calendar_service.get_live_tag(now_utc=now_utc)
                    weather_line = ""
                if cal_tag:
                    label = "今日历法" if weather_line else "今日历法与天气"
                    lines.insert(cal_insert_idx, f"{label}：{cal_tag}（未被问及时不必刻意报时令）")
                    cal_insert_idx += 1
                if weather_line:
                    lines.insert(cal_insert_idx, f"当地天气：{weather_line}")
                    cal_insert_idx += 1
            except Exception as exc:
                logger.warning("Calendar live tag failed: %s", exc)

            # Guarantee today's anniversaries / important dates appear on their own concise line
            # and are never clipped away when brief_tag + weather exceeds 35 chars.
            get_ctx_fn = getattr(self.calendar_service, "get_today_context", None)
            if callable(get_ctx_fn):
                try:
                    try:
                        cal_ctx_res = get_ctx_fn(now_utc=now_utc)
                    except TypeError:
                        cal_ctx_res = get_ctx_fn()
                    cal_ctx = await cal_ctx_res if inspect.isawaitable(cal_ctx_res) else cal_ctx_res
                    if isinstance(cal_ctx, dict):
                        has_details = bool(cal_ctx.get("important_event_details"))
                        configured_dates: list[Any] | None = None
                        if not has_details and cal_ctx.get("important_events"):
                            raw_cfg_dates = await self.db.get_config("important_dates", [])
                            if isinstance(raw_cfg_dates, list):
                                configured_dates = raw_cfg_dates
                        anniversary_items = _format_today_important_events(
                            cal_ctx,
                            configured_dates=configured_dates,
                        )
                        if anniversary_items:
                            lines.insert(
                                cal_insert_idx,
                                f"今日纪念日/重要日子：{'；'.join(anniversary_items)}（自然提起即可）",
                            )
                except Exception as exc:
                    logger.warning("Calendar anniversary context failed: %s", exc)

        self_outfit_line = ""
        try:
            cur_outfit = await wardrobe_store.get_current_outfit(
                self.db,
                character_id,
                local_date=local_date_str,
            )
            if cur_outfit is None:
                cur_outfit = await wardrobe_store.get_current_outfit(self.db, character_id)
            if cur_outfit is not None:
                self_outfit_line = wardrobe_store.format_outfit_one_line(cur_outfit, max_chars=80)
        except Exception as exc:
            logger.warning("Current outfit lookup failed for %s: %s", character_id, exc)

        live_schedule_text = ""
        if self.schedule_service is not None:
            try:
                prev_fp = self._last_schedule_fp_by_char.get(character_id)
                sched_ctx = await self.schedule_service.build_prompt_schedule_context(
                    character_id,
                    latest_user_text,
                    prev_fingerprint=prev_fp,
                    now=now_utc,
                )
                if sched_ctx.get("fingerprint") and not dry_run:
                    self._last_schedule_fp_by_char[character_id] = str(sched_ctx["fingerprint"])
                if not self_outfit_line and sched_ctx.get("daily_outfit"):
                    self_outfit_line = str(sched_ctx["daily_outfit"]).strip()
                if sched_ctx.get("live_schedule_text"):
                    live_schedule_text = str(sched_ctx["live_schedule_text"])
                if sched_ctx.get("on_demand_timeline_text"):
                    on_demand_timeline = str(sched_ctx["on_demand_timeline_text"])
            except Exception as exc:
                logger.warning("Schedule prompt context failed for %s: %s", character_id, exc)

        if self_outfit_line:
            lines.append(f"当前穿搭：{self_outfit_line}")

        if live_schedule_text:
            lines.append(live_schedule_text)
        elif self.schedule_service is None and state_row is not None and state_row["activity_text"]:
            basis = state_row["activity_basis"] or "planned"
            lines.append(f"你此刻的状态：{state_row['activity_text']}（{basis}）")

        if self.state_service is not None:
            try:
                include_care_ctx = _should_include_care_context(memory_route_layer, latest_user_text)
                mood_line = await self.state_service.format_state_for_prompt(
                    character_id, include_care_context=include_care_ctx, now=now_utc
                )
                if mood_line:
                    lines.append(mood_line)
            except Exception as exc:
                logger.warning("State prompt formatting failed for %s: %s", character_id, exc)

        if self.tv_service is not None:
            target_room_id = (
                (active_loc["room_id"] if active_loc else None)
                if channel == "in_person"
                else (None if is_phone_in_transit else (char_loc["room_id"] if char_loc else None))
            )
            if target_room_id:
                try:
                    build_tv_fn = getattr(self.tv_service, "build_room_live_state", None)
                    if callable(build_tv_fn):
                        tv_live_res = build_tv_fn(
                            world_id=active_world_id or BUILTIN_TIDE_TOWN_WORLD_ID,
                            room_id=target_room_id,
                            channel=channel,
                        )
                        tv_live_text = (
                            await tv_live_res if inspect.isawaitable(tv_live_res) else tv_live_res
                        )
                        if isinstance(tv_live_text, str) and tv_live_text.strip():
                            clean_tv_live = tv_live_text.strip()
                            extra_norm = " ".join((extra_text or "").split())
                            tv_norm = " ".join(clean_tv_live.split())
                            if not extra_norm or tv_norm not in extra_norm:
                                lines.append(clean_tv_live)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "TV live state rendering failed for char=%s room=%s: %s",
                        character_id,
                        target_room_id,
                        exc,
                    )

        fridge_notes = await self._load_active_fridge_notes(resolved_now_utc)
        if fridge_notes:
            joined_notes = "；".join(f"「{note}」" for note in fridge_notes)
            lines.append(f"客厅冰箱贴留言（{user_name}留的小纸条）：{joined_notes}")

        if extra_text and extra_text.strip():
            lines.append(extra_text)

        if last_history_dt is not None:
            idle_delta = (resolved_now_utc - last_history_dt).total_seconds()
            idle_live_hint = format_idle_gap_hint(idle_delta, for_live_state=True)
            if idle_live_hint:
                lines.append(idle_live_hint)

        return "\n".join(lines), on_demand_timeline

    async def _load_room_context(
        self,
        room_id: str | None,
        *,
        world_id: str | None = None,
    ) -> dict[str, Any] | None:
        if not room_id:
            return None
        resolved_wid = world_id or await get_active_world_id(self.db)
        row = await self.db.fetchone(
            """
            SELECT r.id AS room_id,
                   r.name AS room_name,
                   r.description AS room_description,
                   tp.id AS place_id,
                   tp.name AS place_name,
                   tp.description AS place_description
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE r.id = ? AND tp.world_id = ?
            """,
            (room_id, resolved_wid),
        )
        if row is None:
            return None
        return {
            "room_id": row["room_id"],
            "room_name": row["room_name"],
            "room_description": row["room_description"] or "",
            "place_id": row["place_id"],
            "place_name": row["place_name"],
            "place_description": row["place_description"] or "",
        }

    async def _build_history_messages(
        self,
        *,
        character_id: str,
        hist_rows: list[dict[str, Any]],
        local_tz: ZoneInfo,
        vision_recent_turns: int,
        current_room_key: str | None = None,
        reference_local_date: date | None = None,
        blocked_reply_ids: set[int] | None = None,
        voice_meta_by_msg_id: dict[str, dict[str, Any]] | None = None,
        audio_duration_by_asset_id: dict[str, int] | None = None,
        character_name: str | None = None,
    ) -> tuple[
        list[dict[str, Any]],
        str,
        dict[str, Any],
        list[dict[str, Any]],
        dict[int, dict[str, Any]],
    ]:
        """Convert timeline rows into OpenAI-style chat messages with strict same-room vision decay & preprocessing."""
        normalized_current_rk = str(current_room_key or "").strip()
        keep_count = max(0, int(vision_recent_turns))

        # Strictly decay historical images by recent same-room USER turns (never keep old images alive across text turns).
        same_room_user_indices = [
            idx
            for idx, m in enumerate(hist_rows)
            if m.get("sender_type") == "user"
            and _is_same_room_for_vision(m, normalized_current_rk)
        ]
        recent_user_window: set[int] = (
            set(same_room_user_indices[-keep_count:]) if keep_count > 0 else set()
        )

        # Enforce per-request raw image cap (`max(keep_count, 4)`), keeping newest attachments first.
        max_raw_images = max(keep_count, 4) if keep_count > 0 else 0
        candidate_image_slots: list[tuple[int, int]] = []
        if max_raw_images > 0:
            for idx in same_room_user_indices:
                if idx not in recent_user_window:
                    continue
                row_atts = hist_rows[idx].get("attachments") or []
                for att_idx in range(len(row_atts)):
                    candidate_image_slots.append((idx, att_idx))
        allowed_image_slots: set[tuple[int, int]] = (
            set(candidate_image_slots[-max_raw_images:]) if max_raw_images > 0 else set()
        )

        messages: list[dict[str, Any]] = []
        summary_lines: list[str] = []
        dropped_items: list[dict[str, Any]] = []
        image_part_meta: dict[int, dict[str, Any]] = {}
        attached_image_count = 0
        degraded_image_count = 0
        degraded_message_ids: list[int] = []
        degraded_message_id_set: set[int] = set()
        vision_estimated_tokens = 0
        total_original_image_bytes = 0
        total_processed_image_bytes = 0
        animated_grid_count = 0
        compressed_image_count = 0
        prev_msg_dt: datetime | None = None

        def _mark_degraded_msg(raw_mid: Any) -> None:
            if raw_mid is None:
                return
            try:
                mid_int = int(raw_mid)
            except (TypeError, ValueError):
                return
            if mid_int not in degraded_message_id_set:
                degraded_message_id_set.add(mid_int)
                degraded_message_ids.append(mid_int)

        for idx, msg in enumerate(hist_rows):
            sender_type = msg["sender_type"]
            sender_id = msg["sender_id"]
            if sender_type == "system_event" and sender_id == "directed_scene":
                logger.debug(
                    "Skipped directed_scene system_event msg_id=%s from prompt history for character_id=%s",
                    msg.get("id"),
                    character_id,
                )
                continue

            is_self = sender_type == "character" and sender_id == character_id
            role = "assistant" if is_self else "user"
            merge_room_key = _resolve_msg_merge_room_key(msg)
            msg_room_key = str(msg.get("room_key") or "").strip()

            msg_created_at = msg.get("created_at")
            msg_dt = _parse_iso_utc_optional(msg_created_at)
            gap_hint = ""
            if prev_msg_dt is not None and msg_dt is not None:
                gap_hint = format_idle_gap_hint((msg_dt - prev_msg_dt).total_seconds())
            if msg_dt is not None:
                prev_msg_dt = msg_dt

            hhmm = _format_local_hhmm(
                msg_created_at,
                local_tz,
                reference_local_date=reference_local_date,
            )
            channel = msg.get("channel") or "in_person"
            raw_content = _format_history_voice_content(
                str(msg.get("content") or ""),
                msg,
                voice_meta_by_msg_id,
                audio_duration_by_asset_id,
            )

            if msg_room_key.startswith("phone:peer:"):
                peer_meta = _parse_message_metadata(msg.get("metadata_json"))
                if isinstance(msg.get("metadata"), dict):
                    peer_meta.update(msg["metadata"])
                meta_peer_name = str(peer_meta.get("directed_peer_name") or "").strip()
                if _LEADING_TIME_CHANNEL_PREFIX_RE.match(raw_content):
                    prefix = ""
                elif is_self:
                    peer_label = meta_peer_name or "同伴"
                    prefix = f"[{hhmm} · 你用手机私信给{peer_label}] "
                else:
                    sender_display = str(msg.get("sender_name") or "").strip()
                    self_name = str(character_name or "").strip()
                    if sender_display:
                        peer_label = sender_display
                    elif meta_peer_name and (not self_name or meta_peer_name != self_name):
                        peer_label = meta_peer_name
                    else:
                        peer_label = "同伴"
                    prefix = f"[{hhmm} · {peer_label}用手机私信你] "
            elif is_self:
                # Never wrap assistant's own history with [MM-DD HH:MM · ...] system prefixes:
                # stops the model from echoing phone/room tags while avoiding double-wrapping legacy rows.
                prefix = ""
            elif _LEADING_TIME_CHANNEL_PREFIX_RE.match(raw_content):
                # Legacy/already-tagged message content -> avoid double-wrapping.
                prefix = ""
            elif channel == "in_person":
                place_name = msg.get("place_name") or ""
                room_name = msg.get("room_name") or ""
                if place_name and room_name:
                    loc_label = f"{place_name}·{room_name}"
                else:
                    loc_label = room_name or place_name or "房间"

                if sender_type == "character":
                    peer_name = msg.get("sender_name") or sender_id
                    prefix = f"[{hhmm} · {loc_label}当面 · {peer_name}] "
                else:
                    prefix = f"[{hhmm} · {loc_label}当面] "
            else:
                phone_label = format_phone_channel_label(msg.get("room_key"))
                if sender_type == "character":
                    peer_name = msg.get("sender_name") or sender_id
                    prefix = f"[{hhmm} · {phone_label} · {peer_name}] "
                else:
                    prefix = f"[{hhmm} · {phone_label}] "

            attachments = msg.get("attachments") or []
            reply_to = msg.get("reply_to")
            quote_line = (
                _format_reply_quote_line(reply_to)
                if _is_reply_visible_to_character(msg, reply_to, character_id, blocked_reply_ids)
                else ""
            )

            if attachments and sender_type == "user":
                msg_id = msg.get("id")
                is_cross_channel_img = not _is_same_room_for_vision(msg, normalized_current_rk)
                if is_cross_channel_img:
                    single_placeholder = _format_cross_channel_image_placeholder(msg)
                    placeholders = " ".join(single_placeholder for _ in attachments)
                    logger.info(
                        "Isolated %d cross-channel image(s) on message_id=%s "
                        "(msg_room=%r != current_room=%r) for character_id=%s",
                        len(attachments),
                        msg_id,
                        str(msg.get("room_key") or "").strip() or None,
                        normalized_current_rk or None,
                        character_id,
                    )
                    degraded_text = (
                        f"{prefix}{raw_content} {placeholders}"
                        if raw_content
                        else f"{prefix}{placeholders}"
                    )
                    if quote_line:
                        degraded_text = f"{quote_line}\n{degraded_text}"
                    if gap_hint:
                        degraded_text = f"{gap_hint}\n{degraded_text}"
                    messages.append(
                        {"role": role, "content": degraded_text, "_room_key": merge_room_key}
                    )
                    summary_lines.append(f"{role}: {degraded_text}")

                    degraded_image_count += len(attachments)
                    _mark_degraded_msg(msg_id)
                    dropped_items.append(
                        {
                            "source": f"message:{msg_id}:image",
                            "reason": "cross_channel_image_isolated",
                        }
                    )
                elif idx not in recent_user_window:
                    placeholders = " ".join(
                        _attachment_degraded_placeholder(att) for att in attachments
                    )
                    logger.info(
                        "Degraded %d historical image(s) on message_id=%s beyond vision_recent_turns=%d "
                        "for character_id=%s",
                        len(attachments),
                        msg_id,
                        keep_count,
                        character_id,
                    )
                    degraded_text = (
                        f"{prefix}{raw_content} {placeholders}"
                        if raw_content
                        else f"{prefix}{placeholders}"
                    )
                    if quote_line:
                        degraded_text = f"{quote_line}\n{degraded_text}"
                    if gap_hint:
                        degraded_text = f"{gap_hint}\n{degraded_text}"
                    messages.append(
                        {"role": role, "content": degraded_text, "_room_key": merge_room_key}
                    )
                    summary_lines.append(f"{role}: {degraded_text}")

                    degraded_image_count += len(attachments)
                    _mark_degraded_msg(msg_id)
                    dropped_items.append(
                        {
                            "source": f"message:{msg_id}:image",
                            "reason": "vision_recent_turns_exceeded",
                        }
                    )
                else:
                    attached_parts: list[dict[str, Any]] = []
                    extra_text_tags: list[str] = []
                    summary_img_tags: list[str] = []

                    for att_idx, att in enumerate(attachments):
                        if (idx, att_idx) not in allowed_image_slots:
                            placeholder = _attachment_degraded_placeholder(att)
                            extra_text_tags.append(placeholder)
                            degraded_image_count += 1
                            _mark_degraded_msg(msg_id)
                            dropped_items.append(
                                {
                                    "source": f"message:{msg_id}:image",
                                    "reason": "vision_image_cap_exceeded",
                                }
                            )
                            logger.info(
                                "Degraded image attachment idx=%d on message_id=%s due to max_raw_images=%d "
                                "for character_id=%s",
                                att_idx,
                                msg_id,
                                max_raw_images,
                                character_id,
                            )
                            continue

                        img_bytes, mime = self._read_attachment_bytes(att)
                        att_id = str(att.get("id") or "").strip()
                        sha_hint = str(att.get("sha256") or "").strip()
                        if not sha_hint:
                            sha_hint = hashlib.sha256(img_bytes).hexdigest()[:16]
                        cache_key = f"{att_id or 'anon'}:{len(img_bytes)}:{sha_hint}"

                        processed = await preprocess_image_for_llm_async(
                            img_bytes,
                            mime,
                            cache_key=cache_key,
                        )
                        total_original_image_bytes += int(processed.original_bytes)

                        if processed.degraded_text or not processed.data:
                            fail_tag = processed.degraded_text or (
                                "[动图无法解析]"
                                if _is_animated_or_gif_attachment(att)
                                else "[图片无法解析]"
                            )
                            extra_text_tags.append(fail_tag)
                            degraded_image_count += 1
                            _mark_degraded_msg(msg_id)
                            dropped_items.append(
                                {
                                    "source": f"message:{msg_id}:image",
                                    "reason": "vision_preprocess_failed",
                                }
                            )
                            logger.warning(
                                "Degraded unparseable image attachment on message_id=%s att_id=%r "
                                "for character_id=%s: %s",
                                msg_id,
                                att_id or None,
                                character_id,
                                fail_tag,
                            )
                            continue

                        send_bytes = processed.data
                        send_mime = processed.mime
                        if _should_keep_tiny_original_png(img_bytes, processed):
                            send_bytes = img_bytes
                            send_mime = "image/png"

                        was_compressed = (send_bytes is not img_bytes) and (
                            len(send_bytes) < len(img_bytes)
                            or send_mime != processed.original_mime
                            or processed.is_animated
                        )
                        if was_compressed:
                            compressed_image_count += 1
                        anim_annotation = ""
                        annot_part_id: int | None = None
                        if processed.is_animated:
                            animated_grid_count += 1
                            anim_annotation = (
                                f"[动图关键帧拼图: 共{processed.total_frames}帧, "
                                f"采样{processed.sampled_frames}帧]"
                            )
                            annot_part: dict[str, Any] = {"type": "text", "text": anim_annotation}
                            annot_part_id = id(annot_part)
                            attached_parts.append(annot_part)

                        b64 = base64.b64encode(send_bytes).decode("ascii")
                        img_part: dict[str, Any] = {
                            "type": "image_url",
                            "image_url": {"url": f"data:{send_mime};base64,{b64}"},
                        }
                        image_part_meta[id(img_part)] = {
                            "source": "history",
                            "estimated_tokens": int(processed.estimated_tokens),
                            "placeholder": (
                                "[动图]"
                                if (processed.is_animated or _is_animated_or_gif_attachment(att))
                                else "[图片]"
                            ),
                            "annotation_text": anim_annotation,
                            "annotation_part_id": annot_part_id,
                            "ephemeral_cue_part_id": None,
                            "msg_id": int(msg_id) if msg_id is not None else None,
                            "att_id": att_id or "unknown",
                            "original_bytes": int(processed.original_bytes),
                            "processed_bytes": len(send_bytes),
                            "is_animated": bool(processed.is_animated),
                            "is_compressed": bool(was_compressed),
                        }
                        attached_parts.append(img_part)
                        attached_image_count += 1
                        vision_estimated_tokens += int(processed.estimated_tokens)
                        total_processed_image_bytes += len(send_bytes)
                        summary_img_tags.append(f"[图片:{att.get('id', 'unknown')}]")

                    if raw_content:
                        text_value = f"{prefix}{raw_content}"
                        if extra_text_tags:
                            text_value = f"{text_value} {' '.join(extra_text_tags)}"
                    elif extra_text_tags:
                        text_value = f"{prefix}{' '.join(extra_text_tags)}"
                    else:
                        text_value = prefix.rstrip()

                    if quote_line:
                        text_value = f"{quote_line}\n{text_value}"
                    if gap_hint:
                        text_value = f"{gap_hint}\n{text_value}"

                    if attached_parts:
                        content_parts: list[dict[str, Any]] = [
                            {"type": "text", "text": text_value},
                            *attached_parts,
                        ]
                        messages.append(
                            {"role": role, "content": content_parts, "_room_key": merge_room_key}
                        )
                        summary_text_parts = [text_value] + [
                            str(p.get("text") or "")
                            for p in attached_parts
                            if isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "")
                        ]
                        summary_joined = "\n".join(t for t in summary_text_parts if t)
                        summary_lines.append(
                            f"{role}: {summary_joined} {' '.join(summary_img_tags)}".strip()
                        )
                    else:
                        messages.append(
                            {"role": role, "content": text_value, "_room_key": merge_room_key}
                        )
                        summary_lines.append(f"{role}: {text_value}")
            else:
                char_img_footnote = (
                    _format_character_image_footnote(attachments)
                    if attachments and sender_type == "character"
                    else ""
                )
                body_content = raw_content
                if char_img_footnote:
                    body_content = (
                        f"{body_content}{char_img_footnote}"
                        if body_content
                        else char_img_footnote
                    )
                full_text = f"{prefix}{body_content}"
                if quote_line:
                    full_text = f"{quote_line}\n{full_text}"
                if gap_hint:
                    full_text = f"{gap_hint}\n{full_text}"
                messages.append({"role": role, "content": full_text, "_room_key": merge_room_key})
                summary_lines.append(f"{role}: {full_text}")

        merged_messages = _merge_consecutive_user_messages(messages)

        vision_stats = {
            "recent_turns": keep_count,
            "attached_image_count": attached_image_count,
            "degraded_image_count": degraded_image_count,
            "degraded_message_ids": degraded_message_ids,
            "vision_estimated_tokens": vision_estimated_tokens,
            "total_original_image_bytes": total_original_image_bytes,
            "total_processed_image_bytes": total_processed_image_bytes,
            "animated_grid_count": animated_grid_count,
            "compressed_image_count": compressed_image_count,
        }
        return (
            merged_messages,
            "\n".join(summary_lines),
            vision_stats,
            dropped_items,
            image_part_meta,
        )

    def _read_attachment_bytes(self, attachment: dict[str, Any]) -> tuple[bytes, str]:
        """Read image bytes from uploads/; raise AppError(ERR_IMAGE_READ_FAILED) on any failure."""
        att_id = str(attachment.get("id") or "")
        mime = str(attachment.get("mime") or "image/png")
        raw_path = attachment.get("path")

        candidate: Path | None = None
        if raw_path:
            p = Path(raw_path)
            if p.is_file():
                candidate = p

        if candidate is None and att_id:
            try:
                candidate, resolved_mime = resolve_upload_file(self.settings, att_id)
                mime = resolved_mime
            except AppError as exc:
                logger.error("Image attachment missing on disk: attachment_id=%r path=%r", att_id, raw_path)
                raise AppError(
                    "ERR_IMAGE_READ_FAILED",
                    f"无法读取图片附件：{att_id or raw_path}",
                    status_code=500,
                    detail={"attachment_id": att_id, "path": raw_path},
                ) from exc

        if candidate is None:
            logger.error("Image attachment has no readable path: attachment=%r", attachment)
            raise AppError(
                "ERR_IMAGE_READ_FAILED",
                "图片附件路径无效或文件已丢失",
                status_code=500,
                detail={"attachment_id": att_id, "path": raw_path},
            )

        try:
            data = candidate.read_bytes()
        except OSError as exc:
            logger.error("OS error reading image attachment %s: %s", candidate, exc)
            raise AppError(
                "ERR_IMAGE_READ_FAILED",
                f"读取图片附件失败：{att_id or candidate.name}",
                status_code=500,
                detail={"attachment_id": att_id, "path": str(candidate)},
            ) from exc

        if not data:
            logger.error("Image attachment is 0 bytes on disk: %s", candidate)
            raise AppError(
                "ERR_IMAGE_READ_FAILED",
                f"图片附件文件为空：{att_id or candidate.name}",
                status_code=500,
                detail={"attachment_id": att_id, "path": str(candidate)},
            )

        return data, mime


def _resolve_msg_merge_room_key(msg: dict[str, Any]) -> str:
    """Derive a stable room-scope key so user turns only merge within the exact same channel/room."""
    rk = str(msg.get("room_key") or "").strip()
    if rk:
        return rk
    channel = str(msg.get("channel") or "in_person").strip()
    if channel == "in_person":
        room_part = str(msg.get("room_id") or msg.get("room_name") or "").strip()
        return f"in_person:{room_part}"
    return channel


def _is_same_room_for_vision(msg: dict[str, Any], current_room_key: str) -> bool:
    """Allow raw multimodal image injection ONLY when `msg.room_key` matches `current_room_key`."""
    msg_rk = str(msg.get("room_key") or "").strip()
    if current_room_key:
        return msg_rk == current_room_key
    return msg_rk == ""


def _format_cross_channel_image_placeholder(msg: dict[str, Any]) -> str:
    """Render an unambiguous text placeholder for historical images from another channel/room."""
    channel = str(msg.get("channel") or "in_person").strip()
    msg_rk = str(msg.get("room_key") or "").strip()
    if channel == "phone" or msg_rk.startswith("phone:"):
        if msg_rk == "phone:group":
            return "[你在手机群聊发了一张图片]"
        if msg_rk.startswith("phone:dm:"):
            return "[你在手机私聊发了一张图片]"
        return "[你在手机发了一张图片]"
    place_name = str(msg.get("place_name") or "").strip()
    room_name = str(msg.get("room_name") or "").strip()
    if place_name and room_name:
        return f"[你在{place_name}·{room_name}当面发了一张图片]"
    if room_name or place_name:
        return f"[你在{room_name or place_name}当面发了一张图片]"
    return "[你在当面发了一张图片]"


def _merge_consecutive_user_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive `role='user'` messages ONLY within the same room_key.

    Preserves debounced bursts in the same channel/room while strictly preventing cross-room
    user messages (e.g. `phone:group` followed by `phone:dm:*`) from collapsing into one turn.
    Always strips internal/room metadata so wire payloads contain strictly standard `role`/`content`.
    """
    if not messages:
        return []

    merged: list[dict[str, Any]] = []
    merged_room_keys: list[str | None] = []
    for msg in messages:
        role = msg["role"]
        curr_content = msg["content"]
        raw_rk = msg.get("_room_key") if "_room_key" in msg else msg.get("room_key")
        curr_rk: str | None = str(raw_rk).strip() if raw_rk is not None else None

        if (
            merged
            and merged[-1]["role"] == "user"
            and role == "user"
            and merged_room_keys[-1] == curr_rk
        ):
            prev_content = merged[-1]["content"]
            if isinstance(prev_content, str) and isinstance(curr_content, str):
                merged[-1]["content"] = f"{prev_content}\n{curr_content}"
            else:
                prev_parts = (
                    [{"type": "text", "text": prev_content}]
                    if isinstance(prev_content, str)
                    else list(prev_content)
                )
                curr_parts = (
                    [{"type": "text", "text": curr_content}]
                    if isinstance(curr_content, str)
                    else list(curr_content)
                )
                merged[-1]["content"] = prev_parts + curr_parts
        else:
            clean_msg = {
                k: (list(v) if k == "content" and isinstance(v, list) else v)
                for k, v in msg.items()
                if k != "room_key" and not str(k).startswith("_")
            }
            merged.append(clean_msg)
            merged_room_keys.append(curr_rk)
    return merged
