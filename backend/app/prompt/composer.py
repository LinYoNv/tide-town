"""Transparent static/dynamic layered PromptComposer with KV-Cache friendly dynamic blocks."""

from __future__ import annotations

import base64
import inspect
import json
import logging
import math
import re
import time
from dataclasses import dataclass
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
    "【移动工具】仅当你当下真的答应并准备立刻动身前往另一个房间时（尤其是用户在手机上叫你现在过去、或你们刚约好马上见面），"
    "在回复最末尾附一个隐形标签 `<move room=\"目标房间ID\" />`（去用户当前所在房间可直接写 `<move room=\"user\" />`）。\n"
    "- 若你只是犹豫、撒娇拖延、打算晚点/待会再去、正在睡觉赖床，或你与用户目前已在同房准备一起挪步（用户尚未离开当前房间），绝不要输出 `<move>` 标签。\n"
    "- 标签不会展示给用户，正常写出自然回复并在最末尾附标签即可；不需要立刻移动时不要输出。"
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
        self._last_schedule_fp_by_char: dict[str, str] = {}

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
        active_world_id = await get_active_world_id(self.db)
        world_name = str(BUILTIN_TIDE_TOWN_META.get("name") or "潮汐小镇")
        world_row_prompt = ""
        try:
            wrow = await self.db.fetchone(
                "SELECT id, name, world_prompt FROM worlds WHERE id = ?",
                (active_world_id,),
            )
            if wrow is None and active_world_id != BUILTIN_TIDE_TOWN_WORLD_ID:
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
        if history_messages is None:
            raw_hist_rows = await self.timeline_service.get_visible_history_for_character(
                character_id,
                max_turns=history_max_turns,
                max_chars=effective_history_max_chars,
                current_room_key=effective_room_key or None,
            )
        else:
            # Enforce character visibility & unread sleep-group isolation even on caller-supplied history
            unread_group_floor: int | None = None
            if effective_room_key != "phone:group":
                unread_group_floor = await get_unread_sleep_group_floor_seq(self.db, character_id)
            excluded_sleep_group = 0
            raw_hist_rows = []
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
                raw_hist_rows.append(m)
            if excluded_sleep_group > 0:
                logger.info(
                    "Excluded %d unread sleeping phone:group message(s) (seq > %d) from caller-supplied history "
                    "for character_id=%s (current_room_key=%r)",
                    excluded_sleep_group,
                    unread_group_floor,
                    character_id,
                    effective_room_key or None,
                )

        if current_user_message is not None:
            raw_hist_rows = [*raw_hist_rows, current_user_message]

        # Defense-in-depth: when caller supplies history or current_user_message, verify any DB-backed reply_to visibility.
        if history_messages is not None or current_user_message is not None:
            reply_id_to_msg_rooms: dict[int, set[str]] = {}
            for m in raw_hist_rows:
                rt = m.get("reply_to")
                if not isinstance(rt, dict) or rt.get("recalled"):
                    continue
                raw_rid = rt.get("id")
                if raw_rid is None:
                    continue
                try:
                    rid = int(raw_rid)
                except (TypeError, ValueError):
                    continue
                if rid > 0 and rid not in hidden_reply_ids:
                    rooms_set = reply_id_to_msg_rooms.setdefault(rid, set())
                    if m.get("room_key"):
                        rooms_set.add(str(m["room_key"]))

            if reply_id_to_msg_rooms:
                check_ids = sorted(reply_id_to_msg_rooms.keys())
                placeholders = ",".join("?" for _ in check_ids)
                rt_rows = await self.db.fetchall(
                    f"""
                    SELECT id, room_key, visible_char_ids_json, recalled_at
                    FROM timeline_messages
                    WHERE id IN ({placeholders})
                    """,
                    check_ids,
                )
                for rrow in rt_rows:
                    rid = int(rrow["id"])
                    try:
                        rt_vis = json.loads(rrow["visible_char_ids_json"] or "[]")
                    except (TypeError, ValueError):
                        rt_vis = []
                    msg_rooms = reply_id_to_msg_rooms.get(rid) or set()
                    cross_room = bool(msg_rooms) and any(
                        mr != str(rrow["room_key"]) for mr in msg_rooms
                    )
                    if rrow["recalled_at"] is not None or character_id not in rt_vis or cross_room:
                        hidden_reply_ids.add(rid)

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
            wb_result = await self.worldbook_engine.evaluate(
                raw_hist_rows,
                character_id=character_id,
                place_id=scope_place_id,
                room_id=scope_room_id,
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
        dynamic_blocks: list[str] = []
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
            "recent_turns": vision_recent_turns,
            "attached_image_count": 0,
            "degraded_image_count": 0,
            "degraded_message_ids": [],
        }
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
                built_msgs, hist_summary, v_stats, hist_dropped = self._build_history_messages(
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
                        dynamic_blocks.append(wrapped)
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

        # Attach transient TV live frame(s) strictly in memory (NEVER persisted to DB or static_prefix).
        if ephemeral_images:
            ephemeral_parts: list[dict[str, Any]] = []
            first_caption = ""
            for raw_img in ephemeral_images:
                if not isinstance(raw_img, dict):
                    continue
                data_uri = str(raw_img.get("data_uri") or raw_img.get("url") or "").strip()
                if not data_uri:
                    continue
                if not first_caption:
                    first_caption = str(raw_img.get("caption") or "").strip()
                ephemeral_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri},
                    }
                )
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
                    messages.append(
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": cue_text}, *ephemeral_parts],
                        }
                    )
                vision_stats["ephemeral_tv_images"] = len(ephemeral_parts)

        # Append constant <voice> and <move> tool specs to static_prefix tail (byte-stable across turns for KV-Cache).
        static_blocks.append(VOICE_TOOL_STATIC_SPEC)
        static_blocks.append(_STATIC_MOVE_TOOL_SPEC)

        # Fallback if live_state slot was disabled in prompt_slots while dynamic directives are active.
        if phone_casual_directive and not phone_casual_directive_injected:
            fallback_phone_casual_block = flatten_dynamic_block("system_note", phone_casual_directive)
            if fallback_phone_casual_block:
                dynamic_blocks.append(fallback_phone_casual_block)

        if formatted_voice_directive and not voice_directive_injected:
            fallback_voice_block = flatten_dynamic_block("system_note", formatted_voice_directive)
            if fallback_voice_block:
                dynamic_blocks.append(fallback_voice_block)

        static_text = "\n\n".join(static_blocks)
        dynamic_text = "\n\n".join(dynamic_blocks)
        if static_text and dynamic_text:
            system_prompt = f"{static_text}\n\n{dynamic_text}"
        else:
            system_prompt = static_text or dynamic_text

        total_chars = len(system_prompt) + len(history_summary_text)
        manifest: dict[str, Any] = {
            "channel": channel,
            "character_id": character_id,
            "room_id": active_room_id,
            "room_key": room_key,
            "total_chars": total_chars,
            "estimated_tokens": estimate_tokens(system_prompt) + estimate_tokens(history_summary_text),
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
            "voice_directive": formatted_voice_directive or None,
            "phone_casual_mode": phone_casual_active,
        }

        return ComposedPrompt(
            system_prompt=system_prompt,
            messages=messages,
            manifest=manifest,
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
    ) -> str:
        """Load up to 10 unread visible peer/backstage records for <current_state>."""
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

        rows = await self.db.fetchall(
            """
            SELECT tm.id, tm.seq, tm.channel, tm.room_key, tm.room_id,
                   tm.sender_type, tm.sender_id, tm.visible_char_ids_json,
                   tm.content, tm.created_at,
                   c.name AS sender_name,
                   r.name AS room_name,
                   tp.name AS place_name
            FROM timeline_messages tm
            LEFT JOIN characters c ON c.id = tm.sender_id AND tm.sender_type = 'character'
            LEFT JOIN rooms r ON r.id = tm.room_id
            LEFT JOIN town_places tp ON tp.id = r.place_id
            WHERE tm.recalled_at IS NULL
              AND tm.seq > ?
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
            ORDER BY tm.seq DESC
            LIMIT 10
            """,
            (
                last_seen_seq,
                character_id,
                character_id,
                room_key,
                room_key,
                active_room_id,
                active_room_id,
            ),
        )
        if not rows:
            return ""

        # Defense-in-depth visibility verification in Python; render chronologically (seq ASC)
        lines: list[str] = []
        for row in reversed(rows):
            try:
                vis = json.loads(row["visible_char_ids_json"] or "[]")
            except (TypeError, ValueError):
                vis = []
            if character_id not in vis:
                continue
            raw_text = " ".join(str(row["content"] or "").split())
            if not raw_text:
                continue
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
                cal_tag = await self.calendar_service.get_live_tag(now_utc=now_utc)
                if cal_tag:
                    lines.insert(cal_insert_idx, f"今日历法与天气：{cal_tag}（未被问及时不必刻意报时令）")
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
                if sched_ctx.get("fingerprint"):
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

    def _build_history_messages(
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
    ) -> tuple[list[dict[str, Any]], str, dict[str, Any], list[dict[str, Any]]]:
        """Convert timeline rows into OpenAI-style chat messages with strict same-room vision isolation."""
        normalized_current_rk = str(current_room_key or "").strip()
        eligible_image_user_indices = [
            idx
            for idx, m in enumerate(hist_rows)
            if m.get("sender_type") == "user"
            and m.get("attachments")
            and _is_same_room_for_vision(m, normalized_current_rk)
        ]
        keep_count = max(0, int(vision_recent_turns))
        active_image_indices = (
            set(eligible_image_user_indices[-keep_count:]) if keep_count > 0 else set()
        )

        messages: list[dict[str, Any]] = []
        summary_lines: list[str] = []
        dropped_items: list[dict[str, Any]] = []
        attached_image_count = 0
        degraded_image_count = 0
        degraded_message_ids: list[int] = []
        prev_msg_dt: datetime | None = None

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
                if idx in active_image_indices:
                    text_value = f"{prefix}{raw_content}" if raw_content else prefix.rstrip()
                    if quote_line:
                        text_value = f"{quote_line}\n{text_value}"
                    if gap_hint:
                        text_value = f"{gap_hint}\n{text_value}"
                    content_parts: list[dict[str, Any]] = [{"type": "text", "text": text_value}]
                    summary_img_tags: list[str] = []

                    for att in attachments:
                        img_bytes, mime = self._read_attachment_bytes(att)
                        b64 = base64.b64encode(img_bytes).decode("ascii")
                        content_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{b64}"},
                            }
                        )
                        attached_image_count += 1
                        summary_img_tags.append(f"[图片:{att.get('id', 'unknown')}]")

                    messages.append(
                        {"role": role, "content": content_parts, "_room_key": merge_room_key}
                    )
                    summary_lines.append(
                        f"{role}: {text_value} {' '.join(summary_img_tags)}".strip()
                    )
                else:
                    is_cross_channel_img = not _is_same_room_for_vision(msg, normalized_current_rk)
                    if is_cross_channel_img:
                        single_placeholder = _format_cross_channel_image_placeholder(msg)
                        placeholders = " ".join(single_placeholder for _ in attachments)
                        drop_reason = "cross_channel_image_isolated"
                        logger.info(
                            "Isolated %d cross-channel image(s) on message_id=%s "
                            "(msg_room=%r != current_room=%r) for character_id=%s",
                            len(attachments),
                            msg.get("id"),
                            str(msg.get("room_key") or "").strip() or None,
                            normalized_current_rk or None,
                            character_id,
                        )
                    else:
                        placeholders = " ".join("[图片]" for _ in attachments)
                        drop_reason = "vision_recent_turns_exceeded"

                    if raw_content:
                        degraded_text = f"{prefix}{raw_content} {placeholders}"
                    else:
                        degraded_text = f"{prefix}{placeholders}"
                    if quote_line:
                        degraded_text = f"{quote_line}\n{degraded_text}"
                    if gap_hint:
                        degraded_text = f"{gap_hint}\n{degraded_text}"
                    messages.append(
                        {"role": role, "content": degraded_text, "_room_key": merge_room_key}
                    )
                    summary_lines.append(f"{role}: {degraded_text}")

                    degraded_image_count += len(attachments)
                    msg_id = msg.get("id")
                    if msg_id is not None:
                        degraded_message_ids.append(int(msg_id))
                    dropped_items.append(
                        {
                            "source": f"message:{msg_id}:image",
                            "reason": drop_reason,
                        }
                    )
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
        }
        return merged_messages, "\n".join(summary_lines), vision_stats, dropped_items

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
