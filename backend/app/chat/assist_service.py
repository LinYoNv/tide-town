"""Stateless protagonist chat assist (compose / expand) service.

Design invariants:
- Strictly stateless: never mutates timeline_messages, character_window_anchors,
  character_read_cursors, character_states, or main-chat KV-Cache prefixes.
- Strict active-world isolation: validates room ownership against the active world and
  filters recent timeline messages & reply targets fail-closed via
  `filter_messages_by_world_provenance` (excluding other worlds, recreated same-ID world
  incarnations, recalled messages, backstage, and private `phone:peer:*` bypass channels).
- Never strips user draft or custom prompt text before sending to the LLM; only uses
  `.strip()` for empty checks.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal

from app.chat.move_tag import strip_move_tags_for_display
from app.chat.voice_tag import strip_voice_tags_for_display
from app.chat.window_summary import (
    filter_messages_by_world_provenance,
    load_world_created_at,
)
from app.config import AppError
from app.db.database import Database
from app.world.map_service import get_active_world_id

logger = logging.getLogger(__name__)

DEFAULT_CHAT_ASSIST_PRESET: str = "auto"
CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH: int = 2000
CHAT_ASSIST_MAX_DRAFT_CHARS: int = 4000
CHAT_ASSIST_RECENT_MESSAGES_LIMIT: int = 12
CHAT_ASSIST_CANDIDATE_FETCH_LIMIT: int = 48
CHAT_ASSIST_CHAR_SUMMARY_MAX_CHARS: int = 200
CHAT_ASSIST_USER_PERSONA_MAX_CHARS: int = 800
CHAT_ASSIST_ROOM_DESC_MAX_CHARS: int = 280
CHAT_ASSIST_GROUP_CHARACTERS_LIMIT: int = 6

CHAT_ASSIST_PRESET_ORDER: tuple[str, ...] = (
    "auto",
    "immersive_rp",
    "casual_daily",
    "concise_short",
    "custom",
)
CHAT_ASSIST_PRESET_IDS: frozenset[str] = frozenset(CHAT_ASSIST_PRESET_ORDER)

_AUTO_IN_PERSON_INSTRUCTION: str = (
    "当前为面对面当面聊天：请自然融入简短的动作、神态或微表情描写（可用圆括号或自然叙述，不冗长不抢戏），"
    "配合口语化对话，贴合当前房间氛围与主角性格，自然推进互动。"
)
_AUTO_PHONE_INSTRUCTION: str = (
    "当前为手机聊天（私聊/群聊）：请像真人在微信/QQ 发消息一样，使用自然口语短句、轻松直接、有真实对话节奏；"
    "严禁写括号动作、神态旁白或舞台说明，也不要使用 ||| 分泡符号。"
)

CHAT_ASSIST_BUILTIN_PRESETS: dict[str, dict[str, str]] = {
    "auto": {
        "id": "auto",
        "label": "自动适配当面/手机（推荐）",
        "in_person": _AUTO_IN_PERSON_INSTRUCTION,
        "phone": _AUTO_PHONE_INSTRUCTION,
    },
    "immersive_rp": {
        "id": "immersive_rp",
        "label": "沉浸 RP 细腻扩写",
        "instruction": (
            "沉浸式角色扮演风格：细腻呈现主角的肢体动作、微表情、语气停顿、视线流转与当下环境的互动感，"
            "让字里行间有画面感、温度与情绪层次，适合面对面沉浸扮演；注意保持自然真诚，不过度堆砌华丽辞藻。"
        ),
    },
    "casual_daily": {
        "id": "casual_daily",
        "label": "轻松日常口语",
        "instruction": (
            "轻松日常口语风格：自然松弛、接地气、接梗顺滑，像熟人日常聊天一样随性真诚，带一点生活气息，"
            "不端着、不客套、不写书面八股文或客服腔。"
        ),
    },
    "concise_short": {
        "id": "concise_short",
        "label": "极简短句防词穷",
        "instruction": (
            "极简短句风格：只写 1~2 句简短直接的话，干脆利落地接住对方话题并自然把话头抛回去，"
            "不啰嗦、不长篇大论、不堆砌铺垫。"
        ),
    },
    "custom": {
        "id": "custom",
        "label": "自定义扩写提示词",
        "instruction": "",
    },
}

_THOUGHT_CLOSED_RE = re.compile(
    r"<(?:thought|think)\b[^>]*>[\s\S]*?</(?:thought|think)>",
    re.IGNORECASE,
)
_THOUGHT_OPEN_RE = re.compile(r"<(?:thought|think)\b[^>]*>[\s\S]*$", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*[ \t]*\r?\n([\s\S]*?)\r?\n?```$")
_MULTI_BLANK_LINE_RE = re.compile(r"\n{3,}")

_ASYMMETRIC_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ("“", "”"),
    ("「", "」"),
    ("『", "』"),
)
_SYMMETRIC_QUOTES: tuple[str, ...] = ('"', "'")


@dataclass(frozen=True, slots=True)
class _ParsedAssistRoom:
    raw_room_key: str
    channel: Literal["in_person", "phone"]
    kind: Literal["room", "phone_dm", "phone_group"]
    room_id: str | None = None
    dm_character_id: str | None = None
    query_room_keys: tuple[str, ...] = ()


def _parse_assist_room_key(raw_room_key: Any) -> _ParsedAssistRoom:
    """Strictly validate supported chat assist room keys (`room:<id>`, `phone:dm:<char_id>`, `phone:group` / `phone:group:all`)."""
    if not isinstance(raw_room_key, str) or not raw_room_key.strip():
        raise AppError(
            "ERR_INVALID_ROOM_KEY",
            "room_key 不能为空",
            status_code=400,
            detail={"room_key": raw_room_key},
        )
    cleaned = raw_room_key.strip()
    if cleaned.startswith("phone:peer:") or cleaned.startswith("backstage:"):
        logger.info("chat_assist rejected unsupported private/backstage room_key=%r", cleaned)
        raise AppError(
            "ERR_INVALID_ROOM_KEY",
            f"不支持在该频道使用 AI 帮写：{cleaned}",
            status_code=400,
            detail={"room_key": cleaned},
        )
    if cleaned.startswith("room:"):
        room_id = cleaned[len("room:") :]
        if not room_id or any(ch.isspace() for ch in room_id):
            raise AppError(
                "ERR_INVALID_ROOM_KEY",
                f"无效的房间 room_key：{cleaned}",
                status_code=400,
                detail={"room_key": cleaned},
            )
        return _ParsedAssistRoom(
            raw_room_key=cleaned,
            channel="in_person",
            kind="room",
            room_id=room_id,
            query_room_keys=(cleaned,),
        )
    if cleaned.startswith("phone:dm:"):
        char_id = cleaned[len("phone:dm:") :]
        if not char_id or any(ch.isspace() for ch in char_id):
            raise AppError(
                "ERR_INVALID_ROOM_KEY",
                f"无效的私聊 room_key：{cleaned}",
                status_code=400,
                detail={"room_key": cleaned},
            )
        return _ParsedAssistRoom(
            raw_room_key=cleaned,
            channel="phone",
            kind="phone_dm",
            dm_character_id=char_id,
            query_room_keys=(cleaned,),
        )
    if cleaned in ("phone:group", "phone:group:all"):
        return _ParsedAssistRoom(
            raw_room_key=cleaned,
            channel="phone",
            kind="phone_group",
            query_room_keys=("phone:group", "phone:group:all"),
        )
    logger.info("chat_assist rejected unknown room_key=%r", cleaned)
    raise AppError(
        "ERR_INVALID_ROOM_KEY",
        f"无效的聊天室 room_key：{cleaned}",
        status_code=400,
        detail={"room_key": cleaned},
    )


def _truncate_text(raw: Any, max_chars: int) -> str:
    text = str(raw or "").strip()
    if not text or max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars == 1:
        return text[:1]
    return text[: max_chars - 1].rstrip() + "…"


def _parse_json_list_safe(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return list(raw)
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        return list(parsed) if isinstance(parsed, list) else []
    except (TypeError, ValueError):
        return []


def _parse_metadata_dict_safe(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return dict(parsed) if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _is_wrapped_by_asymmetric_quotes(text: str, open_q: str, close_q: str) -> bool:
    if len(text) < 2 or not (text.startswith(open_q) and text.endswith(close_q)):
        return False
    depth = 0
    last_idx = len(text) - 1
    for idx, ch in enumerate(text):
        if ch == open_q:
            depth += 1
        elif ch == close_q:
            depth -= 1
            if depth == 0 and idx < last_idx:
                return False
            if depth < 0:
                return False
    return depth == 0


def _strip_outer_redundant_quotes(text: str) -> str:
    """Strip redundant quotes wrapping the entire output without corrupting multi-quote dialogue."""
    current = text.strip()
    for _ in range(3):
        changed = False
        for open_q, close_q in _ASYMMETRIC_QUOTE_PAIRS:
            if _is_wrapped_by_asymmetric_quotes(current, open_q, close_q):
                current = current[len(open_q) : -len(close_q)].strip()
                changed = True
                break
        if changed:
            continue
        for quote_ch in _SYMMETRIC_QUOTES:
            if (
                len(current) >= 2
                and current.startswith(quote_ch)
                and current.endswith(quote_ch)
                and quote_ch not in current[1:-1]
            ):
                current = current[1:-1].strip()
                changed = True
                break
        if not changed:
            break
    return current


def _clean_assist_output(raw_text: str) -> str:
    """Strip accidental reasoning/control tags, wrapping code fences, and whole-reply quotes."""
    if not isinstance(raw_text, str) or not raw_text:
        return ""
    cleaned = _THOUGHT_CLOSED_RE.sub("", raw_text)
    cleaned = _THOUGHT_OPEN_RE.sub("", cleaned)
    cleaned = strip_move_tags_for_display(cleaned)
    cleaned, _extracted_voice = strip_voice_tags_for_display(cleaned)
    cleaned = cleaned.strip()

    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()

    cleaned = _strip_outer_redundant_quotes(cleaned)
    cleaned = _MULTI_BLANK_LINE_RE.sub("\n\n", cleaned).strip()
    return cleaned


def _format_character_summary(row: Any) -> str:
    short_bio = str(row["short_bio"] or "").strip()
    if short_bio:
        return _truncate_text(short_bio, CHAT_ASSIST_CHAR_SUMMARY_MAX_CHARS)
    persona = str(row["persona_text"] or "").strip()
    if persona:
        return _truncate_text(persona, CHAT_ASSIST_CHAR_SUMMARY_MAX_CHARS)
    return ""


def _is_private_bypass_message(msg: dict[str, Any], parsed_room: _ParsedAssistRoom) -> bool:
    """Defense-in-depth check excluding private peer/backstage or mismatched-DM bypass records."""
    rk = str(msg.get("room_key") or "").strip()
    ch = str(msg.get("channel") or "").strip()
    if ch != parsed_room.channel or ch == "backstage" or rk.startswith("phone:peer:"):
        return True

    meta = _parse_metadata_dict_safe(msg.get("metadata_json"))
    if meta.get("is_private") is True or meta.get("private_bypass") is True:
        return True
    if str(meta.get("directed_role") or "").strip() in ("peer_hidden", "private_bypass", "peer_exchange"):
        return True

    if parsed_room.kind == "room":
        rid = str(msg.get("room_id") or "").strip()
        if rid and parsed_room.room_id and rid != parsed_room.room_id:
            return True
    elif parsed_room.kind == "phone_dm" and parsed_room.dm_character_id:
        sender_type = str(msg.get("sender_type") or "")
        sender_id = str(msg.get("sender_id") or "")
        if sender_type == "character" and sender_id and sender_id != parsed_room.dm_character_id:
            return True
        vis = [str(v) for v in _parse_json_list_safe(msg.get("visible_char_ids_json")) if v]
        if vis and parsed_room.dm_character_id not in vis:
            return True

    return False


def _row_to_assist_msg_dict(row: Any) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "seq": int(row["seq"]),
        "channel": str(row["channel"] or ""),
        "room_key": str(row["room_key"] or ""),
        "room_id": row["room_id"],
        "sender_type": str(row["sender_type"] or ""),
        "sender_id": str(row["sender_id"] or ""),
        "sender_name": row["sender_name"],
        "content": str(row["content"] or ""),
        "attachments_json": row["attachments_json"],
        "visible_char_ids_json": row["visible_char_ids_json"],
        "metadata_json": row["metadata_json"],
        "created_at": str(row["created_at"] or ""),
    }


async def _resolve_effective_preset(
    db: Database,
    *,
    preset_override: str | None,
    channel: Literal["in_person", "phone"],
) -> tuple[str, str, str]:
    """Resolve `(effective_preset, style_instruction, requested_preset)` with safe fallback."""
    if preset_override is not None:
        if not isinstance(preset_override, str) or preset_override not in CHAT_ASSIST_PRESET_IDS:
            raise AppError(
                "ERR_INVALID_PRESET",
                f"不支持的帮写提示词预设：{preset_override}",
                status_code=400,
                detail={
                    "preset_override": preset_override,
                    "allowed": list(CHAT_ASSIST_PRESET_ORDER),
                },
            )
        requested_preset = preset_override
    else:
        raw_preset = await db.get_config("chat_assist_prompt_preset", DEFAULT_CHAT_ASSIST_PRESET)
        if isinstance(raw_preset, str) and raw_preset in CHAT_ASSIST_PRESET_IDS:
            requested_preset = raw_preset
        else:
            logger.warning(
                "chat_assist found invalid stored chat_assist_prompt_preset=%r; falling back to %r",
                raw_preset,
                DEFAULT_CHAT_ASSIST_PRESET,
            )
            requested_preset = DEFAULT_CHAT_ASSIST_PRESET

    if requested_preset == "custom":
        raw_custom = await db.get_config("chat_assist_custom_prompt", "")
        custom_text = raw_custom if isinstance(raw_custom, str) else ""
        if custom_text.strip() == "":
            logger.info(
                "chat_assist preset='custom' has empty chat_assist_custom_prompt; "
                "falling back to built-in 'auto' instructions (channel=%s)",
                channel,
            )
            auto_instruction = CHAT_ASSIST_BUILTIN_PRESETS["auto"][channel]
            return DEFAULT_CHAT_ASSIST_PRESET, auto_instruction, requested_preset
        return "custom", custom_text, requested_preset

    if requested_preset == "auto":
        return "auto", CHAT_ASSIST_BUILTIN_PRESETS["auto"][channel], requested_preset

    return (
        requested_preset,
        CHAT_ASSIST_BUILTIN_PRESETS[requested_preset]["instruction"],
        requested_preset,
    )


def _format_message_line(
    msg: dict[str, Any],
    *,
    user_name: str,
    char_name_map: dict[str, str],
) -> str:
    sender_type = str(msg.get("sender_type") or "")
    sender_id = str(msg.get("sender_id") or "")
    if sender_type == "user":
        speaker = f"{user_name}（我）"
    elif sender_type == "character":
        cname = str(msg.get("sender_name") or "").strip() or char_name_map.get(sender_id, sender_id)
        speaker = cname or "角色"
    else:
        speaker = "场景动态"

    content = str(msg.get("content") or "").strip()
    attachments = _parse_json_list_safe(msg.get("attachments_json"))
    if content and attachments:
        body = f"{content} [附带 {len(attachments)} 张图片]"
    elif content:
        body = content
    elif attachments:
        body = f"[发送了 {len(attachments)} 张图片]"
    else:
        body = ""
    if not body:
        return ""
    return f"{speaker}：{body}"


def _build_assist_prompts(
    *,
    mode: Literal["compose", "expand"],
    effective_preset: str,
    style_instruction: str,
    channel: Literal["in_person", "phone"],
    scene_description: str,
    user_name: str,
    user_description: str,
    character_summaries: list[tuple[str, str]],
    recent_lines: list[str],
    reply_to_line: str | None,
    draft: str,
) -> tuple[str, str]:
    """Build clean, tightly-scoped system & user prompts for protagonist reply assist."""
    mode_rules = (
        "本次为【一键代写】模式：结合当前场景、近期对话与主角人设，顺着最新语境替主角自然接话，"
        "既贴合关系氛围又避免生硬重复对方刚说过的话。"
        if mode == "compose"
        else (
            "本次为【草稿扩写】模式：你必须严格保留用户草稿里的核心原意、立场、决定与情绪倾向，"
            "绝不能擅自反转立场或捏造与草稿相悖的新决定；仅按所选风格进行润色、丰富细节或让表达更自然顺畅。"
        )
    )

    if effective_preset == "custom":
        style_block = (
            "【用户自定义风格要求（在不违反上述第一人称与纯净输出铁律的前提下严格遵循）】\n"
            f"{style_instruction}"
        )
    else:
        style_block = f"【风格要求】\n{style_instruction}"

    channel_hint = "面对面当面聊" if channel == "in_person" else "手机消息聊天"
    system_prompt = (
        f"你是聊天输入框旁的「主角台词帮写 / 扩写助手」（当前频道：{channel_hint}）。\n"
        f"你唯一的工作是帮主角「{user_name}」（即用户本人）写出接下来要发出去的那一条消息。\n\n"
        "【铁律（必须 100% 遵守）】\n"
        f"1. 必须严格以主角「{user_name}」（第一人称“我”）的口吻直接输出要发送的话。\n"
        "2. 严禁替任何 AI 角色发言、严禁替对方续写反应或写多轮来回对话、严禁使用第三人称旁观解说主角。\n"
        "3. 只输出可直接放进输入框发送的最终正文：严禁带「你可以这样回复：」「好的，扩写如下：」「参考回复：」等任何解释性前后缀，"
        "严禁输出多条备选方案，严禁用整段引号（“...”/「...」/\"...\"）或 Markdown 代码块包裹整条回复。\n"
        "4. 严禁输出 <move>、<voice>、<thought>、<think> 等任何内部控制标签或 ||| 分泡符号。\n"
        f"5. {mode_rules}\n\n"
        f"{style_block}"
    )

    user_sections: list[str] = [f"【当前场景】\n{scene_description}"]

    persona_lines = [f"称呼：{user_name}"]
    if user_description:
        persona_lines.append(f"简介：{user_description}")
    user_sections.append("【主角（我）的人设】\n" + "\n".join(persona_lines))

    if character_summaries:
        char_lines = [
            f"- {cname}：{csum}" if csum else f"- {cname}"
            for cname, csum in character_summaries
        ]
        user_sections.append("【对话涉及的角色】\n" + "\n".join(char_lines))

    if reply_to_line:
        user_sections.append(f"【主角正在引用回复的消息】\n{reply_to_line}")

    if recent_lines:
        user_sections.append("【近期对话记录（由旧到新）】\n" + "\n".join(recent_lines))
    else:
        user_sections.append("【近期对话记录】\n（暂无近期历史消息，请直接写出主角的自然开场白）")

    if mode == "compose":
        user_sections.append(f"【任务】\n请直接输出主角「{user_name}」接下来要发送的一条回复。")
    else:
        # Preserve user's draft verbatim (never call .strip() on draft).
        user_sections.append(
            f"【任务】\n请保留以下草稿的原意、立场与情绪，按风格要求扩写润色为主角「{user_name}」要发送的一条消息：\n"
            f"<user_draft>\n{draft}\n</user_draft>"
        )

    return system_prompt, "\n\n".join(user_sections)


async def generate_chat_assist_reply(
    db: Database,
    llm_client: Any,
    *,
    room_key: str,
    draft: str = "",
    reply_to_message_id: int | None = None,
    preset_override: str | None = None,
    cancel_event: asyncio.Event | None = None,
) -> dict[str, Any]:
    """Statelessly compose or expand a protagonist chat draft for the given room_key."""
    parsed_room = _parse_assist_room_key(room_key)

    if draft is None:
        raw_draft = ""
    elif isinstance(draft, str):
        raw_draft = draft
    else:
        raise AppError("ERR_INVALID_DRAFT", "draft 必须为字符串", status_code=400)

    if len(raw_draft) > CHAT_ASSIST_MAX_DRAFT_CHARS:
        raise AppError(
            "ERR_DRAFT_TOO_LONG",
            f"草稿长度不能超过 {CHAT_ASSIST_MAX_DRAFT_CHARS} 字符",
            status_code=400,
            detail={"max_length": CHAT_ASSIST_MAX_DRAFT_CHARS, "actual_length": len(raw_draft)},
        )

    if llm_client is None:
        raise AppError("ERR_LLM_CLIENT_UNAVAILABLE", "LLM 客户端未初始化", status_code=503)

    mode: Literal["compose", "expand"] = "compose" if raw_draft.strip() == "" else "expand"
    effective_preset, style_instruction, requested_preset = await _resolve_effective_preset(
        db,
        preset_override=preset_override,
        channel=parsed_room.channel,
    )

    active_world_id = await get_active_world_id(db)
    active_world_created_at = await load_world_created_at(db, active_world_id)
    world_row = await db.fetchone(
        "SELECT name, subtitle FROM worlds WHERE id = ?",
        (active_world_id,),
    )
    world_name = str(world_row["name"]).strip() if (world_row is not None and world_row["name"]) else "潮汐小镇"

    # 1. Validate room/character target & collect scene description + initial characters
    scene_parts: list[str] = [f"当前世界：{world_name}"]
    primary_char_rows: list[Any] = []

    if parsed_room.kind == "room":
        room_row = await db.fetchone(
            """
            SELECT r.id, r.name AS room_name, r.description AS room_desc, r.enabled AS room_enabled,
                   tp.id AS place_id, tp.name AS place_name, tp.enabled AS place_enabled,
                   tp.world_id AS world_id
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE r.id = ?
            """,
            (parsed_room.room_id,),
        )
        if (
            room_row is None
            or not bool(room_row["room_enabled"])
            or not bool(room_row["place_enabled"])
            or str(room_row["world_id"] or "") != active_world_id
        ):
            logger.info(
                "chat_assist rejected room_id=%r outside active_world_id=%s",
                parsed_room.room_id,
                active_world_id,
            )
            raise AppError(
                "ERR_ROOM_NOT_FOUND",
                f"房间不存在、未启用或不属于当前世界：{parsed_room.room_id}",
                status_code=404,
                detail={"room_id": parsed_room.room_id, "world_id": active_world_id},
            )
        place_name = str(room_row["place_name"] or "").strip()
        room_name = str(room_row["room_name"] or "").strip()
        room_desc = _truncate_text(room_row["room_desc"], CHAT_ASSIST_ROOM_DESC_MAX_CHARS)
        loc_label = f"{place_name} · {room_name}" if place_name else room_name
        scene_parts.append(f"方式：面对面当面聊（地点：{loc_label}）")
        if room_desc:
            scene_parts.append(f"房间环境：{room_desc}")

        primary_char_rows = list(
            await db.fetchall(
                """
                SELECT c.id, c.name, c.short_bio, c.persona_text
                FROM characters c
                JOIN character_states cs ON cs.character_id = c.id
                WHERE c.enabled = 1 AND cs.room_id = ?
                ORDER BY c.sort_order ASC, c.id ASC
                """,
                (parsed_room.room_id,),
            )
        )
    elif parsed_room.kind == "phone_dm":
        char_row = await db.fetchone(
            "SELECT id, name, short_bio, persona_text, enabled FROM characters WHERE id = ?",
            (parsed_room.dm_character_id,),
        )
        if char_row is None:
            raise AppError(
                "ERR_CHARACTER_NOT_FOUND",
                f"角色不存在：{parsed_room.dm_character_id}",
                status_code=404,
                detail={"character_id": parsed_room.dm_character_id},
            )
        if not bool(char_row["enabled"]):
            logger.info(
                "chat_assist blocked for disabled DM character_id=%s",
                parsed_room.dm_character_id,
            )
            raise AppError(
                "ERR_CHARACTER_DISABLED",
                f"「{char_row['name']}」当前已停用封存，暂不支持 AI 帮写",
                status_code=409,
                detail={"character_id": parsed_room.dm_character_id},
            )
        scene_parts.append(f"方式：手机一对一私聊（聊天对象：{char_row['name']}）")
        primary_char_rows = [char_row]
    else:
        scene_parts.append(f"方式：手机群聊（{world_name}群聊）")
        primary_char_rows = list(
            await db.fetchall(
                """
                SELECT id, name, short_bio, persona_text
                FROM characters
                WHERE enabled = 1
                ORDER BY sort_order ASC, id ASC
                """
            )
        )

    # 2. Load recent non-recalled messages with strict active-world & privacy isolation
    rk_placeholders = ",".join("?" for _ in parsed_room.query_room_keys)
    raw_msg_rows = await db.fetchall(
        f"""
        SELECT tm.id, tm.seq, tm.channel, tm.room_key, tm.room_id,
               tm.sender_type, tm.sender_id, tm.content,
               tm.attachments_json, tm.visible_char_ids_json, tm.metadata_json,
               tm.created_at, c.name AS sender_name
        FROM timeline_messages tm
        LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
        WHERE tm.recalled_at IS NULL
          AND tm.room_key IN ({rk_placeholders})
          AND tm.room_key NOT LIKE 'phone:peer:%'
          AND tm.channel = ?
        ORDER BY tm.seq DESC
        LIMIT ?
        """,
        (*parsed_room.query_room_keys, parsed_room.channel, CHAT_ASSIST_CANDIDATE_FETCH_LIMIT),
    )

    candidates: list[dict[str, Any]] = []
    for row in reversed(raw_msg_rows):
        msg = _row_to_assist_msg_dict(row)
        if _is_private_bypass_message(msg, parsed_room):
            logger.info(
                "chat_assist filtered private/mismatched message id=%s room_key=%r channel=%r",
                msg["id"],
                msg["room_key"],
                msg["channel"],
            )
            continue
        candidates.append(msg)

    world_scoped_msgs = await filter_messages_by_world_provenance(
        db,
        candidates,
        active_world_id,
        context="chat_assist",
        target_world_created_at=active_world_created_at,
    )
    recent_messages = world_scoped_msgs[-CHAT_ASSIST_RECENT_MESSAGES_LIMIT:]

    # 3. Optionally load validated same-room non-recalled reply target
    reply_to_msg: dict[str, Any] | None = None
    if reply_to_message_id is not None:
        if isinstance(reply_to_message_id, bool) or not isinstance(reply_to_message_id, int) or reply_to_message_id <= 0:
            logger.info("chat_assist ignored invalid reply_to_message_id=%r", reply_to_message_id)
        else:
            rt_row = await db.fetchone(
                """
                SELECT tm.id, tm.seq, tm.channel, tm.room_key, tm.room_id,
                       tm.sender_type, tm.sender_id, tm.content,
                       tm.attachments_json, tm.visible_char_ids_json, tm.metadata_json,
                       tm.recalled_at, tm.created_at, c.name AS sender_name
                FROM timeline_messages tm
                LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
                WHERE tm.id = ?
                """,
                (reply_to_message_id,),
            )
            if rt_row is None:
                logger.info(
                    "chat_assist ignored missing reply_to_message_id=%s for room_key=%s",
                    reply_to_message_id,
                    parsed_room.raw_room_key,
                )
            elif rt_row["recalled_at"] is not None:
                logger.info(
                    "chat_assist ignored recalled reply_to_message_id=%s for room_key=%s",
                    reply_to_message_id,
                    parsed_room.raw_room_key,
                )
            elif str(rt_row["room_key"] or "") not in parsed_room.query_room_keys:
                logger.info(
                    "chat_assist ignored cross-room reply_to_message_id=%s (target_room=%r != %r)",
                    reply_to_message_id,
                    rt_row["room_key"],
                    parsed_room.raw_room_key,
                )
            else:
                rt_dict = _row_to_assist_msg_dict(rt_row)
                if _is_private_bypass_message(rt_dict, parsed_room):
                    logger.info(
                        "chat_assist ignored private/bypass reply_to_message_id=%s for room_key=%s",
                        reply_to_message_id,
                        parsed_room.raw_room_key,
                    )
                else:
                    rt_checked = await filter_messages_by_world_provenance(
                        db,
                        [rt_dict],
                        active_world_id,
                        context="chat_assist_reply_to",
                        target_world_created_at=active_world_created_at,
                    )
                    if rt_checked:
                        reply_to_msg = rt_checked[0]
                    else:
                        logger.info(
                            "chat_assist ignored cross-world/orphan reply_to_message_id=%s for active_world=%s",
                            reply_to_message_id,
                            active_world_id,
                        )

    # 4. Collect enabled characters involved in scene / recent messages
    char_by_id: dict[str, Any] = {str(r["id"]): r for r in primary_char_rows}
    ordered_char_ids: list[str] = []

    if parsed_room.kind == "phone_group":
        # Prioritize characters who recently spoke in group chat, then fill with enabled roster up to limit
        recent_speaker_ids: list[str] = []
        for m in (*recent_messages, *([reply_to_msg] if reply_to_msg else [])):
            if m["sender_type"] == "character" and m["sender_id"] in char_by_id:
                cid = str(m["sender_id"])
                if cid not in recent_speaker_ids:
                    recent_speaker_ids.append(cid)
        for cid in recent_speaker_ids:
            ordered_char_ids.append(cid)
        for r in primary_char_rows:
            cid = str(r["id"])
            if cid not in ordered_char_ids:
                ordered_char_ids.append(cid)
        ordered_char_ids = ordered_char_ids[:CHAT_ASSIST_GROUP_CHARACTERS_LIMIT]
    else:
        ordered_char_ids.extend(str(r["id"]) for r in primary_char_rows)
        if parsed_room.kind == "room":
            extra_cids = [
                str(m["sender_id"])
                for m in (*recent_messages, *([reply_to_msg] if reply_to_msg else []))
                if m["sender_type"] == "character"
                and m["sender_id"]
                and str(m["sender_id"]) not in char_by_id
            ]
            unique_extra = list(dict.fromkeys(extra_cids))
            if unique_extra:
                ph = ",".join("?" for _ in unique_extra)
                extra_rows = await db.fetchall(
                    f"""
                    SELECT id, name, short_bio, persona_text
                    FROM characters
                    WHERE enabled = 1 AND id IN ({ph})
                    ORDER BY sort_order ASC, id ASC
                    """,
                    tuple(unique_extra),
                )
                for er in extra_rows:
                    ecid = str(er["id"])
                    char_by_id[ecid] = er
                    ordered_char_ids.append(ecid)

    char_name_map = {cid: str(row["name"] or cid) for cid, row in char_by_id.items()}
    character_summaries: list[tuple[str, str]] = [
        (str(char_by_id[cid]["name"] or cid), _format_character_summary(char_by_id[cid]))
        for cid in ordered_char_ids
        if cid in char_by_id
    ]

    # 5. Load user persona
    raw_persona = await db.get_config("user_persona", {"name": "你", "description": ""})
    if isinstance(raw_persona, dict):
        raw_uname = raw_persona.get("name")
        user_name = raw_uname.strip() if isinstance(raw_uname, str) and raw_uname.strip() else "你"
        user_description = _truncate_text(raw_persona.get("description"), CHAT_ASSIST_USER_PERSONA_MAX_CHARS)
    else:
        user_name = "你"
        user_description = ""

    recent_lines = [
        line
        for m in recent_messages
        if (line := _format_message_line(m, user_name=user_name, char_name_map=char_name_map))
    ]
    reply_to_line = (
        _format_message_line(reply_to_msg, user_name=user_name, char_name_map=char_name_map)
        if reply_to_msg is not None
        else None
    )

    system_prompt, user_prompt = _build_assist_prompts(
        mode=mode,
        effective_preset=effective_preset,
        style_instruction=style_instruction,
        channel=parsed_room.channel,
        scene_description="\n".join(scene_parts),
        user_name=user_name,
        user_description=user_description,
        character_summaries=character_summaries,
        recent_lines=recent_lines,
        reply_to_line=reply_to_line or None,
        draft=raw_draft,
    )

    manifest: dict[str, Any] = {
        "task": "chat_assist",
        "mode": mode,
        "preset": effective_preset,
        "requested_preset": requested_preset,
        "room_key": parsed_room.raw_room_key,
        "channel": parsed_room.channel,
        "world_id": active_world_id,
        "history_count": len(recent_messages),
        "has_reply_to": reply_to_msg is not None,
    }

    complete_kwargs: dict[str, Any] = {
        "purpose": "chat_assist",
        "system_prompt": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
        "manifest": manifest,
        "character_id": parsed_room.dm_character_id,
        "allow_fallback": True,
    }
    if cancel_event is not None:
        complete_kwargs["cancel_event"] = cancel_event

    result = await llm_client.complete(**complete_kwargs)
    raw_output = str(getattr(result, "content", "") or "")
    cleaned_text = _clean_assist_output(raw_output)
    if not cleaned_text:
        logger.warning(
            "chat_assist returned empty cleaned output (room_key=%s mode=%s preset=%s model=%s raw_len=%d)",
            parsed_room.raw_room_key,
            mode,
            effective_preset,
            getattr(result, "model_id", ""),
            len(raw_output),
        )
        raise AppError(
            "ERR_CHAT_ASSIST_EMPTY",
            "AI 帮写未返回有效内容，请稍后重试",
            status_code=502,
            detail={
                "room_key": parsed_room.raw_room_key,
                "mode": mode,
                "preset": effective_preset,
                "purpose": "chat_assist",
            },
        )

    return {
        "text": cleaned_text,
        "mode": mode,
        "preset": effective_preset,
        "purpose": "chat_assist",
        "model": str(getattr(result, "model_id", "") or ""),
    }
