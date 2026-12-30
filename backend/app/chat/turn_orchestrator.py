"""Turn orchestration: same-room phone guard, phone debounce/interrupt, air coordinator, parallel/serial replies, decoupled background runs & WS streaming, regenerate."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import re
import sqlite3
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Callable

from app.chat.air_coordinator import (
    DEFAULT_ALLOW_BANTER,
    DEFAULT_FOLLOWUP_MODE,
    DEFAULT_MAX_BOT_CHAIN,
    SILENT_TOKEN,
    clamp_max_bot_chain,
    is_silent_reply,
    normalize_allow_banter,
    normalize_followup_mode,
)
from app.chat.burst_tag import (
    BURST_SEPARATOR,
    StreamingBurstSplitter,
    compute_burst_delay_seconds,
    split_burst_bubbles,
)
from app.chat.move_tag import StreamingMoveTagSplitter, parse_move_tags
from app.chat.post_turn_decision import (
    POST_TURN_STATUS_OK,
    POST_TURN_STATUS_STALE_OR_RECALLED,
    PostTurnDecisionBundle,
    evaluate_post_turn_decisions,
    has_active_decision_route_safe,
)
from app.chat.timeline_service import TimelineService
from app.chat.window_summary import invalidate_bridge_summary_in_conn
from app.chat.voice_tag import (
    VOICE_MAX_CHARS_DEFAULT,
    VOICE_MAX_SECONDS_DEFAULT,
    VOICE_META_CONFIG_KEY,
    VOICE_MIN_SECONDS,
    ExplicitVoiceRequest,
    StreamingVoiceTagSplitter,
    clean_voice_transcript,
    detect_explicit_voice_request,
    is_voice_prohibited_request,
    parse_voice_tags,
)
from app.config import AppError, Settings
from app.db import database as _db_mod
from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_WORLD_ID
from app.image_gen import chat_image as _chat_image_mod
from app.image_gen.chat_image import (
    detect_chat_image_intent,
    generate_image_for_message,
    resolve_chat_image_target,
)
from app.llm.decision_client import DecisionQuestion
from app.prompt.composer import (
    ComposedPrompt,
    PromptComposer,
    check_msg_world_ownership,
    enforce_final_context_budget,
    extract_msg_authoritative_room_id,
    extract_msg_directed_scene_ids,
    format_voice_directive,
    is_ordinary_shared_phone_message,
    load_directed_scene_world_map,
    load_room_world_map,
    resolve_active_world_context,
)
from app.world.encounter_service import (
    EncounterTriggerContext,
    build_encounter_cue,
    build_encounter_live_state_note,
)
from app.world.map_service import get_active_world_id
from app.world.rest_gate import (
    DEFAULT_ASLEEP_NOTICE,
    is_emergency_message,
    is_sleep_gate_enabled,
    record_manual_wake_hold,
)
from app.world.state_service import classify_emotion_target

logger = logging.getLogger(__name__)


def _get_world_switch_generation(db: Any) -> int:
    """Read synchronous world-switch generation counter from Database (0 fallback for stubs)."""
    fn = getattr(_db_mod, "get_world_switch_generation", None)
    if callable(fn):
        try:
            return int(fn(db))
        except Exception:  # noqa: BLE001
            return 0
    method = getattr(db, "get_world_switch_generation", None)
    if callable(method):
        try:
            return int(method())
        except Exception:  # noqa: BLE001
            return 0
    return 0


def _parse_active_world_id_json(raw: Any) -> str:
    """Decode `system_config.value_json` for `active_world_id`, defaulting to `tide_town`."""
    if raw is None:
        return BUILTIN_TIDE_TOWN_WORLD_ID
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return BUILTIN_TIDE_TOWN_WORLD_ID
        try:
            parsed = json.loads(cleaned)
        except (TypeError, ValueError):
            return cleaned
        if isinstance(parsed, str) and parsed.strip():
            return parsed.strip()
        return BUILTIN_TIDE_TOWN_WORLD_ID
    return BUILTIN_TIDE_TOWN_WORLD_ID


def _extract_preserve_world_metadata(
    target_meta: Any,
    *,
    world_guarded: bool,
    origin_world_id: str | None,
    origin_world_created_at: str | None,
) -> dict[str, Any] | None:
    """Extract immutable world provenance fields to preserve across regenerate replacements.

    Returns ``None`` for ordinary unguarded shared phone DM/group messages so they remain
    completely untagged and cross-world exempt.
    """
    if not world_guarded:
        return None
    preserved: dict[str, Any] = {}
    if isinstance(target_meta, dict):
        for str_key in ("world_id", "world_created_at", "directed_scene_id", "directed_role"):
            raw_val = target_meta.get(str_key)
            if raw_val is not None and not isinstance(raw_val, bool):
                cleaned_val = str(raw_val).strip()
                if cleaned_val:
                    preserved[str_key] = cleaned_val
        if "directed_report" in target_meta and bool(target_meta.get("directed_report")):
            preserved["directed_report"] = True
        if "directed_user_present" in target_meta and isinstance(
            target_meta.get("directed_user_present"), bool
        ):
            preserved["directed_user_present"] = bool(target_meta["directed_user_present"])

    clean_wid = str(origin_world_id or "").strip()
    clean_wca = (
        str(origin_world_created_at).strip()
        if isinstance(origin_world_created_at, str) and origin_world_created_at.strip()
        else ""
    )
    if clean_wid:
        preserved["world_id"] = clean_wid
    if clean_wca:
        preserved["world_created_at"] = clean_wca
    return preserved or None


def _merge_preserve_world_metadata(
    base_meta: dict[str, Any] | None,
    preserve_meta: dict[str, Any] | None,
    *,
    world_guarded: bool = False,
    origin_world_id: str | None = None,
    origin_world_created_at: str | None = None,
    channel: str = "",
    room_key: str = "",
) -> dict[str, Any] | None:
    """Merge immutable world provenance into message metadata without downgrading guarded turns."""
    merged: dict[str, Any] = {}
    if isinstance(base_meta, dict) and base_meta:
        merged.update(base_meta)
    if isinstance(preserve_meta, dict) and preserve_meta:
        for pk, pv in preserve_meta.items():
            if pv is None:
                continue
            if pk in ("world_id", "world_created_at", "directed_scene_id", "directed_report"):
                # Keep immutable world provenance authoritative
                merged[pk] = pv
            elif pk not in merged or merged[pk] is None:
                merged[pk] = pv

    clean_wid = str(origin_world_id or "").strip()
    clean_wca = (
        str(origin_world_created_at).strip()
        if isinstance(origin_world_created_at, str) and origin_world_created_at.strip()
        else ""
    )
    if world_guarded and clean_wid:
        # Ensure world-guarded phone:dm:* / phone:group turns always carry world_id so
        # TimelineService.append_message never classifies them as ordinary shared phone messages.
        if is_ordinary_shared_phone_message(
            channel=channel,
            room_key=room_key,
            metadata=merged or None,
        ):
            merged["world_id"] = clean_wid
            if clean_wca:
                merged["world_created_at"] = clean_wca
    return merged or None

# Complete/closing phrases that must ALWAYS fire immediately with 0 debounce (never suppressed/skipped).
_COMPLETE_CLOSING_RE = re.compile(
    r"^(?:晚安|早安|午安|再见|拜拜|睡了|先睡了|我去睡了|好梦|安安|晚安安|早呀|晚安呀|晚安啦|晚安咯)"
    r"[呀啦呢哦~～!！。.\s❤️❤]*$"
)

DEFAULT_PHONE_DEBOUNCE_MS: int = 2200
PHONE_DEBOUNCE_MAX_TOTAL_MS: int = 6500
_VOICE_TAG_LOCATE_RE = re.compile(r"<voice(?:\s|>|/)", re.IGNORECASE)

_SUSPENSE_OPENERS: tuple[str, ...] = (
    "跟你说个事",
    "跟你说件事",
    "你知道吗",
    "等下",
    "等一下",
    "等会儿",
    "稍等",
    "还有",
    "对了",
    "听我说",
    "猜猜",
    "你猜",
    "顺便说",
    "先别急",
)

_TRAILING_CONTINUATION_SUFFIXES: tuple[str, ...] = ("，", ",", "、", "...", "……", "——")
_COMPLETE_SENTENCE_ENDINGS: tuple[str, ...] = ("。", "！", "!", "？", "?")

# Explicit future-schedule time cues (beyond "right now") that still require schedule_revisor
# even after an immediate <move> tag has already moved the character for the current slot.
_FUTURE_SCHEDULE_TIME_CUE_RE = re.compile(
    r"(?:"
    r"明天|后天|大后天|下周|周末|今晚|今夜|今天晚上|明早|明晚|明午|改天|"
    r"(?:早上|上午|中午|下午|傍晚|晚上|夜里|凌晨)\s*(?:\d{1,2}|[一二两三四五六七八九十]+)\s*[点時:]|"
    r"\d{1,2}\s*[点時:：]\s*(?:半|\d{1,2})|"
    r"\d{1,2}\s*点(?:钟|整|过|多)?|"
    r"(?:\d+|[一二两三四五六七八九十半]+)\s*(?:分钟|刻钟|小时|个小时|天)\s*(?:后|之后|以后)|"
    r"过(?:一会|一会儿|会儿|半小时|半个小时|一小时|两小时|几小时|\d+\s*(?:分钟|小时))|"
    r"待会|待会儿|晚点|晚些|稍后|等会|等会儿|一会儿后|一会后|半小时后|半个小时后|一小时后|一刻钟后|分钟后|小时后|回头"
    r")"
)


def _has_future_schedule_time_cue(user_text: str, reply_text: str = "") -> bool:
    """Detect future-schedule timing cues, delegating to shared schedule_service classifier when available."""
    try:
        import app.world.schedule_service as _schedule_service_mod

        shared_fn = getattr(_schedule_service_mod, "has_future_schedule_time_cue", None)
        if callable(shared_fn):
            try:
                return bool(shared_fn(user_text, reply_text))
            except TypeError:
                combined = f"{user_text or ''}\n{reply_text or ''}"
                return bool(shared_fn(combined))
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "Fallback to local future time cue regex (schedule_service lookup failed): err_type=%s",
            type(exc).__name__,
        )
    combined_text = f"{user_text or ''}\n{reply_text or ''}"
    return bool(combined_text.strip() and _FUTURE_SCHEDULE_TIME_CUE_RE.search(combined_text))

_FOLLOWUP_STYLE_HINTS: dict[str, str] = {
    "banter": (
        "刚才同伴顺着话头调侃或逗了你，像真人群聊一样自然简短地回 1~2 句接梗/回嘴即可，"
        "别长篇大论；不要复述或改写前一位刚说过的梗或内容，直接给新的反应/吐槽/补充；"
        "自然说完即可，不必句尾硬加礼貌反问；若觉得无需插话再回复 [SILENT]。"
    ),
    "add_on": (
        "刚才同伴的话很有意思，顺势自然地简短插 1~2 句（吐槽、起哄或补充都行），"
        "别抢长篇；不要复述或改写前一位刚说过的梗或内容，直接给新的反应/吐槽/补充；"
        "自然说完即可，不必句尾硬加礼貌反问；若觉得无需插话再回复 [SILENT]。"
    ),
    "answer": (
        "刚才同伴提到了你或把话头抛给了你，自然简短地回应 1~2 句即可；"
        "不要复述或改写前一位刚说过的梗或内容，直接给新的反应/吐槽/补充；"
        "自然说完即可，不必句尾硬加礼貌反问；若觉得无需插话再回复 [SILENT]。"
    ),
}
_FOLLOWUP_SILENT_HINT = _FOLLOWUP_STYLE_HINTS["answer"]
_SERIAL_NEXT_SPEAKER_DEDUP_HINT = (
    "刚才已有同伴先开口回应了，不要复述或改写前一位刚说过的梗或内容，"
    "直接给新的反应、吐槽或补充；自然说完即可，不必句尾硬加礼貌反问。"
)


def _get_followup_hint(style: str | None) -> str:
    """Resolve short style-tailored followup guidance while keeping [SILENT] fallback."""
    key = str(style or "").strip().lower()
    return _FOLLOWUP_STYLE_HINTS.get(key, _FOLLOWUP_STYLE_HINTS["add_on"])


_MOVE_TOGETHER_ATTR_FALLBACK_RE = re.compile(
    r"""(?:^|\s)(?:together|with_user|joint|escort)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'/>]+))""",
    re.I,
)


def _resolve_move_intent_together(move_intent: Any) -> bool:
    """Read ``together`` flag from ``MoveTagIntent`` (backward-compatible with older ``move_tag`` builds)."""
    if move_intent is None:
        return False
    if hasattr(move_intent, "together"):
        return bool(getattr(move_intent, "together", False))
    raw_tag = str(getattr(move_intent, "raw_tag", "") or "")
    if not raw_tag:
        return False
    match = _MOVE_TOGETHER_ATTR_FALLBACK_RE.search(raw_tag)
    if match is None:
        return False
    raw_val = (
        match.group(1)
        if match.group(1) is not None
        else (match.group(2) if match.group(2) is not None else (match.group(3) or ""))
    )
    return raw_val.strip().lower() in ("true", "1", "yes")


def _extract_joint_move_info(outcome: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return normalized room-transition metadata if ``outcome`` completed a joint move with the user."""
    if not isinstance(outcome, dict):
        return None
    move_res = outcome.get("immediate_move")
    if not isinstance(move_res, dict) or not bool(move_res.get("joint_move")):
        return None
    target_rid = str(move_res.get("target_room_id") or "").strip() or None
    from_rid = str(move_res.get("from_room_id") or "").strip() or None
    target_label = str(move_res.get("target_room_name") or "").strip()
    if not target_label:
        applied = move_res.get("applied")
        if isinstance(applied, list) and applied and isinstance(applied[0], dict):
            target_label = str(applied[0].get("room_name") or "").strip()
    return {
        "character_id": str(outcome.get("character_id") or "").strip(),
        "character_name": str(outcome.get("character_name") or "").strip(),
        "from_room_id": from_rid,
        "target_room_id": target_rid,
        "target_label": target_label or target_rid or "另一房间",
        "user_moved": bool(move_res.get("user_moved")),
    }


def _find_joint_move_info(outcomes: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the first completed joint-move transition across a batch of character turn outcomes."""
    for item in outcomes:
        info = _extract_joint_move_info(item)
        if info is not None:
            return info
    return None


def _build_joint_move_peer_hint(joint_info: dict[str, Any]) -> str:
    """Inform subsequent speakers in the original room that a peer and user just moved out together."""
    mover = joint_info.get("character_name") or joint_info.get("character_id") or "前一位同伴"
    target_label = joint_info.get("target_label") or "另一房间"
    return (
        f"房间动态：刚才{mover}已与{{{{user}}}}一同动身前往「{target_label}」；"
        "若你也被邀同行可顺势回应跟上，否则自然告别或保持 [SILENT] 即可。"
    )

_DEFAULT_MULTI_CHAR_REPLY_MODE = "serial"

_IN_PERSON_ASLEEP_DEFAULT_NOTICE = "她正在熟睡，没有吵醒她"
_IN_PERSON_SLEEP_DECISION_TIMEOUT_S: float = 2.5
_IN_PERSON_SLEEP_WAKE_CHAR_THRESHOLD: float = 0.55
_SLEEP_DECISION_CANCELLED = "__cancelled__"
_VALID_SLEEP_WAKE_ACTIONS: frozenset[str] = frozenset(
    {"quiet_care_keep_asleep", "wake_named_or_all", "emergency_wake_all"}
)
# Lightweight 0ms cue for mixed rooms (awake + asleep): only run semantic sleep-wake decision when
# the message mentions a sleeping resident or touches sleep/wake/disturb semantics (0ms TTFT for normal chat).
# Narrow `起来` via negative lookbehind so everyday compounds ("看起来不错", "听起来挺好", "我想起来") never match.
_MIXED_ROOM_SLEEP_CUE_RE = re.compile(
    r"(?:睡|醒|起床"
    r"|(?<![看听想笑哭说聊拿站坐跑跳飞亮黑热冷忙急好坏多少大小高低长短慢重轻难易收藏放叠裹卷缩蜷盖拉合连加算比用做写画唱玩吃喝买装关锁躲围聚凑举抬提挂竖撑支垫架堆搭建燃烧飘吹刮下涨肿鼓皱乱闹打没不别未])起来"
    r"|赖床|懒虫|太阳晒|被子|被窝|晚安|早安|早上好|叫她|叫他|喊她|喊他|拍她|拍他|推她|推他|摇她|摇他|晃她|晃他|吵醒|弄醒|盖好|掖好)"
)

# Explicit "do not wake / don't disturb" guard: prevents waking when user explicitly intends not to disturb
# (emergencies still override this guard because is_emergency_message runs first).
_IN_PERSON_DO_NOT_WAKE_RE = re.compile(
    r"(?:别|不要|不用|先别|别去|不|不想|不能|免得|怕|防止|千万别|可别)"
    r"(?:吵醒|叫醒|弄醒|惊醒|闹醒|摇醒|拍醒|推醒|晃醒|喊醒|打扰)"
    r"|轻手轻脚[^，。！？；\n]{0,12}(?:不|别|免得|怕)?(?:吵醒|打扰|惊动|盖好被子|拉好被角)"
    r"|让(?:她|他|它|你|[^\s，,。！!？?；;、]{1,6})[^，。！？；\n]{0,4}(?:睡吧|继续睡|再睡|多睡|好好睡|安稳睡|熟睡|睡会儿|睡一会儿)"
    r"|嘘[，,。！!~\s]+[^，。！？；\n]{0,12}(?:睡|别吵|小声|安静|轻点)"
)

# Pure RP narration/action segments wrapped in brackets or asterisks, stripped when isolating spoken calls.
_ACTION_NARRATION_SEGMENT_RE = re.compile(
    r"\([^()\n]*\)|（[^（）\n]*）|\*[^*\n]*\*|【[^【】\n]*】"
)

# Quiet care / passive observation cues that must never trigger direct-name sleep wake (2A).
_QUIET_SLEEP_CARE_RE = re.compile(
    r"(?:悄悄|轻手轻脚|轻轻地?|静静地?|默默地?|小声地?|放轻脚步)[^，,。！!？?；;\n]{0,16}"
    r"(?:看|望|瞧|瞅|盖|掖|拉|关|放|替|帮|给|坐|走|退|离开|贴|摸|拢)"
    r"|(?:替|帮|给)[^，,。！!？?；;\n]{0,8}(?:盖好?被|掖好?被|拉好?被|拢好?被|关灯|关窗|拉窗帘|放床头)"
    r"|(?:睡得(?:很|挺|真|正|好)香|睡颜|呼吸均匀|已经睡着了|正在熟睡|在睡觉(?![吗没？?])|睡着了(?![吗没？?]))"
)

_DIRECT_CALL_LEAD_PREFIX_RE = re.compile(
    r"^(?:(?:喂|诶|哎|嘿|嗨|哈喽|hello|hi)[，,、~～!！\s]*)+",
    re.IGNORECASE,
)
_DIRECT_CALL_VOCATIVE_END_RE = re.compile(
    r"^(?:[~～!！?？…\.。啊呀呢嘛啦哦哈\s]*$"
    r"|[，,、~～!！?？…：:\s]+"
    r"|(?:在吗|在不在|还在吗|听得见吗|听见了吗|听见没|你|出来|过来|看看|看下|看一眼"
    r"|吃饭|吃晚饭|吃早饭|吃午饭|早安|早上好|中午好|晚上好|我回来|帮我|陪我|聊|说话|理理我|回我))"
)
_DIRECT_CALL_MULTI_SEP_RE = re.compile(r"^(?:[、和跟与,，\s]+)")
_DIRECT_CALL_TRAILING_END_RE = re.compile(r"^[~～!！?？…\.。啊呀呢嘛啦哦哈\s]*$")
_DIRECT_CALL_THIRD_PERSON_BEFORE_RE = re.compile(
    r"(?:看|看了|看了一眼|望|瞧|瞅|帮|替|给|把|让|叫|吵醒|叫醒|打扰|关于|想|念|说|提|趁|怕|等|见|陪|拉好|盖好|掖好)$"
)
_DIRECT_CALL_TRAILING_BOUNDARY_RE = re.compile(
    r"(?:^|[，,、~～!！?？\s]|(?:喂|诶|哎|嘿|嗨|哈喽|hello|hi|在吗|在不在|早安|早上好|晚上好|我回来啦|我回来了|吃晚饭啦|吃饭啦|出来啦))$",
    re.IGNORECASE,
)

# 0ms in-person wake/emergency keyword detector (complements rest_gate.is_emergency_message).
# Negative lookbehinds guard against phrases like "别叫醒她" / "还没起床" / "看起来" / "心疼".
_IN_PERSON_WAKE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Natural calling / checking awake status
    re.compile(r"(?:醒醒|快醒醒|喂喂|醒了没|醒了吗|醒没醒|睡了吗|睡着了吗|睡没睡|还在睡吗|真睡着了吗)"),
    # Preventing from falling asleep directly
    re.compile(
        r"(?:别(?:直接|这么快|马上|立刻|就)?睡着(?!凉)"
        r"|别(?:直接|这么快|马上|立刻|就)?睡(?:了|啊|嘛|呀|哦|吧)?(?!太晚|过头|冷|着凉|姿|衣)"
        r"|不要睡(?:了|着|啊|嘛)?)"
    ),
    # Getting up ("起床" / natural "起来" without matching compound verbs like "看起来"/"盖起来")
    re.compile(r"(?<!没)(?<!不)(?<!别)(?<!未)起床"),
    re.compile(
        r"(?:(?:^|[，,。！!？?；;\s(（【「])(?:快|赶紧|赶快|你)?起来(?!不)"
        r"|(?:快|赶紧|赶快)起来"
        r"|(?<!没)(?<!不)(?<!别)(?<!未)(?<!看)(?<!听)(?<!想)(?<!说)(?<!盖)(?<!拉)(?<!收)(?<!藏)(?<!放)(?<!叠)(?<!裹)(?<!卷)(?<!缩)(?<!蜷)起来(?:吧|啦|呀|嘛|哦|咯|啊|！|!))"
    ),
    # Explicit wake-up / physical touch cues
    re.compile(
        r"(?<!别)(?<!不要)(?<!不用)(?<!先别)(?<!别去)(?<!没)(?<!不)"
        r"(?:叫醒|摇醒|拍醒|推醒|晃醒|喊醒|弄醒|蹭醒|亲醒|吻醒)"
    ),
    re.compile(
        r"(?<!别)(?<!不要)(?<!不用)(?<!先别)(?<!别去)(?<!没)(?<!不)"
        r"(?:捏(?:捏)?(?:你|她|他|你的|她的|他的|一下|一捏|了捏)?脸(?:蛋|颊)?"
        r"|捏脸蛋"
        r"|戳戳"
        r"|戳(?:了戳|一戳)?(?:你|她|他)?(?:的)?(?:脸(?:蛋|颊)?|腰|胳膊|肩膀|鼻尖|鼻子|额头)"
        r"|戳(?:你|她|他)"
        r"|拍(?:醒|拍你|拍她|拍他|了拍你|了拍她)"
        r"|推(?:醒|推你|推她|推他|了推你|了推她)"
        r"|摇(?:醒|摇你|摇她|摇他|了摇你|了摇她)"
        r"|晃(?:醒|晃你|晃她|晃他|了晃你|了晃她)"
        r"|吻(?:你|她|他|了你|了她|上你|上她|住你|住她)"
        r"|抱(?:起来|醒|你起来|她起来))"
    ),
    # Urgent / physical discomfort cues
    re.compile(r"(?:紧急|救命|出事|不舒服|(?<!心)疼|医院)"),
)


def is_in_person_wake_message(text: str) -> bool:
    """Detect explicit wake-up or emergency intent for in-person room chat in 0ms."""
    raw = (text or "").strip()
    if not raw:
        return False
    if is_emergency_message(raw):
        return True
    if _IN_PERSON_DO_NOT_WAKE_RE.search(raw):
        return False
    return any(pat.search(raw) for pat in _IN_PERSON_WAKE_PATTERNS)


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _parse_str_list_json(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(v).strip() for v in raw if str(v or "").strip()]
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(v).strip() for v in parsed if str(v or "").strip()]


def _build_unique_short_suffixes(chars: list[dict[str, Any]]) -> dict[str, str]:
    """Map character_id -> unique 2-char Chinese given-name suffix when unambiguous in the room."""
    owners: dict[str, set[str]] = {}
    for ch in chars:
        cid = str(ch.get("id") or "")
        name = str(ch.get("name") or "").strip()
        if cid and len(name) in (3, 4) and all("\u4e00" <= c <= "\u9fff" for c in name):
            owners.setdefault(name[-2:], set()).add(cid)
    return {
        next(iter(cids)): suffix
        for suffix, cids in owners.items()
        if len(cids) == 1
    }


def _matches_character_mention(
    text: str,
    char_info: dict[str, Any],
    unique_suffixes: dict[str, str],
) -> bool:
    """Return True if `text` explicitly names this character via name, alias, or unique short suffix."""
    raw = text or ""
    if not raw.strip():
        return False
    raw_lower = raw.lower()
    cid = str(char_info.get("id") or "")
    tokens: list[str] = []
    name = str(char_info.get("name") or "").strip()
    if name:
        tokens.append(name)
    suffix = unique_suffixes.get(cid)
    if suffix:
        tokens.append(suffix)
    for alias in char_info.get("aliases") or ():
        cleaned = str(alias or "").strip()
        if len(cleaned) >= 2:
            tokens.append(cleaned)
        elif len(cleaned) == 1 and f"@{cleaned}" in raw:
            return True

    for tok in tokens:
        if tok.isascii():
            if len(tok) >= 2 and re.search(
                rf"(?<![a-z0-9]){re.escape(tok.lower())}(?![a-z0-9])",
                raw_lower,
            ):
                return True
        elif tok in raw:
            return True
    return False


def _collect_char_call_tokens(
    char_info: dict[str, Any],
    unique_suffixes: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Return `(standard_tokens, single_char_at_aliases)` sorted longest-first for direct call matching."""
    cid = str(char_info.get("id") or "")
    tokens: list[str] = []
    single_at: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        cleaned = tok.strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            tokens.append(cleaned)

    name = str(char_info.get("name") or "").strip()
    if name:
        _add(name)
    suffix = unique_suffixes.get(cid)
    if suffix:
        _add(suffix)
    for alias in char_info.get("aliases") or ():
        cleaned = str(alias or "").strip()
        if len(cleaned) >= 2:
            _add(cleaned)
        elif len(cleaned) == 1 and cleaned not in single_at:
            single_at.append(cleaned)

    tokens.sort(key=len, reverse=True)
    return tokens, single_at


def _match_token_at_start(text: str, tok: str) -> int | None:
    """If `text` starts with `tok` (word-boundary safe for ASCII), return end index else None."""
    if tok.isascii():
        if len(tok) < 2:
            return None
        m = re.match(rf"{re.escape(tok)}(?![A-Za-z0-9])", text, re.IGNORECASE)
        return m.end() if m else None
    if text.startswith(tok):
        return len(tok)
    return None


def _match_direct_sleep_name_calls(
    content: str,
    asleep_infos: list[dict[str, Any]],
    unique_suffixes: dict[str, str],
) -> list[str]:
    """Detect direct vocal name calls in a pure-asleep room (Scheme 2A) without waking on narration or quiet care.

    Matches direct vocative calls such as `苏晴~`, `苏晴？`, `苏晴！`, `苏晴，在吗`, `喂苏晴`, `@苏晴`.
    Strictly refuses:
    - Do-not-wake guards (`别吵醒苏晴`, `嘘，让苏晴继续睡`, etc.);
    - Pure bracket/asterisk action narration (`(悄悄看了一眼苏晴)`, `*替她拉好被角*`);
    - Quiet care / passive third-person observations (`悄悄看了一眼苏晴`, `替苏晴掖好被子`, `苏晴昨晚睡挺晚`).
    Returns the ordered list of directly called sleeping character IDs.
    """
    raw = (content or "").strip()
    if not raw or not asleep_infos:
        return []
    if _IN_PERSON_DO_NOT_WAKE_RE.search(raw):
        return []

    spoken = _ACTION_NARRATION_SEGMENT_RE.sub(" ", raw).strip()
    if not spoken:
        return []
    if _IN_PERSON_DO_NOT_WAKE_RE.search(spoken) or _QUIET_SLEEP_CARE_RE.search(spoken):
        return []

    tokens_by_cid: dict[str, tuple[list[str], list[str]]] = {
        str(info["id"]): _collect_char_call_tokens(info, unique_suffixes)
        for info in asleep_infos
    }

    # Build a flat (token, cid) list sorted longest-first for parsing multi-name leading vocatives
    # such as "苏晴、林雪，在吗" or "喂，苏晴~".
    all_token_pairs: list[tuple[str, str]] = []
    for info in asleep_infos:
        cid = str(info["id"])
        std_tokens, _ = tokens_by_cid[cid]
        for tok in std_tokens:
            all_token_pairs.append((tok, cid))
    all_token_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)

    matched_set: set[str] = set()

    # 1. Explicit @mention in spoken text (e.g. "@苏晴 在吗")
    for info in asleep_infos:
        cid = str(info["id"])
        std_tokens, single_at = tokens_by_cid[cid]
        for tok in std_tokens:
            if tok.isascii():
                if len(tok) >= 2 and re.search(
                    rf"@{re.escape(tok)}(?![A-Za-z0-9])", spoken, re.IGNORECASE
                ):
                    matched_set.add(cid)
                    break
            elif f"@{tok}" in spoken:
                matched_set.add(cid)
                break
        if cid not in matched_set:
            for ch_alias in single_at:
                if f"@{ch_alias}" in spoken:
                    matched_set.add(cid)
                    break

    # 2. Leading vocative (single or multi-name, optionally preceded by calling interjection like "喂")
    call_head = _DIRECT_CALL_LEAD_PREFIX_RE.sub("", spoken).strip()
    if call_head:
        pos = 0
        lead_cids: list[str] = []
        while pos < len(call_head):
            sub = call_head[pos:]
            hit_cid: str | None = None
            hit_len = 0
            for tok, cid in all_token_pairs:
                end_idx = _match_token_at_start(sub, tok)
                if end_idx is not None:
                    hit_cid = cid
                    hit_len = end_idx
                    break
            if hit_cid is None:
                break
            lead_cids.append(hit_cid)
            pos += hit_len
            rest = call_head[pos:]
            sep_m = _DIRECT_CALL_MULTI_SEP_RE.match(rest)
            if sep_m:
                # Only continue consuming if another sleeping character token follows the separator.
                after_sep = rest[sep_m.end() :]
                if any(_match_token_at_start(after_sep, tok) is not None for tok, _ in all_token_pairs):
                    pos += sep_m.end()
                    continue
            break

        if lead_cids:
            remainder = call_head[pos:]
            if _DIRECT_CALL_VOCATIVE_END_RE.match(remainder):
                matched_set.update(lead_cids)

    # 3. Trailing vocative (e.g. "在吗，苏晴？", "我回来啦，苏晴~")
    for info in asleep_infos:
        cid = str(info["id"])
        if cid in matched_set:
            continue
        std_tokens, _ = tokens_by_cid[cid]
        for tok in std_tokens:
            if tok.isascii() and len(tok) < 2:
                continue
            flags = re.IGNORECASE if tok.isascii() else 0
            pattern = (
                rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])"
                if tok.isascii()
                else re.escape(tok)
            )
            for m in re.finditer(pattern, spoken, flags):
                tail = spoken[m.end() :]
                if not _DIRECT_CALL_TRAILING_END_RE.match(tail):
                    continue
                head_before = spoken[: m.start()]
                head_stripped = head_before.rstrip()
                if _DIRECT_CALL_THIRD_PERSON_BEFORE_RE.search(head_stripped):
                    continue
                if _DIRECT_CALL_TRAILING_BOUNDARY_RE.search(head_before):
                    matched_set.add(cid)
                    break
            if cid in matched_set:
                break

    return [str(info["id"]) for info in asleep_infos if str(info["id"]) in matched_set]

# Conservative leading system timestamp/channel prefix regex to strip accidental model echo
# (e.g. "[14:32 · 手机消息] ", "[05-11 22:15 · 主角的家·客厅当面] "). Never matches [SILENT] or TTS tags.
_ECHOED_TIME_CHANNEL_PREFIX_RE = re.compile(
    r"^\s*\[(?:(?:\d{2,4}-)?\d{2}-\d{2}\s+)?\d{1,2}:\d{2}\s*[·•]\s*"
    r"(?:手机消息|手机|当面|群聊|[^\]]{1,24})\]\s*"
)

# Internal thinking / media / control tags stripped before feeding character reply into schedule revisor.
# Deliberately preserves all spoken text and RP narration (e.g. （起身出门）) without truncation.
_SCHEDULE_REPLY_STRIP_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"<thought\b[^>]*>[\s\S]*?</thought>", re.IGNORECASE),
    re.compile(r"<think\b[^>]*>[\s\S]*?</think>", re.IGNORECASE),
    re.compile(r"</(?:thought|think)\s*>", re.IGNORECASE),
    re.compile(r"<image\b[^>]*>[\s\S]*?</image>|<image\b[^>]*/>", re.IGNORECASE),
    re.compile(r"<draw\b[^>]*>[\s\S]*?</draw>|<draw\b[^>]*/>", re.IGNORECASE),
    re.compile(r"</?voice\b[^>]*>", re.IGNORECASE),
    re.compile(r"\[(?:IMG|IMAGE):[^\]]*\]", re.IGNORECASE),
    re.compile(r"\[SILENT\]", re.IGNORECASE),
)

DEFAULT_POST_TURN_HOOK_TIMEOUT_S: float = 60.0
DEFAULT_POST_TURN_SUMMARY_TIMEOUT_S: float = 120.0
_VOICE_META_MAX_ENTRIES: int = 300


def clean_reply_for_schedule(text: str) -> str:
    """Strip internal thinking/format control tags from a character reply without truncating spoken/RP content."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = text
    for pattern in _SCHEDULE_REPLY_STRIP_RES:
        cleaned = pattern.sub("", cleaned)
    cleaned, _ = strip_echoed_system_prefix(cleaned)
    return cleaned.strip()


def strip_echoed_system_prefix(text: str) -> tuple[str, str | None]:
    """Conservatively strip accidental leading `[MM-DD HH:MM · channel]` echo from a model reply.

    Only strips from the very beginning of `text` and ONLY commits if the remaining reply body
    is non-empty (never washes a reply down to empty text). Returns `(cleaned, stripped_prefix)`.
    """
    if not isinstance(text, str) or not text:
        return text, None

    current = text
    stripped_parts: list[str] = []
    for _ in range(3):
        m = _ECHOED_TIME_CHANNEL_PREFIX_RE.match(current)
        if not m:
            break
        candidate = current[m.end() :]
        if not candidate.strip():
            # Never strip away the entire reply body.
            break
        stripped_parts.append(m.group(0))
        current = candidate

    if not stripped_parts:
        return text, None
    return current, "".join(stripped_parts)


def _is_immediate_phone_closing(text: str) -> bool:
    """Return True for complete closing greetings that must always bypass phone debounce."""
    stripped = (text or "").strip()
    return bool(stripped and _COMPLETE_CLOSING_RE.fullmatch(stripped))


def _parse_bool_config(raw: Any, default: bool = True) -> bool:
    """Safely parse boolean config values stored as bool, int, or string."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned in ("true", "1", "yes", "on"):
            return True
        if cleaned in ("false", "0", "no", "off", ""):
            return False
        return default
    return bool(raw)


def _extract_burst_group_id(msg: dict[str, Any]) -> str:
    """Extract non-empty ``burst_group_id`` from a message dict (supporting ``metadata`` or ``metadata_json``)."""
    meta = msg.get("metadata")
    if not isinstance(meta, dict):
        raw_meta = msg.get("metadata_json")
        if isinstance(raw_meta, str) and raw_meta.strip():
            try:
                parsed = json.loads(raw_meta)
                meta = parsed if isinstance(parsed, dict) else None
            except (TypeError, ValueError):
                meta = None
    if not isinstance(meta, dict):
        return ""
    return str(meta.get("burst_group_id") or "").strip()


def _resolve_voice_bubble_index(
    raw_text_after_move: str,
    burst_bubbles: list[str],
    *,
    has_extracted_voice: bool,
) -> int:
    """Map an extracted ``<voice>`` tag to the single burst bubble index it belongs to (default: last bubble)."""
    if not burst_bubbles:
        return 0
    last_idx = len(burst_bubbles) - 1
    if not has_extracted_voice or not raw_text_after_move:
        return last_idx
    match = _VOICE_TAG_LOCATE_RE.search(raw_text_after_move)
    if match is None:
        return last_idx
    prefix = raw_text_after_move[: match.start()]
    segs = prefix.split(BURST_SEPARATOR)
    completed_before = sum(1 for seg in segs[:-1] if seg.strip())
    return min(last_idx, completed_before)


def is_suspense_opener(text: str) -> bool:
    """0ms heuristic identifying unfinished/suspenseful phone openers eligible for short debounce.

    Complete closing phrases (e.g. '晚安', '早安', '再见', '睡了') ALWAYS return False so they
    dispatch immediately with 0 delay and receive a normal reply.
    """
    stripped = text.strip()
    if not stripped:
        return False

    if _COMPLETE_CLOSING_RE.fullmatch(stripped):
        return False

    if stripped.endswith(_TRAILING_CONTINUATION_SUFFIXES):
        return True

    for phrase in _SUSPENSE_OPENERS:
        if phrase in stripped:
            # Avoid holding an already long, self-contained sentence ending with terminal punctuation.
            if len(stripped) > 20 and stripped.endswith(_COMPLETE_SENTENCE_ENDINGS):
                return False
            return True

    return False


def _dedupe_str_ids(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _dedupe_decision_post_turn_specs(
    specs: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deduplicate & merge deferred decision post-turn specs by ``char_id`` in first-appearance order.

    When a character speaks multiple times in the same user turn (e.g. ``air_followup`` banter
    with ``per_char_cap=2``), fanning out raw specs launches duplicate concurrent decision hooks
    (notably ``schedule_revisor``) for the same character. Merging per ``char_id`` guarantees:
    - Base metadata comes from the character's latest spec (latest ``reply_message_id`` /
      ``expected_epoch`` / ``manifest``), while preserving original character appearance order;
    - All non-empty ``reply_content`` strings from that character are joined in speaking order
      with ``\\n`` so earlier schedule/location commitments are never lost;
    - ``skip_schedule_revisor`` is ``True`` ONLY when every spec for that character is ``True``;
    - ``is_followup`` is ``True`` ONLY when every spec for that character is ``True`` (and
      ``manifest.should_curate`` / ``manifest.recalled_memory_ids`` are preserved across specs
      so primary speakers do not lose curation eligibility after a follow-up banter reply);
    - Immediate per-message hooks (``voice_tts`` / ``reinforce`` / ``memory_summarizer``) are
      untouched because they already executed upon each message commit.
    """
    if not specs:
        return []

    slots: list[tuple[str | None, list[dict[str, Any]]]] = []
    char_index: dict[str, int] = {}
    for spec in specs:
        if not isinstance(spec, dict):
            continue
        cid = str(spec.get("char_id") or "").strip()
        if not cid:
            slots.append((None, [spec]))
            continue
        existing_idx = char_index.get(cid)
        if existing_idx is None:
            char_index[cid] = len(slots)
            slots.append((cid, [spec]))
        else:
            slots[existing_idx][1].append(spec)

    deduped: list[dict[str, Any]] = []
    merged_summaries: list[str] = []
    for cid, group in slots:
        if cid is None or len(group) == 1:
            deduped.append(dict(group[0]))
            continue

        base = group[-1]
        merged = dict(base)

        reply_parts: list[str] = []
        for item in group:
            raw_reply = str(item.get("reply_content") or "")
            if raw_reply.strip():
                reply_parts.append(raw_reply.strip())
        merged["reply_content"] = "\n".join(reply_parts)

        merged["skip_schedule_revisor"] = all(
            bool(item.get("skip_schedule_revisor")) for item in group
        )
        merged["is_followup"] = all(bool(item.get("is_followup")) for item in group)

        if not str(merged.get("user_text") or "").strip():
            for item in reversed(group):
                ut = str(item.get("user_text") or "")
                if ut.strip():
                    merged["user_text"] = ut
                    break
        if merged.get("trigger_message_id") is None:
            for item in reversed(group):
                if item.get("trigger_message_id") is not None:
                    merged["trigger_message_id"] = item.get("trigger_message_id")
                    break

        base_manifest = base.get("manifest")
        merged_manifest = (
            dict(base_manifest) if isinstance(base_manifest, dict) else base_manifest
        )
        any_should_curate = any(
            isinstance(item.get("manifest"), dict)
            and bool(item["manifest"].get("should_curate", False))
            for item in group
        )
        if any_should_curate:
            if not isinstance(merged_manifest, dict):
                merged_manifest = {}
            merged_manifest["should_curate"] = True

        all_recalled_ids: list[Any] = []
        seen_recalled: set[str] = set()
        for item in group:
            item_manifest = item.get("manifest")
            if not isinstance(item_manifest, dict):
                continue
            for mid in item_manifest.get("recalled_memory_ids") or ():
                key = str(mid)
                if key not in seen_recalled:
                    seen_recalled.add(key)
                    all_recalled_ids.append(mid)
        if all_recalled_ids:
            if not isinstance(merged_manifest, dict):
                merged_manifest = {}
            merged_manifest["recalled_memory_ids"] = all_recalled_ids
        if merged_manifest is not None:
            merged["manifest"] = merged_manifest

        deduped.append(merged)
        reply_ids = [item.get("reply_message_id") for item in group]
        merged_summaries.append(
            f"{cid}({len(group)}->1, reply_msgs={reply_ids}, "
            f"skip_schedule_revisor={merged['skip_schedule_revisor']})"
        )

    if merged_summaries:
        first = deduped[0] if deduped else {}
        logger.info(
            "Deduplicated deferred post-turn decision specs: room_key=%s trigger_msg=%s "
            "raw_count=%d deduped_count=%d merged=[%s]",
            first.get("room_key"),
            first.get("trigger_message_id"),
            len(specs),
            len(deduped),
            "; ".join(merged_summaries),
        )

    return deduped


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return True if ``fn`` accepts keyword argument ``name`` or ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _preview_text(text: str, max_chars: int = 40) -> str:
    compact = " ".join(str(text or "").split())
    return compact[:max_chars]


def _apply_post_turn_image_decision_safe(
    pre_decision: Any,
    fallback_mode: str | None,
    fallback_reason: str,
) -> tuple[str | None, str, str | None]:
    """Delegate to ``chat_image.apply_post_turn_image_decision`` when available, with identical contract fallback."""
    shared_fn = getattr(_chat_image_mod, "apply_post_turn_image_decision", None)
    if callable(shared_fn):
        return shared_fn(pre_decision, fallback_mode, fallback_reason)
    if pre_decision is None:
        return fallback_mode, fallback_reason, None
    should_gen = (
        pre_decision.get("should_generate")
        if isinstance(pre_decision, dict)
        else getattr(pre_decision, "should_generate", None)
    )
    if should_gen is False:
        logger.info(
            "Auto chat image rejected by post-turn decision (fallback_mode=%s, fallback_reason=%s)",
            fallback_mode,
            fallback_reason,
        )
        return None, "decision_rejected", None
    if should_gen is True:
        raw_mode = (
            pre_decision.get("image_mode")
            if isinstance(pre_decision, dict)
            else getattr(pre_decision, "image_mode", None)
        )
        eff_mode = raw_mode if raw_mode in ("selfie", "scene") else (fallback_mode or "scene")
        raw_target = (
            pre_decision.get("target_char_id")
            if isinstance(pre_decision, dict)
            else getattr(pre_decision, "target_char_id", None)
        )
        pref_target = (
            str(raw_target).strip()
            if isinstance(raw_target, str) and raw_target.strip()
            else None
        )
        return eff_mode, "decision_confirmed", pref_target
    return fallback_mode, fallback_reason, None


def _parse_attachments_json(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []


def _could_still_be_silent_token(text: str) -> bool:
    """Return True while streamed prefix might still resolve to exact `[SILENT]`."""
    stripped = text.lstrip()
    if not stripped:
        return True
    if len(stripped) > len(SILENT_TOKEN):
        return stripped.rstrip() == SILENT_TOKEN
    return SILENT_TOKEN.startswith(stripped)


@dataclass
class _CharacterDraft:
    character_id: str
    character_name: str = ""
    content: str = ""
    thought_content: str = ""
    started_at: str = field(default_factory=utc_now_iso)
    status: str = "streaming"  # streaming | done | silent | error | stopped
    delta_seq: int = 0
    is_followup: bool = False
    draft_id: str = field(default_factory=lambda: f"draft_{uuid.uuid4().hex[:10]}")
    followup_style: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "draft_id": self.draft_id,
            "character_id": self.character_id,
            "character_name": self.character_name,
            "content": self.content,
            "thought_content": self.thought_content,
            "started_at": self.started_at,
            "status": self.status,
            "delta_seq": self.delta_seq,
            "is_followup": self.is_followup,
        }
        if self.followup_style:
            payload["followup_style"] = self.followup_style
        return payload


def _is_transit_physically_departed(active_transit: Any, room_id: str) -> bool:
    """Return True if an active transit means the character has physically departed ``room_id``.

    During ``phase == "dressing"``, the character is still physically preparing inside
    ``from_room_id`` and has NOT left the origin room yet.
    """
    if not isinstance(active_transit, dict):
        return False
    if active_transit.get("to_room_id") == room_id:
        return False
    phase = str(active_transit.get("phase") or "").strip().lower()
    if phase == "dressing":
        from_room = str(active_transit.get("from_room_id") or "").strip()
        if not from_room or from_room == room_id:
            return False
    return True


@dataclass
class _RoomGenerationRun:
    run_id: str
    room_key: str
    channel: str
    kind: str  # "send" | "regenerate"
    started_at: str = field(default_factory=utc_now_iso)
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    cancel_reason: str | None = None
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[Any] | None = None
    drafts: dict[str, _CharacterDraft] = field(default_factory=dict)
    active_draft_by_char: dict[str, str] = field(default_factory=dict)
    stage: str = "selecting"  # selecting | streaming | relay_deciding | finishing
    pending_target_ids: list[str] = field(default_factory=list)
    subscribers: set[asyncio.Queue[dict[str, Any] | None]] = field(default_factory=set)
    finished: bool = False
    stopped: bool = False
    superseded: bool = False
    replacement_persisted: bool = False


async def _await_shielded(task: asyncio.Task[Any]) -> Any:
    """Await a critical task to completion even if the caller receives repeated CancelledError."""
    while not task.done():
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    return task.result()


@dataclass
class _ActiveTurn:
    turn_id: int
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    run: _RoomGenerationRun | None = None


@dataclass(eq=False)
class _ActiveEncounterEntry:
    task: asyncio.Task[Any]
    cancel_event: asyncio.Event
    character_id: str = ""
    cancel_reason: str | None = None
    commit_started: bool = False


class TurnOrchestrator:
    """Coordinates chat turns across in-person and phone channels with guard, air coordinator,
    parallel/serial multi-character generation, decoupled background runs & memory hooks.
    """

    def __init__(
        self,
        db: Database,
        settings: Settings,
        llm_client: Any,
        prompt_composer: PromptComposer,
        timeline_service: TimelineService,
        state_service: Any = None,
        rest_gate: Any = None,
        schedule_service: Any = None,
        air_coordinator: Any = None,
        memory_retriever: Any = None,
        memory_summarizer: Any = None,
        ws_hub: Any = None,
        proactive_engine: Any = None,
        tts_service: Any = None,
        wardrobe_service: Any = None,
        image_gen_service: Any = None,
        transit_service: Any = None,
        tv_service: Any = None,
        encounter_service: Any = None,
        decision_client: Any = None,
        directed_scene_service: Any = None,
        map_service: Any = None,
        burst_delay_fn: Callable[[str], float] | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.llm_client = llm_client
        self.prompt_composer = prompt_composer
        self.timeline_service = timeline_service
        self.state_service = state_service
        self.rest_gate = rest_gate
        self.schedule_service = schedule_service
        self.air_coordinator = air_coordinator
        self.memory_retriever = memory_retriever
        self.memory_summarizer = memory_summarizer
        self.ws_hub = ws_hub
        self.proactive_engine = proactive_engine
        self.tts_service = tts_service
        self.wardrobe_service = wardrobe_service
        self.image_gen_service = image_gen_service
        self.transit_service = transit_service
        self.tv_service = tv_service
        self.encounter_service = encounter_service
        self.decision_client = decision_client
        self.directed_scene_service = directed_scene_service
        self.map_service = map_service
        self._burst_delay_fn: Callable[[str], float] = (
            burst_delay_fn if burst_delay_fn is not None else compute_burst_delay_seconds
        )

        self._room_turns: dict[str, _ActiveTurn] = {}
        self._room_turn_counter: dict[str, int] = {}
        self._room_turn_ingress_seq: dict[str, int] = {}
        self._room_ingress_seq: dict[str, int] = {}
        self._room_ingress_tail: dict[str, asyncio.Event] = {}
        self._room_sleep_decision_cancels: dict[str, set[asyncio.Event]] = {}
        self._room_pending_superseded_merge: set[str] = set()
        self._phone_debounce_chain_started_at: dict[str, float] = {}
        self._room_locks: dict[str, asyncio.Lock] = {}
        self._room_regenerate_admission_locks: dict[str, asyncio.Lock] = {}
        self._room_runs: dict[str, list[_RoomGenerationRun]] = {}
        self._encounter_tasks: dict[str, set[_ActiveEncounterEntry]] = {}
        self._background_runs: set[asyncio.Task[Any]] = set()
        self._post_turn_tasks: set[asyncio.Task[Any]] = set()
        self._summarizing_chars: set[str] = set()
        self._voice_meta_lock: asyncio.Lock = asyncio.Lock()
        self.post_turn_hook_timeout_s: float = DEFAULT_POST_TURN_HOOK_TIMEOUT_S
        self.post_turn_summary_timeout_s: float = DEFAULT_POST_TURN_SUMMARY_TIMEOUT_S

    def set_tv_service(self, tv_service: Any) -> None:
        """Bind or update the optional TvService instance."""
        self.tv_service = tv_service

    def set_encounter_service(self, encounter_service: Any) -> None:
        """Bind or update the optional RoomEncounterService instance."""
        self.encounter_service = encounter_service

    def set_decision_client(self, decision_client: Any) -> None:
        """Bind or update the optional DecisionClient instance."""
        self.decision_client = decision_client

    def set_directed_scene_service(self, directed_scene_service: Any) -> None:
        """Bind or update the optional DirectedSceneService instance."""
        self.directed_scene_service = directed_scene_service

    def set_map_service(self, map_service: Any) -> None:
        """Bind or update the optional MapService instance."""
        self.map_service = map_service

    def is_room_busy(self, room_key: str) -> bool:
        """Return True if `room_key` currently holds its room lock or has any active uncancelled run."""
        lock = self._get_room_lock(room_key)
        if lock is not None and lock.locked():
            return True
        runs = self._room_runs.get(room_key)
        if runs and any(not r.finished and not r.cancel_event.is_set() for r in runs):
            return True
        return False

    def _cancel_room_encounters(
        self,
        room_key: str,
        *,
        room_id: str | None = None,
        reason: str = "user_room_message",
    ) -> int:
        """Non-blocking immediate cancellation of any pending/running room encounter turns for `room_key`."""
        # Immediately cancel any in-flight encounter decision in RoomEncounterService before
        # any async sleep-wake wait or DB persist, without resetting persisted unanswered counters.
        if self.encounter_service is not None:
            clean_room_id = str(room_id or "").strip()
            if not clean_room_id and isinstance(room_key, str) and room_key.startswith("room:"):
                clean_room_id = room_key[len("room:") :].strip()
            cancel_dec_fn = getattr(self.encounter_service, "cancel_pending_room_decision", None)
            if clean_room_id and callable(cancel_dec_fn):
                try:
                    if _accepts_kwarg(cancel_dec_fn, "reason"):
                        cancel_dec_fn(clean_room_id, reason=reason)
                    else:
                        cancel_dec_fn(clean_room_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "encounter_service.cancel_pending_room_decision failed (room_id=%s err_type=%s)",
                        clean_room_id,
                        type(exc).__name__,
                    )
        entries = self._encounter_tasks.pop(room_key, None)
        if not entries:
            return 0
        cur_task = asyncio.current_task()
        cancelled_tasks = 0
        for entry in list(entries):
            entry.cancel_reason = reason
            entry.cancel_event.set()
            if not entry.commit_started and not entry.task.done() and entry.task is not cur_task:
                entry.task.cancel()
                cancelled_tasks += 1
        logger.info(
            "Signalled immediate cancellation for %d pending/active room encounter(s) "
            "(task_cancelled=%d) in room_key=%s (reason=%s)",
            len(entries),
            cancelled_tasks,
            room_key,
            reason,
        )
        return len(entries)

    def cancel_room_encounters(self, room_id_or_key: str, *, reason: str = "user_left_room") -> int:
        """Public alias to immediately preempt/cancel active room encounters by room_id or room_key."""
        raw = str(room_id_or_key or "").strip()
        if not raw:
            return 0
        room_key = raw if ":" in raw else f"room:{raw}"
        return self._cancel_room_encounters(room_key, reason=reason)

    def cancel_character_encounters(
        self,
        character_id: str,
        *,
        reason: str = "character_disabled",
    ) -> int:
        """Immediately cancel any pending/active room encounter turns belonging to ``character_id``."""
        cid = str(character_id or "").strip()
        if not cid:
            return 0
        cur_task = asyncio.current_task()
        cancelled_entries = 0
        cancelled_tasks = 0
        for room_key in list(self._encounter_tasks.keys()):
            bucket = self._encounter_tasks.get(room_key)
            if not bucket:
                continue
            matching = [e for e in list(bucket) if e.character_id == cid]
            if not matching:
                continue
            for entry in matching:
                bucket.discard(entry)
                entry.cancel_reason = reason
                entry.cancel_event.set()
                cancelled_entries += 1
                if not entry.commit_started and not entry.task.done() and entry.task is not cur_task:
                    entry.task.cancel()
                    cancelled_tasks += 1
            if not bucket:
                self._encounter_tasks.pop(room_key, None)
        if cancelled_entries:
            logger.info(
                "Cancelled %d active room encounter(s) (task_cancelled=%d) for character_id=%s (reason=%s)",
                cancelled_entries,
                cancelled_tasks,
                cid,
                reason,
            )
        return cancelled_entries

    def _notify_encounter_user_room_message(self, room_id: str | None) -> None:
        """Notify RoomEncounterService that the user spoke in `room_id` (resets idle breaker)."""
        clean_room = str(room_id or "").strip()
        if not clean_room or self.encounter_service is None:
            return
        notify_fn = getattr(self.encounter_service, "notify_user_room_message", None)
        if not callable(notify_fn):
            return
        try:
            notify_fn(clean_room)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "encounter_service.notify_user_room_message failed (room_id=%s err_type=%s)",
                clean_room,
                type(exc).__name__,
            )

    def _enrich_message_for_broadcast(self, msg: Any) -> Any:
        """Attach dynamic 30m `tv_share.cover_proxy_url` on WS broadcast payload copies without mutating DB."""
        if not isinstance(msg, dict) or self.tv_service is None:
            return msg
        meta = msg.get("metadata")
        if not isinstance(meta, dict) or not isinstance(meta.get("tv_share"), dict):
            return msg
        enrich_fn = getattr(self.tv_service, "enrich_tv_share_metadata", None)
        if not callable(enrich_fn):
            return msg
        enriched = dict(msg)
        enriched["metadata"] = enrich_fn(meta)
        return enriched

    async def _notify_tv_user_activity(self, *, channel: str, room_id: str | None) -> None:
        """Lock-free instant cancellation of any pending/running TV auto-comment before acquiring room lock."""
        if channel != "in_person" or not room_id or self.tv_service is None:
            return
        notify_fn = getattr(self.tv_service, "notify_user_activity", None)
        if not callable(notify_fn):
            return
        try:
            active_wid = await get_active_world_id(self.db)
            notify_fn(active_wid, room_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "tv_service.notify_user_activity failed (room_id=%s err_type=%s)",
                room_id,
                type(exc).__name__,
            )

    async def _resolve_active_tv_tag(
        self,
        *,
        channel: str,
        room_id: str | None,
        world_id: str | None = None,
    ) -> dict[str, str] | None:
        if channel != "in_person" or not room_id or self.tv_service is None:
            return None
        get_tag_fn = getattr(self.tv_service, "get_active_tv_tag", None)
        if not callable(get_tag_fn):
            return None
        try:
            wid = world_id or await get_active_world_id(self.db)
            res = get_tag_fn(wid, room_id)
            tag = await res if inspect.isawaitable(res) else res
            return tag if isinstance(tag, dict) else None
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "tv_service.get_active_tv_tag failed (room_id=%s err_type=%s)",
                room_id,
                type(exc).__name__,
            )
            return None

    async def _resolve_ephemeral_tv_images(
        self,
        *,
        channel: str,
        room_id: str | None,
        world_id: str | None = None,
    ) -> list[dict[str, str]]:
        if channel != "in_person" or not room_id or self.tv_service is None:
            return []
        get_frame_fn = getattr(self.tv_service, "get_ephemeral_frame_for_chat", None)
        if not callable(get_frame_fn):
            return []
        try:
            wid = world_id or await get_active_world_id(self.db)
            res = get_frame_fn(wid, room_id)
            frames = await res if inspect.isawaitable(res) else res
            return list(frames) if isinstance(frames, list) else []
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "tv_service.get_ephemeral_frame_for_chat failed (room_id=%s err_type=%s)",
                room_id,
                type(exc).__name__,
            )
            return []

    async def _persist_tv_message_tag(
        self,
        message_id: int | None,
        tv_tag: dict[str, str] | None,
    ) -> None:
        """Idempotently persist tv_message_tags for W1/W2 third-party video memory isolation."""
        if message_id is None or not isinstance(tv_tag, dict):
            return
        world_id = str(tv_tag.get("world_id") or "").strip()
        room_id = str(tv_tag.get("room_id") or "").strip()
        if not world_id or not room_id:
            return
        tv_title = str(tv_tag.get("tv_title") or "")
        source_kind = str(tv_tag.get("source_kind") or "")
        try:
            await self.db.execute_write(
                """
                INSERT OR IGNORE INTO tv_message_tags
                  (message_id, world_id, room_id, tv_title, source_kind, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (int(message_id), world_id, room_id, tv_title, source_kind, utc_now_iso()),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed persisting tv_message_tags for message_id=%s err_type=%s",
                message_id,
                type(exc).__name__,
            )

    # ------------------------------------------------------------------
    # Background run lifecycle, active draft inspection & explicit stop
    # ------------------------------------------------------------------

    async def wait_active_runs(
        self,
        room_key: str | None = None,
        timeout: float = 5.0,
    ) -> None:
        """Wait for currently active background generation runs to finish."""
        if room_key is not None:
            runs = list(self._room_runs.get(room_key, []))
            tasks = [r.task for r in runs if r.task is not None and not r.task.done()]
        else:
            tasks = [t for t in self._background_runs if not t.done()]
        if not tasks:
            return
        await asyncio.wait(tasks, timeout=timeout)

    async def flush_post_turn_tasks(self, timeout: float = 5.0) -> None:
        if self._background_runs:
            await self.wait_active_runs(timeout=timeout)
        if not self._post_turn_tasks:
            return
        tasks = list(self._post_turn_tasks)
        await asyncio.wait(tasks, timeout=timeout)

    def get_active_generation(self, room_key: str) -> dict[str, Any]:
        """Return live in-flight generation snapshot for `room_key` (read-only)."""
        runs = [
            r
            for r in self._room_runs.get(room_key, [])
            if not r.finished and not r.cancel_event.is_set()
        ]
        if not runs:
            return {
                "active": False,
                "room_key": room_key,
                "run_id": None,
                "drafts": [],
            }

        latest_run = runs[-1]
        drafts: list[dict[str, Any]] = []
        streaming_char_ids: set[str] = set()
        for run in runs:
            for draft in run.drafts.values():
                if draft.status == "streaming":
                    drafts.append(draft.to_public_dict())
                    streaming_char_ids.add(draft.character_id)

        pending_target_ids = _dedupe_str_ids(
            [
                cid
                for run in runs
                for cid in run.pending_target_ids
                if cid not in streaming_char_ids
            ]
        )
        effective_stage = latest_run.stage
        if drafts:
            effective_stage = "streaming"
        elif effective_stage not in ("selecting", "streaming", "relay_deciding", "finishing"):
            effective_stage = "selecting"

        return {
            "active": True,
            "room_key": room_key,
            "run_id": latest_run.run_id,
            "stage": effective_stage,
            "pending_target_ids": pending_target_ids,
            "drafts": drafts,
        }

    async def stop_room_generation(self, room_key: str) -> dict[str, Any]:
        """Explicitly cancel active background generation(s) for `room_key` on user Stop click."""
        self._cancel_room_encounters(room_key, reason="stopped_by_user")
        runs = [r for r in list(self._room_runs.get(room_key, [])) if not r.finished]
        if not runs:
            return {
                "ok": True,
                "stopped": False,
                "room_key": room_key,
                "stopped_count": 0,
            }

        for run in runs:
            run.cancel_reason = "stopped_by_user"
            run.stopped = True
            run.cancel_event.set()

        logger.info(
            "air_interrupted room_key=%s stage=stop_room_generation stopped_count=%d reason=stopped_by_user",
            room_key,
            len(runs),
        )

        # Wait briefly for graceful stream abort; fall back to direct task cancel if blocked.
        wait_tasks = [asyncio.create_task(r.done_event.wait()) for r in runs]
        try:
            _done, pending = await asyncio.wait(wait_tasks, timeout=1.0)
            for wt in pending:
                wt.cancel()
        finally:
            for wt in wait_tasks:
                if not wt.done():
                    wt.cancel()

        stuck_tasks = [
            r.task for r in runs if r.task is not None and not r.task.done()
        ]
        if stuck_tasks:
            for t in stuck_tasks:
                t.cancel()
            await asyncio.gather(*stuck_tasks, return_exceptions=True)

        return {
            "ok": True,
            "stopped": True,
            "room_key": room_key,
            "stopped_count": len(runs),
        }

    async def iter_run_events(
        self,
        run: _RoomGenerationRun,
        queue: asyncio.Queue[dict[str, Any] | None],
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield events from a subscriber queue; detaching NEVER cancels the background run."""
        try:
            while True:
                evt = await queue.get()
                if evt is None:
                    break
                yield evt
        finally:
            run.subscribers.discard(queue)

    async def _broadcast_ws(
        self,
        event_type: str,
        payload: dict[str, Any],
    ) -> None:
        if self.ws_hub is None:
            return
        broadcast_fn = getattr(self.ws_hub, "broadcast", None)
        if not callable(broadcast_fn):
            return
        try:
            res = broadcast_fn(event_type, payload)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.warning(
                "WS broadcast failed for event=%s err_type=%s",
                event_type,
                type(exc).__name__,
            )

    async def _emit_run_event(
        self,
        run: _RoomGenerationRun,
        evt: dict[str, Any],
    ) -> None:
        """Fan out one generation event to local SSE subscribers, live draft store, and WS hub."""
        for q in list(run.subscribers):
            q.put_nowait(evt)

        evt_type = str(evt.get("type") or "")

        def _resolve_active_draft(cid: str, raw_draft_id: Any) -> _CharacterDraft | None:
            did = str(raw_draft_id or "").strip()
            if did and did in run.drafts:
                return run.drafts[did]
            if cid:
                active_did = run.active_draft_by_char.get(cid)
                if active_did and active_did in run.drafts:
                    return run.drafts[active_did]
            return None

        if evt_type == "air_decision":
            raw_targets = evt.get("targets") or []
            targets = _dedupe_str_ids(
                [str(t).strip() for t in raw_targets if str(t or "").strip()]
            )
            run.pending_target_ids = list(targets)
            run.stage = "streaming" if targets else "finishing"
        elif evt_type == "relay_deciding":
            run.stage = "relay_deciding"
            run.pending_target_ids.clear()
            await self._broadcast_ws(
                "chat.relay_deciding",
                {
                    "run_id": run.run_id,
                    "room_key": run.room_key,
                    "channel": run.channel,
                },
            )
        elif evt_type == "character_start":
            cid = str(evt.get("character_id") or "")
            cname = str(evt.get("character_name") or "")
            is_followup = bool(evt.get("is_followup", False))
            followup_style = str(evt.get("followup_style") or "").strip() or None
            replaced_draft_id = str(evt.get("replaced_draft_id") or "").strip() or None
            if cid:
                if cid in run.pending_target_ids:
                    run.pending_target_ids = [x for x in run.pending_target_ids if x != cid]
                run.stage = "streaming"
                if replaced_draft_id and replaced_draft_id in run.drafts:
                    prev_replaced = run.drafts[replaced_draft_id]
                    if prev_replaced.status == "streaming":
                        prev_replaced.status = "stopped"
                prev_active_did = run.active_draft_by_char.get(cid)
                if prev_active_did and prev_active_did in run.drafts:
                    prev_active = run.drafts[prev_active_did]
                    if prev_active.status == "streaming":
                        prev_active.status = "stopped"

                draft_id = str(evt.get("draft_id") or "").strip() or f"draft_{uuid.uuid4().hex[:10]}"
                draft = _CharacterDraft(
                    draft_id=draft_id,
                    character_id=cid,
                    character_name=cname,
                    is_followup=is_followup,
                    followup_style=followup_style,
                )
                run.drafts[draft_id] = draft
                run.active_draft_by_char[cid] = draft_id
                ws_start_payload: dict[str, Any] = {
                    "run_id": run.run_id,
                    "draft_id": draft_id,
                    "room_key": run.room_key,
                    "channel": run.channel,
                    "character_id": cid,
                    "character_name": cname,
                    "started_at": draft.started_at,
                    "is_followup": is_followup,
                }
                if followup_style:
                    ws_start_payload["followup_style"] = followup_style
                if replaced_draft_id:
                    ws_start_payload["replaced_draft_id"] = replaced_draft_id
                if "fallback_used" in evt:
                    ws_start_payload["fallback_used"] = bool(evt.get("fallback_used", False))
                if evt.get("fallback_from_model"):
                    ws_start_payload["fallback_from_model"] = str(evt["fallback_from_model"])
                if evt.get("fallback_to_model"):
                    ws_start_payload["fallback_to_model"] = str(evt["fallback_to_model"])
                if evt.get("fallback_from_provider_name"):
                    ws_start_payload["fallback_from_provider_name"] = str(evt["fallback_from_provider_name"])
                if evt.get("fallback_to_provider_name"):
                    ws_start_payload["fallback_to_provider_name"] = str(evt["fallback_to_provider_name"])
                if evt.get("burst_group_id"):
                    ws_start_payload["burst_group_id"] = str(evt["burst_group_id"])
                    ws_start_payload["burst_index"] = int(evt.get("burst_index", 0))
                    ws_start_payload["burst_total"] = int(evt.get("burst_total", 1))
                await self._broadcast_ws("chat.character_start", ws_start_payload)
        elif evt_type == "thought_delta":
            cid = str(evt.get("character_id") or "")
            delta = str(evt.get("delta") or "")
            if cid and delta:
                draft = _resolve_active_draft(cid, evt.get("draft_id"))
                if draft is None:
                    draft_id = str(evt.get("draft_id") or "").strip() or f"draft_{uuid.uuid4().hex[:10]}"
                    draft = _CharacterDraft(draft_id=draft_id, character_id=cid)
                    run.drafts[draft_id] = draft
                    run.active_draft_by_char[cid] = draft_id
                draft.thought_content += delta
                draft.delta_seq += 1
                await self._broadcast_ws(
                    "chat.delta",
                    {
                        "run_id": run.run_id,
                        "draft_id": draft.draft_id,
                        "room_key": run.room_key,
                        "character_id": cid,
                        "kind": "thought",
                        "delta": delta,
                        "delta_seq": draft.delta_seq,
                    },
                )
        elif evt_type == "content_delta":
            cid = str(evt.get("character_id") or "")
            delta = str(evt.get("delta") or "")
            if cid and delta:
                draft = _resolve_active_draft(cid, evt.get("draft_id"))
                if draft is None:
                    draft_id = str(evt.get("draft_id") or "").strip() or f"draft_{uuid.uuid4().hex[:10]}"
                    draft = _CharacterDraft(draft_id=draft_id, character_id=cid)
                    run.drafts[draft_id] = draft
                    run.active_draft_by_char[cid] = draft_id
                draft.content += delta
                draft.delta_seq += 1
                await self._broadcast_ws(
                    "chat.delta",
                    {
                        "run_id": run.run_id,
                        "draft_id": draft.draft_id,
                        "room_key": run.room_key,
                        "character_id": cid,
                        "kind": "content",
                        "delta": delta,
                        "delta_seq": draft.delta_seq,
                    },
                )
        elif evt_type == "character_done":
            cid = str(evt.get("character_id") or "")
            if cid and cid in run.pending_target_ids:
                run.pending_target_ids = [x for x in run.pending_target_ids if x != cid]
            silent = bool(evt.get("silent", False))
            followup_style = str(evt.get("followup_style") or "").strip() or None
            draft = _resolve_active_draft(cid, evt.get("draft_id")) if cid else None
            resolved_draft_id = (
                draft.draft_id
                if draft is not None
                else (str(evt.get("draft_id") or "").strip() or None)
            )
            if draft is not None:
                draft.status = "silent" if silent else "done"
                if not silent:
                    if evt.get("content") is not None:
                        draft.content = str(evt["content"])
                    if evt.get("thought_content") is not None:
                        draft.thought_content = str(evt["thought_content"])
                if cid and run.active_draft_by_char.get(cid) == draft.draft_id:
                    run.active_draft_by_char.pop(cid, None)
            broadcast_msg = self._enrich_message_for_broadcast(evt.get("message"))
            ws_done_payload: dict[str, Any] = {
                "run_id": run.run_id,
                "draft_id": resolved_draft_id,
                "room_key": run.room_key,
                "channel": run.channel,
                "character_id": cid,
                "silent": silent,
                "message_id": evt.get("message_id"),
                "seq": evt.get("seq"),
                "content": evt.get("content"),
                "thought_content": evt.get("thought_content"),
                "trace_id": evt.get("trace_id"),
                "is_followup": bool(evt.get("is_followup", False)),
                "message": broadcast_msg,
            }
            if followup_style:
                ws_done_payload["followup_style"] = followup_style
            if "fallback_used" in evt:
                ws_done_payload["fallback_used"] = bool(evt.get("fallback_used", False))
            if evt.get("fallback_from_model"):
                ws_done_payload["fallback_from_model"] = str(evt["fallback_from_model"])
            if evt.get("fallback_to_model"):
                ws_done_payload["fallback_to_model"] = str(evt["fallback_to_model"])
            if evt.get("burst_group_id"):
                ws_done_payload["burst_group_id"] = str(evt["burst_group_id"])
                ws_done_payload["burst_index"] = int(evt.get("burst_index", 0))
                ws_done_payload["burst_total"] = int(evt.get("burst_total", 1))
            await self._broadcast_ws("chat.character_done", ws_done_payload)
            if not silent and broadcast_msg is not None:
                await self._broadcast_ws(
                    "message.new",
                    {
                        "run_id": run.run_id,
                        "draft_id": resolved_draft_id,
                        "room_key": run.room_key,
                        "channel": run.channel,
                        "character_id": cid,
                        "message_id": evt.get("message_id"),
                        "seq": evt.get("seq"),
                        "message": broadcast_msg,
                    },
                )
        elif evt_type == "error":
            cid = evt.get("character_id")
            if isinstance(cid, str) and cid:
                if cid in run.pending_target_ids:
                    run.pending_target_ids = [x for x in run.pending_target_ids if x != cid]
                draft = _resolve_active_draft(cid, evt.get("draft_id"))
                if draft is not None:
                    draft.status = "error"
                    if run.active_draft_by_char.get(cid) == draft.draft_id:
                        run.active_draft_by_char.pop(cid, None)
            await self._broadcast_ws(
                "chat.error",
                {
                    "run_id": run.run_id,
                    "draft_id": evt.get("draft_id"),
                    "room_key": run.room_key,
                    "character_id": cid,
                    "code": str(evt.get("code") or "ERR_LLM_STREAM_FAILED"),
                    "message": str(evt.get("message") or "模型回复失败"),
                    "detail": evt.get("detail"),
                    "trace_id": evt.get("trace_id"),
                },
            )
        elif evt_type == "restored":
            raw_msgs = evt.get("messages") or []
            enriched_msgs = [
                self._enrich_message_for_broadcast(m) for m in raw_msgs
            ]
            await self._broadcast_ws(
                "message.restored",
                {
                    "run_id": run.run_id,
                    "room_key": run.room_key,
                    "message_ids": list(evt.get("message_ids") or []),
                    "messages": enriched_msgs,
                },
            )
        elif evt_type == "done":
            run.stage = "finishing"
            run.pending_target_ids.clear()
        elif evt_type == "superseded":
            run.superseded = True
            run.stage = "finishing"
            run.pending_target_ids.clear()
            for draft in run.drafts.values():
                if draft.status == "streaming":
                    draft.status = "stopped"
            run.active_draft_by_char.clear()
        elif evt_type == "stopped":
            run.stopped = True
            run.stage = "finishing"
            run.pending_target_ids.clear()
            for draft in run.drafts.values():
                if draft.status == "streaming":
                    draft.status = "stopped"
            run.active_draft_by_char.clear()

    async def _finalize_run(self, run: _RoomGenerationRun) -> None:
        run.finished = True
        run.stage = "finishing"
        run.pending_target_ids.clear()
        for draft in run.drafts.values():
            if draft.status == "streaming":
                draft.status = (
                    "stopped" if (run.stopped or run.cancel_event.is_set()) else "done"
                )

        room_runs = self._room_runs.get(run.room_key)
        has_other_active_run = False
        if room_runs is not None:
            if run in room_runs:
                room_runs.remove(run)
            has_other_active_run = any(
                not r.finished and not r.cancel_event.is_set()
                for r in room_runs
            )
            if not room_runs:
                self._room_runs.pop(run.room_key, None)

        try:
            if not has_other_active_run:
                await self._broadcast_ws(
                    "chat.done",
                    {
                        "run_id": run.run_id,
                        "room_key": run.room_key,
                        "stopped": bool(
                            run.stopped or run.cancel_reason == "stopped_by_user"
                        ),
                        "superseded": bool(run.superseded),
                        "reason": run.cancel_reason,
                    },
                )
        finally:
            for q in list(run.subscribers):
                q.put_nowait(None)
            run.done_event.set()

    async def _get_multi_char_reply_mode(self) -> str:
        raw = await self.db.get_config(
            "multi_char_reply_mode",
            _DEFAULT_MULTI_CHAR_REPLY_MODE,
        )
        return "parallel" if raw == "parallel" else "serial"

    # ------------------------------------------------------------------
    # Proactive, voice tool policy & post-turn hooks
    # ------------------------------------------------------------------

    async def _load_tts_voice_config(self) -> dict[str, Any]:
        """Load normalized TTS voice-tool settings defensively (supports stubs without config methods)."""
        defaults: dict[str, Any] = {
            "available": False,
            "enabled": False,
            "tts_ready": False,
            "llm_voice_enabled": False,
            "llm_voice_cooldown_turns": 2,
            "llm_voice_max_seconds": VOICE_MAX_SECONDS_DEFAULT,
            "llm_voice_max_chars": VOICE_MAX_CHARS_DEFAULT,
            "allow_default_voice_fallback": True,
        }
        if self.tts_service is None:
            return defaults

        cfg: dict[str, Any] | None = None
        for getter_name in ("get_public_config", "get_raw_config"):
            getter = getattr(self.tts_service, getter_name, None)
            if callable(getter):
                try:
                    res = getter()
                    if inspect.isawaitable(res):
                        res = await res
                    if isinstance(res, dict):
                        cfg = res
                        break
                except Exception as exc:
                    logger.warning(
                        "Failed reading TTS voice config via %s err_type=%s",
                        getter_name,
                        type(exc).__name__,
                    )
                    return defaults

        if cfg is None:
            return defaults

        enabled = bool(cfg.get("enabled", False))
        has_provider_factory = getattr(self.tts_service, "_provider_factory", None) is not None
        if "has_api_key" in cfg:
            has_credentials = bool(cfg.get("has_api_key")) or has_provider_factory
        elif "api_key_enc" in cfg:
            has_credentials = bool(cfg.get("api_key_enc")) or has_provider_factory
        else:
            has_credentials = True

        def _safe_int(key: str, default: int, lo: int, hi: int) -> int:
            raw = cfg.get(key)
            if raw is None or isinstance(raw, bool):
                return default
            try:
                return max(lo, min(hi, int(raw)))
            except (TypeError, ValueError):
                return default

        return {
            "available": True,
            "enabled": enabled,
            "tts_ready": bool(enabled and has_credentials),
            "llm_voice_enabled": bool(cfg.get("llm_voice_enabled", True)),
            "llm_voice_cooldown_turns": _safe_int("llm_voice_cooldown_turns", 2, 0, 20),
            "llm_voice_max_seconds": _safe_int("llm_voice_max_seconds", VOICE_MAX_SECONDS_DEFAULT, VOICE_MIN_SECONDS, 120),
            "llm_voice_max_chars": _safe_int("llm_voice_max_chars", VOICE_MAX_CHARS_DEFAULT, 40, 800),
            "allow_default_voice_fallback": bool(cfg.get("allow_default_voice_fallback", True)),
        }

    async def _load_voice_meta_map(self) -> dict[str, dict[str, Any]]:
        try:
            raw = await self.db.get_config(VOICE_META_CONFIG_KEY, {})
        except Exception as exc:
            logger.warning(
                "Failed reading system_config.%s err_type=%s",
                VOICE_META_CONFIG_KEY,
                type(exc).__name__,
            )
            return {}
        if not isinstance(raw, dict):
            logger.warning("Expected dict in system_config.%s, got %s", VOICE_META_CONFIG_KEY, type(raw).__name__)
            return {}
        return {str(k): v for k, v in raw.items() if isinstance(v, dict)}

    async def _save_voice_message_meta(self, message_id: int, meta: dict[str, Any]) -> None:
        """Atomically persist bounded per-message voice metadata in a single write_transaction (zero DB migration)."""
        key = str(int(message_id))
        async with self._voice_meta_lock:
            try:
                async with self.db.write_transaction() as conn:
                    async with conn.execute(
                        "SELECT value_json FROM system_config WHERE key = ?",
                        (VOICE_META_CONFIG_KEY,),
                    ) as cur:
                        row = await cur.fetchone()

                    if row is None:
                        current: dict[str, dict[str, Any]] = {}
                    else:
                        raw_val = row["value_json"]
                        parsed = json.loads(raw_val) if raw_val else {}
                        if not isinstance(parsed, dict):
                            logger.error(
                                "Aborting system_config.%s write for message_id=%s: expected JSON object, got %s "
                                "(existing history preserved)",
                                VOICE_META_CONFIG_KEY,
                                key,
                                type(parsed).__name__,
                            )
                            return
                        current = {str(k): v for k, v in parsed.items() if isinstance(v, dict)}

                    current[key] = dict(meta)
                    if len(current) > _VOICE_META_MAX_ENTRIES:
                        def _sort_key(item: tuple[str, dict[str, Any]]) -> int:
                            try:
                                return int(item[0])
                            except ValueError:
                                return 0
                        trimmed = sorted(current.items(), key=_sort_key)[-_VOICE_META_MAX_ENTRIES:]
                        current = dict(trimmed)

                    payload = json.dumps(current, ensure_ascii=False)
                    now = utc_now_iso()
                    await conn.execute(
                        """
                        INSERT INTO system_config (key, value_json, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                        """,
                        (VOICE_META_CONFIG_KEY, payload, now),
                    )
            except Exception as exc:
                logger.error(
                    "Aborting system_config.%s write for message_id=%s due to read/write error "
                    "(existing history preserved) err_type=%s",
                    VOICE_META_CONFIG_KEY,
                    key,
                    type(exc).__name__,
                )

    async def _resolve_row_world_maps(
        self,
        rows: Sequence[Any],
        *,
        active_world_id: str,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Batch-load `(room_world_map, scene_world_map)` for `timeline_messages` rows."""
        if not active_world_id or not rows:
            return {}, {}
        room_ids: set[str] = set()
        scene_ids: set[str] = set()
        for r in rows:
            row_probe = {
                "channel": r["channel"],
                "room_id": r["room_id"],
                "room_key": r["room_key"],
                "metadata_json": r["metadata_json"],
            }
            if not is_ordinary_shared_phone_message(row_probe, authoritative_db=True):
                rid = extract_msg_authoritative_room_id(row_probe)
                if rid:
                    room_ids.add(rid)
            sids, _ = extract_msg_directed_scene_ids(row_probe, authoritative_db=True)
            scene_ids.update(sids)
        room_world_map = await load_room_world_map(self.db, room_ids) if room_ids else {}
        scene_world_map = (
            await load_directed_scene_world_map(self.db, scene_ids) if scene_ids else {}
        )
        return room_world_map, scene_world_map

    @staticmethod
    def _row_matches_active_world(
        row: Any,
        *,
        active_world_id: str,
        active_world_created_at: str | None,
        room_world_map: dict[str, str],
        scene_world_map: dict[str, str],
        reject_null_room_for_room_scoped: bool = True,
    ) -> tuple[bool, str]:
        """Authoritative active-world incarnation check for a `timeline_messages` row.

        Ordinary shared phone DM/group messages (`phone:dm:*` / `phone:group` with no
        `world_id` / `directed_scene_id`) always pass. Room/backstage rows with `room_id IS NULL`
        are rejected as orphan boundaries even when room slugs are reused across worlds or
        recreated rooms.
        """
        if not active_world_id:
            return True, ""
        row_keys = set(row.keys())
        row_dict = {
            "id": int(row["id"]) if "id" in row_keys and row["id"] is not None else 0,
            "channel": row["channel"],
            "room_id": row["room_id"],
            "room_key": row["room_key"],
            "metadata_json": row["metadata_json"],
        }
        if is_ordinary_shared_phone_message(row_dict, authoritative_db=True):
            return True, ""

        if reject_null_room_for_room_scoped:
            row_ch = str(row["channel"] or "").strip()
            row_rk = str(row["room_key"] or "").strip()
            row_rid = str(row["room_id"] or "").strip()
            is_room_scoped = bool(
                row_ch in ("in_person", "backstage")
                or row_rk.startswith(("room:", "backstage:"))
            )
            if is_room_scoped and not row_rid:
                return (
                    False,
                    f"orphan_null_room_id: channel={row_ch!r} room_key={row_rk!r} room_id=None",
                )

        return check_msg_world_ownership(
            row_dict,
            target_world_id=active_world_id,
            target_world_created_at=active_world_created_at,
            room_world_map=room_world_map,
            scene_world_map=scene_world_map,
            authoritative_db=True,
        )

    async def _snapshot_room_world_incarnation(
        self,
        *,
        channel: str,
        room_key: str,
        room_id: str | None,
        metadata: dict[str, Any] | None = None,
        allow_room_key_slug_fallback: bool = True,
    ) -> tuple[bool, str | None, str | None, str | None]:
        """Snapshot `(is_guarded, world_id, world_created_at, verified_room_id)` before LLM / persist.

        - Ordinary shared phone messages (`phone:dm:*` / `phone:group` with no explicit `world_id`
          or `directed_scene_id`) return `(False, None, None, None)` and remain exempt.
        - Room-scoped turns (`channel in ('in_person', 'backstage')` or `room_key` starting with
          `'room:'` / `'backstage:'`) resolve `rooms JOIN town_places JOIN worlds` synchronously;
          missing/deleted rooms return `(True, None, None, None)` so callers fail closed before LLM.
          When `allow_room_key_slug_fallback=False`, ONLY authoritative `room_id` is accepted so
          an orphan `room_id IS NULL` row can NEVER resolve another world's room via `room_key` slug.
        - Non-room explicitly world-tagged turns (`metadata.world_id`, `metadata.directed_scene_id`,
          or `phone:peer:*`) resolve `worlds.created_at` synchronously.
        """
        ch_clean = str(channel or "").strip()
        rk_clean = str(room_key or "").strip()
        rid_clean = str(room_id or "").strip()
        meta_dict = metadata if isinstance(metadata, dict) else None

        if is_ordinary_shared_phone_message(
            channel=ch_clean,
            room_key=rk_clean,
            metadata=meta_dict,
        ):
            return False, None, None, None

        is_room_turn = bool(
            ch_clean in ("in_person", "backstage")
            or rk_clean.startswith(("room:", "backstage:"))
        )
        if is_room_turn:
            target_rid = rid_clean
            if not target_rid and allow_room_key_slug_fallback:
                if rk_clean.startswith("room:"):
                    target_rid = rk_clean[len("room:") :].strip()
                elif rk_clean.startswith("backstage:"):
                    target_rid = rk_clean[len("backstage:") :].strip()
            if not target_rid:
                return True, None, None, None
            row = await self.db.fetchone(
                """
                SELECT tp.world_id AS world_id, w.created_at AS world_created_at
                FROM rooms r
                JOIN town_places tp ON tp.id = r.place_id
                JOIN worlds w ON w.id = tp.world_id
                WHERE r.id = ?
                """,
                (target_rid,),
            )
            if row is None:
                return True, None, None, None
            wid = str(row["world_id"] or "").strip() or None
            wca = str(row["world_created_at"] or "").strip() or None
            if wid is None:
                return True, None, None, None
            return True, wid, wca, target_rid

        explicit_wid = ""
        if meta_dict is not None:
            raw_wid = meta_dict.get("world_id")
            if raw_wid is not None and not isinstance(raw_wid, bool):
                explicit_wid = str(raw_wid).strip()

        scene_id = ""
        if meta_dict is not None:
            raw_sid = meta_dict.get("directed_scene_id")
            if raw_sid is not None and not isinstance(raw_sid, bool):
                scene_id = str(raw_sid).strip()
        if not scene_id and rk_clean.startswith("phone:peer:"):
            scene_id = rk_clean[len("phone:peer:") :].strip()

        if not explicit_wid and scene_id:
            smap = await load_directed_scene_world_map(self.db, [scene_id])
            explicit_wid = smap.get(scene_id, "")

        if explicit_wid or scene_id:
            if not explicit_wid:
                return True, None, None, None
            wrow = await self.db.fetchone(
                "SELECT id, created_at FROM worlds WHERE id = ?",
                (explicit_wid,),
            )
            if wrow is None:
                return True, None, None, None
            wca = str(wrow["created_at"] or "").strip() or None
            return True, str(wrow["id"]).strip(), wca, None

        return False, None, None, None

    async def _verify_active_world_incarnation(
        self,
        *,
        expected_world_id: str | None,
        expected_world_created_at: str | None = None,
        channel: str = "",
        room_key: str = "",
        room_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        allow_room_key_slug_fallback: bool = True,
    ) -> tuple[bool, str]:
        """Atomically verify active world + room/scene incarnation in ONE SQLite query plus a sync generation barrier."""
        exp_wid = str(expected_world_id or "").strip()
        exp_wca = (
            str(expected_world_created_at).strip()
            if isinstance(expected_world_created_at, str) and expected_world_created_at.strip()
            else ""
        )
        if not exp_wid:
            return False, "missing_expected_world_id"

        # P1-R7-03: Snapshot synchronous world-switch generation BEFORE the single SQLite read.
        gen_before = _get_world_switch_generation(self.db)

        ch_clean = str(channel or "").strip()
        rk_clean = str(room_key or "").strip()
        rid_clean = str(room_id or "").strip()
        meta_dict = metadata if isinstance(metadata, dict) else None

        is_room_turn = bool(
            ch_clean in ("in_person", "backstage")
            or rk_clean.startswith(("room:", "backstage:"))
        )
        target_rid = ""
        if is_room_turn:
            target_rid = rid_clean
            if not target_rid and allow_room_key_slug_fallback:
                if rk_clean.startswith("room:"):
                    target_rid = rk_clean[len("room:") :].strip()
                elif rk_clean.startswith("backstage:"):
                    target_rid = rk_clean[len("backstage:") :].strip()
            if not target_rid:
                return False, "missing_room_id"
        elif rid_clean and not is_ordinary_shared_phone_message(
            channel=ch_clean,
            room_key=rk_clean,
            metadata=meta_dict,
        ):
            target_rid = rid_clean
            is_room_turn = True

        scene_id = ""
        meta_wid_matches_exp = False
        if not is_room_turn:
            if meta_dict is not None:
                raw_meta_wid = meta_dict.get("world_id")
                if raw_meta_wid is not None and not isinstance(raw_meta_wid, bool):
                    meta_wid = str(raw_meta_wid).strip()
                    if meta_wid:
                        if meta_wid != exp_wid:
                            return (
                                False,
                                f"metadata_world_id={meta_wid!r}!=expected_world_id={exp_wid!r}",
                            )
                        meta_wid_matches_exp = True
                raw_meta_wca = meta_dict.get("world_created_at")
                if exp_wca and raw_meta_wca is not None and not isinstance(raw_meta_wca, bool):
                    meta_wca = str(raw_meta_wca).strip()
                    if meta_wca and meta_wca != exp_wca:
                        return (
                            False,
                            f"metadata_world_created_at={meta_wca!r}!=expected_world_created_at={exp_wca!r}",
                        )
                raw_sid = meta_dict.get("directed_scene_id")
                if raw_sid is not None and not isinstance(raw_sid, bool):
                    scene_id = str(raw_sid).strip()
            if not scene_id and rk_clean.startswith("phone:peer:"):
                scene_id = rk_clean[len("phone:peer:") :].strip()

        try:
            if is_room_turn:
                row = await self.db.fetchone(
                    """
                    SELECT
                      (SELECT value_json FROM system_config WHERE key = 'active_world_id') AS active_world_json,
                      w.id AS world_id,
                      w.created_at AS world_created_at,
                      r.id AS room_id,
                      tp.world_id AS room_world_id
                    FROM (SELECT 1 AS _one) _anchor
                    LEFT JOIN worlds w ON w.id = ?
                    LEFT JOIN rooms r ON r.id = ?
                    LEFT JOIN town_places tp ON tp.id = r.place_id
                    """,
                    (exp_wid, target_rid),
                )
            elif scene_id:
                row = await self.db.fetchone(
                    """
                    SELECT
                      (SELECT value_json FROM system_config WHERE key = 'active_world_id') AS active_world_json,
                      w.id AS world_id,
                      w.created_at AS world_created_at,
                      ds.scene_id AS scene_id,
                      ds.world_id AS scene_world_id
                    FROM (SELECT 1 AS _one) _anchor
                    LEFT JOIN worlds w ON w.id = ?
                    LEFT JOIN directed_scenes ds ON ds.scene_id = ?
                    """,
                    (exp_wid, scene_id),
                )
            else:
                row = await self.db.fetchone(
                    """
                    SELECT
                      (SELECT value_json FROM system_config WHERE key = 'active_world_id') AS active_world_json,
                      w.id AS world_id,
                      w.created_at AS world_created_at
                    FROM (SELECT 1 AS _one) _anchor
                    LEFT JOIN worlds w ON w.id = ?
                    """,
                    (exp_wid,),
                )
        except sqlite3.OperationalError as exc:
            logger.warning(
                "World incarnation verification SQL failed (fail-closed): "
                "expected_world_id=%s room_key=%s room_id=%s err=%s",
                exp_wid,
                rk_clean,
                target_rid or None,
                exc,
            )
            return False, f"verify_sql_error:{type(exc).__name__}"

        if row is None:
            return False, "verify_empty_row"

        live_active_wid = _parse_active_world_id_json(row["active_world_json"])
        if not live_active_wid or live_active_wid != exp_wid:
            return (
                False,
                f"active_world_id={live_active_wid!r}!=expected_world_id={exp_wid!r}",
            )

        world_row_id = str(row["world_id"] or "").strip()
        live_active_wca = str(row["world_created_at"] or "").strip()
        if not world_row_id:
            return False, f"world_deleted:{exp_wid}"
        if exp_wca and live_active_wca != exp_wca:
            return (
                False,
                f"active_world_created_at={live_active_wca!r}!=expected_world_created_at={exp_wca!r}",
            )

        if is_room_turn:
            found_rid = str(row["room_id"] or "").strip()
            room_wid = str(row["room_world_id"] or "").strip()
            if not found_rid:
                return False, f"room_deleted:{target_rid}"
            if room_wid != exp_wid:
                return (
                    False,
                    f"room_world_id={room_wid!r}!=expected_world_id={exp_wid!r}",
                )
        elif scene_id:
            found_sid = str(row["scene_id"] or "").strip()
            scene_wid = str(row["scene_world_id"] or "").strip()
            if found_sid:
                if scene_wid != exp_wid:
                    return (
                        False,
                        f"scene_world_id={scene_wid!r}!=expected_world_id={exp_wid!r}",
                    )
            elif not meta_wid_matches_exp:
                return False, f"scene_deleted_without_world_id:{scene_id}"

        # P1-R7-03: Final pure-synchronous generation barrier closing any concurrent switch race.
        gen_after = _get_world_switch_generation(self.db)
        if gen_after != gen_before:
            return False, f"world_switch_generation_changed:{gen_before}->{gen_after}"
        return True, ""

    async def _validate_regenerate_target_world_ownership(
        self,
        *,
        message_id: int,
    ) -> tuple[str, str | None, bool, str | None, str | None, str | None]:
        """Authoritatively validate regenerate target ownership against the active world incarnation.

        Returns `(active_world_id, active_world_created_at, is_world_guarded, origin_world_id,
        origin_world_created_at, verified_room_id)`. Rejects cross-world, stale-incarnation, or
        `room_id IS NULL` orphan targets with 409 `ERR_CROSS_WORLD_MESSAGE`. Ordinary shared phone
        DM/group messages remain exempt.
        """
        gen_before = _get_world_switch_generation(self.db)
        raw_row = await self.db.fetchone(
            """
            SELECT id, seq, channel, room_id, room_key, metadata_json, recalled_at
            FROM timeline_messages
            WHERE id = ?
            """,
            (int(message_id),),
        )
        if raw_row is None:
            raise AppError(
                "ERR_MESSAGE_NOT_FOUND",
                f"消息不存在：{message_id}",
                status_code=404,
                detail={"message_id": message_id},
            )

        active_world_id, active_world_created_at = await resolve_active_world_context(self.db)
        rmap, smap = await self._resolve_row_world_maps(
            [raw_row],
            active_world_id=active_world_id,
        )
        ok_world, world_reason = self._row_matches_active_world(
            raw_row,
            active_world_id=active_world_id,
            active_world_created_at=active_world_created_at,
            room_world_map=rmap,
            scene_world_map=smap,
            reject_null_room_for_room_scoped=True,
        )
        if not ok_world:
            logger.info(
                "Blocked cross-world/orphan regenerate target: message_id=%s room_key=%s "
                "room_id=%s active_world_id=%s active_world_created_at=%s reason=%s",
                message_id,
                raw_row["room_key"],
                raw_row["room_id"],
                active_world_id,
                active_world_created_at,
                world_reason,
            )
            raise AppError(
                "ERR_CROSS_WORLD_MESSAGE",
                "该消息不属于当前世界，无法重新生成",
                status_code=409,
                detail={
                    "message_id": int(message_id),
                    "room_key": raw_row["room_key"],
                    "room_id": raw_row["room_id"],
                    "active_world_id": active_world_id or None,
                    "reason": world_reason,
                },
            )

        raw_meta: dict[str, Any] | None = None
        raw_meta_json = raw_row["metadata_json"]
        if isinstance(raw_meta_json, str) and raw_meta_json.strip():
            try:
                parsed_meta = json.loads(raw_meta_json)
                if isinstance(parsed_meta, dict):
                    raw_meta = parsed_meta
            except ValueError:
                raw_meta = None

        (
            regen_world_guarded,
            regen_origin_world_id,
            regen_origin_world_created_at,
            regen_verified_room_id,
        ) = await self._snapshot_room_world_incarnation(
            channel=str(raw_row["channel"] or ""),
            room_key=str(raw_row["room_key"] or ""),
            room_id=raw_row["room_id"],
            metadata=raw_meta,
            allow_room_key_slug_fallback=False,
        )
        if regen_world_guarded and (
            not regen_origin_world_id
            or (active_world_id and regen_origin_world_id != active_world_id)
            or (
                active_world_created_at
                and (regen_origin_world_created_at or "") != active_world_created_at
            )
        ):
            logger.info(
                "Blocked regenerate (unverified/mismatched world incarnation): "
                "message_id=%s room_key=%s room_id=%s origin=(%s, %s) active=(%s, %s)",
                message_id,
                raw_row["room_key"],
                raw_row["room_id"],
                regen_origin_world_id,
                regen_origin_world_created_at,
                active_world_id,
                active_world_created_at,
            )
            raise AppError(
                "ERR_CROSS_WORLD_MESSAGE",
                "该消息不属于当前世界，无法重新生成",
                status_code=409,
                detail={
                    "message_id": int(message_id),
                    "room_key": raw_row["room_key"],
                    "room_id": raw_row["room_id"],
                    "active_world_id": active_world_id or None,
                    "origin_world_id": regen_origin_world_id,
                    "reason": "incarnation_mismatch_or_missing_room",
                },
            )

        if regen_world_guarded:
            gen_after = _get_world_switch_generation(self.db)
            if gen_after != gen_before:
                logger.info(
                    "Blocked regenerate target validation (concurrent world switch during validation): "
                    "message_id=%s room_key=%s room_id=%s gen=%d->%d",
                    message_id,
                    raw_row["room_key"],
                    raw_row["room_id"],
                    gen_before,
                    gen_after,
                )
                raise AppError(
                    "ERR_CROSS_WORLD_MESSAGE",
                    "该消息不属于当前世界，无法重新生成",
                    status_code=409,
                    detail={
                        "message_id": int(message_id),
                        "room_key": raw_row["room_key"],
                        "room_id": raw_row["room_id"],
                        "active_world_id": active_world_id or None,
                        "reason": f"world_switch_generation_changed:{gen_before}->{gen_after}",
                    },
                )

        return (
            active_world_id,
            active_world_created_at,
            regen_world_guarded,
            regen_origin_world_id,
            regen_origin_world_created_at,
            regen_verified_room_id,
        )

    async def _is_proactive_voice_in_cooldown(
        self,
        *,
        char_id: str,
        room_key: str,
        cooldown_turns: int,
    ) -> bool:
        """Return True if any of the character's last `cooldown_turns` active-world replies in `room_key` used proactive voice."""
        if cooldown_turns <= 0:
            return False
        active_world_id, active_world_created_at = await resolve_active_world_context(self.db)
        target_count = int(cooldown_turns)
        page_size = max(12, target_count * 4)
        cursor_before_seq: int | None = None
        matched_ids: list[int] = []

        while len(matched_ids) < target_count:
            if cursor_before_seq is not None:
                rows = await self.db.fetchall(
                    """
                    SELECT id, seq, channel, room_id, room_key, metadata_json
                    FROM timeline_messages
                    WHERE room_key = ? AND sender_type = 'character' AND sender_id = ?
                      AND recalled_at IS NULL AND seq < ?
                    ORDER BY seq DESC
                    LIMIT ?
                    """,
                    (room_key, char_id, cursor_before_seq, page_size),
                )
            else:
                rows = await self.db.fetchall(
                    """
                    SELECT id, seq, channel, room_id, room_key, metadata_json
                    FROM timeline_messages
                    WHERE room_key = ? AND sender_type = 'character' AND sender_id = ?
                      AND recalled_at IS NULL
                    ORDER BY seq DESC
                    LIMIT ?
                    """,
                    (room_key, char_id, page_size),
                )
            if not rows:
                break
            room_world_map, scene_world_map = await self._resolve_row_world_maps(
                rows,
                active_world_id=active_world_id,
            )
            for row in rows:
                ok_world, _reason = self._row_matches_active_world(
                    row,
                    active_world_id=active_world_id,
                    active_world_created_at=active_world_created_at,
                    room_world_map=room_world_map,
                    scene_world_map=scene_world_map,
                )
                if not ok_world:
                    continue
                matched_ids.append(int(row["id"]))
                if len(matched_ids) >= target_count:
                    break
            if len(rows) < page_size:
                break
            oldest_seq = int(rows[-1]["seq"])
            if cursor_before_seq is not None and oldest_seq >= cursor_before_seq:
                break
            cursor_before_seq = oldest_seq

        if not matched_ids:
            return False
        meta_map = await self._load_voice_meta_map()
        for mid in matched_ids:
            meta = meta_map.get(str(mid))
            if isinstance(meta, dict) and meta.get("voice_source") == "llm_proactive":
                return True
        return False

    async def _resolve_trigger_user_context(
        self,
        *,
        char_id: str,
        room_key: str,
        trigger_message_id: int | None,
        merged_from_superseded: bool,
    ) -> tuple[str, int | None, list[dict[str, Any]]]:
        """Resolve the triggering active-world user text, message_id, and attachments for pre-prompt & post-turn hooks."""
        latest_user_text = ""
        latest_user_msg_id: int | None = trigger_message_id
        latest_user_attachments: list[dict[str, Any]] = []
        active_world_id, active_world_created_at = await resolve_active_world_context(self.db)

        if trigger_message_id is not None:
            trig_row = await self.db.fetchone(
                """
                SELECT id, seq, channel, room_id, room_key, content, attachments_json,
                       visible_char_ids_json, metadata_json, recalled_at
                FROM timeline_messages
                WHERE id = ?
                """,
                (int(trigger_message_id),),
            )
            if trig_row is not None:
                trig_vis = set(_parse_str_list_json(trig_row["visible_char_ids_json"]))
                if char_id and char_id not in trig_vis:
                    logger.warning(
                        "Blocked invisible trigger user message in _resolve_trigger_user_context: "
                        "char=%s room_key=%s trigger_msg=%s visible=%s",
                        char_id,
                        room_key,
                        trigger_message_id,
                        sorted(trig_vis),
                    )
                    return "", None, []
                room_world_map, scene_world_map = await self._resolve_row_world_maps(
                    [trig_row],
                    active_world_id=active_world_id,
                )
                ok_world, world_reason = self._row_matches_active_world(
                    trig_row,
                    active_world_id=active_world_id,
                    active_world_created_at=active_world_created_at,
                    room_world_map=room_world_map,
                    scene_world_map=scene_world_map,
                )
                if not ok_world:
                    logger.info(
                        "Blocked cross-world/orphan trigger user message in _resolve_trigger_user_context: "
                        "char=%s room_key=%s trigger_msg=%s active_world_id=%s reason=%s",
                        char_id,
                        room_key,
                        trigger_message_id,
                        active_world_id,
                        world_reason,
                    )
                    return "", None, []
                latest_user_msg_id = int(trig_row["id"])
                latest_user_attachments = _parse_attachments_json(trig_row["attachments_json"])
                raw_trig_text = str(trig_row["content"] or "")
                if merged_from_superseded and trig_row["recalled_at"] is None:
                    latest_user_text = await self._collect_pending_user_turn_text(
                        room_key,
                        fallback=raw_trig_text,
                        max_seq=int(trig_row["seq"]),
                        visible_char_ids=[char_id] if char_id else None,
                    )
                else:
                    latest_user_text = raw_trig_text
            else:
                logger.info(
                    "Trigger user message not found in DB: char=%s room_key=%s trigger_msg=%s",
                    char_id,
                    room_key,
                    trigger_message_id,
                )
        else:
            page_size = 20
            cursor_before_seq: int | None = None
            selected_row: Any = None
            while selected_row is None:
                if cursor_before_seq is not None:
                    cand_rows = await self.db.fetchall(
                        """
                        SELECT id, seq, channel, room_id, room_key, content, attachments_json,
                               visible_char_ids_json, metadata_json
                        FROM timeline_messages
                        WHERE room_key = ?
                          AND sender_type = 'user'
                          AND recalled_at IS NULL
                          AND seq < ?
                          AND EXISTS (
                            SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json)
                            WHERE value = ?
                          )
                        ORDER BY seq DESC
                        LIMIT ?
                        """,
                        (room_key, cursor_before_seq, char_id, page_size),
                    )
                else:
                    cand_rows = await self.db.fetchall(
                        """
                        SELECT id, seq, channel, room_id, room_key, content, attachments_json,
                               visible_char_ids_json, metadata_json
                        FROM timeline_messages
                        WHERE room_key = ?
                          AND sender_type = 'user'
                          AND recalled_at IS NULL
                          AND EXISTS (
                            SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json)
                            WHERE value = ?
                          )
                        ORDER BY seq DESC
                        LIMIT ?
                        """,
                        (room_key, char_id, page_size),
                    )
                if not cand_rows:
                    break
                room_world_map, scene_world_map = await self._resolve_row_world_maps(
                    cand_rows,
                    active_world_id=active_world_id,
                )
                for cand in cand_rows:
                    row_vis = set(_parse_str_list_json(cand["visible_char_ids_json"]))
                    if char_id and char_id not in row_vis:
                        logger.warning(
                            "Skipped fallback user context failing visibility double-check: "
                            "char=%s room_key=%s msg_id=%s visible=%s",
                            char_id,
                            room_key,
                            cand["id"],
                            sorted(row_vis),
                        )
                        continue
                    ok_world, world_reason = self._row_matches_active_world(
                        cand,
                        active_world_id=active_world_id,
                        active_world_created_at=active_world_created_at,
                        room_world_map=room_world_map,
                        scene_world_map=scene_world_map,
                    )
                    if not ok_world:
                        logger.info(
                            "Filtered cross-world/orphan fallback user context: "
                            "char=%s room_key=%s msg_id=%s seq=%s active_world_id=%s reason=%s",
                            char_id,
                            room_key,
                            cand["id"],
                            cand["seq"],
                            active_world_id,
                            world_reason,
                        )
                        continue
                    selected_row = cand
                    break
                if selected_row is not None or len(cand_rows) < page_size:
                    break
                oldest_seq = int(cand_rows[-1]["seq"])
                if cursor_before_seq is not None and oldest_seq >= cursor_before_seq:
                    break
                cursor_before_seq = oldest_seq

            if selected_row is not None:
                latest_user_text = str(selected_row["content"] or "")
                latest_user_msg_id = int(selected_row["id"])
                latest_user_attachments = _parse_attachments_json(selected_row["attachments_json"])
        return latest_user_text, latest_user_msg_id, latest_user_attachments

    async def _notify_proactive_user_message(
        self,
        visible_char_ids: list[str],
        content: str,
    ) -> None:
        """Notify ProactiveEngine immediately when a user message is persisted (exception-isolated)."""
        if self.proactive_engine is None:
            return
        hook = getattr(self.proactive_engine, "on_user_message_arrived", None)
        if not callable(hook):
            return
        targets = _dedupe_str_ids(visible_char_ids)
        primary_char_id = targets[0] if targets else None
        try:
            sig = inspect.signature(hook)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if has_var_kw or "visible_char_ids" in sig.parameters:
                res = hook(primary_char_id, content, visible_char_ids=targets)
            else:
                res = hook(primary_char_id, content)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.warning(
                "proactive_engine.on_user_message_arrived failed for chars=%s err_type=%s",
                targets,
                type(exc).__name__,
            )

    def _on_post_turn_task_done(self, task: asyncio.Task[Any]) -> None:
        self._post_turn_tasks.discard(task)
        if task.cancelled():
            logger.info("Post-turn background task was cancelled")
            return
        exc = task.exception()
        if exc is not None:
            logger.error(
                "Unhandled exception in post-turn background task err_type=%s",
                type(exc).__name__,
            )

    def _schedule_post_turn(
        self,
        *,
        char_id: str,
        room_key: str,
        user_text: str,
        trigger_message_id: int | None,
        reply_message_id: int | None,
        expected_epoch: int,
        manifest: dict[str, Any] | None = None,
        is_followup: bool = False,
        channel: str = "",
        reply_content: str = "",
        voice_plan: dict[str, Any] | None = None,
        skip_schedule_revisor: bool = False,
        pre_schedule_decision: Any = None,
        pre_emotion: Any = None,
        pre_curation: Any = None,
        allow_standalone_decision: bool = True,
        include_immediate_hooks: bool = True,
        include_decision_hooks: bool = True,
    ) -> asyncio.Task[Any] | None:
        if (
            self.state_service is None
            and self.schedule_service is None
            and self.memory_retriever is None
            and self.memory_summarizer is None
            and self.tts_service is None
            and self.image_gen_service is None
        ):
            return None

        manifest_snapshot = manifest or {}
        recalled_ids = [
            int(mid)
            for mid in (manifest_snapshot.get("recalled_memory_ids") or [])
            if isinstance(mid, int) or str(mid).isdigit()
        ]
        should_curate = bool(manifest_snapshot.get("should_curate", False))
        pre_curation_needs = (
            bool(pre_curation.get("needs_curation"))
            if isinstance(pre_curation, dict)
            else bool(getattr(pre_curation, "needs_curation", False))
        ) if pre_curation is not None else False
        effective_should_curate = bool(should_curate or pre_curation_needs)
        schedule_reply_content = clean_reply_for_schedule(reply_content)
        if reply_content.strip() and not schedule_reply_content:
            logger.info(
                "Post-turn schedule reply_content became empty after stripping internal tags: "
                "char=%s room_key=%s trigger_msg=%s raw_len=%d",
                char_id,
                room_key,
                trigger_message_id,
                len(reply_content),
            )

        async def _run_hook(name: str, coro: Any, timeout_s: float) -> None:
            try:
                if timeout_s > 0:
                    await asyncio.wait_for(coro, timeout=timeout_s)
                else:
                    await coro
            except asyncio.TimeoutError:
                logger.warning(
                    "Post-turn hook '%s' timed out after %.1fs for char=%s room_key=%s trigger_msg=%s",
                    name,
                    timeout_s,
                    char_id,
                    room_key,
                    trigger_message_id,
                )
            except Exception as exc:
                logger.warning(
                    "Post-turn hook '%s' failed for char=%s room_key=%s trigger_msg=%s err_type=%s",
                    name,
                    char_id,
                    room_key,
                    trigger_message_id,
                    type(exc).__name__,
                )

        async def _hook_reinforce() -> None:
            await self.memory_retriever.reinforce_memories(char_id, recalled_ids)

        async def _hook_mood() -> None:
            settle_fn = self.state_service.settle_interaction
            if pre_emotion is not None and _accepts_kwarg(settle_fn, "pre_emotion"):
                await settle_fn(char_id, user_text, pre_emotion=pre_emotion)
            else:
                await settle_fn(char_id, user_text)

        async def _hook_schedule_revisor() -> None:
            revise_fn = self.schedule_service.revise_from_interaction
            revise_kwargs: dict[str, Any] = {
                "trigger_message_id": trigger_message_id,
                "expected_epoch": expected_epoch,
            }
            if _accepts_kwarg(revise_fn, "reply_content"):
                revise_kwargs["reply_content"] = schedule_reply_content
            if _accepts_kwarg(revise_fn, "reply_message_id"):
                revise_kwargs["reply_message_id"] = reply_message_id
            if channel and _accepts_kwarg(revise_fn, "channel"):
                revise_kwargs["channel"] = channel
            if isinstance(room_key, str) and room_key.strip() and _accepts_kwarg(revise_fn, "room_key"):
                revise_kwargs["room_key"] = room_key.strip()
            if (
                channel == "in_person"
                and isinstance(room_key, str)
                and room_key.startswith("room:")
                and _accepts_kwarg(revise_fn, "current_room_id")
            ):
                in_person_room_id = room_key[len("room:") :].strip()
                if in_person_room_id:
                    revise_kwargs["current_room_id"] = in_person_room_id
            if pre_schedule_decision is not None and _accepts_kwarg(revise_fn, "pre_decision"):
                revise_kwargs["pre_decision"] = pre_schedule_decision
            if not allow_standalone_decision and _accepts_kwarg(revise_fn, "allow_standalone_decision"):
                revise_kwargs["allow_standalone_decision"] = False
            res = await revise_fn(char_id, user_text, **revise_kwargs)
            if isinstance(res, dict):
                saved_promises = res.get("promises") or []
                cancelled_promises = bool(res.get("cancel_promises"))
                if res.get("revised"):
                    logger.info(
                        "Post-turn hook 'schedule_revisor' applied: char=%s room_key=%s channel=%s "
                        "trigger_msg=%s reply_msg=%s applied_count=%d moved=%s promises=%d cancel_promises=%s",
                        char_id,
                        room_key,
                        channel,
                        trigger_message_id,
                        reply_message_id,
                        len(res.get("applied") or []),
                        bool(res.get("moved")),
                        len(saved_promises),
                        cancelled_promises,
                    )
                elif saved_promises or cancelled_promises:
                    logger.info(
                        "Post-turn hook 'schedule_revisor' updated user promises without slot revision: "
                        "char=%s room_key=%s channel=%s trigger_msg=%s reply_msg=%s promises=%d cancel_promises=%s",
                        char_id,
                        room_key,
                        channel,
                        trigger_message_id,
                        reply_message_id,
                        len(saved_promises),
                        cancelled_promises,
                    )
                elif res.get("skipped_reason"):
                    logger.info(
                        "Post-turn hook 'schedule_revisor' skipped: char=%s room_key=%s channel=%s "
                        "trigger_msg=%s reply_msg=%s reason=%s",
                        char_id,
                        room_key,
                        channel,
                        trigger_message_id,
                        reply_message_id,
                        res.get("skipped_reason"),
                    )

        async def _hook_curate() -> None:
            curate_fn = self.memory_summarizer.curate_from_correction
            accepts_pre = _accepts_kwarg(curate_fn, "pre_decision")
            if pre_curation is not None and not pre_curation_needs and not accepts_pre:
                logger.info(
                    "Post-turn hook 'curate' skipped by post-turn decision (needs_curation=False): "
                    "char=%s room_key=%s trigger_msg=%s",
                    char_id,
                    room_key,
                    trigger_message_id,
                )
                return
            curate_msg_id = reply_message_id or trigger_message_id
            curate_kwargs: dict[str, Any] = {
                "recent_injected_ids": recalled_ids,
                "message_id": curate_msg_id,
            }
            if pre_curation is not None and accepts_pre:
                curate_kwargs["pre_decision"] = pre_curation
            cur_res = await curate_fn(
                char_id,
                user_text,
                **curate_kwargs,
            )
            # Broadcast only if summarizer doesn't hold ws_hub itself (avoid duplicate frames)
            if (
                isinstance(cur_res, dict)
                and cur_res.get("mutated")
                and getattr(self.memory_summarizer, "ws_hub", None) is None
                and self.ws_hub is not None
            ):
                await self._broadcast_ws(
                    "memory.curated",
                    {
                        "mutation_id": cur_res.get("mutation_id"),
                        "message_id": cur_res.get("message_id") or curate_msg_id,
                        "character_id": char_id,
                        "room_key": room_key,
                        "summary": cur_res.get("summary") or "已根据你的反馈更正记忆",
                    },
                )

        async def _hook_memory_summarize() -> None:
            if char_id in self._summarizing_chars:
                return
            batch_size = max(1, int(await self.db.get_config("summary_batch_size", 10) or 10))
            cursor_row = await self.db.fetchone(
                """
                SELECT last_seen_seq FROM character_read_cursors
                WHERE character_id = ? AND scope_key = 'memory_summarized'
                """,
                (char_id,),
            )
            last_seq = int(cursor_row["last_seen_seq"]) if cursor_row is not None else 0
            cnt_row = await self.db.fetchone(
                """
                SELECT COUNT(*) AS cnt
                FROM timeline_messages
                WHERE recalled_at IS NULL
                  AND seq > ?
                  AND EXISTS (
                    SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json)
                    WHERE json_each.value = ?
                  )
                """,
                (last_seq, char_id),
            )
            unsummarized_count = int(cnt_row["cnt"]) if cnt_row is not None else 0
            if unsummarized_count >= batch_size:
                if char_id in self._summarizing_chars:
                    return
                self._summarizing_chars.add(char_id)
                try:
                    await self.memory_summarizer.summarize_character_batch(
                        char_id,
                        force=False,
                    )
                finally:
                    self._summarizing_chars.discard(char_id)

        async def _hook_voice_tts(timeout_s: float) -> None:
            assert voice_plan is not None
            raw_voice_msg_id = voice_plan.get("message_id")
            voice_msg_id = int(raw_voice_msg_id) if raw_voice_msg_id is not None else reply_message_id
            voice_text = str(voice_plan.get("voice_text") or "").strip()
            target_sec = voice_plan.get("target_sec")
            max_chars = voice_plan.get("max_chars")
            voice_source = str(voice_plan.get("source") or "llm_proactive")
            if not voice_text or voice_msg_id is None:
                logger.warning(
                    "Skipped async voice TTS: empty voice_text or missing msg_id (char=%s room_key=%s msg_id=%s source=%s)",
                    char_id,
                    room_key,
                    voice_msg_id,
                    voice_source,
                )
                return

            # Recall-race fence before flashing message.audio_generating
            msg_row = await self.db.fetchone(
                "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                (int(voice_msg_id),),
            )
            if msg_row is None or msg_row["recalled_at"] is not None:
                logger.info(
                    "Skipped async voice TTS: message_id=%s recalled/missing (char=%s room_key=%s)",
                    voice_msg_id,
                    char_id,
                    room_key,
                )
                return

            await self._broadcast_ws(
                "message.audio_generating",
                {
                    "room_key": room_key,
                    "message_id": voice_msg_id,
                    "character_id": char_id,
                    "target_sec": target_sec,
                    "source": voice_source,
                },
            )

            synth_kwargs: dict[str, Any] = {
                "message_id": voice_msg_id,
                "character_id": char_id,
                "text": voice_text,
            }
            if _accepts_kwarg(self.tts_service.synthesize, "target_duration_sec"):
                synth_kwargs["target_duration_sec"] = target_sec
            if _accepts_kwarg(self.tts_service.synthesize, "max_chars") and max_chars is not None:
                synth_kwargs["max_chars"] = int(max_chars)

            try:
                synth_coro = self.tts_service.synthesize(**synth_kwargs)
                synth_res = (
                    await asyncio.wait_for(synth_coro, timeout=timeout_s)
                    if timeout_s > 0
                    else await synth_coro
                )
            except asyncio.TimeoutError:
                err_msg = f"语音合成超时（>{timeout_s:.0f}s）"
                logger.warning(
                    "Async voice TTS timed out after %.1fs: char=%s room_key=%s msg_id=%s source=%s target_sec=%s",
                    timeout_s,
                    char_id,
                    room_key,
                    voice_msg_id,
                    voice_source,
                    target_sec,
                )
                await self._broadcast_ws(
                    "message.audio_failed",
                    {
                        "room_key": room_key,
                        "message_id": voice_msg_id,
                        "character_id": char_id,
                        "error": err_msg,
                    },
                )
                return
            except Exception as exc:
                if isinstance(exc, AppError) and exc.code == "ERR_MESSAGE_RECALLED":
                    logger.info(
                        "Skipped async voice TTS after recall race: char=%s room_key=%s msg_id=%s source=%s",
                        char_id,
                        room_key,
                        voice_msg_id,
                        voice_source,
                    )
                    return
                err_msg = exc.message if isinstance(exc, AppError) else (str(exc) or "语音合成失败")
                logger.warning(
                    "Async voice TTS synthesis failed: char=%s room_key=%s msg_id=%s source=%s target_sec=%s err_type=%s",
                    char_id,
                    room_key,
                    voice_msg_id,
                    voice_source,
                    target_sec,
                    type(exc).__name__,
                )
                await self._broadcast_ws(
                    "message.audio_failed",
                    {
                        "room_key": room_key,
                        "message_id": voice_msg_id,
                        "character_id": char_id,
                        "error": err_msg,
                    },
                )
                return

            asset_id = synth_res.get("asset_id") if isinstance(synth_res, dict) else None
            if not asset_id:
                err_msg = "语音合成未返回有效音频资源"
                logger.warning(
                    "Async voice TTS returned empty asset_id: char=%s room_key=%s msg_id=%s source=%s res=%r",
                    char_id,
                    room_key,
                    voice_msg_id,
                    voice_source,
                    synth_res,
                )
                await self._broadcast_ws(
                    "message.audio_failed",
                    {
                        "room_key": room_key,
                        "message_id": voice_msg_id,
                        "character_id": char_id,
                        "error": err_msg,
                    },
                )
                return

            await self._broadcast_ws(
                "message.audio_ready",
                {
                    "room_key": room_key,
                    "message_id": voice_msg_id,
                    "character_id": char_id,
                    "audio_asset_id": asset_id,
                    "audio_url": synth_res.get("audio_url") or f"/api/audio/{asset_id}",
                    "duration_ms": synth_res.get("duration_ms"),
                    "used_default_voice": bool(synth_res.get("used_default_voice", False)),
                    "source": voice_source,
                    "cached": bool(synth_res.get("cached", False)),
                },
            )

        async def _hook_auto_tts() -> None:
            should_auto_fn = getattr(self.tts_service, "should_auto_voice", None)
            auto_allowed = False
            if callable(should_auto_fn):
                auto_res = should_auto_fn(channel=channel, autonomous=False)
                auto_allowed = bool(await auto_res if inspect.isawaitable(auto_res) else auto_res)
            if auto_allowed:
                # Recall-race fence before flashing message.audio_generating
                msg_row = await self.db.fetchone(
                    "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                    (int(reply_message_id),),
                )
                if msg_row is None or msg_row["recalled_at"] is not None:
                    logger.info(
                        "Skipped auto-TTS: message_id=%s recalled/missing (char=%s room_key=%s)",
                        reply_message_id,
                        char_id,
                        room_key,
                    )
                    return
                await self._broadcast_ws(
                    "message.audio_generating",
                    {
                        "room_key": room_key,
                        "message_id": reply_message_id,
                        "character_id": char_id,
                        "target_sec": None,
                        "source": "auto_phone",
                    },
                )
                try:
                    synth_res = await self.tts_service.synthesize(
                        message_id=reply_message_id,
                        character_id=char_id,
                        text=reply_content,
                    )
                except Exception as exc:
                    if isinstance(exc, AppError) and exc.code == "ERR_MESSAGE_RECALLED":
                        logger.info(
                            "Skipped auto-TTS after recall race: char=%s room_key=%s msg_id=%s",
                            char_id,
                            room_key,
                            reply_message_id,
                        )
                        return
                    err_msg = exc.message if isinstance(exc, AppError) else (str(exc) or "语音合成失败")
                    logger.warning(
                        "Auto-TTS synthesis failed: char=%s room_key=%s msg_id=%s err_type=%s",
                        char_id,
                        room_key,
                        reply_message_id,
                        type(exc).__name__,
                    )
                    await self._broadcast_ws(
                        "message.audio_failed",
                        {
                            "room_key": room_key,
                            "message_id": reply_message_id,
                            "character_id": char_id,
                            "error": err_msg,
                        },
                    )
                    return
                asset_id = synth_res.get("asset_id") if isinstance(synth_res, dict) else None
                if asset_id and self.ws_hub is not None:
                    await self._broadcast_ws(
                        "message.audio_ready",
                        {
                            "message_id": reply_message_id,
                            "character_id": char_id,
                            "room_key": room_key,
                            "audio_asset_id": asset_id,
                            "audio_url": synth_res.get("audio_url") or f"/api/audio/{asset_id}",
                            "duration_ms": synth_res.get("duration_ms"),
                            "used_default_voice": bool(synth_res.get("used_default_voice", False)),
                            "source": "auto_phone",
                            "cached": bool(synth_res.get("cached", False)),
                        },
                    )

        async def _runner() -> None:
            hook_timeout = float(self.post_turn_hook_timeout_s)
            summary_timeout = float(self.post_turn_summary_timeout_s)
            coros: list[Any] = []

            if include_immediate_hooks:
                # 1. Reinforce ONLY memory IDs that actually entered final PromptManifest
                if self.memory_retriever is not None and recalled_ids:
                    coros.append(_run_hook("reinforce", _hook_reinforce(), hook_timeout))

            if include_decision_hooks:
                # 2. M2 mood attribution settle
                if self.state_service is not None and user_text.strip():
                    coros.append(_run_hook("mood", _hook_mood(), hook_timeout))

                # 3. M2 interactive schedule revisor (trigger_message_id-fenced, scans both user_text and reply_content)
                if self.schedule_service is not None:
                    if skip_schedule_revisor:
                        logger.info(
                            "Post-turn hook 'schedule_revisor' skipped by caller flag "
                            "(char=%s room_key=%s channel=%s reply_msg=%s)",
                            char_id,
                            room_key,
                            channel,
                            reply_message_id,
                        )
                    elif user_text.strip() or schedule_reply_content.strip():
                        coros.append(_run_hook("schedule_revisor", _hook_schedule_revisor(), hook_timeout))
                    else:
                        logger.info(
                            "Post-turn hook 'schedule_revisor' skipped: empty user_text and reply_content "
                            "(char=%s room_key=%s channel=%s trigger_msg=%s)",
                            char_id,
                            room_key,
                            channel,
                            trigger_message_id,
                        )

                # 4. M3 one-sentence memory curation (0ms turn_router OR post-turn decision recall)
                if (
                    self.memory_summarizer is not None
                    and effective_should_curate
                    and not is_followup
                    and user_text.strip()
                ):
                    coros.append(_run_hook("curate", _hook_curate(), hook_timeout))

            if include_immediate_hooks:
                # 5. M3 async batch summarization when unsummarized visible messages reach batch_size
                if self.memory_summarizer is not None and char_id not in self._summarizing_chars:
                    coros.append(_run_hook("memory_summarizer", _hook_memory_summarize(), summary_timeout))

                # 6. M4 voice-tool / explicit L3 synthesis OR legacy auto_voice_in_phone (mutually exclusive -> zero double billing)
                if self.tts_service is not None and reply_message_id is not None:
                    if voice_plan is not None:
                        coros.append(_hook_voice_tts(hook_timeout))
                    elif reply_content.strip():
                        coros.append(_run_hook("auto_tts", _hook_auto_tts(), hook_timeout))

            if coros:
                results = await asyncio.gather(*coros, return_exceptions=True)
                for res in results:
                    if isinstance(res, Exception):
                        logger.warning(
                            "Unexpected exception in post-turn gather for char=%s room_key=%s err_type=%s",
                            char_id,
                            room_key,
                            type(res).__name__,
                        )

        task = asyncio.create_task(_runner())
        self._post_turn_tasks.add(task)
        task.add_done_callback(self._on_post_turn_task_done)
        return task

    def _schedule_room_wardrobe_turn(
        self,
        *,
        room_key: str,
        room_char_ids: list[str],
        outcomes: list[dict[str, Any]],
        followup_outcomes: list[dict[str, Any]] | None = None,
        pre_decision: Any = None,
        pre_turn_outfit_snapshots: dict[str, dict[str, str]] | None = None,
        allow_standalone_decision: bool = True,
    ) -> asyncio.Task[Any] | None:
        """Schedule exactly ONE room-level async wardrobe/gift extraction task per completed turn."""
        if self.wardrobe_service is None:
            return None

        valid_outcomes: list[dict[str, Any]] = []
        seen_outcome_ids: set[int] = set()
        for o in (*outcomes, *(followup_outcomes or ())):
            if not isinstance(o, dict):
                continue
            oid = id(o)
            if oid in seen_outcome_ids:
                continue
            seen_outcome_ids.add(oid)
            if (
                not o.get("aborted")
                and not o.get("silent")
                and o.get("saved_msg") is not None
            ):
                valid_outcomes.append(o)
        if not valid_outcomes:
            return None

        reply_items = [
            {
                "character_id": str(o["character_id"]),
                "character_name": str(o.get("character_name") or ""),
                "content": str(o.get("content") or ""),
            }
            for o in valid_outcomes
            if str(o.get("content") or "").strip()
        ]
        if not reply_items:
            return None

        clean_room_char_ids = _dedupe_str_ids(list(room_char_ids))
        if not clean_room_char_ids:
            clean_room_char_ids = _dedupe_str_ids([r["character_id"] for r in reply_items])

        expected_epochs: dict[str, int] = {}
        for o in valid_outcomes:
            if o.get("character_id") and o.get("expected_epoch") is not None:
                expected_epochs[str(o["character_id"])] = int(o["expected_epoch"])

        primary_valid = [o for o in valid_outcomes if not o.get("is_followup")]
        anchor = primary_valid[-1] if primary_valid else valid_outcomes[-1]
        trigger_message_id: int | None = anchor.get("trigger_message_id")
        if trigger_message_id is None:
            for o in reversed(valid_outcomes):
                if o.get("trigger_message_id") is not None:
                    trigger_message_id = o.get("trigger_message_id")
                    break
        user_text = str(anchor.get("user_text") or "")
        if not user_text.strip():
            for o in reversed(valid_outcomes):
                ut = str(o.get("user_text") or "")
                if ut.strip():
                    user_text = ut
                    break
        user_attachments = list(anchor.get("user_attachments") or [])
        if not user_attachments:
            for o in reversed(valid_outcomes):
                atts = o.get("user_attachments") or []
                if atts:
                    user_attachments = list(atts)
                    break

        async def _wardrobe_runner() -> None:
            try:
                # Recall-race fence 1: verify none of the responding characters' input_epoch advanced
                if expected_epochs:
                    char_ids = list(expected_epochs.keys())
                    placeholders = ",".join("?" for _ in char_ids)
                    rows = await self.db.fetchall(
                        f"SELECT character_id, input_epoch FROM character_states WHERE character_id IN ({placeholders})",
                        char_ids,
                    )
                    current_epochs = {str(r["character_id"]): int(r["input_epoch"]) for r in rows}
                    for cid, exp_ep in expected_epochs.items():
                        cur_ep = current_epochs.get(cid, 0)
                        if cur_ep != exp_ep:
                            logger.info(
                                "Post-turn room wardrobe task skipped due to stale input_epoch: "
                                "room_key=%s char=%s expected=%d current=%d",
                                room_key,
                                cid,
                                exp_ep,
                                cur_ep,
                            )
                            return

                # Recall-race fence 2: verify trigger user message has not been recalled
                if trigger_message_id is not None:
                    msg_row = await self.db.fetchone(
                        "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                        (int(trigger_message_id),),
                    )
                    if msg_row is None or msg_row["recalled_at"] is not None:
                        logger.info(
                            "Post-turn room wardrobe task skipped: trigger_message_id=%s recalled (room_key=%s)",
                            trigger_message_id,
                            room_key,
                        )
                        return

                wardrobe_fn = (
                    getattr(self.wardrobe_service, "process_chat_outfit_turn", None)
                    or getattr(self.wardrobe_service, "process_chat_turn", None)
                )
                if not callable(wardrobe_fn):
                    logger.warning(
                        "wardrobe_service lacks process_chat_outfit_turn/process_chat_turn; skipping room_key=%s",
                        room_key,
                    )
                    return

                call_kwargs: dict[str, Any] = {
                    "room_key": room_key,
                    "room_char_ids": clean_room_char_ids,
                    "trigger_message_id": trigger_message_id,
                    "user_text": user_text,
                    "user_attachments": user_attachments,
                    "reply_items": reply_items,
                }
                accepts_pre = _accepts_kwarg(wardrobe_fn, "pre_decision")
                accepts_dc = _accepts_kwarg(wardrobe_fn, "decision_client")
                accepts_standalone = _accepts_kwarg(wardrobe_fn, "allow_standalone_decision")
                accepts_snapshots = _accepts_kwarg(wardrobe_fn, "pre_turn_outfit_snapshots")
                if accepts_pre and pre_decision is not None:
                    call_kwargs["pre_decision"] = pre_decision
                if accepts_dc and self.decision_client is not None and allow_standalone_decision:
                    call_kwargs["decision_client"] = self.decision_client
                if accepts_standalone and not allow_standalone_decision:
                    call_kwargs["allow_standalone_decision"] = False
                if accepts_snapshots and pre_turn_outfit_snapshots:
                    call_kwargs["pre_turn_outfit_snapshots"] = dict(pre_turn_outfit_snapshots)

                # Production WardrobeService.process_chat_turn is a thin facade over
                # wardrobe_ai.process_chat_outfit_turn; if the facade signature doesn't yet forward
                # pre_decision/decision_client/allow_standalone_decision/pre_turn_outfit_snapshots
                # (and hasn't been monkeypatched in a test), invoke wardrobe_ai.process_chat_outfit_turn
                # directly so bundled verdicts, pre-turn CAS snapshots, and storm-prevention flags
                # actually take effect.
                # Keep try/except strictly around import/facade/signature probing so any runtime
                # exception from ai_fn propagates to the outer warning handler instead of falling
                # through and executing wardrobe_fn a second time.
                direct_bridge_fn: Any = None
                direct_bridge_kwargs: dict[str, Any] = {}
                ws_for_bridge: Any = None
                needs_bridge = (
                    (not accepts_pre and (pre_decision is not None or not allow_standalone_decision or self.decision_client is not None))
                    or (bool(pre_turn_outfit_snapshots) and not accepts_snapshots)
                )
                if needs_bridge:
                    try:
                        from app.world import wardrobe_ai as _wardrobe_ai_mod
                        from app.world.wardrobe_service import WardrobeService as _WardrobeServiceCls

                        ws = self.wardrobe_service
                        ws_dict = getattr(ws, "__dict__", {})
                        is_unmodified_facade = (
                            isinstance(ws, _WardrobeServiceCls)
                            and type(ws).process_chat_turn is _WardrobeServiceCls.process_chat_turn
                            and "process_chat_turn" not in ws_dict
                            and "process_chat_outfit_turn" not in ws_dict
                        )
                        ai_fn = getattr(_wardrobe_ai_mod, "process_chat_outfit_turn", None)
                        if is_unmodified_facade and callable(ai_fn) and _accepts_kwarg(ai_fn, "pre_decision"):
                            ai_kwargs = dict(call_kwargs)
                            if pre_decision is not None:
                                ai_kwargs["pre_decision"] = pre_decision
                            if (
                                allow_standalone_decision
                                and self.decision_client is not None
                                and _accepts_kwarg(ai_fn, "decision_client")
                            ):
                                ai_kwargs["decision_client"] = self.decision_client
                            if not allow_standalone_decision and _accepts_kwarg(
                                ai_fn, "allow_standalone_decision"
                            ):
                                ai_kwargs["allow_standalone_decision"] = False
                            if pre_turn_outfit_snapshots and _accepts_kwarg(
                                ai_fn, "pre_turn_outfit_snapshots"
                            ):
                                ai_kwargs["pre_turn_outfit_snapshots"] = dict(pre_turn_outfit_snapshots)
                            direct_bridge_fn = ai_fn
                            direct_bridge_kwargs = ai_kwargs
                            ws_for_bridge = ws
                    except Exception as bridge_exc:  # noqa: BLE001
                        logger.debug(
                            "Wardrobe direct pre_decision bridge probe skipped; falling back to facade: err_type=%s",
                            type(bridge_exc).__name__,
                        )

                if direct_bridge_fn is not None:
                    await direct_bridge_fn(
                        ws_for_bridge.db,
                        ws_for_bridge.llm_client,
                        ws_for_bridge.settings,
                        ws_for_bridge.ws_hub,
                        **direct_bridge_kwargs,
                    )
                else:
                    res = wardrobe_fn(**call_kwargs)
                    if inspect.isawaitable(res):
                        await res
            except Exception as exc:
                logger.warning(
                    "Post-turn room wardrobe task failed for room_key=%s trigger_msg=%s err_type=%s",
                    room_key,
                    trigger_message_id,
                    type(exc).__name__,
                )

        task = asyncio.create_task(_wardrobe_runner())
        self._post_turn_tasks.add(task)
        task.add_done_callback(self._post_turn_tasks.discard)
        return task

    async def _sanitize_reply_to_for_active_world(
        self,
        reply_to: dict[str, Any] | None,
        *,
        room_key: str,
        visible_char_ids: Sequence[str] | None = None,
        active_world_id: str | None = None,
        active_world_created_at: str | None = None,
        context_label: str = "secondary_context",
    ) -> tuple[dict[str, Any] | None, set[str]]:
        """Authoritatively verify `reply_to` against DB: exists, non-recalled, same room, visible, and active-world."""
        if not isinstance(reply_to, dict) or reply_to.get("recalled"):
            return None, set()

        raw_qid = reply_to.get("id")
        if raw_qid is None or isinstance(raw_qid, bool):
            logger.info(
                "Blocked reply_to missing valid integer id from %s (room_key=%s)",
                context_label,
                room_key,
            )
            return None, set()
        try:
            quoted_id = int(raw_qid)
        except (TypeError, ValueError):
            logger.info(
                "Blocked reply_to invalid id=%r from %s (room_key=%s)",
                raw_qid,
                context_label,
                room_key,
            )
            return None, set()
        if quoted_id <= 0:
            logger.info(
                "Blocked reply_to non-positive id=%d from %s (room_key=%s)",
                quoted_id,
                context_label,
                room_key,
            )
            return None, set()

        clean_vis = _dedupe_str_ids(list(visible_char_ids or ()))
        try:
            qrow = await self.db.fetchone(
                """
                SELECT id, channel, room_id, room_key, metadata_json, visible_char_ids_json, recalled_at
                FROM timeline_messages
                WHERE id = ?
                """,
                (quoted_id,),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Blocked quoted reply_to id=%s from %s after DB lookup failure (room_key=%s err_type=%s)",
                quoted_id,
                context_label,
                room_key,
                type(exc).__name__,
            )
            return None, set()

        if qrow is None:
            logger.info(
                "Blocked quoted reply_to id=%s from %s: message not found (room_key=%s)",
                quoted_id,
                context_label,
                room_key,
            )
            return None, set()

        qvis = set(_parse_str_list_json(qrow["visible_char_ids_json"]))
        q_room = str(qrow["room_key"] or "").strip()
        target_rk = str(room_key or "").strip()
        if (
            qrow["recalled_at"] is not None
            or (target_rk and q_room != target_rk)
            or (clean_vis and not all(cid in qvis for cid in clean_vis))
        ):
            logger.info(
                "Blocked quoted reply_to id=%s from %s "
                "(room_key=%s actual_room=%s recalled=%s required=%s actual=%s)",
                quoted_id,
                context_label,
                room_key,
                q_room,
                qrow["recalled_at"] is not None,
                clean_vis,
                sorted(qvis),
            )
            return None, set()

        eff_world_id = str(active_world_id or "").strip()
        eff_world_created_at = (
            str(active_world_created_at).strip()
            if isinstance(active_world_created_at, str) and active_world_created_at.strip()
            else None
        )
        if not eff_world_id:
            eff_world_id, eff_world_created_at = await resolve_active_world_context(self.db)

        if eff_world_id:
            q_dict = {
                "id": int(qrow["id"]),
                "channel": qrow["channel"],
                "room_id": qrow["room_id"],
                "room_key": qrow["room_key"],
                "metadata_json": qrow["metadata_json"],
            }
            q_room_world_map: dict[str, str] = {}
            if not is_ordinary_shared_phone_message(q_dict, authoritative_db=True):
                q_rid = extract_msg_authoritative_room_id(q_dict)
                if q_rid:
                    q_room_world_map = await load_room_world_map(self.db, [q_rid])
            q_sids, _ = extract_msg_directed_scene_ids(q_dict, authoritative_db=True)
            q_scene_world_map = (
                await load_directed_scene_world_map(self.db, q_sids) if q_sids else {}
            )
            ok_world, world_reason = check_msg_world_ownership(
                q_dict,
                target_world_id=eff_world_id,
                target_world_created_at=eff_world_created_at,
                room_world_map=q_room_world_map,
                scene_world_map=q_scene_world_map,
                authoritative_db=True,
            )
            if not ok_world:
                logger.info(
                    "Blocked cross-world/orphan quoted reply_to id=%s from %s "
                    "(room_key=%s active_world_id=%s reason=%s)",
                    quoted_id,
                    context_label,
                    room_key,
                    eff_world_id,
                    world_reason,
                )
                return None, set()

        return dict(reply_to), qvis

    async def _load_recent_room_messages_for_image_intent(
        self,
        *,
        room_key: str,
        visible_char_ids: list[str],
        exclude_message_id: int | None = None,
        reply_to: dict[str, Any] | None = None,
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        """Load latest 2~4 visible active-world non-recalled messages in ``room_key`` for follow-up image intent detection."""
        safe_limit = max(2, min(int(limit), 4))
        base_conditions = ["tm.room_key = ?", "tm.recalled_at IS NULL"]
        base_params: list[Any] = [room_key]
        if exclude_message_id is not None:
            base_conditions.append("tm.id != ?")
            base_params.append(int(exclude_message_id))
        clean_vis = _dedupe_str_ids(list(visible_char_ids))
        if not clean_vis:
            logger.debug(
                "Skipped recent room messages for image intent: empty visible_char_ids (room_key=%s)",
                room_key,
            )
            return []
        # Strict visibility intersection: every target character must be in visible_char_ids_json
        # so private 1v1 messages in a shared room never leak into multi-character image-intent context.
        for cid in clean_vis:
            base_conditions.append(
                "EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)"
            )
            base_params.append(cid)

        active_world_id, active_world_created_at = await resolve_active_world_context(self.db)
        page_size = max(16, safe_limit * 4)
        cursor_before_seq: int | None = None
        recent_desc: list[dict[str, Any]] = []

        while True:
            page_conditions = list(base_conditions)
            page_params = list(base_params)
            if cursor_before_seq is not None:
                page_conditions.append("tm.seq < ?")
                page_params.append(cursor_before_seq)
            page_params.append(page_size)

            try:
                rows = await self.db.fetchall(
                    f"""
                    SELECT tm.id, tm.seq, tm.channel, tm.room_id, tm.room_key, tm.sender_type, tm.sender_id,
                           tm.visible_char_ids_json, tm.content, tm.metadata_json, tm.created_at,
                           c.name AS sender_name
                    FROM timeline_messages tm
                    LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
                    WHERE {" AND ".join(page_conditions)}
                    ORDER BY tm.seq DESC
                    LIMIT ?
                    """,
                    page_params,
                )
            except Exception as exc:
                logger.warning(
                    "Failed loading recent room messages for image intent (room_key=%s err_type=%s)",
                    room_key,
                    type(exc).__name__,
                )
                return []

            if not rows:
                break

            room_ids: set[str] = set()
            scene_ids: set[str] = set()
            if active_world_id:
                for r in rows:
                    row_probe = {
                        "channel": r["channel"],
                        "room_id": r["room_id"],
                        "room_key": r["room_key"],
                        "metadata_json": r["metadata_json"],
                    }
                    if not is_ordinary_shared_phone_message(row_probe, authoritative_db=True):
                        rid = extract_msg_authoritative_room_id(row_probe)
                        if rid:
                            room_ids.add(rid)
                    sids, _ = extract_msg_directed_scene_ids(row_probe, authoritative_db=True)
                    scene_ids.update(sids)

            room_world_map = (
                await load_room_world_map(self.db, room_ids) if room_ids else {}
            )
            scene_world_map = (
                await load_directed_scene_world_map(self.db, scene_ids) if scene_ids else {}
            )

            for r in rows:
                row_vis = set(_parse_str_list_json(r["visible_char_ids_json"]))
                if not all(cid in row_vis for cid in clean_vis):
                    logger.warning(
                        "Filtered image-intent context msg=%s failing visibility intersection (required=%s actual=%s)",
                        r["id"],
                        clean_vis,
                        sorted(row_vis),
                    )
                    continue
                if active_world_id:
                    row_dict = {
                        "id": int(r["id"]),
                        "channel": r["channel"],
                        "room_id": r["room_id"],
                        "room_key": r["room_key"],
                        "metadata_json": r["metadata_json"],
                    }
                    ok_world, world_reason = check_msg_world_ownership(
                        row_dict,
                        target_world_id=active_world_id,
                        target_world_created_at=active_world_created_at,
                        room_world_map=room_world_map,
                        scene_world_map=scene_world_map,
                        authoritative_db=True,
                    )
                    if not ok_world:
                        logger.info(
                            "Filtered cross-world/orphan message id=%s seq=%s from image-intent context "
                            "(room_key=%s active_world_id=%s reason=%s)",
                            r["id"],
                            r["seq"],
                            room_key,
                            active_world_id,
                            world_reason,
                        )
                        continue
                recent_desc.append(
                    {
                        "id": int(r["id"]),
                        "seq": int(r["seq"]),
                        "channel": str(r["channel"] or ""),
                        "room_id": r["room_id"],
                        "room_key": str(r["room_key"] or room_key),
                        "sender_type": str(r["sender_type"] or ""),
                        "sender_id": str(r["sender_id"] or ""),
                        "sender_name": r["sender_name"],
                        "visible_char_ids": sorted(row_vis),
                        "content": str(r["content"] or ""),
                        "metadata_json": r["metadata_json"],
                        "created_at": r["created_at"],
                    }
                )
                if len(recent_desc) >= safe_limit:
                    break

            if len(recent_desc) >= safe_limit or len(rows) < page_size:
                break
            oldest_seq = int(rows[-1]["seq"])
            if cursor_before_seq is not None and oldest_seq >= cursor_before_seq:
                break
            cursor_before_seq = oldest_seq

        recent: list[dict[str, Any]] = list(reversed(recent_desc))

        # If the user explicitly quoted an older non-recalled message outside the latest window,
        # prepend its excerpt ONLY when DB confirms same room_key, non-recalled, visible to all
        # `clean_vis`, AND owned by the active world `(active_world_id, active_world_created_at)`.
        if (
            isinstance(reply_to, dict)
            and not reply_to.get("recalled")
            and str(reply_to.get("excerpt") or "").strip()
        ):
            quoted_id = reply_to.get("id")
            if quoted_id is not None and not any(m.get("id") == quoted_id for m in recent):
                sanitized_rt, qvis = await self._sanitize_reply_to_for_active_world(
                    reply_to,
                    room_key=room_key,
                    visible_char_ids=clean_vis,
                    active_world_id=active_world_id,
                    active_world_created_at=active_world_created_at,
                    context_label="image_intent_context",
                )
                if sanitized_rt is not None:
                    quoted_item = {
                        "id": sanitized_rt.get("id"),
                        "seq": sanitized_rt.get("seq"),
                        "channel": "",
                        "room_key": room_key,
                        "sender_type": str(sanitized_rt.get("sender_type") or ""),
                        "sender_id": str(sanitized_rt.get("sender_id") or ""),
                        "sender_name": sanitized_rt.get("sender_name"),
                        "visible_char_ids": sorted(qvis),
                        "content": str(sanitized_rt.get("excerpt") or ""),
                        "created_at": sanitized_rt.get("created_at"),
                    }
                    recent = [quoted_item, *recent[-(safe_limit - 1) :]]

        return recent

    async def _check_image_gen_enabled(self) -> tuple[bool, str]:
        """Check whether `image_gen_service` is configured and enabled BEFORE running intent or decision."""
        if self.image_gen_service is None:
            return False, "image_gen_service_none"
        get_raw_cfg = getattr(self.image_gen_service, "get_raw_config", None)
        if not callable(get_raw_cfg):
            return False, "missing_get_raw_config"
        try:
            raw_cfg = get_raw_cfg()
            if inspect.isawaitable(raw_cfg):
                raw_cfg = await raw_cfg
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed checking image_gen_service.get_raw_config() err_type=%s",
                type(exc).__name__,
            )
            return False, "config_read_error"
        if not isinstance(raw_cfg, dict) or not raw_cfg.get("enabled"):
            return False, "image_gen_disabled"
        return True, "enabled"

    @staticmethod
    def _collect_room_image_outcomes(
        outcomes: list[dict[str, Any]],
        followup_outcomes: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Collect unified primary + explicit follow-up outcomes for image decision and execution."""
        valid_primary = [
            o
            for o in outcomes
            if isinstance(o, dict)
            and not o.get("is_followup")
            and not o.get("aborted")
            and not o.get("silent")
            and isinstance(o.get("saved_msg"), dict)
            and o["saved_msg"].get("id") is not None
        ]
        valid_followups = [
            o
            for o in (followup_outcomes or [])
            if isinstance(o, dict)
            and not o.get("aborted")
            and not o.get("silent")
            and isinstance(o.get("saved_msg"), dict)
            and o["saved_msg"].get("id") is not None
        ]
        return valid_primary, valid_followups, [*valid_primary, *valid_followups]

    def _schedule_room_image_turn(
        self,
        *,
        room_key: str,
        room_char_ids: list[str],
        outcomes: list[dict[str, Any]],
        followup_outcomes: list[dict[str, Any]] | None = None,
        user_text_override: str | None = None,
        channel: str | None = None,
        reply_to: dict[str, Any] | None = None,
        pre_decision: Any = None,
        pre_checked_enabled: bool = False,
        pre_detected_mode: str | None = None,
        pre_detected_reason: str | None = None,
        pre_recent_messages: list[dict[str, Any]] | None = None,
        pre_reply_to: dict[str, Any] | None = None,
    ) -> asyncio.Task[Any] | None:
        """Schedule at most ONE non-blocking room-level auto image generation per completed turn."""
        inferred_channel = (channel or "").strip()
        if not inferred_channel:
            if room_key.startswith("phone:"):
                inferred_channel = "phone"
            elif room_key.startswith("room:"):
                inferred_channel = "in_person"

        preview_hint = _preview_text(user_text_override or "")

        if self.image_gen_service is None:
            logger.info(
                "Auto chat image skipped: room_key=%s channel=%s mode=%s reason=%s user_text_preview=%r",
                room_key,
                inferred_channel or None,
                None,
                "image_gen_service_none",
                preview_hint,
            )
            return None

        valid_primary, valid_followups, valid_outcomes = self._collect_room_image_outcomes(
            outcomes,
            followup_outcomes,
        )
        used_followup_fallback = bool(not valid_primary and valid_followups)

        if not valid_outcomes:
            fallback_text = user_text_override or next(
                (str(o.get("user_text") or "") for o in outcomes if isinstance(o, dict) and o.get("user_text")),
                "",
            )
            logger.info(
                "Auto chat image skipped: room_key=%s channel=%s mode=%s reason=%s user_text_preview=%r",
                room_key,
                inferred_channel or None,
                None,
                "no_valid_outcomes",
                _preview_text(fallback_text),
            )
            return None

        reply_items: list[dict[str, Any]] = []
        for o in valid_outcomes:
            saved_msg = o.get("saved_msg")
            if not isinstance(saved_msg, dict) or saved_msg.get("id") is None:
                continue
            if not inferred_channel and saved_msg.get("channel"):
                inferred_channel = str(saved_msg["channel"]).strip()
            reply_items.append(
                {
                    "message_id": int(saved_msg["id"]),
                    "character_id": str(o["character_id"]),
                    "character_name": str(o.get("character_name") or ""),
                    "content": str(o.get("content") or ""),
                }
            )
        if not reply_items:
            logger.info(
                "Auto chat image skipped: room_key=%s channel=%s mode=%s reason=%s user_text_preview=%r",
                room_key,
                inferred_channel or None,
                None,
                "no_reply_items",
                preview_hint,
            )
            return None

        effective_channel: str | None = inferred_channel or None
        anchor = valid_primary[-1] if valid_primary else valid_outcomes[-1]
        trigger_message_id: int | None = anchor.get("trigger_message_id")
        user_text = (
            user_text_override
            if (isinstance(user_text_override, str) and user_text_override.strip())
            else str(anchor.get("user_text") or "")
        )
        user_text_preview = _preview_text(user_text)

        clean_room_char_ids = _dedupe_str_ids(list(room_char_ids))
        if not clean_room_char_ids:
            clean_room_char_ids = _dedupe_str_ids([r["character_id"] for r in reply_items])

        expected_epochs: dict[str, int] = {
            str(o["character_id"]): int(o["expected_epoch"])
            for o in valid_outcomes
            if o.get("character_id") and o.get("expected_epoch") is not None
        }
        initial_reply_to: dict[str, Any] | None = (
            dict(pre_reply_to)
            if isinstance(pre_reply_to, dict) and not pre_reply_to.get("recalled")
            else (
                dict(reply_to)
                if isinstance(reply_to, dict) and not reply_to.get("recalled")
                else None
            )
        )

        async def _image_runner() -> None:
            mode: str | None = None
            intent_reason = "no_match"
            preferred_target_char_id: str | None = None
            try:
                # Guard 0: verify image generation engine is enabled FIRST (zero overhead when disabled!)
                if not pre_checked_enabled:
                    img_enabled, disabled_reason = await self._check_image_gen_enabled()
                    if not img_enabled:
                        logger.info(
                            "Auto chat image skipped: room_key=%s channel=%s mode=%s reason=%s "
                            "user_text_preview=%r trigger_msg=%s",
                            room_key,
                            effective_channel,
                            None,
                            disabled_reason,
                            user_text_preview,
                            trigger_message_id,
                        )
                        return

                effective_reply_to = initial_reply_to
                if effective_reply_to is None and trigger_message_id is not None:
                    try:
                        trig_msg = await self.timeline_service.get_message(int(trigger_message_id))
                        if (
                            isinstance(trig_msg, dict)
                            and isinstance(trig_msg.get("reply_to"), dict)
                            and not trig_msg["reply_to"].get("recalled")
                        ):
                            effective_reply_to = dict(trig_msg["reply_to"])
                    except Exception as exc:
                        logger.warning(
                            "Failed loading trigger message reply_to (trigger_msg=%s room_key=%s err_type=%s)",
                            trigger_message_id,
                            room_key,
                            type(exc).__name__,
                        )

                if effective_reply_to is not None:
                    effective_reply_to, _ = await self._sanitize_reply_to_for_active_world(
                        effective_reply_to,
                        room_key=room_key,
                        visible_char_ids=clean_room_char_ids,
                        context_label="room_image_turn",
                    )

                if pre_recent_messages is not None:
                    recent_messages = list(pre_recent_messages)
                else:
                    # Load latest 2~4 visible room messages (excluding current trigger user message)
                    # so follow-up prompts like "照片呢" can leverage the prior turn's context.
                    recent_messages = await self._load_recent_room_messages_for_image_intent(
                        room_key=room_key,
                        visible_char_ids=clean_room_char_ids,
                        exclude_message_id=trigger_message_id,
                        reply_to=effective_reply_to,
                        limit=4,
                    )

                if pre_detected_reason is not None:
                    mode, intent_reason = pre_detected_mode, pre_detected_reason
                else:
                    intent_kwargs: dict[str, Any] = {}
                    if _accepts_kwarg(detect_chat_image_intent, "channel"):
                        intent_kwargs["channel"] = effective_channel
                    if _accepts_kwarg(detect_chat_image_intent, "recent_messages"):
                        intent_kwargs["recent_messages"] = recent_messages

                    mode, intent_reason = detect_chat_image_intent(user_text, **intent_kwargs)

                if not mode:
                    logger.info(
                        "Auto chat image skipped: room_key=%s channel=%s mode=%s reason=%s "
                        "user_text_preview=%r trigger_msg=%s recent_ctx=%d",
                        room_key,
                        effective_channel,
                        None,
                        intent_reason or "no_match",
                        user_text_preview,
                        trigger_message_id,
                        len(recent_messages),
                    )
                    return

                # Apply Gate 2 post-turn decision verdict when available
                if pre_decision is not None:
                    mode, intent_reason, preferred_target_char_id = _apply_post_turn_image_decision_safe(
                        pre_decision, mode, intent_reason
                    )
                    if not mode:
                        logger.info(
                            "Auto chat image skipped: room_key=%s channel=%s mode=%s reason=%s "
                            "user_text_preview=%r trigger_msg=%s recent_ctx=%d",
                            room_key,
                            effective_channel,
                            None,
                            intent_reason or "decision_rejected",
                            user_text_preview,
                            trigger_message_id,
                            len(recent_messages),
                        )
                        return

                logger.info(
                    "Auto chat image intent matched: room_key=%s channel=%s mode=%s reason=%s "
                    "user_text_preview=%r trigger_msg=%s followup_fallback=%s recent_ctx=%d",
                    room_key,
                    effective_channel,
                    mode,
                    intent_reason,
                    user_text_preview,
                    trigger_message_id,
                    used_followup_fallback,
                    len(recent_messages),
                )

                # Recall-race fence 1: verify none of the responding characters' input_epoch advanced
                if expected_epochs:
                    char_ids = list(expected_epochs.keys())
                    placeholders = ",".join("?" for _ in char_ids)
                    rows = await self.db.fetchall(
                        f"SELECT character_id, input_epoch FROM character_states WHERE character_id IN ({placeholders})",
                        char_ids,
                    )
                    current_epochs = {str(r["character_id"]): int(r["input_epoch"]) for r in rows}
                    for cid, exp_ep in expected_epochs.items():
                        cur_ep = current_epochs.get(cid, 0)
                        if cur_ep != exp_ep:
                            logger.info(
                                "Auto chat image skipped: room_key=%s channel=%s mode=%s "
                                "reason=stale_input_epoch(char=%s,expected=%d,current=%d) "
                                "user_text_preview=%r",
                                room_key,
                                effective_channel,
                                mode,
                                cid,
                                exp_ep,
                                cur_ep,
                                user_text_preview,
                            )
                            return

                # Recall-race fence 2: verify trigger user message has not been recalled
                if trigger_message_id is not None:
                    msg_row = await self.db.fetchone(
                        "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                        (int(trigger_message_id),),
                    )
                    if msg_row is None or msg_row["recalled_at"] is not None:
                        logger.info(
                            "Auto chat image skipped: room_key=%s channel=%s mode=%s "
                            "reason=trigger_message_recalled(id=%s) user_text_preview=%r",
                            room_key,
                            effective_channel,
                            mode,
                            trigger_message_id,
                            user_text_preview,
                        )
                        return

                # Load room character metadata (name + aliases) for 2A target resolution
                room_chars: list[dict[str, Any]] = []
                if clean_room_char_ids:
                    placeholders = ",".join("?" for _ in clean_room_char_ids)
                    char_rows = await self.db.fetchall(
                        f"SELECT id, name, aliases_json FROM characters WHERE id IN ({placeholders})",
                        clean_room_char_ids,
                    )
                    row_by_id = {str(r["id"]): r for r in char_rows}
                    for cid in clean_room_char_ids:
                        crow = row_by_id.get(cid)
                        if crow is None:
                            continue
                        raw_aliases = crow["aliases_json"]
                        try:
                            parsed_aliases = (
                                json.loads(raw_aliases)
                                if isinstance(raw_aliases, str) and raw_aliases
                                else []
                            )
                        except (TypeError, ValueError):
                            parsed_aliases = []
                        aliases = (
                            [str(a).strip() for a in parsed_aliases if str(a).strip()]
                            if isinstance(parsed_aliases, list)
                            else []
                        )
                        room_chars.append(
                            {
                                "id": str(crow["id"]),
                                "name": str(crow["name"] or ""),
                                "aliases": aliases,
                                "aliases_json": raw_aliases or "[]",
                            }
                        )

                target_kwargs: dict[str, Any] = {}
                if _accepts_kwarg(resolve_chat_image_target, "reply_to"):
                    target_kwargs["reply_to"] = effective_reply_to
                if preferred_target_char_id and _accepts_kwarg(
                    resolve_chat_image_target, "preferred_target_char_id"
                ):
                    target_kwargs["preferred_target_char_id"] = preferred_target_char_id
                target = resolve_chat_image_target(
                    mode,
                    user_text,
                    reply_items,
                    room_chars,
                    **target_kwargs,
                )
                if not isinstance(target, dict) or target.get("message_id") is None:
                    logger.info(
                        "Auto chat image skipped: room_key=%s channel=%s mode=%s reason=%s "
                        "user_text_preview=%r",
                        room_key,
                        effective_channel,
                        mode,
                        "resolve_target_empty",
                        user_text_preview,
                    )
                    return

                target_message_id = int(target["message_id"])
                target_char_id = str(target.get("character_id") or "")
                resolved_mode = str(target.get("mode") or mode)
                companion_char_ids = [
                    str(cid)
                    for cid in (target.get("companion_char_ids") or [])
                    if str(cid).strip()
                ]
                turn_epoch = expected_epochs.get(target_char_id)

                # Recall-race fence 3: verify target reply message has not been recalled
                target_row = await self.db.fetchone(
                    "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                    (target_message_id,),
                )
                if target_row is None or target_row["recalled_at"] is not None:
                    logger.info(
                        "Auto chat image skipped: room_key=%s channel=%s mode=%s "
                        "reason=target_message_recalled(id=%s) user_text_preview=%r",
                        room_key,
                        effective_channel,
                        resolved_mode,
                        target_message_id,
                        user_text_preview,
                    )
                    return

                logger.info(
                    "Scheduling auto chat image generation: room_key=%s channel=%s mode=%s reason=%s "
                    "target_msg=%s char=%s companions=%s epoch=%s has_reply_to=%s user_text_preview=%r",
                    room_key,
                    effective_channel,
                    resolved_mode,
                    intent_reason,
                    target_message_id,
                    target_char_id,
                    companion_char_ids,
                    turn_epoch,
                    effective_reply_to is not None,
                    user_text_preview,
                )
                gen_kwargs: dict[str, Any] = {
                    "db": self.db,
                    "llm_client": self.llm_client,
                    "image_gen_service": self.image_gen_service,
                    "timeline_service": self.timeline_service,
                    "ws_hub": self.ws_hub,
                    "message_id": target_message_id,
                    "mode": resolved_mode,
                    "companion_char_ids": companion_char_ids,
                    "expected_epoch": turn_epoch,
                }
                if _accepts_kwarg(generate_image_for_message, "reply_to"):
                    gen_kwargs["reply_to"] = effective_reply_to
                await generate_image_for_message(**gen_kwargs)
            except Exception as exc:
                logger.warning(
                    "Auto chat image task failed (isolated from main chat): "
                    "room_key=%s channel=%s mode=%s reason=%s trigger_msg=%s err_type=%s",
                    room_key,
                    effective_channel,
                    mode,
                    intent_reason,
                    trigger_message_id,
                    type(exc).__name__,
                )

        task = asyncio.create_task(_image_runner())
        self._post_turn_tasks.add(task)
        task.add_done_callback(self._post_turn_tasks.discard)
        return task

    async def _detect_schedule_gate1_candidates(
        self,
        *,
        specs: list[dict[str, Any]],
        channel: str,
    ) -> list[str]:
        """0ms schedule Gate 1 pre-filter identifying which characters need schedule decision questions."""
        if self.schedule_service is None or not specs:
            return []

        try:
            from app.world import schedule_service as _sched_mod

            match_user_fn = getattr(_sched_mod, "_match_schedule_revision_trigger", None)
            match_reply_fn = getattr(_sched_mod, "_match_reply_schedule_revision_trigger", None)
            build_names_fn = getattr(_sched_mod, "_build_place_room_match_names", None)
        except Exception:  # noqa: BLE001
            match_user_fn = None
            match_reply_fn = None
            build_names_fn = None

        if not callable(match_user_fn):
            return _dedupe_str_ids(
                [
                    str(s["char_id"])
                    for s in specs
                    if not s.get("skip_schedule_revisor")
                    and (str(s.get("user_text") or "").strip() or str(s.get("reply_content") or "").strip())
                ]
            )

        place_room_names: tuple[str, ...] | list[str] = ()
        try:
            load_rooms = getattr(self.schedule_service, "_load_valid_rooms", None)
            if callable(load_rooms) and callable(build_names_fn):
                valid_rooms = await load_rooms()
                place_room_names = build_names_fn(valid_rooms)
            else:
                wid = await get_active_world_id(self.db)
                rrows = await self.db.fetchall(
                    """
                    SELECT r.name AS room_name, tp.name AS place_name
                    FROM rooms r
                    JOIN town_places tp ON tp.id = r.place_id
                    WHERE r.enabled = 1 AND tp.enabled = 1 AND tp.world_id = ?
                    """,
                    (wid,),
                )
                names: list[str] = []
                for rr in rrows:
                    for col in ("room_name", "place_name"):
                        val = str(rr[col] or "").strip()
                        if len(val) >= 2 and val not in names:
                            names.append(val)
                place_room_names = names
        except Exception:  # noqa: BLE001
            place_room_names = ()

        user_room_id = ""
        char_room_map: dict[str, str] = {}
        if channel == "phone":
            try:
                raw_ur = await self.db.get_config("user_room_id")
                user_room_id = str(raw_ur).strip() if isinstance(raw_ur, str) and raw_ur.strip() else ""
                cids = _dedupe_str_ids([str(s["char_id"]) for s in specs])
                if cids and user_room_id:
                    ph = ",".join("?" for _ in cids)
                    srows = await self.db.fetchall(
                        f"SELECT character_id, room_id FROM character_states WHERE character_id IN ({ph})",
                        cids,
                    )
                    char_room_map = {str(r["character_id"]): str(r["room_id"] or "").strip() for r in srows}
            except Exception:  # noqa: BLE001
                user_room_id = ""
                char_room_map = {}

        pending_promise_char_set: set[str] | None = None
        candidates: list[str] = []
        reply_accepts_user_text = bool(callable(match_reply_fn) and _accepts_kwarg(match_reply_fn, "user_text"))
        for spec in specs:
            if spec.get("skip_schedule_revisor"):
                continue
            cid = str(spec.get("char_id") or "").strip()
            if not cid or cid in candidates:
                continue
            utext = str(spec.get("user_text") or "")
            rtext = clean_reply_for_schedule(str(spec.get("reply_content") or ""))
            if not utext.strip() and not rtext.strip():
                continue
            hit = match_user_fn(utext, place_room_names)
            if hit is None and channel == "phone" and user_room_id:
                char_room = char_room_map.get(cid, "")
                if char_room and char_room != user_room_id:
                    hit = match_user_fn(
                        utext,
                        place_room_names,
                        include_phone_cross_room_summon=True,
                    )
            if hit is None and rtext and callable(match_reply_fn):
                if reply_accepts_user_text:
                    hit = match_reply_fn(rtext, place_room_names, user_text=utext)
                else:
                    hit = match_reply_fn(rtext, place_room_names)
            if hit is None and (utext.strip() or rtext.strip()):
                try:
                    from app.world.promise_service import (
                        has_user_promise_cancel_cue,
                        has_user_promise_reschedule_cue,
                        list_pending_user_promises,
                    )

                    is_cancel_cue = bool(utext.strip() and has_user_promise_cancel_cue(utext))
                    is_reschedule_cue = has_user_promise_reschedule_cue(utext, rtext)
                    if is_cancel_cue or is_reschedule_cue:
                        if pending_promise_char_set is None:
                            pending_rows = await list_pending_user_promises(self.db)
                            pending_promise_char_set = {
                                str(p.get("character_id") or "").strip()
                                for p in pending_rows
                                if isinstance(p, dict) and p.get("character_id")
                            }
                        if cid in pending_promise_char_set:
                            hit = "user_promise_cancel" if is_cancel_cue else "user_promise_reschedule"
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Skipped pending user promise Gate 1 check: %s", type(exc).__name__)
            if hit is not None:
                candidates.append(cid)
        return candidates

    async def _load_single_char_wardrobe_items_for_decision(
        self,
        char_id: str,
        *,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Load compact non-accessory, non-archived wardrobe items for single-character direct switch."""
        cid = str(char_id or "").strip()
        if not cid or self.db is None:
            return []
        try:
            rows = await self.db.fetchall(
                """
                SELECT id, name, category, description, archived
                FROM wardrobe_items
                WHERE character_id = ? AND archived = 0 AND category != 'accessory'
                ORDER BY is_favorite DESC, updated_at DESC, created_at DESC
                LIMIT ?
                """,
                (cid, max(1, min(int(limit), 20))),
            )
            return [
                {
                    "id": str(r["id"]),
                    "name": str(r["name"] or ""),
                    "category": str(r["category"] or ""),
                    "description": str(r["description"] or ""),
                    "archived": bool(r["archived"]),
                }
                for r in rows
            ]
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Skipped loading single-char wardrobe items for post-turn decision (char=%s): err_type=%s",
                cid,
                type(exc).__name__,
            )
            return []

    def _flush_aborted_turn_deferred_hooks(self, outcomes: list[dict[str, Any]]) -> None:
        """Flush deferred per-character hooks for replies that already persisted before a mid-turn abort."""
        raw_specs: list[dict[str, Any]] = []
        for outcome in outcomes:
            if not isinstance(outcome, dict):
                continue
            spec = outcome.pop("post_turn_spec", None)
            if isinstance(spec, dict):
                raw_specs.append(spec)
        for spec in _dedupe_decision_post_turn_specs(raw_specs):
            self._schedule_post_turn(
                **spec,
                include_immediate_hooks=False,
                include_decision_hooks=True,
            )

    def _schedule_room_post_turn_bundle(
        self,
        *,
        room_key: str,
        room_char_ids: list[str],
        outcomes: list[dict[str, Any]],
        followup_outcomes: list[dict[str, Any]] | None = None,
        user_text_override: str | None = None,
        channel: str = "",
        allow_auto_image: bool = True,
        reply_to: dict[str, Any] | None = None,
    ) -> asyncio.Task[Any] | None:
        """Schedule ONE non-blocking room-level background task that evaluates post-turn decisions once
        and fans out verdicts to schedule, mood, curation, wardrobe, and image hooks (0ms TTFT)."""
        all_outcomes: list[dict[str, Any]] = [
            o for o in outcomes if isinstance(o, dict)
        ] + [
            o for o in (followup_outcomes or []) if isinstance(o, dict)
        ]
        raw_deferred_specs: list[dict[str, Any]] = []
        for outcome in all_outcomes:
            spec = outcome.pop("post_turn_spec", None)
            if isinstance(spec, dict):
                raw_deferred_specs.append(spec)
        deferred_specs = _dedupe_decision_post_turn_specs(raw_deferred_specs)

        valid_primary, _valid_followups, valid_image_outcomes = self._collect_room_image_outcomes(
            outcomes,
            followup_outcomes,
        )
        valid_any = [
            o
            for o in all_outcomes
            if not o.get("aborted") and not o.get("silent") and o.get("saved_msg") is not None
        ]
        if not deferred_specs and not valid_any:
            return None

        inferred_channel = (channel or "").strip()
        if not inferred_channel:
            if room_key.startswith("phone:"):
                inferred_channel = "phone"
            elif room_key.startswith("room:"):
                inferred_channel = "in_person"

        clean_room_char_ids = _dedupe_str_ids(list(room_char_ids))
        if not clean_room_char_ids:
            clean_room_char_ids = _dedupe_str_ids(
                [str(o.get("character_id") or "") for o in valid_any if o.get("character_id")]
            )

        anchor = valid_primary[-1] if valid_primary else (valid_any[-1] if valid_any else None)
        trigger_message_id: int | None = anchor.get("trigger_message_id") if anchor else None
        effective_user_text = (
            user_text_override
            if (isinstance(user_text_override, str) and user_text_override.strip())
            else (
                str(anchor.get("user_text") or "")
                if anchor is not None
                else (str(deferred_specs[-1].get("user_text") or "") if deferred_specs else "")
            )
        )
        user_attachments = list(anchor.get("user_attachments") or []) if anchor is not None else []
        expected_epochs: dict[str, int] = {}
        for o in valid_any:
            cid = str(o.get("character_id") or "").strip()
            if cid and o.get("expected_epoch") is not None:
                expected_epochs[cid] = int(o["expected_epoch"])
        for spec in deferred_specs:
            cid = str(spec.get("char_id") or "").strip()
            if cid and spec.get("expected_epoch") is not None:
                expected_epochs.setdefault(cid, int(spec["expected_epoch"]))

        async def _bundle_runner() -> None:
            bundle: PostTurnDecisionBundle | None = None
            pre_checked_img_enabled = False
            image_enabled = False
            pre_img_mode: str | None = None
            pre_img_reason: str | None = None
            pre_img_recent: list[dict[str, Any]] | None = None
            pre_img_reply_to: dict[str, Any] | None = (
                dict(reply_to)
                if isinstance(reply_to, dict) and not reply_to.get("recalled")
                else None
            )
            attempted_schedule_chars: set[str] = set()
            attempted_wardrobe_text = False
            bundle_decision_attempted = False
            pre_decision_outfit_snapshots: dict[str, dict[str, str]] = {}

            # T50/T51/T62: Capture pre-turn outfit snapshots strictly BEFORE any unified decision or
            # fallback wardrobe extraction (including empty/None initial outfit sentinel), and fail
            # closed with UNAVAILABLE_OUTFIT_FINGERPRINT if a read fails so a decision timeout or
            # unlocked manual outfit change can NEVER fall back to re-reading a post-manual baseline.
            if self.wardrobe_service is not None and valid_any and clean_room_char_ids:
                _unavailable_fp = "__snapshot_unavailable__"
                try:
                    from app.world import wardrobe_store as _wardrobe_store_mod

                    _compute_outfit_fp = _wardrobe_store_mod.compute_outfit_fingerprint
                    _get_cur_outfit = _wardrobe_store_mod.get_current_outfit
                    _unavailable_fp = str(
                        getattr(_wardrobe_store_mod, "UNAVAILABLE_OUTFIT_FINGERPRINT", _unavailable_fp)
                        or _unavailable_fp
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        "Pre-turn outfit snapshot import failed (room_key=%s err_type=%s); "
                        "marking %d char(s) snapshot unavailable",
                        room_key,
                        type(exc).__name__,
                        len(clean_room_char_ids),
                    )
                    for _cid in clean_room_char_ids:
                        pre_decision_outfit_snapshots[_cid] = {
                            "updated_at": "",
                            "fingerprint": _unavailable_fp,
                        }
                else:
                    for _cid in clean_room_char_ids:
                        try:
                            _cur_out = await _get_cur_outfit(self.db, _cid)
                            pre_decision_outfit_snapshots[_cid] = {
                                "updated_at": str(_cur_out.get("updated_at") or "") if _cur_out is not None else "",
                                "fingerprint": _compute_outfit_fp(_cur_out),
                            }
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:  # noqa: BLE001
                            logger.debug(
                                "Pre-turn outfit snapshot capture failed (room_key=%s char=%s err_type=%s); "
                                "failing closed",
                                room_key,
                                _cid,
                                type(exc).__name__,
                            )
                            pre_decision_outfit_snapshots[_cid] = {
                                "updated_at": "",
                                "fingerprint": _unavailable_fp,
                            }

            try:
                # Check image_gen enabled FIRST (0 overhead when disabled, never enters decision questions)
                if allow_auto_image and self.image_gen_service is not None:
                    image_enabled, _img_reason = await self._check_image_gen_enabled()
                    pre_checked_img_enabled = True

                has_active_route = await has_active_decision_route_safe(
                    self.decision_client, "decision_default"
                )
                if has_active_route:
                    # Resolve effective_reply_to & common-visible recent messages once for image + bundle
                    if pre_img_reply_to is None and trigger_message_id is not None and image_enabled:
                        try:
                            trig_msg = await self.timeline_service.get_message(int(trigger_message_id))
                            if (
                                isinstance(trig_msg, dict)
                                and isinstance(trig_msg.get("reply_to"), dict)
                                and not trig_msg["reply_to"].get("recalled")
                            ):
                                pre_img_reply_to = dict(trig_msg["reply_to"])
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Failed loading trigger reply_to in post-turn bundle "
                                "(trigger_msg=%s room_key=%s err_type=%s)",
                                trigger_message_id,
                                room_key,
                                type(exc).__name__,
                            )

                    if pre_img_reply_to is not None:
                        pre_img_reply_to, _ = await self._sanitize_reply_to_for_active_world(
                            pre_img_reply_to,
                            room_key=room_key,
                            visible_char_ids=clean_room_char_ids,
                            context_label="post_turn_bundle",
                        )

                    # Image subdomain candidate (ONLY when image_enabled == True AND Gate 1 hits)
                    check_image = False
                    if image_enabled and valid_image_outcomes:
                        pre_img_recent = await self._load_recent_room_messages_for_image_intent(
                            room_key=room_key,
                            visible_char_ids=clean_room_char_ids,
                            exclude_message_id=trigger_message_id,
                            reply_to=pre_img_reply_to,
                            limit=4,
                        )
                        intent_kwargs: dict[str, Any] = {}
                        if _accepts_kwarg(detect_chat_image_intent, "channel"):
                            intent_kwargs["channel"] = inferred_channel or None
                        if _accepts_kwarg(detect_chat_image_intent, "recent_messages"):
                            intent_kwargs["recent_messages"] = pre_img_recent
                        pre_img_mode, pre_img_reason = detect_chat_image_intent(
                            effective_user_text, **intent_kwargs
                        )
                        check_image = bool(pre_img_mode)

                    # Schedule subdomain candidates (0ms Gate 1 per character)
                    schedule_candidates = await self._detect_schedule_gate1_candidates(
                        specs=deferred_specs,
                        channel=inferred_channel,
                    )
                    attempted_schedule_chars = set(schedule_candidates)

                    # Pure-text wardrobe subdomain candidate (STRICTLY excluded when images/lookback present)
                    check_wardrobe_text = False
                    single_char_wardrobe_items: list[dict[str, Any]] | None = None
                    if self.wardrobe_service is not None and valid_any:
                        has_direct_images = any(
                            isinstance(att, dict)
                            and bool(att.get("upload_id") or att.get("id") or att.get("path") or att.get("url"))
                            for att in user_attachments
                        )
                        try:
                            from app.world.wardrobe_store import (
                                needs_outfit_processing as _needs_outfit_proc,
                                needs_photo_lookback as _needs_photo_lb,
                            )

                            has_lookback = _needs_photo_lb(effective_user_text or "")
                            if not has_direct_images and not has_lookback:
                                all_reply_texts = [
                                    str(o.get("content") or "").strip()
                                    for o in valid_any
                                    if str(o.get("content") or "").strip()
                                ]
                                matched_w, _w_reason = _needs_outfit_proc(
                                    effective_user_text or "",
                                    all_reply_texts,
                                    False,
                                )
                                if matched_w:
                                    check_wardrobe_text = True
                                    if len(clean_room_char_ids) == 1:
                                        single_char_wardrobe_items = (
                                            await self._load_single_char_wardrobe_items_for_decision(
                                                clean_room_char_ids[0]
                                            )
                                        )
                        except Exception as exc:  # noqa: BLE001
                            logger.debug(
                                "Wardrobe text candidate pre-check failed: err_type=%s",
                                type(exc).__name__,
                            )
                    attempted_wardrobe_text = bool(check_wardrobe_text)

                    # Memory curation subdomain candidate (0ms router OR non-trivial user text for recall)
                    non_followup_specs = [s for s in deferred_specs if not s.get("is_followup")]
                    is_code_or_error = bool(
                        effective_user_text.strip()
                        and classify_emotion_target(effective_user_text).category == "code_or_error"
                    )
                    any_router_curate = any(
                        bool((s.get("manifest") or {}).get("should_curate", False))
                        for s in non_followup_specs
                    )
                    check_curation = bool(
                        self.memory_summarizer is not None
                        and non_followup_specs
                        and effective_user_text.strip()
                        and (any_router_curate or (not is_code_or_error and len(effective_user_text.strip()) >= 4))
                    )

                    # Emotion attribution subdomain candidates (NEVER active on code_or_error)
                    emotion_candidates: list[str] = []
                    if (
                        self.state_service is not None
                        and effective_user_text.strip()
                        and not is_code_or_error
                    ):
                        emotion_candidates = _dedupe_str_ids(
                            [
                                str(s["char_id"])
                                for s in deferred_specs
                                if str(s.get("user_text") or "").strip()
                            ]
                        )

                    bundle_reply_outcomes = valid_image_outcomes if valid_image_outcomes else valid_any
                    reply_items_for_bundle = [
                        {
                            "character_id": str(o["character_id"]),
                            "character_name": str(o.get("character_name") or ""),
                            "content": clean_reply_for_schedule(str(o.get("content") or ""))
                            or str(o.get("content") or ""),
                        }
                        for o in bundle_reply_outcomes
                        if o.get("character_id") and str(o.get("content") or "").strip()
                    ]
                    char_names = await self._load_character_names(
                        _dedupe_str_ids(
                            [
                                *clean_room_char_ids,
                                *schedule_candidates,
                                *emotion_candidates,
                                *(r["character_id"] for r in reply_items_for_bundle),
                            ]
                        )
                    )

                    if (
                        schedule_candidates
                        or check_wardrobe_text
                        or (check_image and image_enabled)
                        or check_curation
                        or emotion_candidates
                    ):
                        bundle_decision_attempted = True

                    pending_promise_char_ids_for_bundle: list[str] = []
                    if schedule_candidates:
                        try:
                            from app.world.promise_service import list_pending_user_promises

                            pending_rows = await list_pending_user_promises(self.db)
                            pending_set = {
                                str(p.get("character_id") or "").strip()
                                for p in pending_rows
                                if isinstance(p, dict) and p.get("character_id")
                            }
                            pending_promise_char_ids_for_bundle = [
                                cid for cid in schedule_candidates if cid in pending_set
                            ]
                        except Exception as exc:  # noqa: BLE001
                            logger.debug(
                                "Skipped loading pending_promise_char_ids for decision bundle: err_type=%s",
                                type(exc).__name__,
                            )

                    bundle_call_kwargs: dict[str, Any] = {
                        "db": self.db,
                        "room_key": room_key,
                        "channel": inferred_channel,
                        "user_text": effective_user_text,
                        "reply_items": reply_items_for_bundle,
                        "recent_messages": pre_img_recent,
                        "target_char_ids": clean_room_char_ids,
                        "char_names": char_names,
                        "schedule_candidate_char_ids": schedule_candidates,
                        "check_wardrobe_text": check_wardrobe_text,
                        "single_char_wardrobe_items": single_char_wardrobe_items,
                        "check_image": check_image,
                        "image_enabled": image_enabled,
                        "check_curation": check_curation,
                        "emotion_candidate_char_ids": emotion_candidates,
                        "trigger_message_id": trigger_message_id,
                        "expected_epochs": expected_epochs,
                    }
                    if pending_promise_char_ids_for_bundle and _accepts_kwarg(
                        evaluate_post_turn_decisions,
                        "pending_promise_char_ids",
                    ):
                        bundle_call_kwargs["pending_promise_char_ids"] = pending_promise_char_ids_for_bundle
                    bundle = await evaluate_post_turn_decisions(
                        self.decision_client,
                        **bundle_call_kwargs,
                    )
                    if (
                        bundle is not None
                        and bundle.wardrobe is not None
                        and pre_decision_outfit_snapshots
                    ):
                        if isinstance(bundle.wardrobe, dict):
                            bundle.wardrobe["outfit_snapshots"] = dict(pre_decision_outfit_snapshots)
                        elif hasattr(bundle.wardrobe, "outfit_snapshots"):
                            bundle.wardrobe.outfit_snapshots = dict(pre_decision_outfit_snapshots)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Post-turn room decision pre-evaluation failed (room_key=%s trigger_msg=%s err_type=%s); "
                    "continuing with native post-turn hooks",
                    room_key,
                    trigger_message_id,
                    type(exc).__name__,
                )
                bundle = None

            # Abort entire fan-out immediately if decision gateway explicitly detected recall or stale epoch.
            if bundle is not None and (
                bundle.aborted_stale or bundle.status == POST_TURN_STATUS_STALE_OR_RECALLED
            ):
                logger.info(
                    "Post-turn room bundle fan-out aborted: decision bundle marked stale/recalled "
                    "(room_key=%s trigger_msg=%s status=%s)",
                    room_key,
                    trigger_message_id,
                    bundle.status,
                )
                return
            if bundle is not None and bundle.status != POST_TURN_STATUS_OK:
                bundle = None

            # Recall & input_epoch fences before fan-out: if trigger user message was recalled OR any
            # responding character's input_epoch advanced (e.g. newer message / regenerate), abort ALL
            # post-turn hooks (including mood/curate/schedule/wardrobe/image) even when decision_client
            # is unconfigured or timed out.
            if trigger_message_id is not None:
                try:
                    trig_row = await self.db.fetchone(
                        "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                        (int(trigger_message_id),),
                    )
                    if trig_row is None or trig_row["recalled_at"] is not None:
                        logger.info(
                            "Post-turn room bundle fan-out aborted: trigger_message_id=%s recalled/missing (room_key=%s)",
                            trigger_message_id,
                            room_key,
                        )
                        return
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Post-turn room bundle recall fence check failed "
                        "(room_key=%s trigger_msg=%s err_type=%s)",
                        room_key,
                        trigger_message_id,
                        type(exc).__name__,
                    )

            if expected_epochs:
                try:
                    ep_char_ids = list(expected_epochs.keys())
                    ep_placeholders = ",".join("?" for _ in ep_char_ids)
                    ep_rows = await self.db.fetchall(
                        f"SELECT character_id, input_epoch FROM character_states WHERE character_id IN ({ep_placeholders})",
                        ep_char_ids,
                    )
                    current_epochs = {str(r["character_id"]): int(r["input_epoch"]) for r in ep_rows}
                    for cid, exp_ep in expected_epochs.items():
                        cur_ep = current_epochs.get(cid, 0)
                        if cur_ep != exp_ep:
                            logger.info(
                                "Post-turn room bundle fan-out aborted: stale input_epoch "
                                "(room_key=%s trigger_msg=%s char=%s expected=%d current=%d)",
                                room_key,
                                trigger_message_id,
                                cid,
                                exp_ep,
                                cur_ep,
                            )
                            return
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Post-turn room bundle input_epoch fence check failed "
                        "(room_key=%s trigger_msg=%s err_type=%s)",
                        room_key,
                        trigger_message_id,
                        type(exc).__name__,
                    )

            spawned: list[asyncio.Task[Any]] = []
            for spec in deferred_specs:
                cid = str(spec["char_id"])
                sched_verdict = bundle.schedule_by_char.get(cid) if bundle is not None else None
                emo_verdict = bundle.emotion_by_char.get(cid) if bundle is not None else None
                cur_verdict = bundle.curation if bundle is not None else None
                allow_sched_standalone = not (
                    bundle is None and (bundle_decision_attempted or cid in attempted_schedule_chars)
                )
                t = self._schedule_post_turn(
                    **spec,
                    pre_schedule_decision=sched_verdict,
                    pre_emotion=emo_verdict,
                    pre_curation=cur_verdict,
                    allow_standalone_decision=allow_sched_standalone,
                    include_immediate_hooks=False,
                    include_decision_hooks=True,
                )
                if isinstance(t, asyncio.Task):
                    spawned.append(t)

            allow_wardrobe_standalone = not (
                bundle is None and (bundle_decision_attempted or attempted_wardrobe_text)
            )
            wt = self._schedule_room_wardrobe_turn(
                room_key=room_key,
                room_char_ids=clean_room_char_ids,
                outcomes=outcomes,
                followup_outcomes=followup_outcomes,
                pre_decision=bundle.wardrobe if bundle is not None else None,
                pre_turn_outfit_snapshots=pre_decision_outfit_snapshots or None,
                allow_standalone_decision=allow_wardrobe_standalone,
            )
            if isinstance(wt, asyncio.Task):
                spawned.append(wt)

            if allow_auto_image:
                if pre_checked_img_enabled and not image_enabled:
                    logger.info(
                        "Auto chat image skipped: room_key=%s channel=%s mode=%s reason=%s "
                        "user_text_preview=%r trigger_msg=%s",
                        room_key,
                        inferred_channel or None,
                        None,
                        "image_gen_disabled",
                        _preview_text(effective_user_text),
                        trigger_message_id,
                    )
                else:
                    if pre_img_reply_to is not None:
                        pre_img_reply_to, _ = await self._sanitize_reply_to_for_active_world(
                            pre_img_reply_to,
                            room_key=room_key,
                            visible_char_ids=clean_room_char_ids,
                            context_label="post_turn_bundle_image_handoff",
                        )
                    it = self._schedule_room_image_turn(
                        room_key=room_key,
                        room_char_ids=clean_room_char_ids,
                        outcomes=outcomes,
                        followup_outcomes=followup_outcomes,
                        user_text_override=user_text_override,
                        channel=inferred_channel or None,
                        reply_to=pre_img_reply_to,
                        pre_decision=bundle.image if bundle is not None else None,
                        pre_checked_enabled=pre_checked_img_enabled and image_enabled,
                        pre_detected_mode=pre_img_mode,
                        pre_detected_reason=pre_img_reason,
                        pre_recent_messages=pre_img_recent,
                        pre_reply_to=pre_img_reply_to,
                    )
                    if isinstance(it, asyncio.Task):
                        spawned.append(it)

            if spawned:
                await asyncio.gather(*spawned, return_exceptions=True)

        task = asyncio.create_task(_bundle_runner())
        self._post_turn_tasks.add(task)
        task.add_done_callback(self._on_post_turn_task_done)
        return task

    # ------------------------------------------------------------------
    # Room locks, phone turn registry & same-room guard
    # ------------------------------------------------------------------

    def _get_room_lock(self, room_key: str) -> asyncio.Lock:
        if self.air_coordinator is not None:
            get_lock = getattr(self.air_coordinator, "get_room_lock", None)
            if callable(get_lock):
                return get_lock(room_key)
        lock = self._room_locks.get(room_key)
        if lock is None:
            lock = asyncio.Lock()
            self._room_locks[room_key] = lock
        return lock

    def _get_room_regenerate_admission_lock(self, room_key: str) -> asyncio.Lock:
        lock = self._room_regenerate_admission_locks.get(room_key)
        if lock is None:
            lock = asyncio.Lock()
            self._room_regenerate_admission_locks[room_key] = lock
        return lock

    def _cancel_room_turn(
        self,
        room_key: str,
        *,
        reason: str = "interrupted_by_new_message",
    ) -> _ActiveTurn | None:
        """Immediately signal any in-flight turn in `room_key` (in_person or phone) to abort."""
        prev = self._room_turns.get(room_key)
        if prev is not None:
            if prev.run is not None and prev.run.cancel_reason is None:
                prev.run.cancel_reason = reason
            prev.cancel_event.set()
            logger.info(
                "air_interrupted room_key=%s stage=cancel_room_turn prev_turn_id=%d prev_run_id=%s reason=%s",
                room_key,
                prev.turn_id,
                prev.run.run_id if prev.run is not None else None,
                reason,
            )
        return prev

    def _cancel_room_sleep_decisions(self, room_key: str) -> int:
        """Signal any in-flight remote sleep-wake decisions for `room_key` to yield to a newer user message."""
        events = list(self._room_sleep_decision_cancels.get(room_key, ()))
        cancelled = 0
        for ev in events:
            if not ev.is_set():
                ev.set()
                cancelled += 1
        return cancelled

    def _register_room_turn(
        self,
        room_key: str,
        run: _RoomGenerationRun,
        *,
        cancel_reason: str = "interrupted_by_new_message",
        ingress_seq: int | None = None,
    ) -> tuple[_ActiveTurn | None, _ActiveTurn]:
        """Register a new room-level turn (covering both `in_person` and `phone`) and interrupt any prior turn."""
        if ingress_seq is not None:
            latest_registered = self._room_turn_ingress_seq.get(room_key, 0)
            if ingress_seq < latest_registered:
                logger.warning(
                    "Refusing to preempt newer room turn with stale ingress_seq: "
                    "room_key=%s ingress_seq=%d latest_registered=%d run_id=%s",
                    room_key,
                    ingress_seq,
                    latest_registered,
                    run.run_id,
                )
                run.superseded = True
                run.cancel_reason = cancel_reason
                run.cancel_event.set()
                stale_turn = _ActiveTurn(
                    turn_id=self._room_turn_counter.get(room_key, 0),
                    cancel_event=run.cancel_event,
                    run=run,
                )
                return None, stale_turn
            self._room_turn_ingress_seq[room_key] = ingress_seq

        prev = self._cancel_room_turn(room_key, reason=cancel_reason)
        next_id = self._room_turn_counter.get(room_key, 0) + 1
        self._room_turn_counter[room_key] = next_id
        current = _ActiveTurn(
            turn_id=next_id,
            cancel_event=run.cancel_event,
            run=run,
        )
        self._room_turns[room_key] = current
        return prev, current

    def _finish_room_turn(self, room_key: str, turn: _ActiveTurn) -> None:
        if self._room_turns.get(room_key) is turn:
            del self._room_turns[room_key]
        turn.done_event.set()

    # Backwards-compatible aliases for legacy callers/tests.
    _cancel_phone_turn = _cancel_room_turn
    _register_phone_turn = _register_room_turn
    _finish_phone_turn = _finish_room_turn

    async def _collect_pending_user_turn_text(
        self,
        room_key: str,
        fallback: str,
        *,
        max_seq: int | None = None,
        visible_char_ids: list[str] | None = None,
    ) -> str:
        """Collect contiguous trailing active-world user messages in `room_key` visible to target character(s)."""
        if max_seq is not None:
            rows = await self.db.fetchall(
                """
                SELECT id, seq, channel, room_id, room_key, sender_type,
                       content, visible_char_ids_json, metadata_json
                FROM timeline_messages
                WHERE room_key = ? AND recalled_at IS NULL AND seq <= ?
                ORDER BY seq DESC
                LIMIT 10
                """,
                (room_key, int(max_seq)),
            )
        else:
            rows = await self.db.fetchall(
                """
                SELECT id, seq, channel, room_id, room_key, sender_type,
                       content, visible_char_ids_json, metadata_json
                FROM timeline_messages
                WHERE room_key = ? AND recalled_at IS NULL
                ORDER BY seq DESC
                LIMIT 10
                """,
                (room_key,),
            )
        if not rows:
            return fallback

        active_world_id, active_world_created_at = await resolve_active_world_context(self.db)
        room_world_map, scene_world_map = await self._resolve_row_world_maps(
            rows,
            active_world_id=active_world_id,
        )
        required_vis = _dedupe_str_ids(list(visible_char_ids)) if visible_char_ids else []
        parts: list[str] = []
        for row in rows:
            if row["sender_type"] != "user":
                break
            ok_world, world_reason = self._row_matches_active_world(
                row,
                active_world_id=active_world_id,
                active_world_created_at=active_world_created_at,
                room_world_map=room_world_map,
                scene_world_map=scene_world_map,
            )
            if not ok_world:
                logger.info(
                    "Stopped pending user turn merge at cross-world/orphan boundary: "
                    "room_key=%s msg_id=%s seq=%s active_world_id=%s reason=%s",
                    room_key,
                    row["id"],
                    row["seq"],
                    active_world_id,
                    world_reason,
                )
                break
            if required_vis:
                row_vis = set(_parse_str_list_json(row["visible_char_ids_json"]))
                if not all(cid in row_vis for cid in required_vis):
                    logger.debug(
                        "Stopped pending user turn merge at seq=%s in room_key=%s due to visibility boundary "
                        "(required=%s actual=%s)",
                        row["seq"],
                        room_key,
                        required_vis,
                        sorted(row_vis),
                    )
                    break
            text = str(row["content"] or "")
            if text:
                parts.append(text)
        if not parts:
            return fallback
        parts.reverse()
        return "\n".join(parts)

    async def _load_character_names(self, char_ids: list[str]) -> dict[str, str]:
        clean = _dedupe_str_ids(list(char_ids))
        if not clean:
            return {}
        placeholders = ",".join("?" for _ in clean)
        rows = await self.db.fetchall(
            f"SELECT id, name FROM characters WHERE id IN ({placeholders})",
            clean,
        )
        return {str(r["id"]): str(r["name"] or "") for r in rows}

    async def _record_deferred_phone_message(
        self,
        character_id: str,
        room_key: str,
        msg_seq: int,
    ) -> None:
        """Record deferred phone message for wakeup catchup (defensive against minimal mock RestGate)."""
        if self.rest_gate is None or not room_key.startswith("phone:"):
            return
        record_fn = getattr(self.rest_gate, "record_deferred_phone_message", None)
        if not callable(record_fn):
            return
        try:
            res = record_fn(character_id, room_key, int(msg_seq))
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.warning(
                "rest_gate.record_deferred_phone_message failed (char=%s room_key=%s seq=%s err_type=%s)",
                character_id,
                room_key,
                msg_seq,
                type(exc).__name__,
            )

    async def _clear_wakeup_pending(
        self,
        character_id: str,
        room_key: str,
        *,
        up_to_seq: int | None = None,
    ) -> None:
        """Clear wakeup pending marker & advance per-channel phone_read cursor defensively."""
        if self.rest_gate is None or not room_key.startswith("phone:"):
            return
        clear_fn = getattr(self.rest_gate, "clear_wakeup_pending", None)
        if not callable(clear_fn):
            return
        try:
            if _accepts_kwarg(clear_fn, "up_to_seq"):
                res = clear_fn(character_id, room_key, up_to_seq=up_to_seq)
            else:
                res = clear_fn(character_id, room_key)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.warning(
                "rest_gate.clear_wakeup_pending failed (char=%s room_key=%s up_to_seq=%s err_type=%s)",
                character_id,
                room_key,
                up_to_seq,
                type(exc).__name__,
            )

    async def _record_manual_wake_timestamps(
        self,
        char_ids: list[str],
        *,
        now_iso: str,
        source: str = "in_person_wake",
    ) -> None:
        """Persist recent in-person manual/keyword wake timestamps in system_config (anti-60s re-sleep)."""
        clean = _dedupe_str_ids(list(char_ids))
        if not clean:
            return
        try:
            await record_manual_wake_hold(
                self.db,
                clean,
                source=source,
                now_iso=now_iso,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed recording manual wake hold timestamps for char_ids=%s err_type=%s",
                clean,
                type(exc).__name__,
            )

    async def _wake_in_person_characters(
        self,
        char_ids: list[str],
        *,
        room_id: str | None = None,
        source: str = "in_person_wake",
        now_iso: str | None = None,
    ) -> list[str]:
        """Transition sleeping character(s) to awake on explicit in-person wake or emergency."""
        clean = _dedupe_str_ids(list(char_ids))
        if not clean:
            return []
        set_sleep_fn = (
            getattr(self.rest_gate, "set_sleep_state", None)
            if self.rest_gate is not None
            else None
        )
        now = now_iso or utc_now_iso()
        char_names = await self._load_character_names(clean)
        for cid in clean:
            updated = False
            if callable(set_sleep_fn):
                try:
                    res = set_sleep_fn(cid, "awake")
                    if inspect.isawaitable(res):
                        await res
                    updated = True
                except Exception as exc:
                    logger.warning(
                        "rest_gate.set_sleep_state failed while waking char=%s in_person err_type=%s; falling back to DB update",
                        cid,
                        type(exc).__name__,
                    )
            if not updated:
                await self.db.execute_write(
                    """
                    UPDATE character_states
                    SET sleep_state = 'awake', updated_at = ?
                    WHERE character_id = ?
                    """,
                    (now, cid),
                )
        await self._record_manual_wake_timestamps(clean, now_iso=now, source=source)
        for cid in clean:
            payload: dict[str, Any] = {
                "character_id": cid,
                "character_name": char_names.get(cid, ""),
                "sleep_state": "awake",
                "unread_count": 0,
                "unread_rooms": [],
                "unread_messages": [],
                "catching_up": False,
                "source": source,
            }
            if room_id:
                payload["room_id"] = room_id
            await self._broadcast_ws("character.woke_up", payload)
        return clean

    async def resolve_in_person_room_char_ids(
        self,
        *,
        room_id: str | None,
        room_key: str,
        requested_char_ids: list[str],
    ) -> list[str]:
        """Validate in-person target character IDs against authoritative characters & character_states."""
        effective_room_id = room_id.strip() if isinstance(room_id, str) else ""
        if not effective_room_id and room_key.startswith("room:"):
            effective_room_id = room_key[len("room:") :].strip()

        clean_requested = _dedupe_str_ids(list(requested_char_ids))
        get_transit = (
            getattr(self.transit_service, "get_transit", None)
            if self.transit_service is not None
            else None
        )

        if not clean_requested:
            if not effective_room_id:
                return []
            room_rows = await self.db.fetchall(
                """
                SELECT c.id
                FROM characters c
                JOIN character_states cs ON cs.character_id = c.id
                WHERE c.enabled = 1 AND cs.room_id = ?
                ORDER BY c.sort_order ASC, c.id ASC
                """,
                (effective_room_id,),
            )
            discovered: list[str] = []
            for row in room_rows:
                cid = str(row["id"])
                if callable(get_transit):
                    active_transit = get_transit(cid)
                    if _is_transit_physically_departed(active_transit, effective_room_id):
                        continue
                discovered.append(cid)
            if discovered:
                logger.info(
                    "Resolved %d in-person room participant(s) from DB for room_id=%s (client sent empty list): %s",
                    len(discovered),
                    effective_room_id,
                    discovered,
                )
            return discovered

        placeholders = ",".join("?" for _ in clean_requested)
        rows = await self.db.fetchall(
            f"""
            SELECT c.id, c.enabled, cs.room_id
            FROM characters c
            LEFT JOIN character_states cs ON cs.character_id = c.id
            WHERE c.id IN ({placeholders})
            """,
            clean_requested,
        )
        row_by_id = {str(r["id"]): r for r in rows}

        verified: list[str] = []
        for cid in clean_requested:
            row = row_by_id.get(cid)
            if row is None:
                logger.info(
                    "Excluded unknown character=%s from in_person room_key=%s",
                    cid,
                    room_key,
                )
                continue
            if not bool(row["enabled"]):
                logger.info(
                    "Excluded disabled character=%s from in_person room_key=%s",
                    cid,
                    room_key,
                )
                continue
            db_room_id = str(row["room_id"] or "").strip()
            if effective_room_id and db_room_id and db_room_id != effective_room_id:
                logger.info(
                    "Excluded character=%s not present in in_person room_id=%s (actual room_id=%s)",
                    cid,
                    effective_room_id,
                    db_room_id,
                )
                continue
            verified.append(cid)
        return verified

    async def _evaluate_in_person_sleep_decision(
        self,
        *,
        room_key: str,
        content: str,
        awake_infos: list[dict[str, Any]],
        asleep_infos: list[dict[str, Any]],
        timeout_s: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[str, list[str]] | None:
        """Semantically disambiguate ambiguous in-person sleeping-room messages via decision_default.

        Returns ``(action, target_wake_ids)`` where ``action`` is one of
        ``"quiet_care_keep_asleep" | "wake_named_or_all" | "emergency_wake_all"``
        (or ``_SLEEP_DECISION_CANCELLED`` when cancelled by a newer concurrent user message),
        or ``None`` when unconfigured, timed out, or errored (falling back to 0ms regex).
        """
        if not asleep_infos or not (content or "").strip():
            return None
        if cancel_event is not None and cancel_event.is_set():
            logger.info(
                "In-person sleep wake decision skipped before dispatch: superseded by newer message (room_key=%s)",
                room_key,
            )
            return _SLEEP_DECISION_CANCELLED, []
        if not await has_active_decision_route_safe(self.decision_client, "decision_default"):
            return None
        if cancel_event is not None and cancel_event.is_set():
            logger.info(
                "In-person sleep wake decision skipped after route check: superseded by newer message (room_key=%s)",
                room_key,
            )
            return _SLEEP_DECISION_CANCELLED, []

        awake_names = [info["name"] or info["id"] for info in awake_infos]
        asleep_lines = [
            f"- 熟睡角色 c{idx}: {info['name'] or info['id']}"
            + (f"（别名：{'、'.join(info['aliases'])}）" if info.get("aliases") else "")
            for idx, info in enumerate(asleep_infos)
        ]
        state_lines = [
            f"【场景】当面房间（{room_key}）存在正在熟睡的角色。",
            f"【清醒在场角色】{'、'.join(awake_names) if awake_names else '无（全员熟睡）'}",
            "【熟睡中角色】",
            *asleep_lines,
            f"【本轮用户发言/动作】{(content or '').strip()[:500]}",
        ]
        state_text = "\n".join(state_lines)

        questions: dict[str, DecisionQuestion] = {
            "sleep_wake_action": DecisionQuestion(
                type="choice",
                instructions=(
                    "判断用户在有熟睡角色的房间里发出的这句话/动作，真实意图是保持熟睡不吵醒、主动叫醒，还是紧急状况必须叫醒所有人？\n"
                    "- 轻声道晚安/好好睡/悄悄看望/盖被子/自言自语/只和清醒同伴聊天 → quiet_care_keep_asleep（即使叫了熟睡者名字道晚安，如「苏晴，晚安，好好睡吧」，也应保持熟睡！）\n"
                    "- 调侃赖床/催起床/呼唤叫醒/肢体弄醒（如「太阳晒屁股啦小懒虫」「起来吃早饭啦」「轻拍她叫醒」） → wake_named_or_all\n"
                    "- 真实突发危机/受伤/急病/求助 → emergency_wake_all"
                ),
                criteria={
                    "quiet_care_keep_asleep": "轻声道晚安、悄悄看望、盖被子、或只与清醒同伴交谈，无意吵醒熟睡角色",
                    "wake_named_or_all": "主动呼唤、叫醒、催起床、调侃赖床或肢体弄醒指定或全部熟睡角色",
                    "emergency_wake_all": "真实紧急状况或突发危险，必须立刻唤醒房间内所有熟睡角色",
                },
            )
        }
        if len(asleep_infos) >= 2:
            for idx, info in enumerate(asleep_infos):
                cname = info["name"] or info["id"]
                questions[f"wake_c{idx}"] = DecisionQuestion(
                    type="noul",
                    instructions=(
                        f"如果用户意在叫醒熟睡角色，是否意在叫醒「{cname}」？"
                        "（仅针对点名或面向该角色时给高分；若同时叫醒全部熟睡者则均给高分；若不吵醒该角色则给低分）"
                    ),
                )

        eff_timeout = max(
            0.2,
            float(_IN_PERSON_SLEEP_DECISION_TIMEOUT_S if timeout_s is None else timeout_s),
        )
        decide_fn = self.decision_client.decide
        sig = inspect.signature(decide_fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        candidate_kwargs: dict[str, Any] = {
            "purpose": "decision_default",
            "state": state_text,
            "questions": questions,
            "timeout_s": eff_timeout,
            "manifest": {
                "component": "in_person_sleep_isolation",
                "task": "in_person_sleep_wake",
                "room_key": room_key,
                "asleep_count": len(asleep_infos),
                "awake_count": len(awake_infos),
            },
            "character_id": asleep_infos[0]["id"] if len(asleep_infos) == 1 else None,
            "task": "in_person_sleep_wake",
        }
        if cancel_event is not None:
            candidate_kwargs["cancel_event"] = cancel_event
        call_kwargs = (
            candidate_kwargs
            if has_var_kw
            else {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        )
        outer_timeout = eff_timeout + min(0.15, eff_timeout * 0.25)

        decide_task: asyncio.Task[Any] | None = None
        cancel_task: asyncio.Task[Any] | None = None
        try:
            if cancel_event is not None and cancel_event.is_set():
                logger.info(
                    "In-person sleep wake decision cancelled before request (room_key=%s)",
                    room_key,
                )
                return _SLEEP_DECISION_CANCELLED, []
            decide_task = asyncio.create_task(decide_fn(**call_kwargs))
            if cancel_event is not None:
                cancel_task = asyncio.create_task(cancel_event.wait())
                done, _pending = await asyncio.wait(
                    {decide_task, cancel_task},
                    timeout=outer_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    raise asyncio.TimeoutError
                if cancel_task in done and cancel_event.is_set():
                    if not decide_task.done():
                        decide_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await decide_task
                    logger.info(
                        "In-person sleep wake decision cancelled in-flight by newer message (room_key=%s)",
                        room_key,
                    )
                    return _SLEEP_DECISION_CANCELLED, []
                result = decide_task.result()
            else:
                result = await asyncio.wait_for(decide_task, timeout=outer_timeout)
        except asyncio.TimeoutError:
            if decide_task is not None and not decide_task.done():
                decide_task.cancel()
            if decide_task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await decide_task
            logger.warning(
                "In-person sleep wake decision timed out after %.2fs (room_key=%s); falling back to 0ms regex",
                eff_timeout,
                room_key,
            )
            return None
        except asyncio.CancelledError:
            if decide_task is not None and not decide_task.done():
                decide_task.cancel()
            if decide_task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await decide_task
            raise
        except Exception as exc:  # noqa: BLE001
            if cancel_event is not None and cancel_event.is_set():
                logger.info(
                    "In-person sleep wake decision aborted after cancel (%s, room_key=%s)",
                    type(exc).__name__,
                    room_key,
                )
                return _SLEEP_DECISION_CANCELLED, []
            logger.warning(
                "In-person sleep wake decision failed (err_type=%s, room_key=%s); falling back to 0ms regex",
                type(exc).__name__,
                room_key,
            )
            return None
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await cancel_task

        raw_answers = (
            result.get("answers")
            if isinstance(result, dict)
            else getattr(result, "answers", None)
        )
        if not isinstance(raw_answers, dict):
            return None

        action_ans = raw_answers.get("sleep_wake_action")
        raw_action = (
            action_ans.get("choice")
            if isinstance(action_ans, dict)
            else getattr(action_ans, "choice", None)
        )
        action = str(raw_action or "").strip()
        if action not in _VALID_SLEEP_WAKE_ACTIONS:
            logger.warning(
                "In-person sleep wake decision returned invalid action=%r (room_key=%s); falling back to 0ms regex",
                raw_action,
                room_key,
            )
            return None

        asleep_ids = [info["id"] for info in asleep_infos]
        trace_id = (
            result.get("trace_id")
            if isinstance(result, dict)
            else getattr(result, "trace_id", None)
        )

        if action == "quiet_care_keep_asleep":
            logger.info(
                "In-person sleep wake decision: action=quiet_care_keep_asleep room_key=%s asleep=%s trace_id=%s",
                room_key,
                asleep_ids,
                trace_id,
            )
            return action, []

        if action == "emergency_wake_all":
            logger.info(
                "In-person sleep wake decision: action=emergency_wake_all room_key=%s wake=%s trace_id=%s",
                room_key,
                asleep_ids,
                trace_id,
            )
            return action, list(asleep_ids)

        # action == "wake_named_or_all"
        if len(asleep_infos) == 1:
            to_wake = list(asleep_ids)
        else:
            scored: list[tuple[str, float]] = []
            picked: list[str] = []
            for idx, info in enumerate(asleep_infos):
                ans_i = raw_answers.get(f"wake_c{idx}")
                noul_i = (
                    ans_i.get("noul")
                    if isinstance(ans_i, dict)
                    else getattr(ans_i, "noul", None)
                )
                if isinstance(noul_i, (int, float)) and not isinstance(noul_i, bool):
                    val = float(noul_i)
                    scored.append((info["id"], val))
                    if val >= _IN_PERSON_SLEEP_WAKE_CHAR_THRESHOLD:
                        picked.append(info["id"])
            if picked:
                to_wake = picked
            else:
                unique_suffixes = _build_unique_short_suffixes(asleep_infos + awake_infos)
                named = [
                    info["id"]
                    for info in asleep_infos
                    if _matches_character_mention(content, info, unique_suffixes)
                ]
                if named:
                    to_wake = named
                elif scored:
                    best_cid, best_val = max(scored, key=lambda pair: pair[1])
                    to_wake = [best_cid] if best_val >= 0.40 else list(asleep_ids)
                else:
                    to_wake = list(asleep_ids)

        logger.info(
            "In-person sleep wake decision: action=wake_named_or_all room_key=%s wake=%s trace_id=%s",
            room_key,
            to_wake,
            trace_id,
        )
        return action, to_wake

    async def _evaluate_in_person_sleep_isolation(
        self,
        *,
        room_id: str | None,
        room_key: str,
        present_char_ids: list[str],
        content: str,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        """Enforce same-room sleep isolation for in_person turns.

        Returns `(message_visible_ids, speaker_targets, deferred_notices)`.
        Sleeping characters are excluded from both visibility and speaker selection unless:
        - Room contains ONLY sleeping character(s) and message has wake/emergency intent (wakes them);
        - Room is mixed (awake + asleep) and message is an emergency OR explicitly names + wakes a sleeping char.
        Solo-asleep room without wake intent defers with empty visibility (`message_visible_ids=[]`).
        """
        clean_present = _dedupe_str_ids(list(present_char_ids))
        if not clean_present:
            return [], [], []

        placeholders = ",".join("?" for _ in clean_present)

        async def _load_sleep_snapshot() -> tuple[
            list[str], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
        ]:
            rows = await self.db.fetchall(
                f"""
                SELECT c.id, c.name, c.aliases_json, COALESCE(cs.sleep_state, 'awake') AS sleep_state
                FROM characters c
                LEFT JOIN character_states cs ON cs.character_id = c.id
                WHERE c.id IN ({placeholders})
                """,
                clean_present,
            )
            row_by_id = {str(r["id"]): r for r in rows}
            cur_awake_ids: list[str] = []
            cur_awake_infos: list[dict[str, Any]] = []
            cur_asleep_infos: list[dict[str, Any]] = []
            cur_all_infos: list[dict[str, Any]] = []
            for cid in clean_present:
                row = row_by_id.get(cid)
                if row is None:
                    cur_awake_ids.append(cid)
                    cur_awake_infos.append({"id": cid, "name": "", "aliases": [], "sleep_state": "awake"})
                    continue
                info = {
                    "id": cid,
                    "name": str(row["name"] or "").strip(),
                    "aliases": _parse_str_list_json(row["aliases_json"]),
                    "sleep_state": str(row["sleep_state"] or "awake"),
                }
                cur_all_infos.append(info)
                if info["sleep_state"] == "asleep":
                    cur_asleep_infos.append(info)
                else:
                    cur_awake_ids.append(cid)
                    cur_awake_infos.append(info)
            return cur_awake_ids, cur_awake_infos, cur_asleep_infos, cur_all_infos

        awake_ids, awake_infos, asleep_infos, all_infos = await _load_sleep_snapshot()

        if not asleep_infos:
            return awake_ids, list(awake_ids), []

        asleep_ids = [c["id"] for c in asleep_infos]
        gate_enabled = await is_sleep_gate_enabled(self.db)
        if not gate_enabled:
            await self._wake_in_person_characters(
                asleep_ids,
                room_id=room_id,
                source="sleep_gate_disabled",
            )
            logger.info(
                "In-person sleep gate disabled; woke sleeping character(s)=%s in room_key=%s "
                "(room_id=%s) and allowed all present=%s",
                asleep_ids,
                room_key,
                room_id,
                clean_present,
            )
            return list(clean_present), list(clean_present), []

        def _build_deferred_notices(infos: list[dict[str, Any]]) -> list[dict[str, Any]]:
            notices: list[dict[str, Any]] = []
            for info in infos:
                cname = info["name"]
                notice_text = f"{cname}正在熟睡，没有吵醒她" if cname else _IN_PERSON_ASLEEP_DEFAULT_NOTICE
                notices.append(
                    {
                        "character_id": info["id"],
                        "character_name": cname,
                        "notice": notice_text,
                        "message": notice_text,
                    }
                )
            return notices

        raw_content = (content or "").strip()
        emergency = is_emergency_message(raw_content)
        do_not_wake = bool(raw_content and _IN_PERSON_DO_NOT_WAKE_RE.search(raw_content))
        wake_intent = is_in_person_wake_message(raw_content)
        unique_suffixes = _build_unique_short_suffixes(all_infos)
        mentioned_asleep_ids = [
            info["id"]
            for info in asleep_infos
            if _matches_character_mention(raw_content, info, unique_suffixes)
        ]

        # 0ms deterministic fast paths (NEVER wait for decision model):
        # 1) Strong emergency -> wake all immediately;
        # 2) Strong do-not-wake guard -> skip decision unless a multi-sleeper message has a separate
        #    non-do-not-wake clause addressing another sleeping resident (e.g. "苏晴起来啦，林雪先让她多睡会儿");
        # 3) Empty content (e.g. TV companion / room encounter probe) -> never wake.
        has_competing_wake_clause = False
        if do_not_wake and len(asleep_infos) >= 2 and len(mentioned_asleep_ids) >= 2:
            non_dnw_clauses = [
                cl.strip()
                for cl in re.split(r"[，,。！!？?；;\n]+", raw_content)
                if cl.strip() and not _IN_PERSON_DO_NOT_WAKE_RE.search(cl)
            ]
            dnw_clauses = [
                cl.strip()
                for cl in re.split(r"[，,。！!？?；;\n]+", raw_content)
                if cl.strip() and _IN_PERSON_DO_NOT_WAKE_RE.search(cl)
            ]
            if non_dnw_clauses and dnw_clauses:
                non_dnw_text = " ".join(non_dnw_clauses)
                dnw_text = " ".join(dnw_clauses)
                addressed_outside_dnw = {
                    info["id"]
                    for info in asleep_infos
                    if _matches_character_mention(non_dnw_text, info, unique_suffixes)
                    and not _matches_character_mention(dnw_text, info, unique_suffixes)
                }
                has_competing_wake_clause = bool(addressed_outside_dnw)

        do_not_wake_blocks_all = do_not_wake and not has_competing_wake_clause
        if raw_content and not emergency and not do_not_wake_blocks_all and self.decision_client is not None:
            should_consult_decision = not awake_ids
            if not should_consult_decision:
                # Mixed room: only consult decision when message touches a sleeping resident or sleep/wake cue
                # (keeps 0ms TTFT for ordinary conversation with awake companions).
                should_consult_decision = bool(
                    mentioned_asleep_ids or wake_intent or _MIXED_ROOM_SLEEP_CUE_RE.search(raw_content)
                )

            if should_consult_decision:
                decision_out = await self._evaluate_in_person_sleep_decision(
                    room_key=room_key,
                    content=raw_content,
                    awake_infos=awake_infos,
                    asleep_infos=asleep_infos,
                    cancel_event=cancel_event,
                )
                # Always re-read latest sleep_state from DB after the async decision wait
                # (never apply stale pre-HTTP snapshots if another message/manual wake changed state!).
                awake_ids, awake_infos, asleep_infos, all_infos = await _load_sleep_snapshot()
                asleep_ids = [c["id"] for c in asleep_infos]
                unique_suffixes = _build_unique_short_suffixes(all_infos)
                if not asleep_infos:
                    return awake_ids, list(awake_ids), []

                if decision_out is not None:
                    dec_action, dec_wake_ids = decision_out
                    if dec_action == _SLEEP_DECISION_CANCELLED:
                        # Newer concurrent user message arrived while this ambiguous message was
                        # awaiting remote decision; keep currently-sleeping characters asleep so
                        # we never false-wake via 0ms regex fallback and let the newer turn decide.
                        return list(awake_ids), list(awake_ids), []
                    if dec_action == "quiet_care_keep_asleep":
                        if not awake_ids:
                            return [], [], _build_deferred_notices(asleep_infos)
                        return list(awake_ids), list(awake_ids), []
                    wake_source = (
                        "in_person_emergency"
                        if dec_action == "emergency_wake_all"
                        else "in_person_wake_decision"
                    )
                    asleep_id_set = set(asleep_ids)
                    effective_wake_ids = (
                        list(asleep_ids)
                        if dec_action == "emergency_wake_all"
                        else [cid for cid in dec_wake_ids if cid in asleep_id_set]
                    )
                    if effective_wake_ids:
                        await self._wake_in_person_characters(
                            effective_wake_ids,
                            room_id=room_id,
                            source=wake_source,
                        )
                    active_set = set(awake_ids) | set(effective_wake_ids)
                    final_active = [cid for cid in clean_present if cid in active_set]
                    if not awake_ids:
                        skipped_infos = [info for info in asleep_infos if info["id"] not in active_set]
                        return final_active, list(final_active), _build_deferred_notices(skipped_infos)
                    return final_active, list(final_active), []

        # Case A: Room has ONLY sleeping character(s) (no awake companions)
        if not awake_ids:
            if wake_intent:
                named_asleep = [
                    c["id"]
                    for c in asleep_infos
                    if _matches_character_mention(content, c, unique_suffixes)
                ]
                to_wake = named_asleep if (named_asleep and not emergency and len(asleep_infos) > 1) else asleep_ids
                await self._wake_in_person_characters(
                    to_wake,
                    room_id=room_id,
                    source="in_person_emergency" if emergency else "in_person_wake",
                )
                to_wake_set = set(to_wake)
                skipped_infos = [info for info in asleep_infos if info["id"] not in to_wake_set]
                skipped_asleep = [info["id"] for info in skipped_infos]
                logger.info(
                    "In-person %s woke solo sleeping character(s)=%s in room_key=%s (room_id=%s, remaining_asleep=%s)",
                    "emergency" if emergency else "wake_intent",
                    to_wake,
                    room_key,
                    room_id,
                    skipped_asleep,
                )
                return list(to_wake), list(to_wake), _build_deferred_notices(skipped_infos)

            # Scheme 2A: Direct vocal name call in a pure-asleep room wakes ONLY the called character(s).
            direct_called = _match_direct_sleep_name_calls(content, asleep_infos, unique_suffixes)
            if direct_called:
                await self._wake_in_person_characters(
                    direct_called,
                    room_id=room_id,
                    source="in_person_direct_call",
                )
                called_set = set(direct_called)
                skipped_infos = [info for info in asleep_infos if info["id"] not in called_set]
                skipped_asleep = [info["id"] for info in skipped_infos]
                logger.info(
                    "In-person direct name call woke sleeping character(s)=%s in solo-asleep room_key=%s "
                    "(room_id=%s, remaining_asleep=%s)",
                    direct_called,
                    room_key,
                    room_id,
                    skipped_asleep,
                )
                return list(direct_called), list(direct_called), _build_deferred_notices(skipped_infos)

            deferred_notices = _build_deferred_notices(asleep_infos)
            logger.info(
                "In-person message in solo-asleep room_key=%s (room_id=%s) lacked wake intent; "
                "deferring without visibility for asleep=%s",
                room_key,
                room_id,
                asleep_ids,
            )
            return [], [], deferred_notices

        # Case B: Mixed room (at least one awake character + at least one asleep character)
        woken_ids: list[str] = []
        if emergency:
            woken_ids = list(asleep_ids)
            await self._wake_in_person_characters(
                woken_ids,
                room_id=room_id,
                source="in_person_emergency",
            )
            logger.info(
                "In-person emergency woke sleeping character(s)=%s alongside awake=%s in room_key=%s (room_id=%s)",
                woken_ids,
                awake_ids,
                room_key,
                room_id,
            )
        elif wake_intent:
            named_asleep = [
                c["id"]
                for c in asleep_infos
                if _matches_character_mention(content, c, unique_suffixes)
            ]
            if named_asleep:
                woken_ids = named_asleep
                await self._wake_in_person_characters(
                    woken_ids,
                    room_id=room_id,
                    source="in_person_wake",
                )
                logger.info(
                    "In-person explicit wake intent named & woke sleeping character(s)=%s in mixed room_key=%s (room_id=%s)",
                    woken_ids,
                    room_key,
                    room_id,
                )

        active_set = set(awake_ids) | set(woken_ids)
        excluded_asleep = [cid for cid in asleep_ids if cid not in active_set]
        if excluded_asleep:
            logger.info(
                "In-person sleep isolation excluded sleeping character(s)=%s from mixed room_key=%s "
                "(room_id=%s); visible/speakers=%s",
                excluded_asleep,
                room_key,
                room_id,
                [cid for cid in clean_present if cid in active_set],
            )
        final_active = [cid for cid in clean_present if cid in active_set]
        return final_active, list(final_active), []

    async def assert_phone_allowed(
        self,
        channel: str,
        visible_char_ids: list[str],
    ) -> None:
        """Reject phone messages when target character(s) are all in the user's current room."""
        if channel != "phone":
            return
        if not visible_char_ids:
            return

        user_room_id = await self.db.get_config("user_room_id")
        if not user_room_id:
            return

        placeholders = ",".join("?" for _ in visible_char_ids)
        state_rows = await self.db.fetchall(
            f"""
            SELECT c.id AS character_id, c.enabled, cs.room_id
            FROM characters c
            LEFT JOIN character_states cs ON cs.character_id = c.id
            WHERE c.id IN ({placeholders})
            """,
            visible_char_ids,
        )
        disabled_ids = {str(row["character_id"]) for row in state_rows if not bool(row["enabled"])}
        active_char_ids = [cid for cid in visible_char_ids if cid not in disabled_ids]
        if not active_char_ids:
            return
        room_by_char = {row["character_id"]: row["room_id"] for row in state_rows}
        get_transit = (
            getattr(self.transit_service, "get_transit", None)
            if self.transit_service is not None
            else None
        )

        def _is_stationary_in_user_room(cid: str) -> bool:
            if room_by_char.get(cid) != user_room_id:
                return False
            if callable(get_transit):
                active_transit = get_transit(cid)
                if _is_transit_physically_departed(active_transit, user_room_id):
                    return False
            return True

        all_in_user_room = all(_is_stationary_in_user_room(cid) for cid in active_char_ids)
        if not all_in_user_room:
            return

        room_meta = await self.db.fetchone(
            """
            SELECT r.id AS room_id, r.name AS room_name,
                   tp.id AS place_id, tp.name AS place_name
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE r.id = ?
            """,
            (user_room_id,),
        )
        room_name = room_meta["room_name"] if room_meta else str(user_room_id)
        place_name = room_meta["place_name"] if room_meta else ""
        place_id = room_meta["place_id"] if room_meta else None
        location_str = f"{place_name} · {room_name}" if place_name else room_name

        if len(active_char_ids) == 1:
            msg = f"她就在你身边（{location_str}），请直接面对面聊"
        else:
            msg = f"大家都在同一房间（{location_str}），请直接面对面聊"

        logger.info(
            "Blocked phone message due to same-room guard: user_room_id=%s visible_char_ids=%s",
            user_room_id,
            active_char_ids,
        )
        raise AppError(
            "ERR_CHARACTER_IN_SAME_ROOM",
            msg,
            status_code=409,
            detail={
                "room_id": user_room_id,
                "room_name": room_name,
                "place_id": place_id,
                "place_name": place_name,
                "character_ids": list(active_char_ids),
            },
        )

    async def retain_departing_room_characters(self, room_id: str) -> list[str]:
        """Cancel active user_interaction walks departing ``room_id`` and retain their active slots in-room."""
        clean_room_id = room_id.strip() if isinstance(room_id, str) else ""
        if not clean_room_id or self.transit_service is None:
            return []

        cancel_fn = getattr(self.transit_service, "cancel_departures_from_room", None)
        if not callable(cancel_fn):
            return []

        cancelled = await cancel_fn(
            clean_room_id,
            sources=("user_interaction",),
            reason="in_person_chat_retained",
        )
        retained_ids = _dedupe_str_ids(
            [
                str(evt.get("character_id") or "").strip()
                for evt in (cancelled or ())
                if isinstance(evt, dict)
            ]
        )
        if not retained_ids:
            return []

        retain_slot_fn = (
            getattr(self.schedule_service, "retain_character_in_room_for_active_slot", None)
            if self.schedule_service is not None
            else None
        )
        reverted_slot_ids: list[str] = []
        if callable(retain_slot_fn):
            for cid in retained_ids:
                try:
                    did_retain = await retain_slot_fn(
                        cid,
                        clean_room_id,
                        only_if_source="user_interaction",
                    )
                    if did_retain:
                        reverted_slot_ids.append(cid)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to retain active schedule slot in room_id=%s for char=%s after walk cancel err_type=%s",
                        clean_room_id,
                        cid,
                        type(exc).__name__,
                    )

        logger.info(
            "Retained %d departing character(s) in room_id=%s on in-person chat continuation: "
            "cancelled_walks=%s reverted_slots=%s",
            len(retained_ids),
            clean_room_id,
            retained_ids,
            reverted_slot_ids,
        )
        return retained_ids

    # ------------------------------------------------------------------
    # Public decoupled entrypoints: start_send_turn / start_regenerate
    # + backwards-compatible async-iterator wrappers send_turn / regenerate_message
    # ------------------------------------------------------------------

    async def _validate_phone_enabled_targets(
        self,
        *,
        room_key: str,
        visible_char_ids: list[str],
        action_label: str = "发送消息",
    ) -> list[str]:
        """Enforce enabled status for phone DM (409 ERR_CHARACTER_DISABLED) and phone group (filter / 409)."""
        clean_room_key = str(room_key or "").strip()
        clean_ids = _dedupe_str_ids(list(visible_char_ids))
        query_ids = list(clean_ids)
        dm_char_id: str | None = None
        if clean_room_key.startswith("phone:dm:"):
            dm_char_id = clean_room_key[len("phone:dm:") :].strip() or None
            if dm_char_id and dm_char_id not in query_ids:
                query_ids.append(dm_char_id)

        if not query_ids:
            return clean_ids

        placeholders = ",".join("?" for _ in query_ids)
        rows = await self.db.fetchall(
            f"SELECT id, name, enabled FROM characters WHERE id IN ({placeholders})",
            query_ids,
        )
        row_by_id = {str(r["id"]): r for r in rows}

        if clean_room_key.startswith("phone:dm:"):
            check_order = [dm_char_id] if dm_char_id else []
            check_order.extend(cid for cid in clean_ids if cid != dm_char_id)
            for cid in check_order:
                if not cid:
                    continue
                row = row_by_id.get(cid)
                if row is not None and not bool(row["enabled"]):
                    char_name = str(row["name"] or cid)
                    logger.info(
                        "Blocked phone DM to disabled character: room_key=%s character_id=%s",
                        clean_room_key,
                        cid,
                    )
                    raise AppError(
                        "ERR_CHARACTER_DISABLED",
                        f"「{char_name}」当前已停用封存，请先在角色页重新启用后再{action_label}",
                        status_code=409,
                        detail={"character_id": cid},
                    )
            return clean_ids

        # phone:group (or other multi-character phone channel): filter out disabled characters with INFO log
        enabled_ids: list[str] = []
        disabled_ids: list[str] = []
        for cid in clean_ids:
            row = row_by_id.get(cid)
            if row is not None and not bool(row["enabled"]):
                disabled_ids.append(cid)
                continue
            enabled_ids.append(cid)

        if disabled_ids:
            logger.info(
                "Filtered %d disabled character(s) from phone group turn: room_key=%s excluded=%s remaining=%s",
                len(disabled_ids),
                clean_room_key,
                disabled_ids,
                enabled_ids,
            )

        if not enabled_ids:
            logger.info(
                "Blocked phone group turn (no enabled characters): room_key=%s requested=%s",
                clean_room_key,
                clean_ids,
            )
            raise AppError(
                "ERR_NO_ENABLED_CHARACTER",
                "当前没有启用中的居民，无法发送群聊消息",
                status_code=409,
            )
        return enabled_ids

    async def start_send_turn(
        self,
        *,
        channel: str,
        room_key: str,
        visible_char_ids: list[str],
        content: str = "",
        room_id: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
        extra_dynamic: dict[str, str] | None = None,
        reply_to_message_id: int | None = None,
        allow_same_room_phone: bool = False,
    ) -> tuple[_RoomGenerationRun, asyncio.Queue[dict[str, Any] | None]]:
        """Validate, persist user message, and spawn a decoupled background generation run.

        Disconnecting the caller's SSE consumer will NEVER cancel the background task.
        """
        if channel not in ("in_person", "phone"):
            raise AppError(
                "ERR_INVALID_CHANNEL",
                f"不支持的对话通道：{channel}",
                status_code=400,
                detail={"channel": channel},
            )

        visible_char_ids = _dedupe_str_ids(list(visible_char_ids))
        clean_room_id = room_id.strip() if isinstance(room_id, str) else ""
        if not clean_room_id and channel == "in_person" and room_key.startswith("room:"):
            clean_room_id = room_key[len("room:") :].strip()

        (
            send_world_guarded,
            send_origin_world_id,
            send_origin_world_created_at,
            send_verified_room_id,
        ) = await self._snapshot_room_world_incarnation(
            channel=channel,
            room_key=room_key,
            room_id=clean_room_id or room_id,
        )
        if send_world_guarded:
            send_live_active_wid, send_live_active_wca = await resolve_active_world_context(self.db)
            if (
                not send_origin_world_id
                or not send_live_active_wid
                or send_origin_world_id != send_live_active_wid
                or (
                    send_origin_world_created_at
                    and (send_live_active_wca or "") != send_origin_world_created_at
                )
            ):
                logger.info(
                    "Rejected start_send_turn for missing/stale/switched room world incarnation: "
                    "channel=%s room_key=%s room_id=%s origin=(%s, %s) active=(%s, %s)",
                    channel,
                    room_key,
                    clean_room_id or room_id,
                    send_origin_world_id,
                    send_origin_world_created_at,
                    send_live_active_wid or None,
                    send_live_active_wca,
                )
                raise AppError(
                    "ERR_STALE_WORLD_INCARNATION",
                    "原世界或房间已变更，已放弃写入过期回复",
                    status_code=409,
                    detail={
                        "room_key": room_key,
                        "room_id": clean_room_id or room_id,
                        "expected_world_id": send_origin_world_id,
                        "active_world_id": send_live_active_wid or None,
                    },
                )

        # Lock-free instant cancellation of any pending/running TV auto-comment or room encounter BEFORE room lock.
        if channel == "in_person" and clean_room_id:
            await self._notify_tv_user_activity(channel=channel, room_id=clean_room_id)
            if content != "" or bool(attachments):
                self._cancel_room_encounters(
                    room_key,
                    room_id=clean_room_id,
                    reason="user_room_message",
                )

        # Fallback early arrival & departing-walk retention for direct TurnOrchestrator callers
        # (idempotent if HTTP route already ran them).
        # Phone messages intentionally do NOT cut short or cancel a character's active walk.
        if (
            channel == "in_person"
            and clean_room_id
            and (content != "" or bool(attachments))
        ):
            if self.transit_service is not None:
                arrive_fn = getattr(self.transit_service, "arrive_immediately_for_room", None)
                if callable(arrive_fn):
                    arrived = await arrive_fn(clean_room_id)
                    arrived_ids = _dedupe_str_ids(
                        [
                            str(evt.get("character_id") or "").strip()
                            for evt in (arrived or ())
                            if isinstance(evt, dict)
                        ]
                    )
                    if arrived_ids:
                        logger.info(
                            "Early-arrived %d walking character(s) into room_id=%s in start_send_turn: %s",
                            len(arrived_ids),
                            clean_room_id,
                            arrived_ids,
                        )
                        visible_char_ids = _dedupe_str_ids([*visible_char_ids, *arrived_ids])
            retained_ids = await self.retain_departing_room_characters(clean_room_id)
            if retained_ids:
                visible_char_ids = _dedupe_str_ids([*visible_char_ids, *retained_ids])

        if channel == "in_person" and (content != "" or bool(attachments)):
            visible_char_ids = await self.resolve_in_person_room_char_ids(
                room_id=clean_room_id or room_id,
                room_key=room_key,
                requested_char_ids=visible_char_ids,
            )
        elif channel == "phone":
            visible_char_ids = await self._validate_phone_enabled_targets(
                room_key=room_key,
                visible_char_ids=visible_char_ids,
            )

        if not visible_char_ids:
            raise AppError(
                "ERR_NO_TARGET_CHARACTER",
                "至少需要指定一位对话角色",
                status_code=400,
            )
        if content == "" and not attachments:
            raise AppError(
                "ERR_EMPTY_MESSAGE",
                "消息内容与图片不能同时为空",
                status_code=400,
            )

        if not allow_same_room_phone:
            await self.assert_phone_allowed(channel, visible_char_ids)

        # Lightweight pure in-memory per-room ingress sequence / commit-order fence (NEVER holds
        # SQLite write transactions while awaiting remote HTTP sleep decisions).
        # Guarantees:
        # 1. Concurrent user messages A -> B always persist in strict arrival order (seq(A) < seq(B));
        # 2. Newer message B immediately cancels older A's slow remote sleep decision so 0ms fast paths
        #    (e.g. emergency wake) never stall behind A's HTTP call;
        # 3. Stale message A never registers a room turn that cancels/preempts newer message B.
        my_ingress_seq = self._room_ingress_seq.get(room_key, 0) + 1
        self._room_ingress_seq[room_key] = my_ingress_seq
        prev_ingress_done = self._room_ingress_tail.get(room_key)
        my_ingress_done = asyncio.Event()
        self._room_ingress_tail[room_key] = my_ingress_done
        self._cancel_room_sleep_decisions(room_key)
        sleep_cancel_event = asyncio.Event()
        self._room_sleep_decision_cancels.setdefault(room_key, set()).add(sleep_cancel_event)

        try:
            if prev_ingress_done is not None and not prev_ingress_done.is_set():
                await prev_ingress_done.wait()
            if self._room_ingress_seq.get(room_key, 0) > my_ingress_seq:
                sleep_cancel_event.set()

            # Evaluate rest_gate / in-person sleep isolation BEFORE persisting side effects
            # (never bump input_epoch or reset proactive timers for deferred asleep characters!).
            message_visible_ids = _dedupe_str_ids(list(visible_char_ids))
            speaker_targets = list(message_visible_ids)
            deferred_notices: list[dict[str, Any]] = []
            deferred_phone_char_ids: list[str] = []

            if channel == "phone" and self.rest_gate is not None:
                char_names = await self._load_character_names(message_visible_ids)
                awake_targets: list[str] = []

                # Deduplicate phone emergency decision across all sleeping recipients (including phone:group):
                # at most 1 decision request per message, and 0 calls when all targets are awake or gate disabled.
                phone_emergency_evaluated = False
                phone_emergency_override: bool | None = None
                eval_emerg_fn = getattr(self.rest_gate, "evaluate_phone_emergency_decision", None)
                if callable(eval_emerg_fn) and message_visible_ids and await is_sleep_gate_enabled(self.db):
                    placeholders = ",".join("?" for _ in message_visible_ids)
                    srows = await self.db.fetchall(
                        f"SELECT character_id, sleep_state FROM character_states WHERE character_id IN ({placeholders})",
                        message_visible_ids,
                    )
                    has_asleep_target = any(
                        str(r["sleep_state"] or "awake") == "asleep" for r in srows
                    )
                    if has_asleep_target:
                        if sleep_cancel_event.is_set():
                            phone_emergency_override = False
                            phone_emergency_evaluated = True
                        else:
                            emerg_kwargs: dict[str, Any] = {}
                            if (
                                getattr(self.rest_gate, "decision_client", None) is None
                                and self.decision_client is not None
                                and _accepts_kwarg(eval_emerg_fn, "decision_client")
                            ):
                                emerg_kwargs["decision_client"] = self.decision_client
                            if _accepts_kwarg(eval_emerg_fn, "cancel_event"):
                                emerg_kwargs["cancel_event"] = sleep_cancel_event
                            emerg_task = asyncio.create_task(eval_emerg_fn(content, **emerg_kwargs))
                            emerg_cancel_task = asyncio.create_task(sleep_cancel_event.wait())
                            try:
                                done, _pending = await asyncio.wait(
                                    {emerg_task, emerg_cancel_task},
                                    return_when=asyncio.FIRST_COMPLETED,
                                )
                                if emerg_cancel_task in done and sleep_cancel_event.is_set():
                                    if not emerg_task.done():
                                        emerg_task.cancel()
                                    with contextlib.suppress(asyncio.CancelledError, Exception):
                                        await emerg_task
                                    logger.info(
                                        "Phone sleep emergency decision cancelled in-flight by newer message (room_key=%s)",
                                        room_key,
                                    )
                                    phone_emergency_override = False
                                else:
                                    phone_emergency_override = emerg_task.result()
                            finally:
                                if not emerg_task.done():
                                    emerg_task.cancel()
                                    with contextlib.suppress(asyncio.CancelledError, Exception):
                                        await emerg_task
                                if not emerg_cancel_task.done():
                                    emerg_cancel_task.cancel()
                                    with contextlib.suppress(asyncio.CancelledError, Exception):
                                        await emerg_cancel_task
                            phone_emergency_evaluated = True

                eval_phone_fn = self.rest_gate.evaluate_phone_message
                accepts_override = _accepts_kwarg(eval_phone_fn, "emergency_override")
                accepts_allow_decision = _accepts_kwarg(eval_phone_fn, "allow_decision")
                for cid in message_visible_ids:
                    gate_kwargs: dict[str, Any] = {}
                    if phone_emergency_evaluated:
                        if accepts_override:
                            gate_kwargs["emergency_override"] = phone_emergency_override
                        if accepts_allow_decision:
                            gate_kwargs["allow_decision"] = False
                    gate = await eval_phone_fn(cid, content, **gate_kwargs)
                    if gate.get("action") == "defer_asleep":
                        deferred_phone_char_ids.append(cid)
                        raw_notice = str(gate.get("notice") or DEFAULT_ASLEEP_NOTICE)
                        deferred_notices.append(
                            {
                                "character_id": cid,
                                "character_name": char_names.get(cid, ""),
                                "notice": raw_notice,
                            }
                        )
                    else:
                        if gate.get("action") == "wake_and_reply":
                            await self._broadcast_ws(
                                "character.woke_up",
                                {
                                    "character_id": cid,
                                    "character_name": char_names.get(cid, ""),
                                    "sleep_state": "awake",
                                    "unread_count": 0,
                                    "unread_rooms": [],
                                    "unread_messages": [],
                                    "catching_up": False,
                                    "source": "phone_emergency_wake",
                                },
                            )
                            logger.info(
                                "Broadcast character.woke_up after phone emergency wake: character_id=%s room_key=%s",
                                cid,
                                room_key,
                            )
                        awake_targets.append(cid)
                # Scheme 2A symmetric visibility: in phone:group (and phone:dm), BOTH user messages
                # and awake companion replies keep the full group `message_visible_ids`; only speaker
                # candidates / epoch bumps / proactive hooks are scoped to `awake_targets`!
                speaker_targets = awake_targets
            elif channel == "in_person":
                (
                    message_visible_ids,
                    speaker_targets,
                    deferred_notices,
                ) = await self._evaluate_in_person_sleep_isolation(
                    room_id=clean_room_id or room_id,
                    room_key=room_key,
                    present_char_ids=message_visible_ids,
                    content=content,
                    cancel_event=sleep_cancel_event,
                )

            # Persist user message verbatim (validating same-room reply_to_message_id if given)
            # and bump input_epoch ONLY for awake speaker_targets (never deferred asleep chars).
            user_append_kwargs: dict[str, Any] = {
                "channel": channel,
                "room_key": room_key,
                "room_id": room_id or send_verified_room_id,
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": message_visible_ids,
                "content": content,
                "attachments": attachments or [],
                "reply_to_message_id": reply_to_message_id,
                "bump_epoch_for": speaker_targets,
            }
            if (
                send_world_guarded
                and send_origin_world_id
                and _accepts_kwarg(self.timeline_service.append_message, "expected_world_id")
                and _accepts_kwarg(self.timeline_service.append_message, "expected_world_created_at")
            ):
                user_append_kwargs["expected_world_id"] = send_origin_world_id
                user_append_kwargs["expected_world_created_at"] = send_origin_world_created_at
            user_msg = await self.timeline_service.append_message(**user_append_kwargs)
            if channel == "in_person" and clean_room_id:
                self._notify_encounter_user_room_message(clean_room_id)
                user_tv_tag = await self._resolve_active_tv_tag(
                    channel=channel,
                    room_id=clean_room_id,
                )
                if user_tv_tag is not None:
                    await self._persist_tv_message_tag(int(user_msg["id"]), user_tv_tag)
            user_reply_to: dict[str, Any] | None = user_msg.get("reply_to")

            # Record deferred phone unread cursors AFTER user_msg has an assigned seq.
            for cid in deferred_phone_char_ids:
                await self._record_deferred_phone_message(cid, room_key, int(user_msg["seq"]))

            # M4 proactive hook: ONLY notify awake targets (never reset unanswered breaker / idle timer for asleep chars).
            if speaker_targets:
                await self._notify_proactive_user_message(speaker_targets, content)

            run = _RoomGenerationRun(
                run_id=f"run_{uuid.uuid4().hex[:12]}",
                room_key=room_key,
                channel=channel,
                kind="send",
            )
            queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
            run.subscribers.add(queue)
            queue.put_nowait(
                {
                    "type": "user_saved",
                    "message_id": user_msg["id"],
                    "seq": user_msg["seq"],
                    "reply_to_message_id": user_msg.get("reply_to_message_id"),
                    "reply_to": user_reply_to,
                    "message": user_msg,
                }
            )

            # Always emit defer_asleep notices to SSE (including mixed awake+asleep phone:group turns!).
            for item in deferred_notices:
                defer_evt: dict[str, Any] = {
                    "type": "defer_asleep",
                    "character_id": item["character_id"],
                    "notice": item["notice"],
                    "message_id": user_msg["id"],
                }
                if item.get("character_name"):
                    defer_evt["character_name"] = item["character_name"]
                if item.get("message"):
                    defer_evt["message"] = item["message"]
                queue.put_nowait(defer_evt)

            # If a newer concurrent user message already arrived for this room, yield gracefully
            # without registering a room turn or cancelling/preempting the newer turn.
            latest_ingress_seq = self._room_ingress_seq.get(room_key, 0)
            if latest_ingress_seq > my_ingress_seq:
                if message_visible_ids and speaker_targets:
                    self._room_pending_superseded_merge.add(room_key)
                run.superseded = True
                run.cancel_reason = "interrupted_by_new_message"
                run.cancel_event.set()
                run.finished = True
                logger.info(
                    "Superseded older user turn before dispatch: room_key=%s ingress_seq=%d "
                    "latest_ingress_seq=%d msg_seq=%s",
                    room_key,
                    my_ingress_seq,
                    latest_ingress_seq,
                    user_msg["seq"],
                )
                queue.put_nowait({"type": "superseded", "reason": "interrupted_by_new_message"})
                queue.put_nowait(None)
                run.done_event.set()
                return run, queue

            if not speaker_targets:
                self._phone_debounce_chain_started_at.pop(room_key, None)
                queue.put_nowait({"type": "done", "room_key": room_key})
                run.finished = True
                await self._broadcast_ws(
                    "chat.done",
                    {
                        "run_id": run.run_id,
                        "room_key": room_key,
                        "stopped": False,
                        "superseded": False,
                        "reason": None,
                    },
                )
                queue.put_nowait(None)
                run.done_event.set()
                return run, queue

            phone_debounce_enabled = _parse_bool_config(
                await self.db.get_config("phone_debounce_enabled", True),
                default=True,
            )
            raw_phone_debounce_ms = await self.db.get_config(
                "phone_debounce_ms",
                DEFAULT_PHONE_DEBOUNCE_MS,
            )
            try:
                phone_debounce_ms = (
                    int(raw_phone_debounce_ms)
                    if raw_phone_debounce_ms is not None
                    else DEFAULT_PHONE_DEBOUNCE_MS
                )
            except (TypeError, ValueError):
                phone_debounce_ms = DEFAULT_PHONE_DEBOUNCE_MS
            should_phone_debounce = bool(
                channel == "phone"
                and phone_debounce_enabled
                and not attachments
                and phone_debounce_ms > 0
                and not _is_immediate_phone_closing(content)
            )
            if should_phone_debounce:
                self._phone_debounce_chain_started_at.setdefault(room_key, time.monotonic())

            had_superseded_ingress = room_key in self._room_pending_superseded_merge
            self._room_pending_superseded_merge.discard(room_key)

            self._room_runs.setdefault(room_key, []).append(run)
            # Always register room-level turn for BOTH `in_person` and `phone` so user interjections
            # immediately interrupt in-flight followup judges or remaining relay hops without conflict.
            prev_turn, current_turn = self._register_room_turn(
                room_key,
                run,
                ingress_seq=my_ingress_seq,
            )
        finally:
            cancel_bucket = self._room_sleep_decision_cancels.get(room_key)
            if cancel_bucket is not None:
                cancel_bucket.discard(sleep_cancel_event)
                if not cancel_bucket:
                    self._room_sleep_decision_cancels.pop(room_key, None)
            my_ingress_done.set()
            if self._room_ingress_tail.get(room_key) is my_ingress_done:
                self._room_ingress_tail.pop(room_key, None)

        user_msg_id = int(user_msg["id"])

        async def _bg() -> None:
            try:
                merged_from_superseded = had_superseded_ingress
                if prev_turn is not None:
                    await prev_turn.done_event.wait()
                    merged_from_superseded = merged_from_superseded or bool(
                        prev_turn.run is not None and prev_turn.run.superseded
                    )

                if current_turn.cancel_event.is_set():
                    if run.cancel_reason == "stopped_by_user":
                        self._phone_debounce_chain_started_at.pop(room_key, None)
                        await self._emit_run_event(
                            run,
                            {"type": "stopped", "room_key": room_key, "reason": "stopped_by_user"},
                        )
                        await self._emit_run_event(
                            run,
                            {"type": "done", "room_key": room_key, "stopped": True},
                        )
                    else:
                        superseded_reason = (
                            "debounced_merged"
                            if (channel == "phone" and phone_debounce_enabled)
                            else (run.cancel_reason or "interrupted_by_new_message")
                        )
                        logger.info(
                            "air_interrupted room_key=%s stage=before_dispatch turn_id=%d reason=%s",
                            room_key,
                            current_turn.turn_id,
                            superseded_reason,
                        )
                        await self._emit_run_event(
                            run,
                            {"type": "superseded", "reason": superseded_reason},
                        )
                    return

                # Hold debounce window for ordinary text-only phone messages (complete closings bypass with 0ms),
                # bounded by anti-starvation cap PHONE_DEBOUNCE_MAX_TOTAL_MS per burst chain.
                if should_phone_debounce:
                    chain_started_at = self._phone_debounce_chain_started_at.setdefault(
                        room_key,
                        time.monotonic(),
                    )
                    max_total_ms = max(0, int(PHONE_DEBOUNCE_MAX_TOTAL_MS))
                    elapsed_ms = max(0.0, (time.monotonic() - chain_started_at) * 1000.0)
                    remaining_cap_ms = max(0.0, float(max_total_ms) - elapsed_ms)
                    effective_wait_ms = min(float(phone_debounce_ms), remaining_cap_ms)
                    if effective_wait_ms <= 0.0:
                        logger.info(
                            "Phone debounce anti-starvation cap reached: room_key=%s turn_id=%d "
                            "elapsed_ms=%.0f cap_ms=%d",
                            room_key,
                            current_turn.turn_id,
                            elapsed_ms,
                            max_total_ms,
                        )
                    else:
                        try:
                            await asyncio.wait_for(
                                current_turn.cancel_event.wait(),
                                timeout=effective_wait_ms / 1000.0,
                            )
                            if run.cancel_reason == "stopped_by_user":
                                self._phone_debounce_chain_started_at.pop(room_key, None)
                                await self._emit_run_event(
                                    run,
                                    {"type": "stopped", "room_key": room_key, "reason": "stopped_by_user"},
                                )
                                await self._emit_run_event(
                                    run,
                                    {"type": "done", "room_key": room_key, "stopped": True},
                                )
                            else:
                                logger.info(
                                    "Phone message debounced/merged: room_key=%s turn_id=%d",
                                    room_key,
                                    current_turn.turn_id,
                                )
                                await self._emit_run_event(
                                    run,
                                    {"type": "superseded", "reason": "debounced_merged"},
                                )
                            return
                        except asyncio.TimeoutError:
                            if remaining_cap_ms <= float(phone_debounce_ms):
                                logger.info(
                                    "Phone debounce anti-starvation cap reached after wait: "
                                    "room_key=%s turn_id=%d cap_ms=%d",
                                    room_key,
                                    current_turn.turn_id,
                                    max_total_ms,
                                )

                lock = self._get_room_lock(room_key)
                async with lock:
                    if run.cancel_event.is_set():
                        if run.cancel_reason == "stopped_by_user":
                            self._phone_debounce_chain_started_at.pop(room_key, None)
                            await self._emit_run_event(
                                run,
                                {"type": "stopped", "room_key": room_key, "reason": "stopped_by_user"},
                            )
                            await self._emit_run_event(
                                run,
                                {"type": "done", "room_key": room_key, "stopped": True},
                            )
                        else:
                            logger.info(
                                "air_interrupted room_key=%s stage=after_lock turn_id=%d reason=%s",
                                room_key,
                                current_turn.turn_id,
                                run.cancel_reason or "interrupted_by_new_message",
                            )
                            await self._emit_run_event(
                                run,
                                {"type": "superseded", "reason": "interrupted_by_new_message"},
                            )
                        return

                    # Reply dispatch has started: reset debounce chain timer for this room.
                    self._phone_debounce_chain_started_at.pop(room_key, None)

                    if send_world_guarded and send_origin_world_id:
                        ok_world, stale_reason = await self._verify_active_world_incarnation(
                            expected_world_id=send_origin_world_id,
                            expected_world_created_at=send_origin_world_created_at,
                            channel=channel,
                            room_key=room_key,
                            room_id=room_id or send_verified_room_id,
                            allow_room_key_slug_fallback=False,
                        )
                        if not ok_world:
                            logger.info(
                                "Aborted start_send_turn background run after lock (stale/switched world): "
                                "room_key=%s room_id=%s origin=(%s, %s) reason=%s",
                                room_key,
                                room_id or send_verified_room_id,
                                send_origin_world_id,
                                send_origin_world_created_at,
                                stale_reason,
                            )
                            await self._emit_run_event(
                                run,
                                {"type": "superseded", "reason": "stale_world_incarnation"},
                            )
                            return

                    scene_service = getattr(self, "directed_scene_service", None)
                    if scene_service is not None and content.strip() and not attachments:
                        recognize_kwargs: dict[str, Any] = {
                            "source_character_ids": list(speaker_targets),
                            "source_room_key": room_key,
                            "cancel_event": run.cancel_event,
                        }
                        if _accepts_kwarg(scene_service.recognize, "source_message_id"):
                            recognize_kwargs["source_message_id"] = user_msg_id
                        try:
                            scene_spec = await scene_service.recognize(content, **recognize_kwargs)
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:  # noqa: BLE001
                            logger.info(
                                "Directed scene recognize failed (%s); continuing normal chat in room_key=%s",
                                type(exc).__name__,
                                room_key,
                            )
                            scene_spec = None

                        if run.cancel_event.is_set():
                            if run.cancel_reason == "stopped_by_user":
                                await self._emit_run_event(
                                    run,
                                    {"type": "stopped", "room_key": room_key, "reason": "stopped_by_user"},
                                )
                                await self._emit_run_event(
                                    run,
                                    {"type": "done", "room_key": room_key, "stopped": True},
                                )
                            else:
                                await self._emit_run_event(
                                    run,
                                    {"type": "superseded", "reason": "interrupted_by_new_message"},
                                )
                            return

                        if scene_spec is not None:
                            try:
                                scene = await scene_service.create_scene(
                                    **scene_spec,
                                    source_message_id=user_msg_id,
                                    source_room_key=room_key,
                                    run_async=True,
                                )
                            except AppError as exc:
                                logger.info(
                                    "Directed scene rejected (code=%s); falling back to normal chat in room_key=%s",
                                    exc.code,
                                    room_key,
                                )
                            else:
                                scene_summary = {
                                    k: v
                                    for k, v in scene.items()
                                    if k not in ("messages", "report_message")
                                }
                                await self._emit_run_event(
                                    run,
                                    {
                                        "type": "directed_scene",
                                        "room_key": room_key,
                                        "scene": scene_summary,
                                        "initiator_name": str(scene.get("initiator_name") or ""),
                                        "target_name": str(scene.get("target_name") or ""),
                                        "room_name": str(scene.get("room_name") or ""),
                                    },
                                )
                                await self._emit_run_event(
                                    run,
                                    {
                                        "type": "done",
                                        "room_key": room_key,
                                        "directed_scene_id": scene["scene_id"],
                                    },
                                )
                                return

                    async for event in self._run_character_responses(
                        channel=channel,
                        room_key=room_key,
                        room_id=room_id or send_verified_room_id,
                        visible_char_ids=message_visible_ids,
                        target_char_ids=list(speaker_targets),
                        extra_dynamic=extra_dynamic,
                        cancel_event=run.cancel_event,
                        cancel_reason_getter=lambda: run.cancel_reason,
                        use_air_coordinator=True,
                        user_content=content,
                        reply_to=user_reply_to,
                        trigger_message_id=user_msg_id,
                        merged_from_superseded=merged_from_superseded,
                        allow_immediate_move=(user_msg_id is not None),
                        run_state=run,
                        world_guarded=send_world_guarded,
                        expected_world_id=send_origin_world_id if send_world_guarded else None,
                        expected_world_created_at=send_origin_world_created_at if send_world_guarded else None,
                    ):
                        await self._emit_run_event(run, event)
            except asyncio.CancelledError:
                logger.info(
                    "Background generation task cancelled: room_key=%s run_id=%s reason=%s",
                    room_key,
                    run.run_id,
                    run.cancel_reason,
                )
                run.stopped = True
            except AppError as exc:
                await self._emit_run_event(
                    run,
                    {
                        "type": "error",
                        "code": exc.code,
                        "message": exc.message,
                        "detail": exc.detail,
                    },
                )
            except Exception as exc:
                logger.error(
                    "Unhandled error in background send_turn: room_key=%s run_id=%s err_type=%s",
                    room_key,
                    run.run_id,
                    type(exc).__name__,
                )
                await self._emit_run_event(
                    run,
                    {
                        "type": "error",
                        "code": "ERR_CHAT_TURN_FAILED",
                        "message": f"对话生成失败：{exc}",
                    },
                )
            finally:
                self._finish_room_turn(room_key, current_turn)
                await self._finalize_run(run)

        task = asyncio.create_task(_bg())
        run.task = task
        self._background_runs.add(task)
        task.add_done_callback(self._background_runs.discard)
        return run, queue

    async def send_turn(
        self,
        *,
        channel: str,
        room_key: str,
        visible_char_ids: list[str],
        content: str = "",
        room_id: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
        extra_dynamic: dict[str, str] | None = None,
        reply_to_message_id: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Execute a full chat turn in a decoupled background task and stream SSE event dicts."""
        run, queue = await self.start_send_turn(
            channel=channel,
            room_key=room_key,
            visible_char_ids=visible_char_ids,
            content=content,
            room_id=room_id,
            attachments=attachments,
            extra_dynamic=extra_dynamic,
            reply_to_message_id=reply_to_message_id,
        )
        async for evt in self.iter_run_events(run, queue):
            yield evt

    async def wake_in_person_room(
        self,
        *,
        room_id: str,
        room_key: str | None = None,
        character_ids: list[str] | None = None,
        message_id: int | None = None,
    ) -> dict[str, Any]:
        """Manually wake sleeping character(s) in an in-person room, reveal deferred user message, and stream reply via WS."""
        clean_room_id = str(room_id or "").strip()
        clean_room_key = str(room_key or "").strip()
        if not clean_room_id and clean_room_key.startswith("room:"):
            clean_room_id = clean_room_key[len("room:") :].strip()
        if not clean_room_key and clean_room_id:
            clean_room_key = f"room:{clean_room_id}"

        if not clean_room_id:
            raise AppError(
                "ERR_INVALID_ROOM_ID",
                "room_id 不能为空",
                status_code=400,
            )
        expected_room_key = f"room:{clean_room_id}"
        if not clean_room_key.startswith("room:") or clean_room_key != expected_room_key:
            raise AppError(
                "ERR_INVALID_ROOM_KEY",
                "无效的面对面房间会话标识",
                status_code=400,
                detail={"room_id": clean_room_id, "room_key": clean_room_key},
            )

        rows = await self.db.fetchall(
            """
            SELECT c.id, COALESCE(cs.sleep_state, 'awake') AS sleep_state
            FROM characters c
            JOIN character_states cs ON cs.character_id = c.id
            WHERE c.enabled = 1 AND cs.room_id = ?
            ORDER BY c.sort_order ASC, c.id ASC
            """,
            (clean_room_id,),
        )
        get_transit = (
            getattr(self.transit_service, "get_transit", None)
            if self.transit_service is not None
            else None
        )
        present_ids: list[str] = []
        asleep_present: list[str] = []
        for row in rows:
            cid = str(row["id"] or "").strip()
            if not cid:
                continue
            if callable(get_transit):
                active_transit = get_transit(cid)
                if _is_transit_physically_departed(active_transit, clean_room_id):
                    continue
            present_ids.append(cid)
            if str(row["sleep_state"] or "awake").strip().lower() == "asleep":
                asleep_present.append(cid)

        requested_ids = _dedupe_str_ids(list(character_ids)) if character_ids else []
        if requested_ids:
            req_set = set(requested_ids)
            to_wake = [cid for cid in asleep_present if cid in req_set]
        else:
            to_wake = list(asleep_present)

        if to_wake:
            await self._wake_in_person_characters(
                to_wake,
                room_id=clean_room_id,
                source="manual_wake",
            )
            logger.info(
                "wake_in_person_room woke character(s)=%s in room_id=%s room_key=%s",
                to_wake,
                clean_room_id,
                clean_room_key,
            )
            reveal_targets = list(to_wake)
        else:
            # Bug E race fix: character may have naturally woken up moments before click while
            # deferred visible_char_ids_json='[]' messages remain unseen in this room.
            asleep_set = set(asleep_present)
            awake_present = [cid for cid in present_ids if cid not in asleep_set]
            if requested_ids:
                req_set = set(requested_ids)
                reveal_targets = [cid for cid in awake_present if cid in req_set]
            else:
                reveal_targets = list(awake_present)
            if not reveal_targets:
                logger.info(
                    "wake_in_person_room found no sleeping or awake target character: "
                    "room_id=%s room_key=%s requested=%s present=%s asleep=%s",
                    clean_room_id,
                    clean_room_key,
                    requested_ids,
                    present_ids,
                    asleep_present,
                )
                return {
                    "ok": True,
                    "woken_character_ids": [],
                    "replied": False,
                    "run_id": None,
                    "message_id": None,
                    "revealed_message_ids": [],
                }

        # Collect all recent (<=10 min) active-world deferred empty-visibility user messages in this room (seq ASC).
        active_world_id, active_world_created_at = await resolve_active_world_context(self.db)
        (
            wake_world_guarded,
            wake_origin_world_id,
            wake_origin_world_created_at,
            _wake_verified_rid,
        ) = await self._snapshot_room_world_incarnation(
            channel="in_person",
            room_key=clean_room_key,
            room_id=clean_room_id,
        )
        cutoff_dt = datetime.now(timezone.utc) - timedelta(minutes=10)
        recent_candidates = await self.db.fetchall(
            """
            SELECT id, seq, room_key, room_id, channel, sender_type,
                   content, visible_char_ids_json, reply_to_message_id, metadata_json, recalled_at, created_at
            FROM timeline_messages
            WHERE room_key = ?
              AND sender_type = 'user'
              AND recalled_at IS NULL
            ORDER BY seq DESC
            LIMIT 30
            """,
            (clean_room_key,),
        )
        cand_room_world_map, cand_scene_world_map = await self._resolve_row_world_maps(
            recent_candidates,
            active_world_id=active_world_id,
        )
        recent_in_window: list[Any] = []
        recent_empty_vis_rows: list[Any] = []
        for cand in recent_candidates:
            ok_world, world_reason = self._row_matches_active_world(
                cand,
                active_world_id=active_world_id,
                active_world_created_at=active_world_created_at,
                room_world_map=cand_room_world_map,
                scene_world_map=cand_scene_world_map,
            )
            if not ok_world:
                logger.info(
                    "wake_in_person_room filtered cross-world/orphan message id=%s seq=%s "
                    "(room_key=%s active_world_id=%s reason=%s)",
                    cand["id"],
                    cand["seq"],
                    clean_room_key,
                    active_world_id,
                    world_reason,
                )
                continue
            created_dt = _parse_iso_utc(cand["created_at"])
            if created_dt is None or created_dt < cutoff_dt:
                continue
            recent_in_window.append(cand)
            if not _parse_str_list_json(cand["visible_char_ids_json"]):
                recent_empty_vis_rows.append(cand)
        recent_empty_vis_rows.sort(key=lambda r: int(r["seq"]))

        resolved_msg_row: Any = None
        messages_to_reveal: list[Any] = []
        if message_id is not None:
            cand = await self.db.fetchone(
                """
                SELECT id, seq, room_key, room_id, channel, sender_type,
                       content, visible_char_ids_json, reply_to_message_id, metadata_json, recalled_at, created_at
                FROM timeline_messages
                WHERE id = ?
                """,
                (int(message_id),),
            )
            cand_ok_world = True
            cand_world_reason = ""
            if cand is not None:
                rmap, smap = await self._resolve_row_world_maps(
                    [cand],
                    active_world_id=active_world_id,
                )
                cand_ok_world, cand_world_reason = self._row_matches_active_world(
                    cand,
                    active_world_id=active_world_id,
                    active_world_created_at=active_world_created_at,
                    room_world_map=rmap,
                    scene_world_map=smap,
                )
            if cand is None:
                logger.info(
                    "wake_in_person_room ignored missing message_id=%s for room_key=%s",
                    message_id,
                    clean_room_key,
                )
            elif not cand_ok_world:
                logger.info(
                    "wake_in_person_room rejected cross-world/orphan message_id=%s "
                    "(room_key=%s active_world_id=%s reason=%s)",
                    message_id,
                    clean_room_key,
                    active_world_id,
                    cand_world_reason,
                )
            elif cand["recalled_at"] is not None:
                logger.info(
                    "wake_in_person_room ignored recalled message_id=%s for room_key=%s",
                    message_id,
                    clean_room_key,
                )
            elif str(cand["room_key"] or "") != clean_room_key:
                logger.info(
                    "wake_in_person_room rejected cross-room message_id=%s (msg_room_key=%s != %s)",
                    message_id,
                    cand["room_key"],
                    clean_room_key,
                )
            elif str(cand["sender_type"] or "") != "user":
                logger.info(
                    "wake_in_person_room ignored non-user message_id=%s (sender_type=%s)",
                    message_id,
                    cand["sender_type"],
                )
            elif not to_wake and _parse_str_list_json(cand["visible_char_ids_json"]):
                logger.info(
                    "wake_in_person_room skipped already-visible message_id=%s when no character needed waking "
                    "(room_key=%s)",
                    message_id,
                    clean_room_key,
                )
            else:
                resolved_msg_row = cand
                by_id: dict[int, Any] = {int(r["id"]): r for r in recent_empty_vis_rows}
                by_id[int(cand["id"])] = cand
                messages_to_reveal = sorted(by_id.values(), key=lambda r: int(r["seq"]))
        else:
            if recent_empty_vis_rows:
                messages_to_reveal = list(recent_empty_vis_rows)
                resolved_msg_row = messages_to_reveal[-1]
            elif to_wake:
                for cand in recent_in_window:
                    existing_vis = set(_parse_str_list_json(cand["visible_char_ids_json"]))
                    if any(cid not in existing_vis for cid in to_wake):
                        resolved_msg_row = cand
                        messages_to_reveal = [cand]
                        break

        if resolved_msg_row is None or not messages_to_reveal:
            logger.info(
                "wake_in_person_room finished without triggering reply (no eligible deferred user message): "
                "room_key=%s woken=%s reveal_targets=%s",
                clean_room_key,
                to_wake,
                reveal_targets,
            )
            return {
                "ok": True,
                "woken_character_ids": to_wake,
                "replied": False,
                "run_id": None,
                "message_id": None,
                "revealed_message_ids": [],
            }

        revealed_rows: list[Any] = []
        async with self.db.write_transaction() as conn:
            for row in messages_to_reveal:
                mid = int(row["id"])
                existing_vis_list = _parse_str_list_json(row["visible_char_ids_json"])
                updated_vis_list = _dedupe_str_ids([*existing_vis_list, *reveal_targets])
                updated_vis_json = json.dumps(updated_vis_list, ensure_ascii=False)
                cur = await conn.execute(
                    """
                    UPDATE timeline_messages
                    SET visible_char_ids_json = ?
                    WHERE id = ? AND room_key = ? AND recalled_at IS NULL
                    """,
                    (updated_vis_json, mid, clean_room_key),
                )
                if int(cur.rowcount or 0) > 0:
                    revealed_rows.append(row)

        if not revealed_rows:
            logger.info(
                "wake_in_person_room skipped reply: deferred message(s) disappeared or recalled before visibility patch "
                "(room_key=%s)",
                clean_room_key,
            )
            return {
                "ok": True,
                "woken_character_ids": to_wake,
                "replied": False,
                "run_id": None,
                "message_id": None,
                "revealed_message_ids": [],
            }

        revealed_ids = [int(r["id"]) for r in revealed_rows]
        resolved_msg_id = int(resolved_msg_row["id"])
        if resolved_msg_id not in revealed_ids:
            resolved_msg_row = revealed_rows[-1]
            resolved_msg_id = int(resolved_msg_row["id"])

        logger.info(
            "wake_in_person_room revealed %d deferred user message(s) ids=%s for targets=%s "
            "in room_key=%s (woken=%s)",
            len(revealed_ids),
            revealed_ids,
            reveal_targets,
            clean_room_key,
            to_wake,
        )

        await self.timeline_service.bump_input_epoch(reveal_targets)
        revealed_texts = [
            str(r["content"] or "").strip()
            for r in revealed_rows
            if str(r["content"] or "").strip()
        ]
        user_content = "\n".join(revealed_texts) if revealed_texts else str(resolved_msg_row["content"] or "")
        await self._notify_proactive_user_message(reveal_targets, user_content)

        full_msg = await self.timeline_service.get_message(resolved_msg_id)
        user_reply_to: dict[str, Any] | None = (
            full_msg.get("reply_to") if isinstance(full_msg, dict) else None
        )

        # Keep reply visibility aligned with all currently awake/drowsy characters in the room
        # (including newly woken `to_wake` and already-awake `reveal_targets`, while preserving isolation
        # for any remaining asleep char).
        remaining_asleep = set(asleep_present) - set(to_wake)
        reply_visible_ids = _dedupe_str_ids(
            [cid for cid in present_ids if cid not in remaining_asleep] + list(reveal_targets)
        )

        run = _RoomGenerationRun(
            run_id=f"run_{uuid.uuid4().hex[:12]}",
            room_key=clean_room_key,
            channel="in_person",
            kind="wake_in_person",
        )
        self._room_runs.setdefault(clean_room_key, []).append(run)
        prev_turn, current_turn = self._register_room_turn(clean_room_key, run)

        async def _bg() -> None:
            try:
                if prev_turn is not None:
                    await prev_turn.done_event.wait()

                if current_turn.cancel_event.is_set():
                    if run.cancel_reason == "stopped_by_user":
                        await self._emit_run_event(
                            run,
                            {"type": "stopped", "room_key": clean_room_key, "reason": "stopped_by_user"},
                        )
                        await self._emit_run_event(
                            run,
                            {"type": "done", "room_key": clean_room_key, "stopped": True},
                        )
                    else:
                        await self._emit_run_event(
                            run,
                            {
                                "type": "superseded",
                                "reason": run.cancel_reason or "interrupted_by_new_message",
                            },
                        )
                    return

                lock = self._get_room_lock(clean_room_key)
                async with lock:
                    if run.cancel_event.is_set():
                        if run.cancel_reason == "stopped_by_user":
                            await self._emit_run_event(
                                run,
                                {"type": "stopped", "room_key": clean_room_key, "reason": "stopped_by_user"},
                            )
                            await self._emit_run_event(
                                run,
                                {"type": "done", "room_key": clean_room_key, "stopped": True},
                            )
                        else:
                            await self._emit_run_event(
                                run,
                                {"type": "superseded", "reason": "interrupted_by_new_message"},
                            )
                        return

                    async for event in self._run_character_responses(
                        channel="in_person",
                        room_key=clean_room_key,
                        room_id=clean_room_id,
                        visible_char_ids=reply_visible_ids,
                        target_char_ids=list(reveal_targets),
                        extra_dynamic=None,
                        cancel_event=run.cancel_event,
                        cancel_reason_getter=lambda: run.cancel_reason,
                        use_air_coordinator=True,
                        user_content=user_content,
                        reply_to=user_reply_to,
                        trigger_message_id=resolved_msg_id,
                        allow_immediate_move=(resolved_msg_id is not None),
                        run_state=run,
                        world_guarded=wake_world_guarded,
                        expected_world_id=wake_origin_world_id if wake_world_guarded else None,
                        expected_world_created_at=(
                            wake_origin_world_created_at if wake_world_guarded else None
                        ),
                    ):
                        await self._emit_run_event(run, event)
            except asyncio.CancelledError:
                logger.info(
                    "Background wake_in_person task cancelled: room_key=%s run_id=%s reason=%s",
                    clean_room_key,
                    run.run_id,
                    run.cancel_reason,
                )
                run.stopped = True
            except AppError as exc:
                await self._emit_run_event(
                    run,
                    {
                        "type": "error",
                        "code": exc.code,
                        "message": exc.message,
                        "detail": exc.detail,
                    },
                )
            except Exception as exc:
                logger.error(
                    "Unhandled error in background wake_in_person_room: room_key=%s run_id=%s err_type=%s",
                    clean_room_key,
                    run.run_id,
                    type(exc).__name__,
                )
                await self._emit_run_event(
                    run,
                    {
                        "type": "error",
                        "code": "ERR_CHAT_TURN_FAILED",
                        "message": f"叫醒后回复生成失败：{exc}",
                    },
                )
            finally:
                self._finish_room_turn(clean_room_key, current_turn)
                await self._finalize_run(run)

        task = asyncio.create_task(_bg())
        run.task = task
        self._background_runs.add(task)
        task.add_done_callback(self._background_runs.discard)
        logger.info(
            "wake_in_person_room launched async reply run_id=%s for room_key=%s woken=%s targets=%s "
            "message_id=%d revealed_count=%d",
            run.run_id,
            clean_room_key,
            to_wake,
            reveal_targets,
            resolved_msg_id,
            len(revealed_ids),
        )
        return {
            "ok": True,
            "woken_character_ids": to_wake,
            "replied": True,
            "run_id": run.run_id,
            "message_id": resolved_msg_id,
            "revealed_message_ids": revealed_ids,
        }

    async def _drain_room_runs_for_regenerate(self, room_key: str) -> None:
        """Cancel and await any active turn/run in `room_key` before inspecting or recalling burst siblings."""
        self._cancel_room_encounters(room_key, reason="stopped_by_user")
        prev_turn = self._room_turns.get(room_key)
        active_runs = [r for r in list(self._room_runs.get(room_key, [])) if not r.finished]
        if prev_turn is None and not active_runs:
            return

        if prev_turn is not None:
            turn_reason = (
                "superseded_by_regenerate"
                if (prev_turn.run is not None and prev_turn.run.kind == "regenerate")
                else "stopped_by_user"
            )
            self._cancel_room_turn(room_key, reason=turn_reason)

        for r in active_runs:
            if r.cancel_reason is None:
                r.cancel_reason = (
                    "superseded_by_regenerate" if r.kind == "regenerate" else "stopped_by_user"
                )
            if r.kind != "regenerate":
                r.stopped = True
            r.cancel_event.set()

        logger.info(
            "Draining %d active run(s) before regenerate recall in room_key=%s",
            len(active_runs),
            room_key,
        )

        wait_tasks: list[asyncio.Task[Any]] = [
            asyncio.create_task(r.done_event.wait()) for r in active_runs
        ]
        if prev_turn is not None and all(prev_turn.run is not r for r in active_runs):
            wait_tasks.append(asyncio.create_task(prev_turn.done_event.wait()))

        if wait_tasks:
            try:
                _done, pending = await asyncio.wait(wait_tasks, timeout=2.0)
                for wt in pending:
                    wt.cancel()
            finally:
                for wt in wait_tasks:
                    if not wt.done():
                        wt.cancel()

        stuck_tasks = [
            r.task for r in active_runs if r.task is not None and not r.task.done()
        ]
        if stuck_tasks:
            for t in stuck_tasks:
                t.cancel()
            await asyncio.gather(*stuck_tasks, return_exceptions=True)

    async def _atomic_recall_messages_for_regenerate(
        self,
        *,
        room_key: str,
        message_ids: list[int],
        expected_world_id: str | None = None,
        expected_world_created_at: str | None = None,
        world_guarded: bool = False,
    ) -> dict[str, Any]:
        """Atomically soft-recall all target messages for regenerate in ONE SQLite write transaction.

        When ``world_guarded=True``, strictly validates inside the write transaction BEFORE any
        ``UPDATE recalled_at``, ``input_epoch`` increment, or bridge-summary invalidation that:
        1. ``system_config.active_world_id == expected_world_id`` and ``worlds.created_at == expected_world_created_at``;
        2. Every candidate message row (target + siblings) still belongs to that exact world incarnation
           (including rejecting ``room_id IS NULL`` orphans for room-scoped rows).
        Any mismatch raises ``AppError("ERR_STALE_WORLD_INCARNATION", ..., status_code=409)``
        leaving zero rows recalled, zero ``input_epoch`` bumps, and zero invalidated summaries.
        """
        deduped_ids: list[int] = []
        seen_ids: set[int] = set()
        for raw_id in message_ids:
            mid = int(raw_id)
            if mid not in seen_ids:
                seen_ids.add(mid)
                deduped_ids.append(mid)
        if not deduped_ids:
            return {
                "recalled_ids": [],
                "affected_character_ids": [],
                "image_links": [],
                "recalled_at": None,
                "earliest_seq": None,
            }

        exp_wid = str(expected_world_id or "").strip()
        exp_wca = (
            str(expected_world_created_at).strip()
            if isinstance(expected_world_created_at, str) and expected_world_created_at.strip()
            else ""
        )

        now = utc_now_iso()
        recalled_ids: list[int] = []
        affected_chars: set[str] = set()
        image_links: list[tuple[str, int]] = []
        earliest_seq: int | None = None

        async with self.db.write_transaction() as conn:
            verified_wca = exp_wca
            if world_guarded:
                if not exp_wid:
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "原世界或房间已变更，已放弃撤回过期消息",
                        status_code=409,
                        detail={
                            "room_key": room_key,
                            "reason": "missing_expected_world_id",
                        },
                    )
                async with conn.execute(
                    """
                    SELECT
                      (SELECT value_json FROM system_config WHERE key = 'active_world_id') AS active_world_json,
                      w.id AS world_id,
                      w.created_at AS world_created_at
                    FROM (SELECT 1 AS _one) _anchor
                    LEFT JOIN worlds w ON w.id = ?
                    """,
                    (exp_wid,),
                ) as wcur:
                    wrow = await wcur.fetchone()

                tx_active_wid = (
                    _parse_active_world_id_json(wrow["active_world_json"])
                    if wrow is not None
                    else BUILTIN_TIDE_TOWN_WORLD_ID
                )
                tx_world_id = str(wrow["world_id"] or "").strip() if wrow is not None else ""
                tx_world_wca = str(wrow["world_created_at"] or "").strip() if wrow is not None else ""

                if tx_active_wid != exp_wid:
                    logger.info(
                        "Blocked atomic regenerate recall in write_transaction (active world switched): "
                        "room_key=%s ids=%s expected=(%s, %s) active_world_id=%s",
                        room_key,
                        deduped_ids,
                        exp_wid,
                        exp_wca or None,
                        tx_active_wid,
                    )
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "原世界已切换或变更，已放弃撤回过期消息",
                        status_code=409,
                        detail={
                            "room_key": room_key,
                            "expected_world_id": exp_wid,
                            "expected_world_created_at": exp_wca or None,
                            "active_world_id": tx_active_wid,
                            "reason": "active_world_switched",
                        },
                    )
                if not tx_world_id:
                    logger.info(
                        "Blocked atomic regenerate recall in write_transaction (world deleted): "
                        "room_key=%s ids=%s expected=(%s, %s)",
                        room_key,
                        deduped_ids,
                        exp_wid,
                        exp_wca or None,
                    )
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "原世界已删除或重建，已放弃撤回过期消息",
                        status_code=409,
                        detail={
                            "room_key": room_key,
                            "expected_world_id": exp_wid,
                            "expected_world_created_at": exp_wca or None,
                            "reason": "world_deleted",
                        },
                    )
                if exp_wca and tx_world_wca != exp_wca:
                    logger.info(
                        "Blocked atomic regenerate recall in write_transaction (world incarnation mismatch): "
                        "room_key=%s ids=%s expected=(%s, %s) actual_created_at=%s",
                        room_key,
                        deduped_ids,
                        exp_wid,
                        exp_wca,
                        tx_world_wca or None,
                    )
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "原世界已重建，已放弃撤回过期消息",
                        status_code=409,
                        detail={
                            "room_key": room_key,
                            "expected_world_id": exp_wid,
                            "expected_world_created_at": exp_wca,
                            "actual_world_created_at": tx_world_wca or None,
                            "reason": "world_incarnation_mismatch",
                        },
                    )
                verified_wca = exp_wca or tx_world_wca

            ph = ",".join("?" for _ in deduped_ids)
            async with conn.execute(
                f"""
                SELECT id, seq, channel, room_id, room_key, sender_type, sender_id,
                       visible_char_ids_json, metadata_json
                FROM timeline_messages
                WHERE room_key = ? AND id IN ({ph}) AND recalled_at IS NULL
                ORDER BY seq ASC
                """,
                (room_key, *deduped_ids),
            ) as cur:
                rows = await cur.fetchall()

            if not rows:
                return {
                    "recalled_ids": [],
                    "affected_character_ids": [],
                    "image_links": [],
                    "recalled_at": None,
                    "earliest_seq": None,
                }

            if not world_guarded:
                for r in rows:
                    row_probe = {
                        "channel": r["channel"],
                        "room_id": r["room_id"],
                        "room_key": r["room_key"],
                        "metadata_json": r["metadata_json"],
                    }
                    if not is_ordinary_shared_phone_message(row_probe, authoritative_db=True):
                        logger.info(
                            "Blocked unguarded atomic regenerate recall in write_transaction "
                            "(candidate row is world-scoped, not ordinary shared phone): "
                            "room_key=%s message_id=%s channel=%s room_id=%s",
                            room_key,
                            r["id"],
                            r["channel"],
                            r["room_id"],
                        )
                        raise AppError(
                            "ERR_STALE_WORLD_INCARNATION",
                            "待撤回消息包含世界作用域消息，已拒绝无保护撤回",
                            status_code=409,
                            detail={
                                "room_key": room_key,
                                "message_id": int(r["id"]),
                                "channel": r["channel"],
                                "room_id": r["room_id"],
                                "reason": "world_scoped_row_in_unguarded_recall",
                            },
                        )
            else:
                tx_room_ids: set[str] = set()
                tx_scene_ids: set[str] = set()
                is_phone_room_key = str(room_key or "").startswith("phone:")
                for r in rows:
                    row_probe = {
                        "channel": r["channel"],
                        "room_id": r["room_id"],
                        "room_key": r["room_key"],
                        "metadata_json": r["metadata_json"],
                    }
                    row_is_shared = is_ordinary_shared_phone_message(
                        row_probe,
                        authoritative_db=True,
                    )
                    if is_phone_room_key and row_is_shared:
                        logger.info(
                            "Blocked world-guarded phone atomic regenerate recall in write_transaction "
                            "(candidate row is ordinary shared phone message): "
                            "room_key=%s message_id=%s expected=(%s, %s)",
                            room_key,
                            r["id"],
                            exp_wid,
                            verified_wca or None,
                        )
                        raise AppError(
                            "ERR_STALE_WORLD_INCARNATION",
                            "待撤回消息混入普通共享手机消息，已拒绝世界作用域撤回",
                            status_code=409,
                            detail={
                                "room_key": room_key,
                                "message_id": int(r["id"]),
                                "expected_world_id": exp_wid,
                                "expected_world_created_at": verified_wca or None,
                                "reason": "ordinary_shared_phone_row_in_world_guarded_recall",
                            },
                        )
                    if not row_is_shared:
                        rid = extract_msg_authoritative_room_id(row_probe)
                        if rid:
                            tx_room_ids.add(rid)
                    sids, _ = extract_msg_directed_scene_ids(row_probe, authoritative_db=True)
                    tx_scene_ids.update(sids)

                tx_room_world_map: dict[str, str] = {}
                if tx_room_ids:
                    sorted_rids = sorted(tx_room_ids)
                    rph = ",".join("?" for _ in sorted_rids)
                    try:
                        async with conn.execute(
                            f"""
                            SELECT r.id AS room_id, tp.world_id AS world_id
                            FROM rooms r
                            JOIN town_places tp ON tp.id = r.place_id
                            WHERE r.id IN ({rph})
                            """,
                            tuple(sorted_rids),
                        ) as rcur:
                            for rrow in await rcur.fetchall():
                                rid_val = str(rrow["room_id"] or "").strip()
                                wid_val = str(rrow["world_id"] or "").strip()
                                if rid_val and wid_val:
                                    tx_room_world_map[rid_val] = wid_val
                    except sqlite3.OperationalError:
                        tx_room_world_map = {}

                tx_scene_world_map: dict[str, str] = {}
                if tx_scene_ids:
                    sorted_sids = sorted(tx_scene_ids)
                    sph = ",".join("?" for _ in sorted_sids)
                    try:
                        async with conn.execute(
                            f"SELECT scene_id, world_id FROM directed_scenes WHERE scene_id IN ({sph})",
                            tuple(sorted_sids),
                        ) as scur:
                            for srow in await scur.fetchall():
                                sid_val = str(srow["scene_id"] or "").strip()
                                wid_val = str(srow["world_id"] or "").strip()
                                if sid_val and wid_val:
                                    tx_scene_world_map[sid_val] = wid_val
                    except sqlite3.OperationalError:
                        tx_scene_world_map = {}

                for r in rows:
                    ok_row, row_reason = self._row_matches_active_world(
                        r,
                        active_world_id=exp_wid,
                        active_world_created_at=verified_wca,
                        room_world_map=tx_room_world_map,
                        scene_world_map=tx_scene_world_map,
                        reject_null_room_for_room_scoped=True,
                    )
                    if not ok_row:
                        logger.info(
                            "Blocked atomic regenerate recall in write_transaction (candidate row world mismatch): "
                            "room_key=%s message_id=%s room_id=%s expected=(%s, %s) reason=%s",
                            room_key,
                            r["id"],
                            r["room_id"],
                            exp_wid,
                            verified_wca or None,
                            row_reason,
                        )
                        raise AppError(
                            "ERR_STALE_WORLD_INCARNATION",
                            "待撤回消息所属世界或房间已变更，已放弃撤回",
                            status_code=409,
                            detail={
                                "room_key": room_key,
                                "message_id": int(r["id"]),
                                "room_id": r["room_id"],
                                "expected_world_id": exp_wid,
                                "expected_world_created_at": verified_wca or None,
                                "reason": row_reason,
                            },
                        )

            recalled_ids = [int(r["id"]) for r in rows]
            earliest_seq = min(int(r["seq"]) for r in rows)
            recalled_min_seq_by_char: dict[str, int] = {}
            for r in rows:
                r_seq = int(r["seq"])
                row_chars: set[str] = set()
                try:
                    vis_list = json.loads(r["visible_char_ids_json"] or "[]")
                except (TypeError, ValueError):
                    vis_list = []
                for cid in vis_list:
                    if cid:
                        cid_str = str(cid)
                        affected_chars.add(cid_str)
                        row_chars.add(cid_str)
                if r["sender_type"] == "character" and r["sender_id"]:
                    sid_str = str(r["sender_id"])
                    affected_chars.add(sid_str)
                    row_chars.add(sid_str)
                for cid_str in row_chars:
                    prev_min = recalled_min_seq_by_char.get(cid_str)
                    if prev_min is None or r_seq < prev_min:
                        recalled_min_seq_by_char[cid_str] = r_seq

            rec_ph = ",".join("?" for _ in recalled_ids)
            try:
                async with conn.execute(
                    f"SELECT id, message_id FROM generated_images WHERE message_id IN ({rec_ph})",
                    tuple(recalled_ids),
                ) as icur:
                    img_rows = await icur.fetchall()
                image_links = [
                    (str(ir["id"]), int(ir["message_id"]))
                    for ir in img_rows
                    if ir["message_id"] is not None
                ]
                await conn.execute(
                    f"UPDATE generated_images SET message_id = NULL WHERE message_id IN ({rec_ph})",
                    tuple(recalled_ids),
                )
            except Exception:  # noqa: BLE001
                image_links = []

            await conn.execute(
                f"""
                UPDATE timeline_messages
                SET recalled_at = ?
                WHERE room_key = ? AND id IN ({rec_ph}) AND recalled_at IS NULL
                """,
                (now, room_key, *recalled_ids),
            )

            if affected_chars:
                sorted_affected = sorted(affected_chars)
                ph_a = ",".join("?" for _ in sorted_affected)
                async with conn.execute(
                    f"SELECT id FROM characters WHERE id IN ({ph_a}) AND enabled = 0",
                    tuple(sorted_affected),
                ) as dcur:
                    disabled_affected = {str(dr["id"]) for dr in await dcur.fetchall()}
                affected_chars.difference_update(disabled_affected)

            for cid in sorted(affected_chars):
                await conn.execute(
                    """
                    UPDATE character_states
                    SET input_epoch = input_epoch + 1, updated_at = ?
                    WHERE character_id = ?
                    """,
                    (now, cid),
                )

            for cid, min_seq in sorted(recalled_min_seq_by_char.items()):
                await invalidate_bridge_summary_in_conn(
                    conn,
                    cid,
                    recalled_min_seq=min_seq,
                )

        logger.info(
            "Atomically recalled %d timeline message(s) for regenerate: room_key=%s ids=%s affected=%s",
            len(recalled_ids),
            room_key,
            recalled_ids,
            sorted(affected_chars),
        )
        return {
            "recalled_ids": recalled_ids,
            "affected_character_ids": sorted(affected_chars),
            "image_links": image_links,
            "recalled_at": now,
            "earliest_seq": earliest_seq,
        }

    async def _run_atomic_recall_shielded(
        self,
        *,
        room_key: str,
        message_ids: list[int],
        expected_world_id: str | None = None,
        expected_world_created_at: str | None = None,
        world_guarded: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Run atomic regenerate recall inside a shielded task so COMMIT-boundary cancellation
        still surfaces the committed ``recalled_ids`` for guaranteed compensation."""
        recall_task = asyncio.create_task(
            self._atomic_recall_messages_for_regenerate(
                room_key=room_key,
                message_ids=message_ids,
                expected_world_id=expected_world_id,
                expected_world_created_at=expected_world_created_at,
                world_guarded=world_guarded,
            )
        )
        cancelled_during_recall = False
        while not recall_task.done():
            try:
                await asyncio.shield(recall_task)
            except asyncio.CancelledError:
                cancelled_during_recall = True
                continue
        return recall_task.result(), cancelled_during_recall

    async def _restore_recalled_messages_for_run(
        self,
        *,
        run: _RoomGenerationRun | None,
        room_key: str,
        message_ids: list[int],
        affected_char_ids: list[str],
        image_links: list[tuple[str, int]],
        guard_run: _RoomGenerationRun | None = None,
        expected_world_id: str | None = None,
        expected_world_created_at: str | None = None,
    ) -> list[dict[str, Any]]:
        """Atomically restore recalled messages in DB when regeneration ends with 0 persisted replies."""
        effective_guard = guard_run if guard_run is not None else run
        if effective_guard is not None and effective_guard.replacement_persisted:
            return []
        deduped_ids: list[int] = []
        seen_ids: set[int] = set()
        for raw_id in message_ids:
            mid = int(raw_id)
            if mid not in seen_ids:
                seen_ids.add(mid)
                deduped_ids.append(mid)
        if not deduped_ids:
            return []

        exp_wid = str(expected_world_id or "").strip()
        exp_wca = (
            str(expected_world_created_at).strip()
            if isinstance(expected_world_created_at, str) and expected_world_created_at.strip()
            else ""
        )

        actual_ids: list[int] = []
        try:
            async with self.db.write_transaction() as conn:
                if effective_guard is not None and effective_guard.replacement_persisted:
                    logger.info(
                        "Skipped regenerate restore inside write_transaction (replacement already persisted): "
                        "room_key=%s run_id=%s",
                        room_key,
                        effective_guard.run_id,
                    )
                    return []
                ph = ",".join("?" for _ in deduped_ids)
                async with conn.execute(
                    f"""
                    SELECT id
                    FROM timeline_messages
                    WHERE room_key = ? AND id IN ({ph}) AND recalled_at IS NOT NULL
                    ORDER BY seq ASC
                    """,
                    (room_key, *deduped_ids),
                ) as cur:
                    rows = await cur.fetchall()
                actual_ids = [int(r["id"]) for r in rows]
                if not actual_ids:
                    return []

                actual_ph = ",".join("?" for _ in actual_ids)
                await conn.execute(
                    f"""
                    UPDATE timeline_messages
                    SET recalled_at = NULL
                    WHERE room_key = ? AND id IN ({actual_ph}) AND recalled_at IS NOT NULL
                    """,
                    (room_key, *actual_ids),
                )

                actual_id_set = set(actual_ids)
                if image_links:
                    for img_id, linked_mid in image_links:
                        if linked_mid not in actual_id_set:
                            continue
                        try:
                            await conn.execute(
                                """
                                UPDATE generated_images
                                SET message_id = ?
                                WHERE id = ? AND message_id IS NULL
                                """,
                                (linked_mid, img_id),
                            )
                        except Exception:  # noqa: BLE001
                            pass

                should_bump_epoch = True
                if exp_wid:
                    async with conn.execute(
                        """
                        SELECT
                          (SELECT value_json FROM system_config WHERE key = 'active_world_id') AS active_world_json,
                          w.id AS world_id,
                          w.created_at AS world_created_at
                        FROM (SELECT 1 AS _one) _anchor
                        LEFT JOIN worlds w ON w.id = ?
                        """,
                        (exp_wid,),
                    ) as wcur:
                        wrow = await wcur.fetchone()
                    tx_active_wid = (
                        _parse_active_world_id_json(wrow["active_world_json"])
                        if wrow is not None
                        else BUILTIN_TIDE_TOWN_WORLD_ID
                    )
                    tx_world_id = str(wrow["world_id"] or "").strip() if wrow is not None else ""
                    tx_world_wca = (
                        str(wrow["world_created_at"] or "").strip() if wrow is not None else ""
                    )
                    if (
                        tx_active_wid != exp_wid
                        or tx_world_id != exp_wid
                        or (exp_wca and tx_world_wca != exp_wca)
                    ):
                        should_bump_epoch = False
                        logger.info(
                            "Restored recalled messages without bumping input_epoch (active world changed): "
                            "room_key=%s restored_ids=%s expected=(%s, %s) active_world_id=%s actual_created_at=%s",
                            room_key,
                            actual_ids,
                            exp_wid,
                            exp_wca or None,
                            tx_active_wid,
                            tx_world_wca or None,
                        )

                clean_cids = _dedupe_str_ids(list(affected_char_ids))
                if should_bump_epoch and clean_cids:
                    ep_ph = ",".join("?" for _ in clean_cids)
                    async with conn.execute(
                        f"SELECT id FROM characters WHERE id IN ({ep_ph}) AND enabled = 1",
                        tuple(clean_cids),
                    ) as ccur:
                        enabled_cids = [str(r["id"]) for r in await ccur.fetchall()]
                    if enabled_cids:
                        now_iso = utc_now_iso()
                        for cid in enabled_cids:
                            await conn.execute(
                                """
                                UPDATE character_states
                                SET input_epoch = input_epoch + 1, updated_at = ?
                                WHERE character_id = ?
                                """,
                                (now_iso, cid),
                            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed restoring recalled messages after aborted regenerate: room_key=%s ids=%s err_type=%s",
                room_key,
                deduped_ids,
                type(exc).__name__,
            )
            return []

        restored_msgs: list[dict[str, Any]] = []
        for mid in actual_ids:
            msg = await self.timeline_service.get_message(mid)
            if msg is not None and msg.get("recalled_at") is None:
                restored_msgs.append(msg)
        restored_msgs.sort(key=lambda m: int(m.get("seq", 0)))
        if not restored_msgs:
            return []

        restored_ids = [int(m["id"]) for m in restored_msgs]
        run_id_str = run.run_id if run is not None else None
        logger.info(
            "Restored %d recalled message(s) after regenerate ended with 0 persisted replies: "
            "room_key=%s run_id=%s restored_ids=%s",
            len(restored_ids),
            room_key,
            run_id_str,
            restored_ids,
        )
        if run is not None:
            await self._emit_run_event(
                run,
                {
                    "type": "restored",
                    "run_id": run.run_id,
                    "room_key": room_key,
                    "message_ids": restored_ids,
                    "messages": restored_msgs,
                },
            )
        else:
            enriched_msgs = [self._enrich_message_for_broadcast(m) for m in restored_msgs]
            await self._broadcast_ws(
                "message.restored",
                {
                    "run_id": None,
                    "room_key": room_key,
                    "message_ids": restored_ids,
                    "messages": enriched_msgs,
                },
            )
        return restored_msgs

    async def start_regenerate(
        self,
        message_id: int,
        *,
        extra_dynamic: dict[str, str] | None = None,
    ) -> tuple[_RoomGenerationRun, asyncio.Queue[dict[str, Any] | None]]:
        """Recall the previous AI reply atomically and launch a decoupled background regeneration run."""
        target_msg = await self.timeline_service.get_message(message_id)
        if target_msg is None:
            raise AppError(
                "ERR_MESSAGE_NOT_FOUND",
                f"消息不存在：{message_id}",
                status_code=404,
                detail={"message_id": message_id},
            )

        channel = target_msg["channel"]
        room_key = target_msg["room_key"]
        room_id = target_msg["room_id"]
        if target_msg["sender_type"] not in ("character", "user"):
            raise AppError(
                "ERR_CANNOT_REGENERATE",
                "不支持对该类型消息重说",
                status_code=400,
                detail={"sender_type": target_msg["sender_type"]},
            )

        # P1-R6-01: Authoritative read-only active-world ownership pre-check BEFORE draining
        # any live room run so cross-world or orphan (`room_id IS NULL`) regenerate clicks never
        # disrupt an unrelated active run in another world reusing the same room_key slug.
        (
            _pre_active_wid,
            _pre_active_wca,
            pre_world_guarded,
            pre_origin_world_id,
            pre_origin_world_created_at,
            _pre_verified_room_id,
        ) = await self._validate_regenerate_target_world_ownership(message_id=message_id)

        # Quick read-only enabled pre-check BEFORE draining any active room run so invalid/disabled
        # regenerate clicks never disrupt an unrelated live turn.
        if target_msg["sender_type"] == "character":
            pre_sender_cid = str(target_msg["sender_id"] or "").strip()
            pre_sender_row = await self.db.fetchone(
                "SELECT id, name, enabled FROM characters WHERE id = ?",
                (pre_sender_cid,),
            )
            if pre_sender_row is not None and not bool(pre_sender_row["enabled"]):
                char_name = str(pre_sender_row["name"] or pre_sender_cid)
                logger.info(
                    "Blocked regenerate for disabled character: message_id=%s room_key=%s character_id=%s",
                    message_id,
                    room_key,
                    pre_sender_cid,
                )
                raise AppError(
                    "ERR_CHARACTER_DISABLED",
                    f"「{char_name}」当前已停用封存，请先在角色页重新启用后再重新生成",
                    status_code=409,
                    detail={"character_id": pre_sender_cid},
                )
        elif channel == "phone" and str(room_key or "").startswith("phone:dm:"):
            pre_dm_cid = str(room_key)[len("phone:dm:") :].strip()
            if pre_dm_cid:
                pre_dm_row = await self.db.fetchone(
                    "SELECT id, name, enabled FROM characters WHERE id = ?",
                    (pre_dm_cid,),
                )
                if pre_dm_row is not None and not bool(pre_dm_row["enabled"]):
                    char_name = str(pre_dm_row["name"] or pre_dm_cid)
                    logger.info(
                        "Blocked regenerate on phone DM with disabled character: message_id=%s room_key=%s character_id=%s",
                        message_id,
                        room_key,
                        pre_dm_cid,
                    )
                    raise AppError(
                        "ERR_CHARACTER_DISABLED",
                        f"「{char_name}」当前已停用封存，请先在角色页重新启用后再重新生成",
                        status_code=409,
                        detail={"character_id": pre_dm_cid},
                    )

        # Serialize regenerate admission per room_key so concurrent start_regenerate calls
        # strictly validate -> drain -> recall -> register -> launch in order without racing on room_lock.
        admission_lock = self._get_room_regenerate_admission_lock(room_key)
        async with admission_lock:
            # P1-R7-02(A): Re-load fresh target and authoritatively re-validate active-world
            # ownership + generation barrier AFTER acquiring admission_lock and STRICTLY BEFORE
            # calling _drain_room_runs_for_regenerate so a stale queued regenerate NEVER kills
            # an unrelated active generation in another world sharing `room_key`.
            pre_drain_gen = _get_world_switch_generation(self.db)
            fresh_target_pre_drain = await self.timeline_service.get_message(message_id)
            if fresh_target_pre_drain is None:
                raise AppError(
                    "ERR_MESSAGE_NOT_FOUND",
                    f"消息不存在：{message_id}",
                    status_code=404,
                    detail={"message_id": message_id},
                )
            has_active_regen_run = any(
                not r.finished and r.kind == "regenerate"
                for r in self._room_runs.get(room_key, [])
            )
            if fresh_target_pre_drain.get("recalled_at") is not None and not has_active_regen_run:
                raise AppError(
                    "ERR_MESSAGE_NOT_FOUND",
                    f"消息不存在或已撤回：{message_id}",
                    status_code=404,
                    detail={"message_id": message_id},
                )
            (
                _pd_active_wid,
                _pd_active_wca,
                pd_world_guarded,
                pd_origin_world_id,
                pd_origin_world_created_at,
                _pd_verified_room_id,
            ) = await self._validate_regenerate_target_world_ownership(message_id=message_id)
            if pd_world_guarded or pre_world_guarded:
                incarnation_drifted = bool(
                    (pre_origin_world_id and pd_origin_world_id != pre_origin_world_id)
                    or (
                        pre_origin_world_created_at
                        and (pd_origin_world_created_at or "") != pre_origin_world_created_at
                    )
                    or (_get_world_switch_generation(self.db) != pre_drain_gen)
                )
                if incarnation_drifted:
                    logger.info(
                        "Blocked queued regenerate before drain (world switched/incarnation drifted): "
                        "message_id=%s room_key=%s pre_origin=(%s, %s) post_lock_origin=(%s, %s) "
                        "gen=%d->%d",
                        message_id,
                        room_key,
                        pre_origin_world_id,
                        pre_origin_world_created_at,
                        pd_origin_world_id,
                        pd_origin_world_created_at,
                        pre_drain_gen,
                        _get_world_switch_generation(self.db),
                    )
                    raise AppError(
                        "ERR_CROSS_WORLD_MESSAGE",
                        "该消息不属于当前世界，无法重新生成",
                        status_code=409,
                        detail={
                            "message_id": int(message_id),
                            "room_key": room_key,
                            "reason": "world_switched_before_drain",
                        },
                    )

            # Stop and drain any active turn/run in this room BEFORE querying burst siblings and recalling.
            # If an overlapping regenerate run A had not persisted a replacement yet, draining causes A
            # to atomically restore its recalled siblings before exiting so this run B cleanly inherits them.
            await self._drain_room_runs_for_regenerate(room_key)

            lock = self._get_room_lock(room_key)
            target_char_ids: list[str] = []
            visible_char_ids: list[str] = []
            recalled_ids: list[int] = []
            recalled_affected_chars: set[str] = set()
            recalled_image_links: list[tuple[str, int]] = []
            last_recalled_at: str | None = None
            regen_trigger_msg_id: int | None = None
            regen_user_content = ""
            regen_world_guarded = False
            regen_origin_world_id: str | None = None
            regen_origin_world_created_at: str | None = None
            regen_verified_room_id: str | None = None
            regen_preserve_world_metadata: dict[str, Any] | None = None
            created_run: _RoomGenerationRun | None = None
            registered_current_turn: _ActiveTurn | None = None
            bg_launched = False

            try:
                async with lock:
                    fresh_target = await self.timeline_service.get_message(message_id)
                    if fresh_target is None or fresh_target.get("recalled_at") is not None:
                        raise AppError(
                            "ERR_MESSAGE_NOT_FOUND",
                            f"消息不存在或已撤回：{message_id}",
                            status_code=404,
                            detail={"message_id": message_id},
                        )
                    # P1-R6-01: Re-validate target world ownership & lock immutable incarnation
                    # AFTER acquiring room lock and BEFORE ANY recall, epoch bump, or replacement.
                    (
                        regen_active_wid,
                        regen_active_wca,
                        regen_world_guarded,
                        regen_origin_world_id,
                        regen_origin_world_created_at,
                        regen_verified_room_id,
                    ) = await self._validate_regenerate_target_world_ownership(
                        message_id=message_id,
                    )
                    if (regen_world_guarded or pre_world_guarded) and (
                        (pre_origin_world_id and regen_origin_world_id != pre_origin_world_id)
                        or (
                            pre_origin_world_created_at
                            and (regen_origin_world_created_at or "") != pre_origin_world_created_at
                        )
                    ):
                        raise AppError(
                            "ERR_CROSS_WORLD_MESSAGE",
                            "该消息不属于当前世界，无法重新生成",
                            status_code=409,
                            detail={
                                "message_id": int(message_id),
                                "room_key": room_key,
                                "reason": "incarnation_drifted_after_drain",
                            },
                        )
                    regen_preserve_world_metadata = _extract_preserve_world_metadata(
                        fresh_target.get("metadata"),
                        world_guarded=regen_world_guarded,
                        origin_world_id=regen_origin_world_id,
                        origin_world_created_at=regen_origin_world_created_at,
                    )
                    target_msg = fresh_target
                    channel = target_msg["channel"]
                    room_key = target_msg["room_key"]
                    room_id = regen_verified_room_id or target_msg["room_id"]
                    visible_char_ids = list(target_msg["visible_char_ids"])
                    earliest_target_seq = int(target_msg["seq"])

                    if target_msg["sender_type"] == "character":
                        sender_cid = str(target_msg["sender_id"] or "").strip()
                        sender_row = await self.db.fetchone(
                            "SELECT id, name, enabled FROM characters WHERE id = ?",
                            (sender_cid,),
                        )
                        if sender_row is not None and not bool(sender_row["enabled"]):
                            char_name = str(sender_row["name"] or sender_cid)
                            logger.info(
                                "Blocked regenerate for disabled character: message_id=%s room_key=%s character_id=%s",
                                message_id,
                                room_key,
                                sender_cid,
                            )
                            raise AppError(
                                "ERR_CHARACTER_DISABLED",
                                f"「{char_name}」当前已停用封存，请先在角色页重新启用后再重新生成",
                                status_code=409,
                                detail={"character_id": sender_cid},
                            )
                        if channel == "phone":
                            visible_char_ids = await self._validate_phone_enabled_targets(
                                room_key=room_key,
                                visible_char_ids=visible_char_ids,
                                action_label="重新生成",
                            )
                        elif visible_char_ids:
                            ph = ",".join("?" for _ in visible_char_ids)
                            vis_rows = await self.db.fetchall(
                                f"SELECT id, enabled FROM characters WHERE id IN ({ph})",
                                visible_char_ids,
                            )
                            disabled_vis = {str(r["id"]) for r in vis_rows if not bool(r["enabled"])}
                            if disabled_vis:
                                filtered_vis = [cid for cid in visible_char_ids if cid not in disabled_vis]
                                logger.info(
                                    "Filtered %d disabled character(s) from %s regenerate visibility: "
                                    "message_id=%s room_key=%s excluded=%s",
                                    len(disabled_vis),
                                    channel,
                                    message_id,
                                    room_key,
                                    sorted(disabled_vis),
                                )
                                visible_char_ids = filtered_vis or [sender_cid]
                        await self.assert_phone_allowed(channel, visible_char_ids)

                        burst_group_id = _extract_burst_group_id(target_msg)
                        ids_to_recall: list[int] = [int(target_msg["id"])]
                        if burst_group_id:
                            sibling_rows = await self.db.fetchall(
                                """
                                SELECT id, seq, channel, room_id, room_key, metadata_json
                                FROM timeline_messages
                                WHERE room_key = ?
                                  AND sender_type = 'character'
                                  AND sender_id = ?
                                  AND recalled_at IS NULL
                                  AND json_extract(metadata_json, '$.burst_group_id') = ?
                                ORDER BY seq ASC
                                """,
                                (room_key, sender_cid, burst_group_id),
                            )
                            if sibling_rows:
                                sib_rmap, sib_smap = await self._resolve_row_world_maps(
                                    sibling_rows,
                                    active_world_id=regen_active_wid,
                                )
                                matched_sibling_rows: list[Any] = []
                                for srow in sibling_rows:
                                    srow_probe = {
                                        "channel": srow["channel"],
                                        "room_id": srow["room_id"],
                                        "room_key": srow["room_key"],
                                        "metadata_json": srow["metadata_json"],
                                    }
                                    srow_is_shared = is_ordinary_shared_phone_message(
                                        srow_probe,
                                        authoritative_db=True,
                                    )
                                    if not regen_world_guarded and not srow_is_shared:
                                        logger.info(
                                            "Regenerate skipped world-scoped burst sibling during ordinary shared phone regenerate: "
                                            "target_message_id=%s skipped_id=%s seq=%s room_key=%s burst_group_id=%s",
                                            message_id,
                                            srow["id"],
                                            srow["seq"],
                                            room_key,
                                            burst_group_id,
                                        )
                                        continue
                                    if regen_world_guarded and channel == "phone" and srow_is_shared:
                                        logger.info(
                                            "Regenerate skipped ordinary shared phone burst sibling during world-scoped phone regenerate: "
                                            "target_message_id=%s skipped_id=%s seq=%s room_key=%s burst_group_id=%s",
                                            message_id,
                                            srow["id"],
                                            srow["seq"],
                                            room_key,
                                            burst_group_id,
                                        )
                                        continue
                                    sib_ok, sib_reason = self._row_matches_active_world(
                                        srow,
                                        active_world_id=regen_active_wid,
                                        active_world_created_at=regen_active_wca,
                                        room_world_map=sib_rmap,
                                        scene_world_map=sib_smap,
                                        reject_null_room_for_room_scoped=True,
                                    )
                                    if not sib_ok:
                                        logger.info(
                                            "Regenerate skipped cross-world/orphan burst sibling "
                                            "id=%s seq=%s (room_key=%s burst_group_id=%s active_world_id=%s reason=%s)",
                                            srow["id"],
                                            srow["seq"],
                                            room_key,
                                            burst_group_id,
                                            regen_active_wid,
                                            sib_reason,
                                        )
                                        continue
                                    matched_sibling_rows.append(srow)
                                if matched_sibling_rows:
                                    ids_to_recall = [int(r["id"]) for r in matched_sibling_rows]
                                    earliest_target_seq = min(
                                        earliest_target_seq,
                                        *(int(r["seq"]) for r in matched_sibling_rows),
                                    )
                                    if int(target_msg["id"]) not in ids_to_recall:
                                        ids_to_recall.append(int(target_msg["id"]))
                                    logger.info(
                                        "Regenerate expanding recall to full burst group: room_key=%s char=%s "
                                        "target_msg_id=%s burst_group_id=%s sibling_ids=%s",
                                        room_key,
                                        sender_cid,
                                        target_msg["id"],
                                        burst_group_id,
                                        ids_to_recall,
                                    )

                        recall_res, cancelled_during_recall = await self._run_atomic_recall_shielded(
                            room_key=room_key,
                            message_ids=ids_to_recall,
                            expected_world_id=(
                                regen_origin_world_id if regen_world_guarded else None
                            ),
                            expected_world_created_at=(
                                regen_origin_world_created_at if regen_world_guarded else None
                            ),
                            world_guarded=regen_world_guarded,
                        )
                        recalled_ids = list(recall_res["recalled_ids"])
                        recalled_affected_chars.update(recall_res["affected_character_ids"])
                        recalled_image_links = list(recall_res["image_links"])
                        last_recalled_at = recall_res["recalled_at"]
                        if recall_res["earliest_seq"] is not None:
                            earliest_target_seq = min(earliest_target_seq, int(recall_res["earliest_seq"]))
                        target_char_ids = [sender_cid]
                        if cancelled_during_recall:
                            raise asyncio.CancelledError
                    elif target_msg["sender_type"] == "user":
                        # Inspect following active-world character replies first (read-only) so disabled/cross-world characters are never recalled/triggered.
                        following = await self.db.fetchall(
                            """
                            SELECT id, seq, channel, room_id, room_key, sender_type, sender_id, metadata_json
                            FROM timeline_messages
                            WHERE room_key = ? AND seq > ? AND recalled_at IS NULL
                            ORDER BY seq ASC
                            """,
                            (room_key, int(target_msg["seq"])),
                        )
                        f_rmap, f_smap = await self._resolve_row_world_maps(
                            following,
                            active_world_id=regen_active_wid,
                        )
                        following_char_rows: list[Any] = []
                        for row in following:
                            row_probe = {
                                "channel": row["channel"],
                                "room_id": row["room_id"],
                                "room_key": row["room_key"],
                                "metadata_json": row["metadata_json"],
                            }
                            row_is_shared = is_ordinary_shared_phone_message(
                                row_probe,
                                authoritative_db=True,
                            )
                            if not regen_world_guarded and not row_is_shared:
                                logger.info(
                                    "Regenerate skipped world-scoped following message during ordinary shared phone regenerate: "
                                    "target_message_id=%s skipped_id=%s seq=%s room_key=%s",
                                    message_id,
                                    row["id"],
                                    row["seq"],
                                    room_key,
                                )
                                continue
                            if regen_world_guarded and channel == "phone" and row_is_shared:
                                logger.info(
                                    "Regenerate skipped ordinary shared phone following message during world-scoped phone regenerate: "
                                    "target_message_id=%s skipped_id=%s seq=%s room_key=%s",
                                    message_id,
                                    row["id"],
                                    row["seq"],
                                    room_key,
                                )
                                continue
                            ok_world, _wreason = self._row_matches_active_world(
                                row,
                                active_world_id=regen_active_wid,
                                active_world_created_at=regen_active_wca,
                                room_world_map=f_rmap,
                                scene_world_map=f_smap,
                                reject_null_room_for_room_scoped=True,
                            )
                            if not ok_world:
                                logger.info(
                                    "Regenerate skipped cross-world/orphan following message "
                                    "id=%s seq=%s (room_key=%s active_world_id=%s reason=%s)",
                                    row["id"],
                                    row["seq"],
                                    room_key,
                                    regen_active_wid,
                                    _wreason,
                                )
                                continue
                            if row["sender_type"] == "user":
                                break
                            if row["sender_type"] == "character":
                                following_char_rows.append(row)

                        candidate_cids = _dedupe_str_ids(
                            [
                                *[str(r["sender_id"]) for r in following_char_rows if r["sender_id"]],
                                *visible_char_ids,
                            ]
                        )
                        if str(room_key or "").startswith("phone:dm:"):
                            dm_cid = str(room_key)[len("phone:dm:") :].strip()
                            if dm_cid and dm_cid not in candidate_cids:
                                candidate_cids.append(dm_cid)

                        char_rows_by_id: dict[str, Any] = {}
                        if candidate_cids:
                            ph = ",".join("?" for _ in candidate_cids)
                            crows = await self.db.fetchall(
                                f"SELECT id, name, enabled FROM characters WHERE id IN ({ph})",
                                candidate_cids,
                            )
                            char_rows_by_id = {str(r["id"]): r for r in crows}

                        if channel == "phone" and str(room_key or "").startswith("phone:dm:"):
                            dm_cid = str(room_key)[len("phone:dm:") :].strip()
                            dm_row = char_rows_by_id.get(dm_cid)
                            if dm_row is not None and not bool(dm_row["enabled"]):
                                char_name = str(dm_row["name"] or dm_cid)
                                logger.info(
                                    "Blocked regenerate on phone DM with disabled character: message_id=%s room_key=%s character_id=%s",
                                    message_id,
                                    room_key,
                                    dm_cid,
                                )
                                raise AppError(
                                    "ERR_CHARACTER_DISABLED",
                                    f"「{char_name}」当前已停用封存，请先在角色页重新启用后再重新生成",
                                    status_code=409,
                                    detail={"character_id": dm_cid},
                                )

                        enabled_following_rows: list[Any] = []
                        skipped_disabled_reply_cids: list[str] = []
                        for row in following_char_rows:
                            cid = str(row["sender_id"] or "").strip()
                            crow = char_rows_by_id.get(cid)
                            if crow is not None and not bool(crow["enabled"]):
                                skipped_disabled_reply_cids.append(cid)
                                continue
                            enabled_following_rows.append(row)

                        if skipped_disabled_reply_cids:
                            logger.info(
                                "Preserved archived character reply(s) during regenerate: message_id=%s room_key=%s disabled=%s",
                                message_id,
                                room_key,
                                _dedupe_str_ids(skipped_disabled_reply_cids),
                            )

                        enabled_visible_ids = [
                            cid
                            for cid in visible_char_ids
                            if not (cid in char_rows_by_id and not bool(char_rows_by_id[cid]["enabled"]))
                        ]
                        planned_targets = _dedupe_str_ids(
                            [str(r["sender_id"]) for r in enabled_following_rows if r["sender_id"]]
                        )
                        if not planned_targets:
                            planned_targets = list(enabled_visible_ids)

                        if not planned_targets:
                            logger.info(
                                "Blocked regenerate (no enabled target characters): message_id=%s room_key=%s",
                                message_id,
                                room_key,
                            )
                            raise AppError(
                                "ERR_NO_ENABLED_CHARACTER",
                                "当前没有启用中的居民，无法重新生成回复",
                                status_code=409,
                            )

                        visible_char_ids = enabled_visible_ids or list(planned_targets)
                        await self.assert_phone_allowed(channel, visible_char_ids)

                        planned_following_ids = [int(r["id"]) for r in enabled_following_rows]
                        if planned_following_ids:
                            recall_res, cancelled_during_recall = await self._run_atomic_recall_shielded(
                                room_key=room_key,
                                message_ids=planned_following_ids,
                                expected_world_id=(
                                    regen_origin_world_id if regen_world_guarded else None
                                ),
                                expected_world_created_at=(
                                    regen_origin_world_created_at if regen_world_guarded else None
                                ),
                                world_guarded=regen_world_guarded,
                            )
                            recalled_ids = list(recall_res["recalled_ids"])
                            recalled_affected_chars.update(recall_res["affected_character_ids"])
                            recalled_image_links = list(recall_res["image_links"])
                            last_recalled_at = recall_res["recalled_at"]
                            for row in enabled_following_rows:
                                cid = row["sender_id"]
                                if cid and cid not in target_char_ids:
                                    target_char_ids.append(cid)
                            if cancelled_during_recall:
                                raise asyncio.CancelledError

                        if not target_char_ids:
                            bump_fn = self.timeline_service.bump_input_epoch
                            bump_kwargs: dict[str, Any] = {}
                            supports_tx_guard = False
                            try:
                                bump_sig = inspect.signature(bump_fn)
                                bump_params = bump_sig.parameters
                                has_var_kw = any(
                                    p.kind == inspect.Parameter.VAR_KEYWORD
                                    for p in bump_params.values()
                                )
                                if has_var_kw or "world_guarded" in bump_params:
                                    supports_tx_guard = True
                                    candidate_bump_kwargs: dict[str, Any] = {
                                        "expected_world_id": (
                                            regen_origin_world_id if regen_world_guarded else None
                                        ),
                                        "expected_world_created_at": (
                                            regen_origin_world_created_at
                                            if regen_world_guarded
                                            else None
                                        ),
                                        "world_guarded": regen_world_guarded,
                                        "room_id": room_id,
                                        "room_key": room_key,
                                    }
                                    if has_var_kw:
                                        bump_kwargs = candidate_bump_kwargs
                                    else:
                                        bump_kwargs = {
                                            k: v
                                            for k, v in candidate_bump_kwargs.items()
                                            if k in bump_params
                                        }
                            except (TypeError, ValueError):
                                supports_tx_guard = False

                            if not supports_tx_guard and regen_world_guarded and regen_origin_world_id:
                                ok_epoch_world, epoch_stale_reason = (
                                    await self._verify_active_world_incarnation(
                                        expected_world_id=regen_origin_world_id,
                                        expected_world_created_at=regen_origin_world_created_at,
                                        channel=channel,
                                        room_key=room_key,
                                        room_id=room_id,
                                        metadata=regen_preserve_world_metadata,
                                        allow_room_key_slug_fallback=False,
                                    )
                                )
                                if not ok_epoch_world:
                                    raise AppError(
                                        "ERR_STALE_WORLD_INCARNATION",
                                        "原世界或房间已变更，已放弃更新角色状态",
                                        status_code=409,
                                        detail={
                                            "room_key": room_key,
                                            "expected_world_id": regen_origin_world_id,
                                            "reason": epoch_stale_reason,
                                        },
                                    )
                            await bump_fn(visible_char_ids, **bump_kwargs)
                            target_char_ids = list(planned_targets)
                    else:
                        raise AppError(
                            "ERR_CANNOT_REGENERATE",
                            "不支持对该类型消息重说",
                            status_code=400,
                            detail={"sender_type": target_msg["sender_type"]},
                        )

                    if recalled_ids:
                        await self._broadcast_ws(
                            "message.recalled",
                            {
                                "room_key": room_key,
                                "recalled_ids": list(recalled_ids),
                                "recalled_at": last_recalled_at or utc_now_iso(),
                            },
                        )

                    # Actively cancel any in-flight memory batch summarization for affected characters (recall-race fence)
                    if self.memory_summarizer is not None:
                        cancel_fn = getattr(self.memory_summarizer, "cancel_pending_for_character", None)
                        if callable(cancel_fn):
                            for cid in _dedupe_str_ids([*target_char_ids, *visible_char_ids]):
                                try:
                                    cancel_fn(cid)
                                except Exception as exc:
                                    logger.warning(
                                        "Failed cancelling pending summarization for %s err_type=%s",
                                        cid,
                                        type(exc).__name__,
                                    )

                    if target_msg["sender_type"] == "user":
                        regen_trigger_msg_id = int(target_msg["id"])
                        regen_user_content = str(target_msg.get("content") or "")
                    else:
                        regen_wid, regen_wca = regen_active_wid, regen_active_wca
                        prev_user_row: Any = None
                        first_prev = await self.db.fetchone(
                            """
                            SELECT id, seq, channel, room_id, room_key, content, metadata_json
                            FROM timeline_messages
                            WHERE room_key = ?
                              AND sender_type = 'user'
                              AND recalled_at IS NULL
                              AND seq < ?
                              AND EXISTS (
                                SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json)
                                WHERE value = ?
                              )
                            ORDER BY seq DESC
                            LIMIT 1
                            """,
                            (room_key, earliest_target_seq, str(target_msg["sender_id"])),
                        )
                        if first_prev is not None:
                            fp_rmap, fp_smap = await self._resolve_row_world_maps(
                                [first_prev],
                                active_world_id=regen_wid,
                            )
                            fp_ok, fp_reason = self._row_matches_active_world(
                                first_prev,
                                active_world_id=regen_wid,
                                active_world_created_at=regen_wca,
                                room_world_map=fp_rmap,
                                scene_world_map=fp_smap,
                            )
                            if fp_ok:
                                prev_user_row = first_prev
                            else:
                                logger.info(
                                    "Regenerate skipped cross-world/orphan preceding user message "
                                    "id=%s seq=%s (room_key=%s active_world_id=%s reason=%s)",
                                    first_prev["id"],
                                    first_prev["seq"],
                                    room_key,
                                    regen_wid,
                                    fp_reason,
                                )
                                prev_cursor_seq = int(first_prev["seq"])
                                prev_page_size = 20
                                while prev_user_row is None:
                                    prev_rows = await self.db.fetchall(
                                        """
                                        SELECT id, seq, channel, room_id, room_key, content, metadata_json
                                        FROM timeline_messages
                                        WHERE room_key = ?
                                          AND sender_type = 'user'
                                          AND recalled_at IS NULL
                                          AND seq < ?
                                          AND EXISTS (
                                            SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json)
                                            WHERE value = ?
                                          )
                                        ORDER BY seq DESC
                                        LIMIT ?
                                        """,
                                        (room_key, prev_cursor_seq, str(target_msg["sender_id"]), prev_page_size),
                                    )
                                    if not prev_rows:
                                        break
                                    p_rmap, p_smap = await self._resolve_row_world_maps(
                                        prev_rows,
                                        active_world_id=regen_wid,
                                    )
                                    for prow in prev_rows:
                                        ok_world, world_reason = self._row_matches_active_world(
                                            prow,
                                            active_world_id=regen_wid,
                                            active_world_created_at=regen_wca,
                                            room_world_map=p_rmap,
                                            scene_world_map=p_smap,
                                        )
                                        if not ok_world:
                                            logger.info(
                                                "Regenerate skipped cross-world/orphan preceding user message "
                                                "id=%s seq=%s (room_key=%s active_world_id=%s reason=%s)",
                                                prow["id"],
                                                prow["seq"],
                                                room_key,
                                                regen_wid,
                                                world_reason,
                                            )
                                            continue
                                        prev_user_row = prow
                                        break
                                    if prev_user_row is not None or len(prev_rows) < prev_page_size:
                                        break
                                    oldest_pseq = int(prev_rows[-1]["seq"])
                                    if oldest_pseq >= prev_cursor_seq:
                                        break
                                    prev_cursor_seq = oldest_pseq
                        if prev_user_row is not None:
                            regen_trigger_msg_id = int(prev_user_row["id"])
                            regen_user_content = str(prev_user_row["content"] or "")
                        else:
                            logger.info(
                                "Regenerate found no preceding non-recalled active-world user message: "
                                "room_key=%s target_msg_id=%s",
                                room_key,
                                message_id,
                            )

                    run = _RoomGenerationRun(
                        run_id=f"run_{uuid.uuid4().hex[:12]}",
                        room_key=room_key,
                        channel=channel,
                        kind="regenerate",
                    )
                    created_run = run
                    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
                    run.subscribers.add(queue)
                    queue.put_nowait(
                        {
                            "type": "regenerating",
                            "run_id": run.run_id,
                            "recalled_ids": list(recalled_ids),
                        }
                    )

                    self._room_runs.setdefault(room_key, []).append(run)
                    _prev_turn, current_turn = self._register_room_turn(
                        room_key,
                        run,
                        cancel_reason="superseded_by_regenerate",
                    )
                    registered_current_turn = current_turn

                restore_affected_chars = _dedupe_str_ids(
                    [*sorted(recalled_affected_chars), *target_char_ids, *visible_char_ids]
                )
                bg_started = False

                async def _bg() -> None:
                    nonlocal bg_started
                    bg_started = True
                    restored_already = False
                    restore_task: asyncio.Task[list[dict[str, Any]]] | None = None

                    async def _maybe_restore() -> None:
                        nonlocal restored_already, restore_task
                        if restored_already:
                            if restore_task is not None and not restore_task.done():
                                await _await_shielded(restore_task)
                            return
                        is_interrupted_by_new_msg = (
                            run.cancel_event.is_set()
                            and run.cancel_reason not in (None, "stopped_by_user", "superseded_by_regenerate")
                        )
                        should_restore = bool(
                            recalled_ids
                            and not run.replacement_persisted
                            and not is_interrupted_by_new_msg
                        )
                        if not should_restore:
                            return
                        restored_already = True
                        restore_task = asyncio.create_task(
                            self._restore_recalled_messages_for_run(
                                run=run,
                                room_key=room_key,
                                message_ids=recalled_ids,
                                affected_char_ids=restore_affected_chars,
                                image_links=recalled_image_links,
                                guard_run=run,
                                expected_world_id=(
                                    regen_origin_world_id if regen_world_guarded else None
                                ),
                                expected_world_created_at=(
                                    regen_origin_world_created_at if regen_world_guarded else None
                                ),
                            )
                        )
                        await _await_shielded(restore_task)

                    try:
                        if _prev_turn is not None:
                            await _prev_turn.done_event.wait()

                        async with lock:
                            if run.cancel_event.is_set():
                                if run.cancel_reason in (None, "stopped_by_user"):
                                    run.stopped = True
                                    await self._emit_run_event(
                                        run,
                                        {"type": "stopped", "room_key": room_key, "reason": "stopped_by_user"},
                                    )
                                    await _maybe_restore()
                                    await self._emit_run_event(
                                        run,
                                        {"type": "done", "room_key": room_key, "stopped": True},
                                    )
                                else:
                                    await _maybe_restore()
                                    await self._emit_run_event(
                                        run,
                                        {
                                            "type": "superseded",
                                            "reason": run.cancel_reason or "interrupted_by_new_message",
                                        },
                                    )
                                return

                            resp_gen = self._run_character_responses(
                                channel=channel,
                                room_key=room_key,
                                room_id=room_id,
                                visible_char_ids=visible_char_ids,
                                target_char_ids=target_char_ids,
                                extra_dynamic=extra_dynamic,
                                cancel_event=run.cancel_event,
                                cancel_reason_getter=lambda: run.cancel_reason,
                                use_air_coordinator=False,
                                user_content=regen_user_content,
                                allow_auto_image=False,
                                trigger_message_id=regen_trigger_msg_id,
                                allow_immediate_move=(regen_trigger_msg_id is not None),
                                run_state=run,
                                world_guarded=regen_world_guarded,
                                preserve_world_metadata=regen_preserve_world_metadata,
                                expected_world_id=(
                                    regen_origin_world_id if regen_world_guarded else None
                                ),
                                expected_world_created_at=(
                                    regen_origin_world_created_at if regen_world_guarded else None
                                ),
                            )
                            try:
                                async for event in resp_gen:
                                    evt_t = event.get("type")
                                    if (
                                        evt_t == "character_done"
                                        and not event.get("silent")
                                        and event.get("message_id") is not None
                                    ):
                                        run.replacement_persisted = True
                                    elif evt_t == "stopped":
                                        run.stopped = True
                                    elif evt_t == "done":
                                        if event.get("stopped"):
                                            run.stopped = True
                                        await _maybe_restore()
                                    await self._emit_run_event(run, event)
                            finally:
                                # Explicitly close resp_gen and wait for any parallel workers' shielded
                                # append_message calls to settle before evaluating _maybe_restore().
                                close_task = asyncio.create_task(resp_gen.aclose())
                                try:
                                    await _await_shielded(close_task)
                                except BaseException as close_exc:  # noqa: BLE001
                                    logger.debug(
                                        "Ignoring error closing regenerate response generator: "
                                        "room_key=%s run_id=%s err_type=%s",
                                        room_key,
                                        run.run_id,
                                        type(close_exc).__name__,
                                    )
                    except asyncio.CancelledError:
                        logger.info(
                            "Background regenerate task cancelled: room_key=%s run_id=%s",
                            room_key,
                            run.run_id,
                        )
                        run.stopped = True
                    except AppError as exc:
                        await self._emit_run_event(
                            run,
                            {
                                "type": "error",
                                "code": exc.code,
                                "message": exc.message,
                                "detail": exc.detail,
                            },
                        )
                    except Exception as exc:
                        logger.error(
                            "Unhandled error in background regenerate: room_key=%s run_id=%s err_type=%s",
                            room_key,
                            run.run_id,
                            type(exc).__name__,
                        )
                        await self._emit_run_event(
                            run,
                            {
                                "type": "error",
                                "code": "ERR_CHAT_REGEN_FAILED",
                                "message": f"重新生成失败：{exc}",
                            },
                        )
                    finally:
                        try:
                            await _maybe_restore()
                        except BaseException as restore_exc:  # noqa: BLE001
                            logger.error(
                                "Unexpected error during regenerate restore cleanup: "
                                "room_key=%s run_id=%s err_type=%s",
                                room_key,
                                run.run_id,
                                type(restore_exc).__name__,
                            )
                        finally:
                            self._finish_room_turn(room_key, current_turn)
                            finalize_task = asyncio.create_task(self._finalize_run(run))
                            try:
                                await _await_shielded(finalize_task)
                            except BaseException as fin_exc:  # noqa: BLE001
                                logger.error(
                                    "Unexpected error finalizing regenerate run: "
                                    "room_key=%s run_id=%s err_type=%s",
                                    room_key,
                                    run.run_id,
                                    type(fin_exc).__name__,
                                )
                                run.finished = True
                                for q in list(run.subscribers):
                                    q.put_nowait(None)
                                run.done_event.set()

                def _on_regen_task_done(done_task: asyncio.Task[Any]) -> None:
                    self._background_runs.discard(done_task)
                    if not bg_started and done_task.cancelled():
                        logger.info(
                            "Regenerate task cancelled before start; cleaning up turn/run and scheduling restore: "
                            "room_key=%s run_id=%s recalled_ids=%s",
                            room_key,
                            run.run_id,
                            recalled_ids,
                        )
                        run.stopped = True
                        self._finish_room_turn(room_key, current_turn)

                        is_interrupted_by_new_msg = (
                            run.cancel_event.is_set()
                            and run.cancel_reason not in (None, "stopped_by_user", "superseded_by_regenerate")
                        )
                        need_restore = bool(
                            recalled_ids
                            and not run.replacement_persisted
                            and not is_interrupted_by_new_msg
                        )
                        if need_restore:
                            try:
                                loop = asyncio.get_running_loop()
                            except RuntimeError:
                                loop = done_task.get_loop()

                            async def _prestart_restore_and_finalize() -> None:
                                try:
                                    restore_t = asyncio.create_task(
                                        self._restore_recalled_messages_for_run(
                                            run=run,
                                            room_key=room_key,
                                            message_ids=recalled_ids,
                                            affected_char_ids=restore_affected_chars,
                                            image_links=recalled_image_links,
                                            guard_run=run,
                                            expected_world_id=(
                                                regen_origin_world_id if regen_world_guarded else None
                                            ),
                                            expected_world_created_at=(
                                                regen_origin_world_created_at
                                                if regen_world_guarded
                                                else None
                                            ),
                                        )
                                    )
                                    await _await_shielded(restore_t)
                                except BaseException as pre_exc:  # noqa: BLE001
                                    logger.error(
                                        "Pre-start regenerate restore failed: room_key=%s run_id=%s err_type=%s",
                                        room_key,
                                        run.run_id,
                                        type(pre_exc).__name__,
                                    )
                                finally:
                                    fin_t = asyncio.create_task(self._finalize_run(run))
                                    try:
                                        await _await_shielded(fin_t)
                                    except BaseException:  # noqa: BLE001
                                        room_runs = self._room_runs.get(room_key)
                                        if room_runs is not None and run in room_runs:
                                            room_runs.remove(run)
                                            if not room_runs:
                                                self._room_runs.pop(room_key, None)
                                        run.finished = True
                                        for q in list(run.subscribers):
                                            q.put_nowait(None)
                                        run.done_event.set()

                            cleanup_task = loop.create_task(_prestart_restore_and_finalize())
                            run.task = cleanup_task
                            self._background_runs.add(cleanup_task)
                            cleanup_task.add_done_callback(self._background_runs.discard)
                        else:
                            room_runs = self._room_runs.get(room_key)
                            if room_runs is not None and run in room_runs:
                                room_runs.remove(run)
                                if not room_runs:
                                    self._room_runs.pop(room_key, None)
                            run.finished = True
                            for q in list(run.subscribers):
                                q.put_nowait(None)
                            run.done_event.set()

                task = asyncio.create_task(_bg())
                run.task = task
                self._background_runs.add(task)
                task.add_done_callback(_on_regen_task_done)
                bg_launched = True
                return run, queue
            except BaseException:
                if not bg_launched and recalled_ids:
                    if registered_current_turn is not None:
                        self._finish_room_turn(room_key, registered_current_turn)
                    if created_run is not None:
                        room_runs = self._room_runs.get(room_key)
                        if room_runs is not None and created_run in room_runs:
                            room_runs.remove(created_run)
                            if not room_runs:
                                self._room_runs.pop(room_key, None)
                        created_run.finished = True
                        for q in list(created_run.subscribers):
                            q.put_nowait(None)
                        created_run.done_event.set()
                    comp_affected = _dedupe_str_ids(
                        [*sorted(recalled_affected_chars), *target_char_ids, *visible_char_ids]
                    )
                    comp_task = asyncio.create_task(
                        self._restore_recalled_messages_for_run(
                            run=None,
                            room_key=room_key,
                            message_ids=recalled_ids,
                            affected_char_ids=comp_affected,
                            image_links=recalled_image_links,
                            expected_world_id=(
                                regen_origin_world_id if regen_world_guarded else None
                            ),
                            expected_world_created_at=(
                                regen_origin_world_created_at if regen_world_guarded else None
                            ),
                        )
                    )
                    try:
                        await _await_shielded(comp_task)
                    except BaseException as comp_exc:  # noqa: BLE001
                        logger.error(
                            "Failed compensating atomic recall after start_regenerate setup failure: "
                            "room_key=%s ids=%s err_type=%s",
                            room_key,
                            recalled_ids,
                            type(comp_exc).__name__,
                        )
                raise

    async def regenerate_message(
        self,
        message_id: int,
        *,
        extra_dynamic: dict[str, str] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Recall the previous AI reply (bumping input_epoch + cancelling pending summarization) and regenerate."""
        run, queue = await self.start_regenerate(
            message_id,
            extra_dynamic=extra_dynamic,
        )
        async for evt in self.iter_run_events(run, queue):
            yield evt

    async def run_wakeup_catchup_turn(
        self,
        *,
        character_id: str,
        room_key: str,
        unread_messages: list[dict[str, Any]],
        sleep_state: str = "awake",
        transition_label: str = "刚睡醒",
    ) -> dict[str, Any]:
        """Generate a main-pipeline catchup reply for phone messages missed while asleep (Scheme 1A)."""
        def _result(
            status: str,
            reason: str,
            *,
            message_id: int | None = None,
            seq: int | None = None,
            content: str = "",
        ) -> dict[str, Any]:
            return {
                "status": status,
                "reason": reason,
                "message_id": message_id,
                "seq": seq,
                "content": content,
                "room_key": room_key,
                "character_id": character_id,
            }

        try:
            clean_char_id = str(character_id or "").strip()
            clean_room_key = str(room_key or "").strip()
            if not clean_char_id or not clean_room_key.startswith("phone:"):
                logger.warning(
                    "Wakeup catchup skipped due to invalid target: char=%r room_key=%r",
                    character_id,
                    room_key,
                )
                return _result("skipped", "invalid_target")

            char_row = await self.db.fetchone(
                "SELECT id, name, enabled FROM characters WHERE id = ?",
                (clean_char_id,),
            )
            if char_row is None:
                logger.info(
                    "Wakeup catchup skipped: character_id=%s not found (room_key=%s)",
                    clean_char_id,
                    clean_room_key,
                )
                return _result("skipped", "character_not_found")
            if not bool(char_row["enabled"]):
                logger.info(
                    "Wakeup catchup skipped: character_id=%s is disabled (room_key=%s)",
                    clean_char_id,
                    clean_room_key,
                )
                return _result("skipped", "character_disabled")

            state_row = await self.db.fetchone(
                "SELECT sleep_state FROM character_states WHERE character_id = ?",
                (clean_char_id,),
            )
            current_sleep_state = (
                str(state_row["sleep_state"] or "awake")
                if state_row is not None
                else str(sleep_state or "awake")
            )
            if current_sleep_state == "asleep":
                logger.info(
                    "Wakeup catchup skipped: character_id=%s is still asleep (room_key=%s); preserving pending",
                    clean_char_id,
                    clean_room_key,
                )
                return _result("skipped", "character_still_asleep")

            valid_unread = [m for m in (unread_messages or []) if isinstance(m, dict)]
            if not valid_unread:
                await self._clear_wakeup_pending(clean_char_id, clean_room_key, up_to_seq=None)
                logger.info(
                    "Wakeup catchup skipped: empty unread_messages for char=%s room_key=%s; cleared pending",
                    clean_char_id,
                    clean_room_key,
                )
                return _result("skipped", "no_unread_messages")

            unread_seqs: list[int] = []
            for item in valid_unread:
                if item.get("seq") is not None:
                    try:
                        unread_seqs.append(int(item["seq"]))
                    except (TypeError, ValueError):
                        continue
            max_unread_seq = max(unread_seqs) if unread_seqs else 0

            latest_unread_msg_id: int | None = None
            sorted_unread = sorted(
                valid_unread,
                key=lambda item: int(item["seq"]) if str(item.get("seq") or "").isdigit() else -1,
            )
            for item in reversed(sorted_unread):
                if item.get("id") is not None:
                    try:
                        latest_unread_msg_id = int(item["id"])
                        break
                    except (TypeError, ValueError):
                        continue

            lock = self._get_room_lock(clean_room_key)
            async with lock:
                locked_char = await self.db.fetchone(
                    "SELECT enabled FROM characters WHERE id = ?",
                    (clean_char_id,),
                )
                if locked_char is None or not bool(locked_char["enabled"]):
                    logger.info(
                        "Wakeup catchup skipped inside room lock: char=%s is disabled or missing (room_key=%s)",
                        clean_char_id,
                        clean_room_key,
                    )
                    return _result("skipped", "character_disabled")
                locked_state = await self.db.fetchone(
                    "SELECT sleep_state FROM character_states WHERE character_id = ?",
                    (clean_char_id,),
                )
                if locked_state is not None and str(locked_state["sleep_state"] or "awake") == "asleep":
                    logger.info(
                        "Wakeup catchup skipped inside room lock: char=%s is asleep (room_key=%s); preserving pending",
                        clean_char_id,
                        clean_room_key,
                    )
                    return _result("skipped", "character_still_asleep")

                if max_unread_seq > 0:
                    replied_row = await self.db.fetchone(
                        """
                        SELECT id, seq FROM timeline_messages
                        WHERE room_key = ?
                          AND sender_type = 'character'
                          AND sender_id = ?
                          AND recalled_at IS NULL
                          AND seq > ?
                        ORDER BY seq DESC
                        LIMIT 1
                        """,
                        (clean_room_key, clean_char_id, max_unread_seq),
                    )
                    if replied_row is not None:
                        replied_seq = int(replied_row["seq"])
                        await self._clear_wakeup_pending(
                            clean_char_id,
                            clean_room_key,
                            up_to_seq=replied_seq,
                        )
                        logger.info(
                            "Wakeup catchup skipped (already_replied): char=%s room_key=%s reply_seq=%d > max_unread_seq=%d",
                            clean_char_id,
                            clean_room_key,
                            replied_seq,
                            max_unread_seq,
                        )
                        return _result(
                            "skipped",
                            "already_replied",
                            message_id=int(replied_row["id"]),
                            seq=replied_seq,
                        )

                if clean_room_key == "phone:group":
                    enabled_rows = await self.db.fetchall(
                        "SELECT id FROM characters WHERE enabled = 1 ORDER BY sort_order ASC, id ASC"
                    )
                    visible_char_ids = _dedupe_str_ids(
                        [str(r["id"]) for r in enabled_rows] + [clean_char_id]
                    )
                else:
                    visible_char_ids = [clean_char_id]

                label = str(transition_label or "").strip() or "刚睡醒"
                wakeup_hint = (
                    f"【刚刚睡醒看手机】你刚刚醒来（{label}），看到手机里你在熟睡期间错过的未读消息。"
                    "请以刚睡醒的自然口吻结合完整上下文（含图片）一次性回应；如在群聊中请分清各人发言再自然接话。"
                )
                extra_dynamic = {"live_state": wakeup_hint}

                run = _RoomGenerationRun(
                    run_id=f"run_{uuid.uuid4().hex[:12]}",
                    room_key=clean_room_key,
                    channel="phone",
                    kind="wakeup_catchup",
                )
                self._room_runs.setdefault(clean_room_key, []).append(run)

                outcome: dict[str, Any] = {}
                error_code = ""
                error_msg = ""
                try:
                    async for evt in self._execute_single_character_turn(
                        char_id=clean_char_id,
                        channel="phone",
                        room_key=clean_room_key,
                        room_id=None,
                        visible_char_ids=visible_char_ids,
                        extra_dynamic=extra_dynamic,
                        cancel_event=run.cancel_event,
                        cancel_reason_getter=lambda: run.cancel_reason,
                        is_followup=False,
                        outcome=outcome,
                        trigger_message_id=latest_unread_msg_id,
                        merged_from_superseded=len(valid_unread) > 1,
                        allow_immediate_move=False,
                    ):
                        await self._emit_run_event(run, evt)
                        if evt.get("type") == "error":
                            error_code = str(evt.get("code") or "")
                            error_msg = str(evt.get("message") or "")
                finally:
                    await self._finalize_run(run)

                saved_msg = outcome.get("saved_msg")
                if isinstance(saved_msg, dict) and saved_msg.get("id") is not None:
                    saved_id = int(saved_msg["id"])
                    saved_seq = int(saved_msg["seq"])
                    saved_content = str(saved_msg.get("content") or "")
                    logger.info(
                        "Wakeup catchup replied: char=%s room_key=%s sleep_state=%s unread=%d msg_id=%d seq=%d",
                        clean_char_id,
                        clean_room_key,
                        current_sleep_state,
                        len(valid_unread),
                        saved_id,
                        saved_seq,
                    )
                    return _result(
                        "replied",
                        "ok",
                        message_id=saved_id,
                        seq=saved_seq,
                        content=saved_content,
                    )

                if outcome.get("silent"):
                    await self._clear_wakeup_pending(
                        clean_char_id,
                        clean_room_key,
                        up_to_seq=max_unread_seq if max_unread_seq > 0 else None,
                    )
                    logger.info(
                        "Wakeup catchup stayed [SILENT]: char=%s room_key=%s; cleared pending up_to_seq=%s",
                        clean_char_id,
                        clean_room_key,
                        max_unread_seq or None,
                    )
                    return _result("skipped", "character_silent")

                if run.stopped or run.cancel_reason == "stopped_by_user":
                    await self._clear_wakeup_pending(
                        clean_char_id,
                        clean_room_key,
                        up_to_seq=max_unread_seq if max_unread_seq > 0 else None,
                    )
                    logger.info(
                        "Wakeup catchup stopped by user: char=%s room_key=%s; cleared pending up_to_seq=%s",
                        clean_char_id,
                        clean_room_key,
                        max_unread_seq or None,
                    )
                    return _result("skipped", "stopped")

                fail_reason = error_code or error_msg or "generation_failed"
                logger.warning(
                    "Wakeup catchup failed: char=%s room_key=%s reason=%s",
                    clean_char_id,
                    clean_room_key,
                    fail_reason,
                )
                return _result("failed", fail_reason)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Unhandled exception in run_wakeup_catchup_turn: char=%s room_key=%s err_type=%s",
                character_id,
                room_key,
                type(exc).__name__,
            )
            return _result("failed", f"exception:{exc}")

    async def run_tv_companion_turn(
        self,
        *,
        world_id: str,
        room_id: str,
        trigger_context: str,
        is_auto: bool = False,
        max_speakers: int = 1,
        cancel_event: asyncio.Event | None = None,
        tv_tag: dict[str, str] | None = None,
        ephemeral_images: list[dict[str, str]] | None = None,
        user_note: str | None = None,
        recent_speakers: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run a watch-together companion reaction turn with strict active-world, sleep isolation,
        non-blocking auto lock check, single-frame billing cap, and instant cancellation."""
        clean_world_id = str(world_id or "").strip()
        clean_room_id = str(room_id or "").strip()
        if not clean_room_id:
            return {"status": "skipped", "reason": "invalid_room", "speakers": []}

        active_world_id = await get_active_world_id(self.db)
        if clean_world_id and clean_world_id != active_world_id:
            logger.info(
                "TV companion turn skipped (inactive_world): target_world=%s active_world=%s room=%s",
                clean_world_id,
                active_world_id,
                clean_room_id,
            )
            return {"status": "skipped", "reason": "inactive_world", "speakers": []}

        room_row = await self.db.fetchone(
            """
            SELECT r.id, r.enabled AS room_enabled, tp.enabled AS place_enabled,
                   w.created_at AS world_created_at
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            JOIN worlds w ON w.id = tp.world_id
            WHERE r.id = ? AND tp.world_id = ?
            """,
            (clean_room_id, active_world_id),
        )
        if room_row is None or not (bool(room_row["room_enabled"]) and bool(room_row["place_enabled"])):
            logger.info(
                "TV companion turn skipped (room_not_in_active_world): world=%s room=%s",
                active_world_id,
                clean_room_id,
            )
            return {"status": "skipped", "reason": "room_not_in_active_world", "speakers": []}
        tv_origin_world_created_at = str(room_row["world_created_at"] or "").strip() or None

        if cancel_event is not None and cancel_event.is_set():
            return {"status": "skipped", "reason": "cancelled", "speakers": []}

        room_key = f"room:{clean_room_id}"
        present_char_ids = await self.resolve_in_person_room_char_ids(
            room_id=clean_room_id,
            room_key=room_key,
            requested_char_ids=[],
        )
        # Pass empty content to sleep isolation so video titles/subtitles can NEVER falsely wake sleeping residents.
        visible_char_ids, awake_char_ids, _ = await self._evaluate_in_person_sleep_isolation(
            room_id=clean_room_id,
            room_key=room_key,
            present_char_ids=present_char_ids,
            content="",
        )
        if not awake_char_ids:
            logger.info(
                "TV companion turn skipped (no_awake_residents): world=%s room=%s present=%s",
                active_world_id,
                clean_room_id,
                present_char_ids,
            )
            return {"status": "skipped", "reason": "no_awake_residents", "speakers": []}

        lock = self._get_room_lock(room_key)
        if is_auto and lock.locked():
            logger.info(
                "Auto TV companion turn skipped because room_lock is busy: room_key=%s",
                room_key,
            )
            return {"status": "skipped", "reason": "room_busy", "speakers": []}

        effective_cancel = cancel_event if cancel_event is not None else asyncio.Event()
        eff_max_speakers = max(1, int(max_speakers or 1))
        clean_note = str(user_note or "").strip()
        clean_trigger = str(trigger_context or "").strip()
        clean_recent_speakers = [str(s).strip() for s in (recent_speakers or []) if str(s).strip()]

        # Separate trailing speaker-rotation hint so AirCoordinator Level 3 alias matching
        # never misinterprets the previous speaker's name as an explicit mention, while
        # Level 4 Judge still receives the rotation hint via user_message.
        rotation_marker = "；上一轮电视搭话的是 "
        judge_trigger_core = clean_trigger
        rotation_hint = ""
        if rotation_marker in clean_trigger:
            core_part, tail_part = clean_trigger.rsplit(rotation_marker, 1)
            judge_trigger_core = core_part.strip()
            rotation_hint = f"上一轮电视搭话的是 {tail_part.strip()}"
        judge_user_message = (
            f"{clean_note}；{rotation_hint}"
            if (clean_note and rotation_hint)
            else (clean_note or rotation_hint)
        )

        async with lock:
            if effective_cancel.is_set():
                return {"status": "skipped", "reason": "cancelled", "speakers": []}

            if await get_active_world_id(self.db) != active_world_id:
                return {"status": "skipped", "reason": "inactive_world", "speakers": []}

            present_char_ids = await self.resolve_in_person_room_char_ids(
                room_id=clean_room_id,
                room_key=room_key,
                requested_char_ids=[],
            )
            visible_char_ids, awake_char_ids, _ = await self._evaluate_in_person_sleep_isolation(
                room_id=clean_room_id,
                room_key=room_key,
                present_char_ids=present_char_ids,
                content="",
            )
            if not awake_char_ids:
                return {"status": "skipped", "reason": "no_awake_residents", "speakers": []}

            awake_set = set(awake_char_ids)
            selected_targets: list[str]
            if self.air_coordinator is not None:
                decide_kwargs: dict[str, Any] = {
                    "room_key": room_key,
                    "user_message": judge_user_message,
                    "present_characters": list(awake_char_ids),
                }
                if _accepts_kwarg(self.air_coordinator.decide_speakers, "trigger_context"):
                    decide_kwargs["trigger_context"] = judge_trigger_core or clean_trigger
                if _accepts_kwarg(self.air_coordinator.decide_speakers, "cancel_event"):
                    decide_kwargs["cancel_event"] = effective_cancel
                decision = await self.air_coordinator.decide_speakers(**decide_kwargs)

                if decision.level == "cancelled" or effective_cancel.is_set():
                    return {"status": "skipped", "reason": "cancelled", "speakers": []}

                selected_targets = [
                    cid for cid in (decision.targets or []) if cid in awake_set
                ][:eff_max_speakers]
                if (
                    is_auto
                    and len(awake_char_ids) >= 2
                    and decision.level == "fallback_recent"
                    and clean_recent_speakers
                    and len(selected_targets) == 1
                    and selected_targets[0] == clean_recent_speakers[-1]
                ):
                    last_seen_idx = {cid: idx for idx, cid in enumerate(clean_recent_speakers)}
                    alt_candidates = sorted(
                        (cid for cid in awake_char_ids if cid != clean_recent_speakers[-1]),
                        key=lambda cid: last_seen_idx.get(cid, -1),
                    )
                    if alt_candidates:
                        logger.info(
                            "TV companion rotated fallback_recent speaker from %s to %s in room_key=%s",
                            selected_targets[0],
                            alt_candidates[0],
                            room_key,
                        )
                        selected_targets = [alt_candidates[0]]
                if not selected_targets:
                    if is_auto:
                        return {"status": "skipped", "reason": "air_silent", "speakers": []}
                    selected_targets = awake_char_ids[:1]
            else:
                selected_targets = awake_char_ids[:eff_max_speakers]

            if effective_cancel.is_set():
                return {"status": "skipped", "reason": "cancelled", "speakers": []}

            effective_tv_tag = tv_tag or await self._resolve_active_tv_tag(
                channel="in_person",
                room_id=clean_room_id,
                world_id=active_world_id,
            )
            dynamic_live_state = judge_trigger_core or clean_trigger
            tv_extra_dynamic: dict[str, str] | None = (
                {"live_state": dynamic_live_state} if dynamic_live_state else None
            )

            run = _RoomGenerationRun(
                run_id=f"run_{uuid.uuid4().hex[:12]}",
                room_key=room_key,
                channel="in_person",
                kind="tv_companion",
                cancel_event=effective_cancel,
            )
            self._room_runs.setdefault(room_key, []).append(run)

            spoken_ids: list[str] = []
            saved_message_ids: list[int] = []
            aborted_any = False

            try:
                for speaker_idx, char_id in enumerate(selected_targets):
                    if effective_cancel.is_set():
                        aborted_any = True
                        break
                    # Strictly pass ephemeral_images ONLY to the first speaker (speaker_idx == 0).
                    speaker_images = (
                        list(ephemeral_images)
                        if (speaker_idx == 0 and ephemeral_images)
                        else None
                    )
                    outcome: dict[str, Any] = {}
                    async for evt in self._execute_single_character_turn(
                        char_id=char_id,
                        channel="in_person",
                        room_key=room_key,
                        room_id=clean_room_id,
                        visible_char_ids=list(visible_char_ids),
                        extra_dynamic=tv_extra_dynamic,
                        cancel_event=effective_cancel,
                        cancel_reason_getter=lambda: run.cancel_reason or "tv_companion_cancelled",
                        is_followup=False,
                        outcome=outcome,
                        trigger_message_id=None,
                        merged_from_superseded=False,
                        ephemeral_images=speaker_images,
                        tv_tag=effective_tv_tag,
                        is_tv_companion=True,
                        tv_user_note=clean_note,
                        skip_schedule_revisor=True,
                        allow_immediate_move=False,
                        expected_world_id=active_world_id,
                        expected_world_created_at=tv_origin_world_created_at,
                    ):
                        await self._emit_run_event(run, evt)

                    if outcome.get("aborted"):
                        aborted_any = True
                        break
                    saved_msg = outcome.get("saved_msg")
                    if not outcome.get("silent") and isinstance(saved_msg, dict) and saved_msg.get("id") is not None:
                        spoken_ids.append(char_id)
                        saved_message_ids.append(int(saved_msg["id"]))
            finally:
                await self._finalize_run(run)

            if spoken_ids:
                res: dict[str, Any] = {
                    "status": "triggered",
                    "speakers": spoken_ids,
                    "message_ids": saved_message_ids,
                }
                if aborted_any:
                    res["reason"] = "cancelled_partial"
                return res
            if aborted_any or effective_cancel.is_set():
                return {"status": "skipped", "reason": "cancelled", "speakers": []}
            return {"status": "skipped", "reason": "all_silent", "speakers": []}

    async def run_room_encounter_turn(
        self,
        ctx: EncounterTriggerContext,
        *,
        wait_if_busy_sec: float = 0.0,
        pre_run_check: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        """Run a natural in-room proactive opening turn when a character enters the user's room.

        Strictly emits standard in-room streaming WS events (`chat.character_start` / `chat.delta` /
        `chat.character_done` / `message.new` / `chat.done`) and NEVER dispatches external mobile pushes.
        Yields immediately (0 blocking) when the user sends a message in the same room.
        """
        clean_room_id = str(getattr(ctx, "to_room_id", "") or "").strip()
        char_id = str(getattr(ctx, "character_id", "") or "").strip()
        if not clean_room_id or not char_id:
            logger.info("Room encounter turn skipped (invalid_context): ctx=%r", ctx)
            return {"status": "skipped", "message_id": None, "reason": "invalid_context", "spoken": False}

        room_key = str(getattr(ctx, "room_key", "") or f"room:{clean_room_id}").strip()
        wait_s = max(0.0, float(wait_if_busy_sec or 0.0))
        lock = self._get_room_lock(room_key)

        if wait_s <= 0.0 and self.is_room_busy(room_key):
            logger.info(
                "Room encounter turn skipped (room_busy): char=%s room_key=%s kind=%s",
                char_id,
                room_key,
                getattr(ctx, "kind", None),
            )
            return {"status": "skipped", "message_id": None, "reason": "room_busy", "spoken": False}

        cancel_event = asyncio.Event()
        entry_holder: list[_ActiveEncounterEntry] = []

        def _get_cancel_reason() -> str:
            if entry_holder and entry_holder[0].cancel_reason:
                return entry_holder[0].cancel_reason
            return "user_room_message"

        def _mark_commit_started() -> None:
            if entry_holder:
                entry_holder[0].commit_started = True

        async def _default_presence_check() -> tuple[bool, str]:
            raw_user_room = await self.db.get_config("user_room_id", None)
            live_user_room = str(raw_user_room or "").strip() if isinstance(raw_user_room, str) else ""
            if live_user_room != clean_room_id:
                return True, "user_left_room"
            arrived_at = float(getattr(ctx, "arrived_at", 0.0) or 0.0)
            if arrived_at > 0.0:
                enc_wid, enc_wca = await resolve_active_world_context(self.db)
                user_rows = await self.db.fetchall(
                    """
                    SELECT id, seq, channel, room_id, room_key, metadata_json, created_at
                    FROM timeline_messages
                    WHERE room_key = ?
                      AND sender_type = 'user'
                      AND recalled_at IS NULL
                    ORDER BY seq DESC
                    LIMIT 10
                    """,
                    (room_key,),
                )
                u_rmap, u_smap = await self._resolve_row_world_maps(
                    user_rows,
                    active_world_id=enc_wid,
                )
                for user_row in user_rows:
                    ok_world, _wreason = self._row_matches_active_world(
                        user_row,
                        active_world_id=enc_wid,
                        active_world_created_at=enc_wca,
                        room_world_map=u_rmap,
                        scene_world_map=u_smap,
                    )
                    if not ok_world:
                        continue
                    msg_dt = _parse_iso_utc(user_row["created_at"])
                    if msg_dt is not None and msg_dt.timestamp() >= arrived_at:
                        return True, "user_spoke_after_arrival"
                    break
            state_row = await self.db.fetchone(
                """
                SELECT c.enabled, cs.room_id, cs.sleep_state
                FROM characters c
                LEFT JOIN character_states cs ON cs.character_id = c.id
                WHERE c.id = ?
                """,
                (char_id,),
            )
            if state_row is None or not bool(state_row["enabled"]):
                return True, "character_disabled_or_missing"
            if str(state_row["room_id"] or "").strip() != clean_room_id:
                return True, "character_left_room"
            if str(state_row["sleep_state"] or "awake").strip().lower() == "asleep":
                return True, "character_asleep"
            return False, ""

        async def _invoke_encounter_check() -> tuple[bool, str]:
            if callable(pre_run_check):
                try:
                    sig = inspect.signature(pre_run_check)
                    positional = [
                        p
                        for p in sig.parameters.values()
                        if p.kind
                        in (
                            inspect.Parameter.POSITIONAL_ONLY,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            inspect.Parameter.VAR_POSITIONAL,
                        )
                    ]
                    chk_res = pre_run_check(ctx) if positional else pre_run_check()
                except (TypeError, ValueError):
                    chk_res = pre_run_check(ctx)
                if inspect.isawaitable(chk_res):
                    chk_res = await chk_res
                abort, abort_reason = chk_res
                return bool(abort), str(abort_reason or "")
            return await _default_presence_check()

        async def _acquire_lock_or_cancel() -> str:
            if cancel_event.is_set():
                return "cancelled"
            lock_task = asyncio.create_task(lock.acquire())
            cancel_task = asyncio.create_task(cancel_event.wait())
            try:
                done, pending = await asyncio.wait(
                    {lock_task, cancel_task},
                    timeout=wait_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

                if lock_task in done and not lock_task.cancelled() and lock_task.exception() is None:
                    if cancel_event.is_set():
                        lock.release()
                        return "cancelled"
                    return "acquired"
                if cancel_event.is_set():
                    return "cancelled"
                return "timeout"
            except BaseException:
                for t in (lock_task, cancel_task):
                    if not t.done():
                        t.cancel()
                await asyncio.gather(lock_task, cancel_task, return_exceptions=True)
                if lock_task.done() and not lock_task.cancelled() and lock_task.exception() is None:
                    if lock.locked():
                        lock.release()
                raise

        async def _execute_encounter() -> dict[str, Any]:
            acquired = False
            outcome: dict[str, Any] = {}
            run: _RoomGenerationRun | None = None
            try:
                if wait_s <= 0.0:
                    if self.is_room_busy(room_key):
                        logger.info(
                            "Room encounter turn skipped (room_busy): char=%s room_key=%s kind=%s",
                            char_id,
                            room_key,
                            getattr(ctx, "kind", None),
                        )
                        return {
                            "status": "skipped",
                            "message_id": None,
                            "reason": "room_busy",
                            "spoken": False,
                        }
                    await lock.acquire()
                    acquired = True
                else:
                    acq_status = await _acquire_lock_or_cancel()
                    if acq_status == "cancelled":
                        cancel_reason = _get_cancel_reason()
                        logger.info(
                            "Room encounter turn cancelled while waiting for room lock: "
                            "char=%s room_key=%s kind=%s reason=%s",
                            char_id,
                            room_key,
                            getattr(ctx, "kind", None),
                            cancel_reason,
                        )
                        return {
                            "status": "cancelled",
                            "message_id": None,
                            "reason": cancel_reason,
                            "spoken": False,
                        }
                    if acq_status != "acquired":
                        logger.info(
                            "Room encounter turn skipped (room_busy_timeout after %.1fs): "
                            "char=%s room_key=%s kind=%s",
                            wait_s,
                            char_id,
                            room_key,
                            getattr(ctx, "kind", None),
                        )
                        return {
                            "status": "skipped",
                            "message_id": None,
                            "reason": "room_busy_timeout",
                            "spoken": False,
                        }
                    acquired = True

                if cancel_event.is_set():
                    cancel_reason = _get_cancel_reason()
                    logger.info(
                        "Room encounter turn cancelled after lock acquisition: char=%s room_key=%s reason=%s",
                        char_id,
                        room_key,
                        cancel_reason,
                    )
                    return {
                        "status": "cancelled",
                        "message_id": None,
                        "reason": cancel_reason,
                        "spoken": False,
                    }

                abort, abort_reason = await _invoke_encounter_check()
                if abort:
                    logger.info(
                        "Room encounter turn aborted by pre_run_check (%s): char=%s room_key=%s kind=%s",
                        abort_reason,
                        char_id,
                        room_key,
                        getattr(ctx, "kind", None),
                    )
                    return {
                        "status": "skipped",
                        "message_id": None,
                        "reason": str(abort_reason or "pre_run_check_aborted"),
                        "spoken": False,
                    }

                raw_user_persona = await self.db.get_config("user_persona", None)
                user_name = (
                    str(raw_user_persona.get("name") or "").strip()
                    if isinstance(raw_user_persona, dict)
                    else ""
                )
                present_char_ids = await self.resolve_in_person_room_char_ids(
                    room_id=clean_room_id,
                    room_key=room_key,
                    requested_char_ids=[],
                )
                if char_id not in present_char_ids:
                    logger.info(
                        "Room encounter turn skipped (character_not_in_room): char=%s room_key=%s present=%s",
                        char_id,
                        room_key,
                        present_char_ids,
                    )
                    return {
                        "status": "skipped",
                        "message_id": None,
                        "reason": "character_not_in_room",
                        "spoken": False,
                    }
                visible_char_ids, awake_char_ids, _ = await self._evaluate_in_person_sleep_isolation(
                    room_id=clean_room_id,
                    room_key=room_key,
                    present_char_ids=present_char_ids,
                    content="",
                )
                if char_id not in awake_char_ids:
                    logger.info(
                        "Room encounter turn skipped (character_asleep): char=%s room_key=%s awake=%s",
                        char_id,
                        room_key,
                        awake_char_ids,
                    )
                    return {
                        "status": "skipped",
                        "message_id": None,
                        "reason": "character_asleep",
                        "spoken": False,
                    }

                live_state_note = build_encounter_live_state_note(ctx, user_name)
                cue_text = build_encounter_cue(ctx, user_name)
                encounter_meta = {
                    "encounter": {
                        "kind": str(getattr(ctx, "kind", "") or "casual"),
                        "source": str(getattr(ctx, "source", "") or ""),
                    }
                }

                run = _RoomGenerationRun(
                    run_id=f"run_{uuid.uuid4().hex[:12]}",
                    room_key=room_key,
                    channel="in_person",
                    kind="room_encounter",
                    cancel_event=cancel_event,
                )
                self._room_runs.setdefault(room_key, []).append(run)
                try:
                    async for evt in self._execute_single_character_turn(
                        char_id=char_id,
                        channel="in_person",
                        room_key=room_key,
                        room_id=clean_room_id,
                        visible_char_ids=list(visible_char_ids),
                        extra_dynamic={"live_state": live_state_note},
                        cancel_event=cancel_event,
                        cancel_reason_getter=lambda: run.cancel_reason or _get_cancel_reason(),
                        is_followup=False,
                        outcome=outcome,
                        trigger_message_id=None,
                        merged_from_superseded=False,
                        is_proactive=True,
                        skip_schedule_revisor=True,
                        message_metadata=encounter_meta,
                        allow_silent=True,
                        encounter_cue=cue_text,
                        allow_immediate_move=False,
                        pre_commit_check=_invoke_encounter_check,
                        on_commit_start=_mark_commit_started,
                    ):
                        await self._emit_run_event(run, evt)
                except asyncio.CancelledError:
                    if cancel_event.is_set():
                        cancel_reason = _get_cancel_reason()
                        run.cancel_reason = run.cancel_reason or cancel_reason
                        if run.cancel_reason == "stopped_by_user":
                            run.stopped = True
                        else:
                            run.superseded = True
                        logger.info(
                            "Room encounter turn task preempted mid-flight: char=%s room_key=%s reason=%s",
                            char_id,
                            room_key,
                            run.cancel_reason,
                        )
                    else:
                        raise
                finally:
                    await self._finalize_run(run)

                # Post-commit consistency: once the message is genuinely committed to DB,
                # ALWAYS report replied + message_id even if cancellation arrived afterwards.
                saved_msg = outcome.get("saved_msg")
                if isinstance(saved_msg, dict) and saved_msg.get("id") is not None:
                    return {
                        "status": "replied",
                        "message_id": int(saved_msg["id"]),
                        "reason": None,
                        "spoken": True,
                    }
                if cancel_event.is_set():
                    cancel_reason = run.cancel_reason or _get_cancel_reason()
                    return {
                        "status": "cancelled",
                        "message_id": None,
                        "reason": cancel_reason,
                        "spoken": False,
                    }
                if outcome.get("silent"):
                    return {
                        "status": "all_silent",
                        "message_id": None,
                        "reason": "silent",
                        "silent": True,
                        "spoken": False,
                    }
                if outcome.get("aborted"):
                    return {
                        "status": "skipped",
                        "message_id": None,
                        "reason": str(outcome.get("abort_reason") or "turn_aborted"),
                        "spoken": False,
                    }
                return {
                    "status": "skipped",
                    "message_id": None,
                    "reason": "no_message_saved",
                    "spoken": False,
                }
            except asyncio.CancelledError:
                saved_msg = outcome.get("saved_msg")
                if isinstance(saved_msg, dict) and saved_msg.get("id") is not None:
                    return {
                        "status": "replied",
                        "message_id": int(saved_msg["id"]),
                        "reason": None,
                        "spoken": True,
                    }
                if cancel_event.is_set():
                    cancel_reason = _get_cancel_reason()
                    logger.info(
                        "Room encounter turn cancelled and released room lock immediately: "
                        "char=%s room_key=%s reason=%s",
                        char_id,
                        room_key,
                        cancel_reason,
                    )
                    return {
                        "status": "cancelled",
                        "message_id": None,
                        "reason": cancel_reason,
                        "spoken": False,
                    }
                raise
            finally:
                if acquired and lock.locked():
                    lock.release()

        enc_task = asyncio.create_task(
            _execute_encounter(),
            name=f"room-encounter-turn-{room_key}-{char_id}",
        )
        entry = _ActiveEncounterEntry(task=enc_task, cancel_event=cancel_event, character_id=char_id)
        entry_holder.append(entry)
        self._encounter_tasks.setdefault(room_key, set()).add(entry)
        try:
            return await enc_task
        except asyncio.CancelledError:
            if not entry.commit_started:
                cancel_event.set()
                if not enc_task.done():
                    enc_task.cancel()
            if not enc_task.done():
                await asyncio.shield(asyncio.gather(enc_task, return_exceptions=True))
            raise
        finally:
            bucket = self._encounter_tasks.get(room_key)
            if bucket is not None:
                bucket.discard(entry)
                if not bucket:
                    self._encounter_tasks.pop(room_key, None)

    # ------------------------------------------------------------------
    # Multi-character response scheduling (serial default / parallel opt-in)
    # ------------------------------------------------------------------

    async def _execute_parallel_character_turns(
        self,
        *,
        targets: list[str],
        channel: str,
        room_key: str,
        room_id: str | None,
        visible_char_ids: list[str],
        extra_dynamic: dict[str, str] | None,
        cancel_event: asyncio.Event | None,
        cancel_reason_getter: Callable[[], str | None] | None,
        outcomes: list[dict[str, Any]],
        trigger_message_id: int | None = None,
        merged_from_superseded: bool = False,
        first_speaker_ephemeral_images: list[dict[str, str]] | None = None,
        tv_tag: dict[str, str] | None = None,
        allow_immediate_move: bool = False,
        defer_post_turn_decision: bool = False,
        run_state: _RoomGenerationRun | None = None,
        world_guarded: bool | None = None,
        preserve_world_metadata: dict[str, Any] | None = None,
        expected_world_id: str | None = None,
        expected_world_created_at: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Launch all target characters concurrently and interleave their stream events via a shared queue."""
        event_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        per_char_outcomes: dict[str, dict[str, Any]] = {cid: {} for cid in targets}
        for cid in targets:
            outcomes.append(per_char_outcomes[cid])

        async def _worker(cid: str, speaker_idx: int) -> None:
            outcome = per_char_outcomes[cid]
            speaker_images = (
                list(first_speaker_ephemeral_images)
                if (speaker_idx == 0 and first_speaker_ephemeral_images)
                else None
            )
            single_gen = self._execute_single_character_turn(
                char_id=cid,
                channel=channel,
                room_key=room_key,
                room_id=room_id,
                visible_char_ids=visible_char_ids,
                extra_dynamic=extra_dynamic,
                cancel_event=cancel_event,
                cancel_reason_getter=cancel_reason_getter,
                is_followup=False,
                outcome=outcome,
                trigger_message_id=trigger_message_id,
                merged_from_superseded=merged_from_superseded,
                ephemeral_images=speaker_images,
                tv_tag=tv_tag,
                allow_immediate_move=bool(allow_immediate_move and trigger_message_id is not None),
                defer_post_turn_decision=defer_post_turn_decision,
                run_state=run_state,
                world_guarded=world_guarded,
                preserve_world_metadata=preserve_world_metadata,
                expected_world_id=expected_world_id,
                expected_world_created_at=expected_world_created_at,
            )
            try:
                async for evt in single_gen:
                    await event_queue.put(("event", evt))
            except asyncio.CancelledError:
                outcome["aborted"] = True
                raise
            except Exception as exc:
                logger.error(
                    "Unexpected error in parallel turn worker for char=%s err_type=%s",
                    cid,
                    type(exc).__name__,
                )
                outcome["aborted"] = True
                await event_queue.put(
                    (
                        "event",
                        {
                            "type": "error",
                            "character_id": cid,
                            "code": "ERR_LLM_STREAM_FAILED",
                            "message": f"角色并发回复失败：{exc}",
                        },
                    )
                )
            finally:
                with contextlib.suppress(BaseException):
                    await single_gen.aclose()
                await event_queue.put(("worker_done", cid))

        tasks = [asyncio.create_task(_worker(cid, idx)) for idx, cid in enumerate(targets)]
        remaining = len(tasks)
        emitted_cancel_notice = False

        try:
            while remaining > 0:
                kind, payload = await event_queue.get()
                if kind == "worker_done":
                    remaining -= 1
                    continue

                evt = payload
                if evt.get("type") in ("superseded", "stopped"):
                    if not emitted_cancel_notice:
                        emitted_cancel_notice = True
                        yield evt
                    continue

                yield evt
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    async def _run_character_responses(
        self,
        *,
        channel: str,
        room_key: str,
        room_id: str | None,
        visible_char_ids: list[str],
        target_char_ids: list[str],
        extra_dynamic: dict[str, str] | None,
        cancel_event: asyncio.Event | None,
        cancel_reason_getter: Callable[[], str | None] | None = None,
        use_air_coordinator: bool = True,
        user_content: str = "",
        allow_auto_image: bool = True,
        reply_to: dict[str, Any] | None = None,
        trigger_message_id: int | None = None,
        merged_from_superseded: bool = False,
        allow_immediate_move: bool = False,
        run_state: _RoomGenerationRun | None = None,
        world_guarded: bool | None = None,
        preserve_world_metadata: dict[str, Any] | None = None,
        expected_world_id: str | None = None,
        expected_world_created_at: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Execute character responses while guaranteeing deferred post-turn hooks flush on any exit."""
        tracked_outcome_lists: list[list[dict[str, Any]]] = []
        tracked_single_outcomes: list[dict[str, Any]] = []
        inner = self._run_character_responses_inner(
            channel=channel,
            room_key=room_key,
            room_id=room_id,
            visible_char_ids=visible_char_ids,
            target_char_ids=target_char_ids,
            extra_dynamic=extra_dynamic,
            cancel_event=cancel_event,
            cancel_reason_getter=cancel_reason_getter,
            use_air_coordinator=use_air_coordinator,
            user_content=user_content,
            allow_auto_image=allow_auto_image,
            reply_to=reply_to,
            trigger_message_id=trigger_message_id,
            merged_from_superseded=merged_from_superseded,
            allow_immediate_move=allow_immediate_move,
            run_state=run_state,
            world_guarded=world_guarded,
            preserve_world_metadata=preserve_world_metadata,
            expected_world_id=expected_world_id,
            expected_world_created_at=expected_world_created_at,
            _tracked_outcome_lists=tracked_outcome_lists,
            _tracked_single_outcomes=tracked_single_outcomes,
        )
        try:
            async for evt in inner:
                yield evt
        finally:
            try:
                await inner.aclose()
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Ignoring error closing inner character response stream err_type=%s",
                    type(exc).__name__,
                )
            finally:
                for outcome_list in tracked_outcome_lists:
                    self._flush_aborted_turn_deferred_hooks(outcome_list)
                self._flush_aborted_turn_deferred_hooks(tracked_single_outcomes)

    async def _run_character_responses_inner(
        self,
        *,
        channel: str,
        room_key: str,
        room_id: str | None,
        visible_char_ids: list[str],
        target_char_ids: list[str],
        extra_dynamic: dict[str, str] | None,
        cancel_event: asyncio.Event | None,
        cancel_reason_getter: Callable[[], str | None] | None = None,
        use_air_coordinator: bool = True,
        user_content: str = "",
        allow_auto_image: bool = True,
        reply_to: dict[str, Any] | None = None,
        trigger_message_id: int | None = None,
        merged_from_superseded: bool = False,
        allow_immediate_move: bool = False,
        run_state: _RoomGenerationRun | None = None,
        world_guarded: bool | None = None,
        preserve_world_metadata: dict[str, Any] | None = None,
        expected_world_id: str | None = None,
        expected_world_created_at: str | None = None,
        _tracked_outcome_lists: list[list[dict[str, Any]]] | None = None,
        _tracked_single_outcomes: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        effective_allow_move = bool(allow_immediate_move and trigger_message_id is not None)
        deduped_visible = _dedupe_str_ids(list(visible_char_ids))
        deduped_targets = _dedupe_str_ids(list(target_char_ids))
        if isinstance(reply_to, dict):
            reply_to, _ = await self._sanitize_reply_to_for_active_world(
                reply_to,
                room_key=room_key,
                visible_char_ids=deduped_targets or deduped_visible,
                context_label="character_responses",
            )
        effective_room_id = room_id.strip() if isinstance(room_id, str) else ""
        if not effective_room_id and channel == "in_person" and room_key.startswith("room:"):
            effective_room_id = room_key[len("room:") :].strip()

        # P1-R6-02 + P1-R7-01: Lock one immutable `(run_expected_world_id, run_expected_world_created_at)`
        # for ALL sequential, parallel, and followup/banter speakers in this world-guarded turn.
        # NEVER downgrade an explicitly guarded or expected_world_id/provenance-tagged phone:dm:*
        # turn (e.g. regenerating a directed report) solely from `(channel, room_key)`!
        # Only exempt ordinary untagged shared phone DM/group turns.
        clean_preserve_meta: dict[str, Any] | None = (
            dict(preserve_world_metadata)
            if isinstance(preserve_world_metadata, dict) and preserve_world_metadata
            else None
        )
        run_expected_world_id = (
            str(expected_world_id).strip()
            if isinstance(expected_world_id, str) and expected_world_id.strip()
            else None
        )
        run_expected_world_created_at = (
            str(expected_world_created_at).strip()
            if isinstance(expected_world_created_at, str) and expected_world_created_at.strip()
            else None
        )
        if world_guarded is False:
            run_world_guarded = False
            run_expected_world_id = None
            run_expected_world_created_at = None
        elif world_guarded is True:
            run_world_guarded = True
            if not run_expected_world_id:
                (
                    _snap_guarded,
                    snap_wid,
                    snap_wca,
                    _snap_rid,
                ) = await self._snapshot_room_world_incarnation(
                    channel=channel,
                    room_key=room_key,
                    room_id=effective_room_id or room_id,
                    metadata=clean_preserve_meta,
                    allow_room_key_slug_fallback=False,
                )
                if not snap_wid:
                    logger.info(
                        "Aborted character responses (explicitly guarded but missing world incarnation): "
                        "channel=%s room_key=%s room_id=%s",
                        channel,
                        room_key,
                        effective_room_id or room_id,
                    )
                    yield {"type": "superseded", "reason": "stale_world_incarnation"}
                    return
                run_expected_world_id = snap_wid
                run_expected_world_created_at = run_expected_world_created_at or snap_wca
        elif run_expected_world_id:
            run_world_guarded = True
        elif clean_preserve_meta is None and is_ordinary_shared_phone_message(
            channel=channel,
            room_key=room_key,
        ):
            run_world_guarded = False
        else:
            (
                run_world_guarded,
                snap_wid,
                snap_wca,
                _snap_rid,
            ) = await self._snapshot_room_world_incarnation(
                channel=channel,
                room_key=room_key,
                room_id=effective_room_id or room_id,
                metadata=clean_preserve_meta,
            )
            if run_world_guarded:
                if not snap_wid:
                    logger.info(
                        "Aborted character responses (missing/stale room world incarnation): "
                        "channel=%s room_key=%s room_id=%s",
                        channel,
                        room_key,
                        effective_room_id or room_id,
                    )
                    yield {"type": "superseded", "reason": "stale_world_incarnation"}
                    return
                run_expected_world_id = snap_wid
                run_expected_world_created_at = snap_wca

        if run_world_guarded and run_expected_world_id:
            clean_preserve_meta = _merge_preserve_world_metadata(
                None,
                clean_preserve_meta,
                world_guarded=True,
                origin_world_id=run_expected_world_id,
                origin_world_created_at=run_expected_world_created_at,
                channel=channel,
                room_key=room_key,
            )

        turn_tv_tag = await self._resolve_active_tv_tag(
            channel=channel,
            room_id=effective_room_id or None,
        )
        turn_ephemeral_images = await self._resolve_ephemeral_tv_images(
            channel=channel,
            room_id=effective_room_id or None,
        )
        reply_mode = await self._get_multi_char_reply_mode()
        air_active = (
            use_air_coordinator
            and len(deduped_targets) >= 2
            and self.air_coordinator is not None
        )

        # 1v1, regenerate, single awake speaker in group, or no-air-coordinator path
        if not air_active:
            turn_user_text = (
                await self._collect_pending_user_turn_text(
                    room_key,
                    fallback=user_content,
                    visible_char_ids=deduped_targets,
                )
                if (allow_auto_image and self.image_gen_service is not None)
                else ""
            )
            targets = list(deduped_targets)
            use_parallel = len(targets) >= 2 and reply_mode == "parallel"
            if len(targets) == 1:
                mode = "single"
            elif use_parallel:
                mode = "group_parallel"
            else:
                mode = "group_sequential"

            yield {
                "type": "air_decision",
                "targets": targets,
                "mode": mode,
                "reply_mode": reply_mode,
            }

            if use_parallel:
                outcomes: list[dict[str, Any]] = []
                if _tracked_outcome_lists is not None:
                    _tracked_outcome_lists.append(outcomes)
                parallel_gen = self._execute_parallel_character_turns(
                    targets=targets,
                    channel=channel,
                    room_key=room_key,
                    room_id=room_id,
                    visible_char_ids=deduped_visible,
                    extra_dynamic=extra_dynamic,
                    cancel_event=cancel_event,
                    cancel_reason_getter=cancel_reason_getter,
                    outcomes=outcomes,
                    trigger_message_id=trigger_message_id,
                    merged_from_superseded=merged_from_superseded,
                    first_speaker_ephemeral_images=turn_ephemeral_images or None,
                    tv_tag=turn_tv_tag,
                    allow_immediate_move=effective_allow_move,
                    defer_post_turn_decision=True,
                    run_state=run_state,
                    world_guarded=run_world_guarded,
                    preserve_world_metadata=clean_preserve_meta,
                    expected_world_id=run_expected_world_id,
                    expected_world_created_at=run_expected_world_created_at,
                )
                try:
                    async for evt in parallel_gen:
                        yield evt
                finally:
                    await parallel_gen.aclose()
                if cancel_event is not None and cancel_event.is_set():
                    self._flush_aborted_turn_deferred_hooks(outcomes)
                    if cancel_reason_getter and cancel_reason_getter() == "stopped_by_user":
                        yield {"type": "done", "room_key": room_key, "stopped": True}
                    return
                if any(o.get("abort_reason") == "stale_world_incarnation" for o in outcomes) and not any(
                    o.get("saved_msg") is not None for o in outcomes
                ):
                    self._flush_aborted_turn_deferred_hooks(outcomes)
                    return
                self._schedule_room_post_turn_bundle(
                    room_key=room_key,
                    room_char_ids=deduped_targets,
                    outcomes=outcomes,
                    user_text_override=turn_user_text or user_content,
                    channel=channel,
                    allow_auto_image=allow_auto_image,
                    reply_to=reply_to,
                )
                yield {"type": "done", "room_key": room_key}
                return

            seq_outcomes: list[dict[str, Any]] = []
            prior_joint_move: dict[str, Any] | None = None
            for speaker_idx, char_id in enumerate(targets):
                outcome: dict[str, Any] = {}
                if _tracked_single_outcomes is not None:
                    _tracked_single_outcomes.append(outcome)
                speaker_images = (
                    list(turn_ephemeral_images)
                    if (speaker_idx == 0 and turn_ephemeral_images)
                    else None
                )
                speaker_extra_dynamic = extra_dynamic
                if speaker_idx >= 1:
                    speaker_extra_dynamic = dict(extra_dynamic or {})
                    peer_notes: list[str] = []
                    prev_peer = str(speaker_extra_dynamic.get("current_state_peer") or "").strip()
                    if prev_peer:
                        peer_notes.append(prev_peer)
                    peer_notes.append(_SERIAL_NEXT_SPEAKER_DEDUP_HINT)
                    if channel == "in_person" and prior_joint_move is not None:
                        logger.info(
                            "In-person sequential loop continuing to char=%s in room_key=%s after prior "
                            "joint_move by char=%s (%s -> %s, user_moved=%s)",
                            char_id,
                            room_key,
                            prior_joint_move["character_id"],
                            prior_joint_move["from_room_id"],
                            prior_joint_move["target_room_id"],
                            prior_joint_move["user_moved"],
                        )
                        peer_notes.append(_build_joint_move_peer_hint(prior_joint_move))
                    speaker_extra_dynamic["current_state_peer"] = "\n".join(peer_notes)
                async for evt in self._execute_single_character_turn(
                    char_id=char_id,
                    channel=channel,
                    room_key=room_key,
                    room_id=room_id,
                    visible_char_ids=deduped_visible,
                    extra_dynamic=speaker_extra_dynamic,
                    cancel_event=cancel_event,
                    cancel_reason_getter=cancel_reason_getter,
                    is_followup=False,
                    outcome=outcome,
                    trigger_message_id=trigger_message_id,
                    merged_from_superseded=merged_from_superseded,
                    ephemeral_images=speaker_images,
                    tv_tag=turn_tv_tag,
                    allow_immediate_move=effective_allow_move,
                    defer_post_turn_decision=True,
                    run_state=run_state,
                    world_guarded=run_world_guarded,
                    preserve_world_metadata=clean_preserve_meta,
                    expected_world_id=run_expected_world_id,
                    expected_world_created_at=run_expected_world_created_at,
                ):
                    yield evt
                if outcome.get("aborted"):
                    self._flush_aborted_turn_deferred_hooks(seq_outcomes)
                    if (
                        cancel_event is not None
                        and cancel_event.is_set()
                        and cancel_reason_getter
                        and cancel_reason_getter() == "stopped_by_user"
                    ):
                        yield {"type": "done", "room_key": room_key, "stopped": True}
                    return
                seq_outcomes.append(outcome)
                if channel == "in_person" and prior_joint_move is None:
                    prior_joint_move = _extract_joint_move_info(outcome)

            self._schedule_room_post_turn_bundle(
                room_key=room_key,
                room_char_ids=deduped_targets,
                outcomes=seq_outcomes,
                user_text_override=turn_user_text or user_content,
                channel=channel,
                allow_auto_image=allow_auto_image,
                reply_to=reply_to,
            )
            yield {"type": "done", "room_key": room_key}
            return

        # Multi-character AirCoordinator path (room lock already held by caller).
        # Strictly pass awake `deduped_targets` as speaker candidates while preserving
        # `deduped_visible` on persisted replies for symmetric phone:group visibility.
        if run_world_guarded and run_expected_world_id:
            ok_world, stale_reason = await self._verify_active_world_incarnation(
                expected_world_id=run_expected_world_id,
                expected_world_created_at=run_expected_world_created_at,
                channel=channel,
                room_key=room_key,
                room_id=effective_room_id or room_id,
                metadata=clean_preserve_meta,
                allow_room_key_slug_fallback=False,
            )
            if not ok_world:
                logger.info(
                    "Aborted AirCoordinator speaker selection (stale/switched world): "
                    "room_key=%s room_id=%s origin=(%s, %s) reason=%s",
                    room_key,
                    effective_room_id or room_id,
                    run_expected_world_id,
                    run_expected_world_created_at,
                    stale_reason,
                )
                yield {"type": "superseded", "reason": "stale_world_incarnation"}
                return
        if run_state is not None:
            run_state.stage = "selecting"
            run_state.pending_target_ids.clear()
        self.air_coordinator.reset_bot_chain(room_key)
        air_user_message = await self._collect_pending_user_turn_text(
            room_key,
            fallback=user_content,
            visible_char_ids=deduped_targets,
        )
        decide_kwargs: dict[str, Any] = {
            "room_key": room_key,
            "user_message": air_user_message,
            "present_characters": deduped_targets,
        }
        if _accepts_kwarg(self.air_coordinator.decide_speakers, "reply_to"):
            decide_kwargs["reply_to"] = reply_to
        if _accepts_kwarg(self.air_coordinator.decide_speakers, "cancel_event"):
            decide_kwargs["cancel_event"] = cancel_event
        decision = await self.air_coordinator.decide_speakers(**decide_kwargs)

        if cancel_event is not None and cancel_event.is_set():
            reason = cancel_reason_getter() if cancel_reason_getter else "interrupted_by_new_message"
            logger.info(
                "air_interrupted room_key=%s stage=after_initial_decision reason=%s",
                room_key,
                reason,
            )
            if reason == "stopped_by_user":
                yield {"type": "stopped", "room_key": room_key, "reason": "stopped_by_user"}
                yield {"type": "done", "room_key": room_key, "stopped": True}
            else:
                yield {"type": "superseded", "reason": reason or "interrupted_by_new_message"}
            return

        yield {
            "type": "air_decision",
            "targets": list(decision.targets),
            "mode": "air_coordinator",
            "reply_mode": reply_mode,
            "level": decision.level,
            "reason": decision.reason,
            "followup": bool(decision.followup),
            "fallback_used": bool(decision.fallback_used),
            "judge_trace_ids": list(decision.judge_trace_ids),
        }

        if not decision.targets:
            yield {"type": "done", "room_key": room_key}
            return

        initial_outcomes: list[dict[str, Any]] = []
        if _tracked_outcome_lists is not None:
            _tracked_outcome_lists.append(initial_outcomes)
        if len(decision.targets) >= 2 and reply_mode == "parallel":
            # Concurrent upstream dispatch: each character builds its isolated prompt & streams simultaneously.
            parallel_gen = self._execute_parallel_character_turns(
                targets=list(decision.targets),
                channel=channel,
                room_key=room_key,
                room_id=room_id,
                visible_char_ids=deduped_visible,
                extra_dynamic=extra_dynamic,
                cancel_event=cancel_event,
                cancel_reason_getter=cancel_reason_getter,
                outcomes=initial_outcomes,
                trigger_message_id=trigger_message_id,
                merged_from_superseded=merged_from_superseded,
                first_speaker_ephemeral_images=turn_ephemeral_images or None,
                tv_tag=turn_tv_tag,
                allow_immediate_move=effective_allow_move,
                defer_post_turn_decision=True,
                run_state=run_state,
                world_guarded=run_world_guarded,
                preserve_world_metadata=clean_preserve_meta,
                expected_world_id=run_expected_world_id,
                expected_world_created_at=run_expected_world_created_at,
            )
            try:
                async for evt in parallel_gen:
                    yield evt
            finally:
                await parallel_gen.aclose()
            if cancel_event is not None and cancel_event.is_set():
                self._flush_aborted_turn_deferred_hooks(initial_outcomes)
                if cancel_reason_getter and cancel_reason_getter() == "stopped_by_user":
                    yield {"type": "done", "room_key": room_key, "stopped": True}
                return
            if any(o.get("abort_reason") == "stale_world_incarnation" for o in initial_outcomes):
                self._flush_aborted_turn_deferred_hooks(initial_outcomes)
                return
            if any(o.get("saved_msg") is not None for o in initial_outcomes):
                await self.air_coordinator.build_shared_blackboard(room_key, deduped_targets)
        else:
            # Strictly sequential execution: speaker #2 sees speaker #1's complete persisted reply.
            prior_air_joint_move: dict[str, Any] | None = None
            for speaker_idx, char_id in enumerate(decision.targets):
                outcome = {}
                if _tracked_single_outcomes is not None:
                    _tracked_single_outcomes.append(outcome)
                speaker_images = (
                    list(turn_ephemeral_images)
                    if (speaker_idx == 0 and turn_ephemeral_images)
                    else None
                )
                speaker_extra_dynamic = extra_dynamic
                if speaker_idx >= 1:
                    speaker_extra_dynamic = dict(extra_dynamic or {})
                    peer_notes = []
                    prev_peer = str(speaker_extra_dynamic.get("current_state_peer") or "").strip()
                    if prev_peer:
                        peer_notes.append(prev_peer)
                    peer_notes.append(_SERIAL_NEXT_SPEAKER_DEDUP_HINT)
                    if channel == "in_person" and prior_air_joint_move is not None:
                        logger.info(
                            "In-person AirCoordinator sequential loop continuing to char=%s in room_key=%s "
                            "after prior joint_move by char=%s (%s -> %s, user_moved=%s)",
                            char_id,
                            room_key,
                            prior_air_joint_move["character_id"],
                            prior_air_joint_move["from_room_id"],
                            prior_air_joint_move["target_room_id"],
                            prior_air_joint_move["user_moved"],
                        )
                        peer_notes.append(_build_joint_move_peer_hint(prior_air_joint_move))
                    speaker_extra_dynamic["current_state_peer"] = "\n".join(peer_notes)
                async for evt in self._execute_single_character_turn(
                    char_id=char_id,
                    channel=channel,
                    room_key=room_key,
                    room_id=room_id,
                    visible_char_ids=deduped_visible,
                    extra_dynamic=speaker_extra_dynamic,
                    cancel_event=cancel_event,
                    cancel_reason_getter=cancel_reason_getter,
                    is_followup=False,
                    outcome=outcome,
                    trigger_message_id=trigger_message_id,
                    merged_from_superseded=merged_from_superseded,
                    ephemeral_images=speaker_images,
                    tv_tag=turn_tv_tag,
                    allow_immediate_move=effective_allow_move,
                    defer_post_turn_decision=True,
                    run_state=run_state,
                    world_guarded=run_world_guarded,
                    preserve_world_metadata=clean_preserve_meta,
                    expected_world_id=run_expected_world_id,
                    expected_world_created_at=run_expected_world_created_at,
                ):
                    yield evt
                if outcome.get("aborted"):
                    self._flush_aborted_turn_deferred_hooks(initial_outcomes)
                    if (
                        cancel_event is not None
                        and cancel_event.is_set()
                        and cancel_reason_getter
                        and cancel_reason_getter() == "stopped_by_user"
                    ):
                        yield {"type": "done", "room_key": room_key, "stopped": True}
                    return
                initial_outcomes.append(outcome)
                if channel == "in_person" and prior_air_joint_move is None:
                    prior_air_joint_move = _extract_joint_move_info(outcome)
                if not outcome.get("silent"):
                    await self.air_coordinator.build_shared_blackboard(room_key, deduped_targets)

        # Multi-turn followup relay: supports A->B->A banter (per_char_cap=2 when air_allow_banter=True)
        # and 3+ character relays, while strictly forbidding same-speaker consecutive turns.
        followup_outcomes: list[dict[str, Any]] = []
        speak_counts: dict[str, int] = {}
        silent_ids: set[str] = set()
        for outcome in initial_outcomes:
            cid = str(outcome.get("character_id") or "")
            if not cid:
                continue
            if outcome.get("silent"):
                silent_ids.add(cid)
            elif not outcome.get("aborted"):
                speak_counts[cid] = speak_counts.get(cid, 0) + 1

        non_silent_initial = [
            o for o in initial_outcomes if not o.get("silent") and not o.get("aborted")
        ]
        initial_joint_move = (
            _find_joint_move_info(initial_outcomes)
            if channel == "in_person"
            else None
        )
        if initial_joint_move is not None and non_silent_initial and len(deduped_targets) >= 2:
            logger.info(
                "Skipping in-person followup relay in room_key=%s after joint_move by char=%s "
                "(%s -> %s, user_moved=%s)",
                room_key,
                initial_joint_move["character_id"],
                initial_joint_move["from_room_id"],
                initial_joint_move["target_room_id"],
                initial_joint_move["user_moved"],
            )
        elif non_silent_initial and len(deduped_targets) >= 2:
            if run_state is not None:
                run_state.stage = "relay_deciding"
                run_state.pending_target_ids.clear()
            if hasattr(self.air_coordinator, "load_relay_config"):
                relay_cfg = await self.air_coordinator.load_relay_config()
                configured_max_chain = int(relay_cfg["max_bot_chain"])
                allow_banter = bool(relay_cfg["allow_banter"])
                per_char_cap = int(relay_cfg["per_char_cap"])
                followup_mode = str(relay_cfg["followup_mode"])
            else:
                raw_cfg_chain = await self.db.get_config("air_max_bot_chain", DEFAULT_MAX_BOT_CHAIN)
                configured_max_chain = clamp_max_bot_chain(raw_cfg_chain)
                allow_banter = normalize_allow_banter(
                    await self.db.get_config("air_allow_banter", DEFAULT_ALLOW_BANTER)
                )
                per_char_cap = 2 if allow_banter else 1
                followup_mode = normalize_followup_mode(
                    await self.db.get_config("air_followup_mode", DEFAULT_FOLLOWUP_MODE)
                )

            supports_director_api = callable(
                getattr(self.air_coordinator, "decide_followup_speaker", None)
            )
            if supports_director_api:
                if configured_max_chain > 0:
                    all_profiles = await self.air_coordinator.resolve_profiles(
                        deduped_targets,
                        room_key=room_key,
                    )
                    has_judge_route = (
                        followup_mode == "judge"
                        and callable(getattr(self.air_coordinator, "has_followup_judge_route", None))
                        and await self.air_coordinator.has_followup_judge_route()
                    )
                    initial_spoken = set(speak_counts.keys()) | silent_ids
                    if hasattr(self.air_coordinator, "collect_initial_followup_queue"):
                        collect_kwargs: dict[str, Any] = {
                            "room_key": room_key,
                            "initial_replies": [str(o.get("content") or "") for o in non_silent_initial],
                            "present_characters": all_profiles,
                            "spoken_ids": initial_spoken,
                        }
                        if _accepts_kwarg(
                            self.air_coordinator.collect_initial_followup_queue, "explicit_only"
                        ):
                            collect_kwargs["explicit_only"] = has_judge_route
                        pending_followup_queue = await self.air_coordinator.collect_initial_followup_queue(
                            **collect_kwargs
                        )
                    else:
                        pending_followup_queue = []

                    cached_board = (
                        self.air_coordinator.get_cached_blackboard(room_key)
                        if hasattr(self.air_coordinator, "get_cached_blackboard")
                        else None
                    )
                    recent_messages = cached_board.entries if cached_board is not None else None
                    last_outcome = non_silent_initial[-1]
                    last_speaker_id = str(last_outcome["character_id"])
                    last_reply_content = str(last_outcome.get("content") or "")
                    bot_chain_count = 0
                    hop = 0

                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            self._flush_aborted_turn_deferred_hooks(initial_outcomes + followup_outcomes)
                            reason = (
                                cancel_reason_getter()
                                if cancel_reason_getter
                                else "interrupted_by_new_message"
                            )
                            logger.info(
                                "air_interrupted room_key=%s stage=before_followup_decision hop=%d reason=%s",
                                room_key,
                                hop,
                                reason,
                            )
                            if reason == "stopped_by_user":
                                yield {"type": "stopped", "room_key": room_key, "reason": "stopped_by_user"}
                                yield {"type": "done", "room_key": room_key, "stopped": True}
                            else:
                                yield {"type": "superseded", "reason": reason or "interrupted_by_new_message"}
                            return

                        if run_world_guarded and run_expected_world_id:
                            ok_world, stale_reason = await self._verify_active_world_incarnation(
                                expected_world_id=run_expected_world_id,
                                expected_world_created_at=run_expected_world_created_at,
                                channel=channel,
                                room_key=room_key,
                                room_id=effective_room_id or room_id,
                                metadata=clean_preserve_meta,
                                allow_room_key_slug_fallback=False,
                            )
                            if not ok_world:
                                self._flush_aborted_turn_deferred_hooks(
                                    initial_outcomes + followup_outcomes
                                )
                                logger.info(
                                    "Aborted followup relay before decision (stale/switched world): "
                                    "room_key=%s hop=%d origin=(%s, %s) reason=%s",
                                    room_key,
                                    hop,
                                    run_expected_world_id,
                                    run_expected_world_created_at,
                                    stale_reason,
                                )
                                yield {"type": "superseded", "reason": "stale_world_incarnation"}
                                return

                        eligible_profiles = [
                            p
                            for p in all_profiles
                            if p.id != last_speaker_id
                            and p.id not in silent_ids
                            and speak_counts.get(p.id, 0) < per_char_cap
                        ]
                        hop_initial_followup = bool(decision.followup) if hop == 0 else False
                        if run_state is not None:
                            run_state.stage = "relay_deciding"
                            run_state.pending_target_ids.clear()
                        if eligible_profiles and bot_chain_count < configured_max_chain:
                            yield {
                                "type": "relay_deciding",
                                "room_key": room_key,
                                "run_id": run_state.run_id if run_state is not None else None,
                            }
                        fu_decision = await self.air_coordinator.decide_followup_speaker(
                            room_key=room_key,
                            speak_counts=dict(speak_counts),
                            last_speaker_id=last_speaker_id,
                            eligible_profiles=eligible_profiles,
                            bot_chain_count=bot_chain_count,
                            max_bot_chain=configured_max_chain,
                            recent_messages=recent_messages,
                            latest_reply_text=last_reply_content,
                            hop_initial_followup=hop_initial_followup,
                            pending_mentioned_queue=pending_followup_queue,
                            cancel_event=cancel_event,
                            all_profiles=all_profiles,
                            allow_banter=allow_banter,
                            followup_mode=followup_mode,
                        )

                        if cancel_event is not None and cancel_event.is_set():
                            self._flush_aborted_turn_deferred_hooks(initial_outcomes + followup_outcomes)
                            reason = (
                                cancel_reason_getter()
                                if cancel_reason_getter
                                else "interrupted_by_new_message"
                            )
                            logger.info(
                                "air_interrupted room_key=%s stage=after_followup_decision hop=%d reason=%s",
                                room_key,
                                hop,
                                reason,
                            )
                            if reason == "stopped_by_user":
                                yield {"type": "stopped", "room_key": room_key, "reason": "stopped_by_user"}
                                yield {"type": "done", "room_key": room_key, "stopped": True}
                            else:
                                yield {"type": "superseded", "reason": reason or "interrupted_by_new_message"}
                            return

                        next_char_id = fu_decision.next_char_id
                        if (
                            next_char_id is None
                            or next_char_id == last_speaker_id
                            or next_char_id in silent_ids
                            or speak_counts.get(next_char_id, 0) >= per_char_cap
                        ):
                            break

                        bot_chain_count += 1
                        if hasattr(self.air_coordinator, "record_followup_hop"):
                            self.air_coordinator.record_followup_hop(room_key, bot_chain_count)

                        logger.info(
                            "air_followup room_key=%s hop=%d prev_speaker=%s next_speaker=%s "
                            "style=%s path=%s reason=%s latency_ms=%d speak_count=%d queue_remaining=%d",
                            room_key,
                            hop,
                            last_speaker_id,
                            next_char_id,
                            fu_decision.style,
                            fu_decision.path,
                            fu_decision.reason,
                            fu_decision.latency_ms,
                            speak_counts.get(next_char_id, 0) + 1,
                            len(pending_followup_queue),
                        )

                        followup_hint = _get_followup_hint(fu_decision.style)
                        followup_extra = dict(extra_dynamic or {})
                        prev_peer = followup_extra.get("current_state_peer", "")
                        followup_extra["current_state_peer"] = (
                            f"{prev_peer}\n{followup_hint}" if prev_peer.strip() else followup_hint
                        )

                        followup_outcome: dict[str, Any] = {}
                        if _tracked_single_outcomes is not None:
                            _tracked_single_outcomes.append(followup_outcome)
                        if run_state is not None:
                            run_state.pending_target_ids = [next_char_id]
                            run_state.stage = "streaming"
                        async for evt in self._execute_single_character_turn(
                            char_id=next_char_id,
                            channel=channel,
                            room_key=room_key,
                            room_id=room_id,
                            visible_char_ids=deduped_visible,
                            extra_dynamic=followup_extra,
                            cancel_event=cancel_event,
                            cancel_reason_getter=cancel_reason_getter,
                            is_followup=True,
                            followup_style=fu_decision.style,
                            outcome=followup_outcome,
                            trigger_message_id=trigger_message_id,
                            merged_from_superseded=merged_from_superseded,
                            tv_tag=turn_tv_tag,
                            allow_immediate_move=effective_allow_move,
                            defer_post_turn_decision=True,
                            run_state=run_state,
                            world_guarded=run_world_guarded,
                            preserve_world_metadata=clean_preserve_meta,
                            expected_world_id=run_expected_world_id,
                            expected_world_created_at=run_expected_world_created_at,
                        ):
                            yield evt

                        if followup_outcome.get("aborted"):
                            self._flush_aborted_turn_deferred_hooks(initial_outcomes + followup_outcomes)
                            if (
                                cancel_event is not None
                                and cancel_event.is_set()
                                and cancel_reason_getter
                                and cancel_reason_getter() == "stopped_by_user"
                            ):
                                yield {"type": "done", "room_key": room_key, "stopped": True}
                            return

                        if followup_outcome.get("silent"):
                            silent_ids.add(next_char_id)
                            if pending_followup_queue:
                                logger.info(
                                    "Followup speaker %s stayed [SILENT] in room_key=%s; "
                                    "continuing remaining queued peers (%d)",
                                    next_char_id,
                                    room_key,
                                    len(pending_followup_queue),
                                )
                                last_speaker_id = next_char_id
                                last_reply_content = SILENT_TOKEN
                                hop += 1
                                continue
                            logger.info(
                                "Followup speaker %s stayed [SILENT] in room_key=%s; terminating bot chain",
                                next_char_id,
                                room_key,
                            )
                            break

                        speak_counts[next_char_id] = speak_counts.get(next_char_id, 0) + 1
                        if followup_outcome.get("saved_msg") is not None:
                            followup_outcomes.append(followup_outcome)
                        if channel == "in_person":
                            followup_joint_move = _extract_joint_move_info(followup_outcome)
                            if followup_joint_move is not None:
                                logger.info(
                                    "Stopping in-person followup relay in room_key=%s after followup "
                                    "joint_move by char=%s (%s -> %s, user_moved=%s)",
                                    room_key,
                                    followup_joint_move["character_id"],
                                    followup_joint_move["from_room_id"],
                                    followup_joint_move["target_room_id"],
                                    followup_joint_move["user_moved"],
                                )
                                break
                        board = await self.air_coordinator.build_shared_blackboard(room_key, deduped_targets)
                        if board is not None:
                            recent_messages = board.entries
                        last_speaker_id = next_char_id
                        last_reply_content = str(followup_outcome.get("content") or "")
                        hop += 1
            else:
                # Legacy fallback for minimal mock air_coordinators exposing only evaluate_followup_speaker.
                spoken_ids: set[str] = set(speak_counts.keys()) | silent_ids
                pending_followup_queue = (
                    await self.air_coordinator.collect_initial_followup_queue(
                        room_key=room_key,
                        initial_replies=[str(o.get("content") or "") for o in non_silent_initial],
                        present_characters=deduped_targets,
                        spoken_ids=spoken_ids,
                    )
                    if hasattr(self.air_coordinator, "collect_initial_followup_queue")
                    else []
                )
                cached_board = (
                    self.air_coordinator.get_cached_blackboard(room_key)
                    if hasattr(self.air_coordinator, "get_cached_blackboard")
                    else None
                )
                recent_messages = cached_board.entries if cached_board is not None else None
                last_outcome = non_silent_initial[-1]
                last_speaker_id = str(last_outcome["character_id"])
                last_reply_content = str(last_outcome.get("content") or "")
                eval_fn = self.air_coordinator.evaluate_followup_speaker
                hop = 0

                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        self._flush_aborted_turn_deferred_hooks(initial_outcomes + followup_outcomes)
                        if cancel_reason_getter and cancel_reason_getter() == "stopped_by_user":
                            yield {"type": "stopped", "room_key": room_key, "reason": "stopped_by_user"}
                            yield {"type": "done", "room_key": room_key, "stopped": True}
                        else:
                            yield {"type": "superseded", "reason": "interrupted_by_new_message"}
                        return

                    if run_world_guarded and run_expected_world_id:
                        ok_world, stale_reason = await self._verify_active_world_incarnation(
                            expected_world_id=run_expected_world_id,
                            expected_world_created_at=run_expected_world_created_at,
                            channel=channel,
                            room_key=room_key,
                            room_id=effective_room_id or room_id,
                            metadata=clean_preserve_meta,
                            allow_room_key_slug_fallback=False,
                        )
                        if not ok_world:
                            self._flush_aborted_turn_deferred_hooks(
                                initial_outcomes + followup_outcomes
                            )
                            logger.info(
                                "Aborted legacy followup relay before decision (stale/switched world): "
                                "room_key=%s hop=%d origin=(%s, %s) reason=%s",
                                room_key,
                                hop,
                                run_expected_world_id,
                                run_expected_world_created_at,
                                stale_reason,
                            )
                            yield {"type": "superseded", "reason": "stale_world_incarnation"}
                            return

                    hop_initial_followup = bool(decision.followup) if hop == 0 else False
                    eval_kwargs: dict[str, Any] = {
                        "room_key": room_key,
                        "speaker_id": last_speaker_id,
                        "reply_text": last_reply_content,
                        "present_characters": deduped_targets,
                        "initial_followup": hop_initial_followup,
                        "max_bot_chain": configured_max_chain,
                    }
                    if _accepts_kwarg(eval_fn, "spoken_ids"):
                        eval_kwargs["spoken_ids"] = spoken_ids
                    if _accepts_kwarg(eval_fn, "pending_queue"):
                        eval_kwargs["pending_queue"] = pending_followup_queue
                    if _accepts_kwarg(eval_fn, "recent_messages"):
                        eval_kwargs["recent_messages"] = recent_messages

                    if run_state is not None:
                        run_state.stage = "relay_deciding"
                        run_state.pending_target_ids.clear()
                    if hop < configured_max_chain and len(spoken_ids) < len(deduped_targets):
                        yield {
                            "type": "relay_deciding",
                            "room_key": room_key,
                            "run_id": run_state.run_id if run_state is not None else None,
                        }
                    next_char_id = await eval_fn(**eval_kwargs)
                    if next_char_id is None or next_char_id == last_speaker_id or next_char_id in spoken_ids:
                        break

                    spoken_ids.add(next_char_id)
                    followup_extra = dict(extra_dynamic or {})
                    prev_peer = followup_extra.get("current_state_peer", "")
                    followup_extra["current_state_peer"] = (
                        f"{prev_peer}\n{_FOLLOWUP_SILENT_HINT}" if prev_peer.strip() else _FOLLOWUP_SILENT_HINT
                    )

                    followup_outcome = {}
                    if _tracked_single_outcomes is not None:
                        _tracked_single_outcomes.append(followup_outcome)
                    if run_state is not None:
                        run_state.pending_target_ids = [next_char_id]
                        run_state.stage = "streaming"
                    async for evt in self._execute_single_character_turn(
                        char_id=next_char_id,
                        channel=channel,
                        room_key=room_key,
                        room_id=room_id,
                        visible_char_ids=deduped_visible,
                        extra_dynamic=followup_extra,
                        cancel_event=cancel_event,
                        cancel_reason_getter=cancel_reason_getter,
                        is_followup=True,
                        outcome=followup_outcome,
                        trigger_message_id=trigger_message_id,
                        merged_from_superseded=merged_from_superseded,
                        tv_tag=turn_tv_tag,
                        allow_immediate_move=effective_allow_move,
                        defer_post_turn_decision=True,
                        run_state=run_state,
                        world_guarded=run_world_guarded,
                        preserve_world_metadata=clean_preserve_meta,
                        expected_world_id=run_expected_world_id,
                        expected_world_created_at=run_expected_world_created_at,
                    ):
                        yield evt

                    if followup_outcome.get("aborted"):
                        self._flush_aborted_turn_deferred_hooks(initial_outcomes + followup_outcomes)
                        if (
                            cancel_event is not None
                            and cancel_event.is_set()
                            and cancel_reason_getter
                            and cancel_reason_getter() == "stopped_by_user"
                        ):
                            yield {"type": "done", "room_key": room_key, "stopped": True}
                        return
                    if followup_outcome.get("silent"):
                        if pending_followup_queue:
                            last_speaker_id = next_char_id
                            last_reply_content = ""
                            hop += 1
                            continue
                        break

                    if followup_outcome.get("saved_msg") is not None:
                        followup_outcomes.append(followup_outcome)
                    if channel == "in_person":
                        followup_joint_move = _extract_joint_move_info(followup_outcome)
                        if followup_joint_move is not None:
                            logger.info(
                                "Stopping legacy in-person followup relay in room_key=%s after followup "
                                "joint_move by char=%s (%s -> %s, user_moved=%s)",
                                room_key,
                                followup_joint_move["character_id"],
                                followup_joint_move["from_room_id"],
                                followup_joint_move["target_room_id"],
                                followup_joint_move["user_moved"],
                            )
                            break
                    board = await self.air_coordinator.build_shared_blackboard(room_key, deduped_targets)
                    if board is not None:
                        recent_messages = board.entries
                    last_speaker_id = next_char_id
                    last_reply_content = str(followup_outcome.get("content") or "")
                    hop += 1

        if run_state is not None:
            run_state.stage = "finishing"
            run_state.pending_target_ids.clear()
        self._schedule_room_post_turn_bundle(
            room_key=room_key,
            room_char_ids=deduped_targets,
            outcomes=initial_outcomes,
            followup_outcomes=followup_outcomes,
            user_text_override=air_user_message,
            channel=channel,
            allow_auto_image=allow_auto_image,
            reply_to=reply_to,
        )
        yield {"type": "done", "room_key": room_key}

    async def _execute_single_character_turn(
        self,
        *,
        char_id: str,
        channel: str,
        room_key: str,
        room_id: str | None,
        visible_char_ids: list[str],
        extra_dynamic: dict[str, str] | None,
        cancel_event: asyncio.Event | None,
        cancel_reason_getter: Callable[[], str | None] | None = None,
        is_followup: bool,
        outcome: dict[str, Any],
        trigger_message_id: int | None = None,
        merged_from_superseded: bool = False,
        followup_style: str | None = None,
        ephemeral_images: list[dict[str, str]] | None = None,
        tv_tag: dict[str, str] | None = None,
        is_tv_companion: bool = False,
        tv_user_note: str | None = None,
        is_proactive: bool = False,
        skip_schedule_revisor: bool = False,
        message_metadata: dict[str, Any] | None = None,
        allow_silent: bool = True,
        encounter_cue: str | None = None,
        allow_immediate_move: bool = False,
        pre_commit_check: Callable[[], Any] | None = None,
        on_commit_start: Callable[[], None] | None = None,
        defer_post_turn_decision: bool = False,
        run_state: _RoomGenerationRun | None = None,
        world_guarded: bool | None = None,
        preserve_world_metadata: dict[str, Any] | None = None,
        expected_world_id: str | None = None,
        expected_world_created_at: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream, persist, and schedule post-turn hooks for a single character turn."""
        draft_id = f"draft_{uuid.uuid4().hex[:10]}"
        outcome.update(
            {
                "character_id": char_id,
                "draft_id": draft_id,
                "is_followup": is_followup,
                "followup_style": followup_style,
                "aborted": False,
                "silent": False,
                "content": "",
                "saved_msg": None,
                "trace_id": None,
            }
        )

        def _build_cancel_event() -> dict[str, Any]:
            reason = cancel_reason_getter() if cancel_reason_getter else None
            if reason == "stopped_by_user":
                return {"type": "stopped", "room_key": room_key, "reason": "stopped_by_user"}
            return {"type": "superseded", "reason": "interrupted_by_new_message"}

        if cancel_event is not None and cancel_event.is_set():
            logger.info(
                "air_interrupted room_key=%s stage=before_character_start char=%s reason=%s",
                room_key,
                char_id,
                cancel_reason_getter() if cancel_reason_getter else "interrupted",
            )
            outcome["aborted"] = True
            yield _build_cancel_event()
            return

        char_row = await self.db.fetchone(
            "SELECT id, name, enabled, tts_voice_id FROM characters WHERE id = ?",
            (char_id,),
        )
        if char_row is None:
            outcome["aborted"] = True
            yield {
                "type": "error",
                "draft_id": draft_id,
                "character_id": char_id,
                "code": "ERR_CHARACTER_NOT_FOUND",
                "message": f"角色不存在：{char_id}",
            }
            return
        if not bool(char_row["enabled"]):
            logger.info(
                "Skipped character turn (character_disabled): room_key=%s character_id=%s",
                room_key,
                char_id,
            )
            outcome["aborted"] = True
            return

        # P1-R5-03 + P1-R7-01 + P1-R7-03: Snapshot the room/world immutable incarnation
        # BEFORE prompt composition and LLM streaming so mid-flight world switches or
        # deletion + same-ID recreation can NEVER persist stale replies.
        # Explicitly world-guarded / expected_world_id / provenance-tagged phone:dm:* turns
        # (such as regenerating a directed report) stay strictly guarded, while ordinary
        # untagged shared phone DM/group turns return `is_world_guarded=False` and stay exempt.
        exp_wid_clean = str(expected_world_id or "").strip()
        exp_wca_clean = (
            str(expected_world_created_at).strip()
            if isinstance(expected_world_created_at, str) and expected_world_created_at.strip()
            else ""
        )
        effective_preserve_meta: dict[str, Any] | None = (
            dict(preserve_world_metadata)
            if isinstance(preserve_world_metadata, dict) and preserve_world_metadata
            else None
        )
        effective_message_metadata = _merge_preserve_world_metadata(
            message_metadata if isinstance(message_metadata, dict) else None,
            effective_preserve_meta,
            world_guarded=bool(world_guarded is True or exp_wid_clean),
            origin_world_id=exp_wid_clean or None,
            origin_world_created_at=exp_wca_clean or None,
            channel=channel,
            room_key=room_key,
        )

        if world_guarded is False:
            is_world_guarded = False
            origin_world_id: str | None = None
            origin_world_created_at: str | None = None
            verified_room_id: str | None = None
        else:
            pre_start_gen = _get_world_switch_generation(self.db)
            (
                snap_world_guarded,
                origin_world_id,
                origin_world_created_at,
                verified_room_id,
            ) = await self._snapshot_room_world_incarnation(
                channel=channel,
                room_key=room_key,
                room_id=room_id,
                metadata=effective_message_metadata,
                allow_room_key_slug_fallback=(world_guarded is not True),
            )
            if world_guarded is True or exp_wid_clean:
                is_world_guarded = True
                if not snap_world_guarded and not origin_world_id and exp_wid_clean:
                    origin_world_id = exp_wid_clean
                    if exp_wca_clean:
                        origin_world_created_at = exp_wca_clean
                    else:
                        wrow = await self.db.fetchone(
                            "SELECT created_at FROM worlds WHERE id = ?",
                            (exp_wid_clean,),
                        )
                        origin_world_created_at = (
                            str(wrow["created_at"] or "").strip() or None
                            if wrow is not None
                            else None
                        )
            else:
                is_world_guarded = snap_world_guarded

        effective_persist_room_id = room_id or verified_room_id
        if is_world_guarded:
            effective_message_metadata = _merge_preserve_world_metadata(
                effective_message_metadata,
                effective_preserve_meta,
                world_guarded=True,
                origin_world_id=origin_world_id,
                origin_world_created_at=origin_world_created_at,
                channel=channel,
                room_key=room_key,
            )
            incarnation_stale = (
                not origin_world_id
                or (exp_wid_clean and origin_world_id != exp_wid_clean)
                or (exp_wca_clean and (origin_world_created_at or "") != exp_wca_clean)
            )
            stale_detail_reason = "snapshot_incarnation_mismatch"
            if not incarnation_stale:
                ok_pre_start, stale_detail_reason = await self._verify_active_world_incarnation(
                    expected_world_id=origin_world_id,
                    expected_world_created_at=origin_world_created_at,
                    channel=channel,
                    room_key=room_key,
                    room_id=effective_persist_room_id,
                    metadata=effective_message_metadata,
                    allow_room_key_slug_fallback=False,
                )
                post_start_gen = _get_world_switch_generation(self.db)
                if not ok_pre_start or post_start_gen != pre_start_gen:
                    incarnation_stale = True
                    if ok_pre_start:
                        stale_detail_reason = (
                            f"world_switch_generation_changed:{pre_start_gen}->{post_start_gen}"
                        )
            if incarnation_stale:
                logger.info(
                    "Aborted character turn before character_start (stale/missing/switched world incarnation): "
                    "room_key=%s room_id=%s char=%s channel=%s expected=(%s, %s) snapshot=(%s, %s) reason=%s",
                    room_key,
                    room_id,
                    char_id,
                    channel,
                    exp_wid_clean or None,
                    exp_wca_clean or None,
                    origin_world_id,
                    origin_world_created_at,
                    stale_detail_reason,
                )
                outcome["aborted"] = True
                outcome["abort_reason"] = "stale_world_incarnation"
                yield {
                    "type": "superseded",
                    "draft_id": draft_id,
                    "character_id": char_id,
                    "reason": "stale_world_incarnation",
                }
                return

        char_name = str(char_row["name"])
        char_tts_voice_id = str(char_row["tts_voice_id"] or "").strip()
        outcome["character_name"] = char_name
        start_evt: dict[str, Any] = {
            "type": "character_start",
            "draft_id": draft_id,
            "character_id": char_id,
            "character_name": char_name,
        }
        if is_followup:
            start_evt["is_followup"] = True
            if followup_style:
                start_evt["followup_style"] = followup_style
        yield start_evt

        # Resolve triggering user text once so 0ms voice intent detection & cooldown gate inform dynamic_tail.
        if is_tv_companion:
            latest_user_text = str(tv_user_note or "").strip()
            latest_user_msg_id = None
            latest_user_attachments = []
        elif is_proactive:
            latest_user_text = ""
            latest_user_msg_id = None
            latest_user_attachments = []
        else:
            latest_user_text, latest_user_msg_id, latest_user_attachments = (
                await self._resolve_trigger_user_context(
                    char_id=char_id,
                    room_key=room_key,
                    trigger_message_id=trigger_message_id,
                    merged_from_superseded=merged_from_superseded,
                )
            )
        tts_cfg = await self._load_tts_voice_config()
        voice_prohibited = bool(latest_user_text and is_voice_prohibited_request(latest_user_text))
        explicit_req = (
            detect_explicit_voice_request(
                latest_user_text,
                max_seconds=tts_cfg["llm_voice_max_seconds"],
                max_chars=tts_cfg["llm_voice_max_chars"],
            )
            if (not is_followup and latest_user_text and not voice_prohibited)
            else ExplicitVoiceRequest(requested=False)
        )
        char_has_voice = bool(char_tts_voice_id) or bool(tts_cfg["allow_default_voice_fallback"])
        voice_feature_active = bool(tts_cfg["tts_ready"] and tts_cfg["llm_voice_enabled"])
        explicit_voice_active = bool(voice_feature_active and char_has_voice)
        in_cooldown = False
        if explicit_voice_active and not explicit_req.requested and not voice_prohibited:
            in_cooldown = await self._is_proactive_voice_in_cooldown(
                char_id=char_id,
                room_key=room_key,
                cooldown_turns=tts_cfg["llm_voice_cooldown_turns"],
            )
        if explicit_req.requested and not explicit_voice_active:
            logger.info(
                "Explicit voice request degraded to text (TTS voice tool unavailable or unbound voice): "
                "char=%s room_key=%s matched=%r enabled=%s tts_ready=%s llm_voice_enabled=%s "
                "char_has_voice=%s allow_default_voice_fallback=%s",
                char_id,
                room_key,
                explicit_req.matched_phrase,
                tts_cfg["enabled"],
                tts_cfg["tts_ready"],
                tts_cfg["llm_voice_enabled"],
                char_has_voice,
                tts_cfg["allow_default_voice_fallback"],
            )

        voice_directive: str | None = None
        if tts_cfg["available"]:
            proactive_allowed = bool(explicit_voice_active and not in_cooldown and not voice_prohibited)
            directive_enabled = bool(
                explicit_voice_active and not voice_prohibited and (explicit_req.requested or proactive_allowed)
            )
            voice_directive = format_voice_directive(
                explicit_req=explicit_req if explicit_voice_active else None,
                proactive_allowed=proactive_allowed,
                in_cooldown=in_cooldown,
                enabled=directive_enabled,
            )

        try:
            build_kwargs: dict[str, Any] = {
                "character_id": char_id,
                "channel": channel,
                "room_id": room_id,
                "room_key": room_key,
                "extra_dynamic": extra_dynamic,
            }
            if _accepts_kwarg(self.prompt_composer.build, "voice_directive"):
                build_kwargs["voice_directive"] = voice_directive
            if room_key == "phone:group" and _accepts_kwarg(self.prompt_composer.build, "group_members"):
                build_kwargs["group_members"] = list(visible_char_ids)
            if ephemeral_images and _accepts_kwarg(self.prompt_composer.build, "ephemeral_images"):
                build_kwargs["ephemeral_images"] = list(ephemeral_images)
            if is_world_guarded and origin_world_id:
                if _accepts_kwarg(self.prompt_composer.build, "expected_world_id"):
                    build_kwargs["expected_world_id"] = origin_world_id
                if _accepts_kwarg(self.prompt_composer.build, "expected_world_created_at"):
                    build_kwargs["expected_world_created_at"] = origin_world_created_at
            has_post_compose_cue = bool(is_tv_companion or encounter_cue)
            defer_budget = bool(
                has_post_compose_cue
                and _accepts_kwarg(self.prompt_composer.build, "defer_budget_enforcement")
            )
            if defer_budget:
                build_kwargs["defer_budget_enforcement"] = True
            composed = await self.prompt_composer.build(**build_kwargs)
            composed_mutated = False
            if is_tv_companion and (
                not composed.messages or composed.messages[-1].get("role") != "user"
            ):
                note_clean = str(tv_user_note or "").strip()
                cue_text = (
                    f"[电视伴看] 对方指着屏幕顺口说：{note_clean}（请结合眼前电视画面自然接话，不要报播放时间或进度条秒数）"
                    if note_clean
                    else "[电视伴看] 像坐在沙发上一起看视频那样，针对眼前刚看到的画面、动作、氛围或笑点随口聊一两句即可；不要报播放时间或进度条秒数，不要重复刚才已经聊过的弹幕或旧内容。"
                )
                composed.messages.append({"role": "user", "content": cue_text})
                composed_mutated = True
            elif encounter_cue:
                if composed.messages and composed.messages[-1].get("role") == "user":
                    last_msg = dict(composed.messages[-1])
                    last_content = last_msg.get("content", "")
                    if isinstance(last_content, list):
                        last_msg["content"] = [*last_content, {"type": "text", "text": encounter_cue}]
                    else:
                        base_text = str(last_content or "")
                        last_msg["content"] = (
                            f"{base_text}\n\n{encounter_cue}" if base_text else encounter_cue
                        )
                    composed.messages[-1] = last_msg
                else:
                    composed.messages.append({"role": "user", "content": encounter_cue})
                composed_mutated = True
            if defer_budget or composed_mutated:
                enforce_fn = getattr(self.prompt_composer, "enforce_final_context_budget", None)
                if callable(enforce_fn):
                    composed = enforce_fn(
                        composed,
                        character_id=char_id,
                        dry_run=False,
                    )
                else:
                    raw_max_tok = await self.db.get_config("context_max_input_tokens", 32000)
                    try:
                        fallback_max_tok = (
                            32000
                            if (isinstance(raw_max_tok, bool) or raw_max_tok is None)
                            else max(0, int(raw_max_tok))
                        )
                    except (TypeError, ValueError):
                        fallback_max_tok = 32000
                    composed = enforce_final_context_budget(
                        composed,
                        max_input_tokens=fallback_max_tok,
                        character_id=char_id,
                        dry_run=False,
                    )
        except asyncio.CancelledError:
            if cancel_event is not None and cancel_event.is_set():
                logger.info(
                    "air_interrupted room_key=%s stage=prompt_build char=%s reason=%s",
                    room_key,
                    char_id,
                    cancel_reason_getter() if cancel_reason_getter else "cancelled",
                )
                outcome["aborted"] = True
                yield _build_cancel_event()
                return
            raise
        except AppError as exc:
            if exc.code == "ERR_STALE_WORLD_INCARNATION":
                logger.info(
                    "Aborted character turn during prompt composition (stale/switched world incarnation): "
                    "room_key=%s room_id=%s char=%s channel=%s origin=(%s, %s) detail=%r",
                    room_key,
                    effective_persist_room_id,
                    char_id,
                    channel,
                    origin_world_id,
                    origin_world_created_at,
                    exc.detail,
                )
                outcome["aborted"] = True
                outcome["abort_reason"] = "stale_world_incarnation"
                yield {
                    "type": "superseded",
                    "draft_id": draft_id,
                    "character_id": char_id,
                    "reason": "stale_world_incarnation",
                }
                return
            logger.error(
                "Prompt composition failed for character_id=%s code=%s err_type=%s",
                char_id,
                exc.code,
                type(exc).__name__,
            )
            outcome["aborted"] = True
            yield {
                "type": "error",
                "draft_id": draft_id,
                "character_id": char_id,
                "code": exc.code,
                "message": exc.message,
                "detail": exc.detail,
            }
            return

        # Single source of truth for phone_casual_mode within the turn: prefer PromptComposer's manifest
        # so prompt directives and burst splitting can never diverge across mid-turn config updates.
        # Resolved BEFORE the final pre-LLM world barrier so there are ZERO intervening awaits
        # between world verification and LLM streaming dispatch.
        manifest_casual = (
            composed.manifest.get("phone_casual_mode")
            if isinstance(composed.manifest, dict) and "phone_casual_mode" in composed.manifest
            else None
        )
        if manifest_casual is not None:
            phone_casual_active = _parse_bool_config(manifest_casual, default=True)
        else:
            phone_casual_active = _parse_bool_config(
                await self.db.get_config("phone_casual_mode", True),
                default=True,
            )
        burst_enabled = bool(
            channel == "phone"
            and phone_casual_active
            and not is_proactive
            and not is_tv_companion
        )

        content_parts: list[str] = []
        thought_parts: list[str] = []
        raw_reasoning_parts: list[str] = []
        silent_buffer: list[str] = []
        silent_buffering = True
        move_splitter = StreamingMoveTagSplitter()
        voice_splitter = StreamingVoiceTagSplitter()
        burst_splitter = StreamingBurstSplitter() if burst_enabled else None
        final_content_override: str | None = None
        final_thought_override: str | None = None
        final_raw_reasoning_override: str | None = None
        trace_id: str | None = None
        fallback_used: bool = False
        fallback_from_model: str | None = None
        fallback_to_model: str | None = None
        stream_obj: Any = None

        # P1-R6-02 + P1-R7-03 + P1-R8-03: Final single-query + synchronous generation barrier
        # IMMEDIATELY before dispatching the streaming LLM request with ZERO intervening awaits,
        # plus a pre-request guard propagated into `LLMClient.stream_chat` to close async route-
        # resolution / retry / fallback windows before any real HTTP request hits the wire.
        pre_llm_dispatch_guard: Callable[[], Any] | None = None
        if is_world_guarded and origin_world_id:
            pre_llm_gen = _get_world_switch_generation(self.db)
            still_valid, stale_reason = await self._verify_active_world_incarnation(
                expected_world_id=origin_world_id,
                expected_world_created_at=origin_world_created_at,
                channel=channel,
                room_key=room_key,
                room_id=effective_persist_room_id,
                metadata=effective_message_metadata,
                allow_room_key_slug_fallback=False,
            )
            post_verify_gen = _get_world_switch_generation(self.db)
            if not still_valid or post_verify_gen != pre_llm_gen:
                effective_stale_reason = (
                    stale_reason
                    if not still_valid
                    else f"world_switch_generation_changed:{pre_llm_gen}->{post_verify_gen}"
                )
                logger.info(
                    "Aborted character turn before LLM dispatch (active world changed after prompt build): "
                    "room_key=%s room_id=%s char=%s channel=%s origin=(%s, %s) reason=%s",
                    room_key,
                    effective_persist_room_id,
                    char_id,
                    channel,
                    origin_world_id,
                    origin_world_created_at,
                    effective_stale_reason,
                )
                outcome["aborted"] = True
                outcome["abort_reason"] = "stale_world_incarnation"
                yield {
                    "type": "superseded",
                    "draft_id": draft_id,
                    "character_id": char_id,
                    "reason": "stale_world_incarnation",
                }
                return

            pinned_gen = pre_llm_gen

            async def _pre_llm_dispatch_guard() -> None:
                cur_gen = _get_world_switch_generation(self.db)
                if cur_gen != pinned_gen:
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "原世界已切换或变更，已放弃发起过期模型请求",
                        status_code=409,
                        detail={
                            "room_key": room_key,
                            "room_id": effective_persist_room_id,
                            "character_id": char_id,
                            "expected_world_id": origin_world_id,
                            "expected_world_created_at": origin_world_created_at,
                            "reason": f"world_switch_generation_changed:{pinned_gen}->{cur_gen}",
                        },
                    )
                guard_valid, guard_reason = await self._verify_active_world_incarnation(
                    expected_world_id=origin_world_id,
                    expected_world_created_at=origin_world_created_at,
                    channel=channel,
                    room_key=room_key,
                    room_id=effective_persist_room_id,
                    metadata=effective_message_metadata,
                    allow_room_key_slug_fallback=False,
                )
                if not guard_valid:
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "原世界或房间已变更，已放弃发起过期模型请求",
                        status_code=409,
                        detail={
                            "room_key": room_key,
                            "room_id": effective_persist_room_id,
                            "character_id": char_id,
                            "expected_world_id": origin_world_id,
                            "expected_world_created_at": origin_world_created_at,
                            "reason": guard_reason,
                        },
                    )
                final_gen = _get_world_switch_generation(self.db)
                if final_gen != pinned_gen:
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "原世界已切换或变更，已放弃发起过期模型请求",
                        status_code=409,
                        detail={
                            "room_key": room_key,
                            "room_id": effective_persist_room_id,
                            "character_id": char_id,
                            "expected_world_id": origin_world_id,
                            "expected_world_created_at": origin_world_created_at,
                            "reason": f"world_switch_generation_changed:{pinned_gen}->{final_gen}",
                        },
                    )

            pre_llm_dispatch_guard = _pre_llm_dispatch_guard

        try:
            stream_obj = await self._stream_llm_for_character(
                char_id=char_id,
                composed=composed,
                cancel_event=cancel_event,
                pre_request_guard=pre_llm_dispatch_guard,
            )
            aiter = stream_obj.__aiter__()

            while True:
                cancelled, exhausted, raw_chunk = await _next_with_cancel(aiter, cancel_event)
                if cancelled:
                    logger.info(
                        "air_interrupted room_key=%s stage=llm_stream_chunk char=%s reason=%s (discarded partial output)",
                        room_key,
                        char_id,
                        cancel_reason_getter() if cancel_reason_getter else "interrupted",
                    )
                    outcome["aborted"] = True
                    yield _build_cancel_event()
                    return
                if exhausted:
                    break

                evt = _normalize_llm_event(raw_chunk)
                evt_type = evt.get("type")

                if evt.get("trace_id"):
                    trace_id = str(evt["trace_id"])

                if evt_type in ("thought_delta", "thought"):
                    delta = str(evt.get("delta") or evt.get("text") or "")
                    if delta:
                        thought_parts.append(delta)
                        yield {
                            "type": "thought_delta",
                            "draft_id": draft_id,
                            "character_id": char_id,
                            "delta": delta,
                        }
                elif evt_type in ("raw_reasoning_delta", "reasoning_delta"):
                    delta = str(evt.get("delta") or evt.get("text") or "")
                    if delta:
                        raw_reasoning_parts.append(delta)
                elif evt_type in ("content_delta", "content"):
                    delta = str(evt.get("delta") or evt.get("text") or "")
                    if delta:
                        content_parts.append(delta)
                        move_safe_delta = move_splitter.feed(delta)
                        voice_safe_delta = (
                            voice_splitter.feed(move_safe_delta) if move_safe_delta else ""
                        )
                        visible_delta = (
                            burst_splitter.feed(voice_safe_delta)
                            if (burst_splitter is not None and voice_safe_delta)
                            else voice_safe_delta
                        )
                        if visible_delta:
                            if silent_buffering:
                                silent_buffer.append(visible_delta)
                                combined = "".join(silent_buffer)
                                if not _could_still_be_silent_token(combined):
                                    silent_buffering = False
                                    silent_buffer.clear()
                                    yield {
                                        "type": "content_delta",
                                        "draft_id": draft_id,
                                        "character_id": char_id,
                                        "delta": combined,
                                    }
                            else:
                                yield {
                                    "type": "content_delta",
                                    "draft_id": draft_id,
                                    "character_id": char_id,
                                    "delta": visible_delta,
                                }
                elif evt_type == "reset":
                    reset_meta = evt.get("meta") if isinstance(evt.get("meta"), dict) else evt
                    old_draft_id = draft_id
                    draft_id = f"draft_{uuid.uuid4().hex[:10]}"
                    outcome["draft_id"] = draft_id

                    content_parts.clear()
                    thought_parts.clear()
                    raw_reasoning_parts.clear()
                    silent_buffer.clear()
                    silent_buffering = True
                    move_splitter = StreamingMoveTagSplitter()
                    voice_splitter = StreamingVoiceTagSplitter()
                    if burst_splitter is not None:
                        burst_splitter.reset()
                    final_content_override = None
                    final_thought_override = None
                    final_raw_reasoning_override = None
                    trace_id = None

                    reset_fallback_used = bool(reset_meta.get("fallback_used", False))
                    from_model = str(reset_meta.get("from_model") or "").strip() or None
                    to_model = str(reset_meta.get("to_model") or "").strip() or None
                    from_provider_name = str(reset_meta.get("from_provider_name") or "").strip() or None
                    to_provider_name = str(reset_meta.get("to_provider_name") or "").strip() or None
                    reset_reason = str(reset_meta.get("reason") or "").strip() or None

                    if reset_fallback_used:
                        fallback_used = True
                        if from_model:
                            fallback_from_model = from_model
                        if to_model:
                            fallback_to_model = to_model

                    logger.info(
                        "Rotating streaming draft_id on LLM reset: char=%s room_key=%s "
                        "old_draft_id=%s new_draft_id=%s fallback_used=%s from_model=%s to_model=%s reason=%s",
                        char_id,
                        room_key,
                        old_draft_id,
                        draft_id,
                        reset_fallback_used,
                        from_model,
                        to_model,
                        reset_reason,
                    )

                    rotated_start_evt: dict[str, Any] = {
                        "type": "character_start",
                        "draft_id": draft_id,
                        "replaced_draft_id": old_draft_id,
                        "character_id": char_id,
                        "character_name": char_name,
                        "fallback_used": reset_fallback_used,
                    }
                    if from_model:
                        rotated_start_evt["fallback_from_model"] = from_model
                    if to_model:
                        rotated_start_evt["fallback_to_model"] = to_model
                    if from_provider_name:
                        rotated_start_evt["fallback_from_provider_name"] = from_provider_name
                    if to_provider_name:
                        rotated_start_evt["fallback_to_provider_name"] = to_provider_name
                    if reset_reason:
                        rotated_start_evt["reset_reason"] = reset_reason
                    if is_followup:
                        rotated_start_evt["is_followup"] = True
                        if followup_style:
                            rotated_start_evt["followup_style"] = followup_style
                    yield rotated_start_evt
                elif evt_type == "done":
                    if evt.get("content") is not None:
                        final_content_override = str(evt["content"])
                    if evt.get("thought_content") is not None:
                        final_thought_override = str(evt["thought_content"])
                    if evt.get("raw_reasoning") is not None:
                        final_raw_reasoning_override = str(evt["raw_reasoning"])
                    if evt.get("fallback_used"):
                        fallback_used = True
                        if evt.get("primary_model_id") and not fallback_from_model:
                            fallback_from_model = str(evt["primary_model_id"])
                        if evt.get("model_id") and not fallback_to_model:
                            fallback_to_model = str(evt["model_id"])
                elif evt_type == "error":
                    # Never persist dirty/error responses into timeline_messages!
                    err_code = str(evt.get("code") or "ERR_LLM_UPSTREAM")
                    err_msg = str(evt.get("message") or evt.get("error") or "上游模型返回错误")
                    logger.warning(
                        "LLM stream error for char=%s trace_id=%s code=%s msg=%s",
                        char_id,
                        trace_id,
                        err_code,
                        err_msg,
                    )
                    outcome["aborted"] = True
                    yield {
                        "type": "error",
                        "draft_id": draft_id,
                        "character_id": char_id,
                        "code": err_code,
                        "message": err_msg,
                        "trace_id": trace_id,
                    }
                    return
        except asyncio.CancelledError:
            if cancel_event is not None and cancel_event.is_set():
                logger.info(
                    "air_interrupted room_key=%s stage=llm_stream char=%s reason=%s",
                    room_key,
                    char_id,
                    cancel_reason_getter() if cancel_reason_getter else "cancelled",
                )
                outcome["aborted"] = True
                yield _build_cancel_event()
                return
            raise
        except AppError as exc:
            if exc.code == "ERR_STALE_WORLD_INCARNATION":
                logger.info(
                    "Aborted character turn during LLM dispatch/stream (stale/switched world incarnation): "
                    "room_key=%s room_id=%s char=%s channel=%s origin=(%s, %s) detail=%r",
                    room_key,
                    effective_persist_room_id,
                    char_id,
                    channel,
                    origin_world_id,
                    origin_world_created_at,
                    exc.detail,
                )
                outcome["aborted"] = True
                outcome["abort_reason"] = "stale_world_incarnation"
                yield {
                    "type": "superseded",
                    "draft_id": draft_id,
                    "character_id": char_id,
                    "reason": "stale_world_incarnation",
                }
                return
            err_trace_id = trace_id
            if not err_trace_id and isinstance(exc.detail, dict) and exc.detail.get("trace_id"):
                err_trace_id = str(exc.detail["trace_id"])
            logger.warning(
                "AppError during LLM stream for char=%s code=%s err_type=%s trace_id=%s",
                char_id,
                exc.code,
                type(exc).__name__,
                err_trace_id,
            )
            outcome["aborted"] = True
            yield {
                "type": "error",
                "draft_id": draft_id,
                "character_id": char_id,
                "code": exc.code,
                "message": exc.message,
                "detail": exc.detail,
                "trace_id": err_trace_id,
            }
            return
        except Exception as exc:
            logger.error(
                "Unexpected error during LLM stream for char=%s err_type=%s",
                char_id,
                type(exc).__name__,
            )
            outcome["aborted"] = True
            yield {
                "type": "error",
                "draft_id": draft_id,
                "character_id": char_id,
                "code": "ERR_LLM_STREAM_FAILED",
                "message": f"模型流式调用失败：{exc}",
                "trace_id": trace_id,
            }
            return
        finally:
            if stream_obj is not None and hasattr(stream_obj, "aclose"):
                try:
                    await stream_obj.aclose()
                except Exception:
                    pass

        if cancel_event is not None and cancel_event.is_set():
            logger.info(
                "air_interrupted room_key=%s stage=before_persistence char=%s reason=%s",
                room_key,
                char_id,
                cancel_reason_getter() if cancel_reason_getter else "interrupted",
            )
            outcome["aborted"] = True
            yield _build_cancel_event()
            return

        raw_streamed_content = "".join(content_parts)
        raw_full_content = (
            final_content_override
            if final_content_override is not None
            else raw_streamed_content
        )
        full_thought = (
            (final_thought_override if final_thought_override is not None else "".join(thought_parts))
            or None
        )
        full_raw_reasoning = (
            (
                final_raw_reasoning_override
                if final_raw_reasoning_override is not None
                else "".join(raw_reasoning_parts)
            )
            or None
        )

        # Finalize <move> -> <voice> -> burst splitters (re-parse if final_content_override replaced streamed deltas)
        if final_content_override is not None and final_content_override != raw_streamed_content:
            move_result = parse_move_tags(raw_full_content)
            voice_result = parse_voice_tags(move_result.display_text)
            trailing_visible = ""
        else:
            move_result = move_splitter.finalize()
            extra_from_move = (
                voice_splitter.feed(move_splitter.trailing_visible)
                if move_splitter.trailing_visible
                else ""
            )
            voice_result = voice_splitter.finish()
            trailing_before_burst = f"{extra_from_move}{voice_splitter.trailing_visible}"
            if burst_splitter is not None:
                extra_from_burst = (
                    burst_splitter.feed(trailing_before_burst)
                    if trailing_before_burst
                    else ""
                )
                burst_stream_result = burst_splitter.finalize()
                trailing_visible = f"{extra_from_burst}{burst_stream_result.trailing_first_bubble}"
            else:
                trailing_visible = trailing_before_burst

        reply_is_silent = bool(
            allow_silent
            and (is_silent_reply(raw_full_content) or is_silent_reply(move_result.display_text))
        )

        # Flush any buffered prefix or literal trailing '<'/'|' if final reply is NOT [SILENT]
        if not reply_is_silent:
            if silent_buffering:
                if trailing_visible:
                    silent_buffer.append(trailing_visible)
                if silent_buffer:
                    yield {
                        "type": "content_delta",
                        "draft_id": draft_id,
                        "character_id": char_id,
                        "delta": "".join(silent_buffer),
                    }
                    silent_buffer.clear()
            elif trailing_visible:
                yield {
                    "type": "content_delta",
                    "draft_id": draft_id,
                    "character_id": char_id,
                    "delta": trailing_visible,
                }

        if reply_is_silent:
            logger.info("Character %s opted to stay silent ([SILENT]); skipping timeline write", char_id)
            outcome["silent"] = True
            outcome["content"] = raw_full_content
            outcome["trace_id"] = trace_id
            outcome["fallback_used"] = fallback_used
            outcome["fallback_from_model"] = fallback_from_model
            outcome["fallback_to_model"] = fallback_to_model
            done_evt: dict[str, Any] = {
                "type": "character_done",
                "draft_id": draft_id,
                "character_id": char_id,
                "silent": True,
                "message_id": None,
                "trace_id": trace_id,
                "fallback_used": fallback_used,
            }
            if fallback_from_model:
                done_evt["fallback_from_model"] = fallback_from_model
            if fallback_to_model:
                done_evt["fallback_to_model"] = fallback_to_model
            if is_followup:
                done_evt["is_followup"] = True
                if followup_style:
                    done_evt["followup_style"] = followup_style
            yield done_evt
            return

        if (
            move_result.display_text != move_result.raw_visible_text
            and voice_result.voice is None
            and voice_result.display_text == voice_result.raw_visible_text
        ):
            display_content = move_result.display_text
        else:
            display_content = voice_result.display_text
        extracted_voice = voice_result.voice
        voice_only = voice_result.voice_only

        # Handle rare case where visible text was ONLY an echoed timestamp/channel prefix before <voice>
        if extracted_voice is not None and _ECHOED_TIME_CHANNEL_PREFIX_RE.fullmatch(display_content):
            logger.info(
                "Stripped lone echoed timestamp/channel prefix ahead of <voice>: char=%s room_key=%s prefix=%r",
                char_id,
                room_key,
                display_content,
            )
            display_content = clean_voice_transcript(extracted_voice.text)
            voice_only = True
        else:
            cleaned_content, stripped_prefix = strip_echoed_system_prefix(display_content)
            if stripped_prefix is not None:
                logger.info(
                    "Stripped echoed system timestamp/channel prefix before persistence: "
                    "char=%s room_key=%s prefix=%r orig_len=%d cleaned_len=%d",
                    char_id,
                    room_key,
                    stripped_prefix,
                    len(display_content),
                    len(cleaned_content),
                )
                display_content = cleaned_content

        def _clamp_target_sec(raw_sec: float | None) -> float | None:
            if raw_sec is None:
                return None
            return float(max(VOICE_MIN_SECONDS, min(tts_cfg["llm_voice_max_seconds"], int(round(raw_sec)))))

        voice_plan: dict[str, Any] | None = None
        if explicit_req.requested and explicit_voice_active:
            if extracted_voice is not None and extracted_voice.text.strip():
                resolved_target = (
                    float(explicit_req.target_seconds)
                    if explicit_req.target_seconds is not None
                    else _clamp_target_sec(extracted_voice.target_sec)
                )
                voice_plan = {
                    "voice_text": extracted_voice.text,
                    "target_sec": resolved_target,
                    "max_chars": tts_cfg["llm_voice_max_chars"],
                    "source": "user_requested",
                    "voice_only": voice_only,
                }
            elif display_content.strip():
                # L3 strong fallback: user explicitly asked for voice, synthesize cleaned reply even without <voice>.
                resolved_target = (
                    float(explicit_req.target_seconds)
                    if explicit_req.target_seconds is not None
                    else None
                )
                fallback_voice_text = (
                    "\n".join(split_burst_bubbles(display_content))
                    if (burst_enabled and BURST_SEPARATOR in display_content)
                    else display_content
                )
                if fallback_voice_text.strip():
                    voice_plan = {
                        "voice_text": fallback_voice_text,
                        "target_sec": resolved_target,
                        "max_chars": tts_cfg["llm_voice_max_chars"],
                        "source": "user_requested_fallback",
                        "voice_only": False,
                    }
                    logger.info(
                        "L3 explicit voice fallback triggered (LLM omitted <voice>): "
                        "char=%s room_key=%s target_sec=%s matched=%r",
                        char_id,
                        room_key,
                        resolved_target,
                        explicit_req.matched_phrase,
                    )
        elif extracted_voice is not None and extracted_voice.text.strip():
            if voice_feature_active and char_has_voice and not in_cooldown and not voice_prohibited:
                voice_plan = {
                    "voice_text": extracted_voice.text,
                    "target_sec": _clamp_target_sec(extracted_voice.target_sec),
                    "max_chars": tts_cfg["llm_voice_max_chars"],
                    "source": "llm_proactive",
                    "voice_only": voice_only,
                }
            else:
                logger.info(
                    "Suppressed proactive <voice> synthesis: char=%s room_key=%s "
                    "voice_feature_active=%s char_has_voice=%s in_cooldown=%s voice_prohibited=%s",
                    char_id,
                    room_key,
                    voice_feature_active,
                    char_has_voice,
                    in_cooldown,
                    voice_prohibited,
                )
                spoken_clean = clean_voice_transcript(extracted_voice.text)
                if not voice_only and spoken_clean and spoken_clean not in display_content:
                    display_content = f"{display_content}\n{spoken_clean}".strip()
                voice_only = False

        burst_bubbles: list[str] = []
        if burst_enabled and not voice_only and BURST_SEPARATOR in display_content:
            burst_bubbles = split_burst_bubbles(display_content)
            if not burst_bubbles:
                display_content = ""
            elif len(burst_bubbles) == 1:
                display_content = burst_bubbles[0]

        if display_content == "":
            logger.warning(
                "Empty AI response for char=%s trace_id=%s; refusing to persist empty bubble",
                char_id,
                trace_id,
            )
            outcome["aborted"] = True
            yield {
                "type": "error",
                "draft_id": draft_id,
                "character_id": char_id,
                "code": "ERR_EMPTY_LLM_RESPONSE",
                "message": "模型返回空内容",
                "trace_id": trace_id,
            }
            return

        # Final cancellation & presence verification immediately before DB persistence boundary.
        if cancel_event is not None and cancel_event.is_set():
            logger.info(
                "air_interrupted room_key=%s stage=before_append_message char=%s reason=%s",
                room_key,
                char_id,
                cancel_reason_getter() if cancel_reason_getter else "interrupted",
            )
            outcome["aborted"] = True
            yield _build_cancel_event()
            return

        if callable(pre_commit_check):
            chk_res = pre_commit_check()
            if inspect.isawaitable(chk_res):
                chk_res = await chk_res
            abort_commit, abort_commit_reason = chk_res
            if abort_commit:
                reason_str = str(abort_commit_reason or "pre_commit_check_aborted")
                logger.info(
                    "air_interrupted room_key=%s stage=pre_commit_check char=%s reason=%s",
                    room_key,
                    char_id,
                    reason_str,
                )
                outcome["aborted"] = True
                outcome["abort_reason"] = reason_str
                yield {"type": "superseded", "reason": reason_str}
                return

        if cancel_event is not None and cancel_event.is_set():
            logger.info(
                "air_interrupted room_key=%s stage=after_pre_commit_check char=%s reason=%s",
                room_key,
                char_id,
                cancel_reason_getter() if cancel_reason_getter else "interrupted",
            )
            outcome["aborted"] = True
            yield _build_cancel_event()
            return

        supports_metadata = _accepts_kwarg(self.timeline_service.append_message, "metadata")
        supports_expected_world = (
            _accepts_kwarg(self.timeline_service.append_message, "expected_world_id")
            and _accepts_kwarg(self.timeline_service.append_message, "expected_world_created_at")
        )
        base_meta: dict[str, Any] = (
            dict(effective_message_metadata)
            if isinstance(effective_message_metadata, dict)
            else {}
        )
        is_multi_burst = bool(burst_enabled and not voice_only and len(burst_bubbles) >= 2)

        if callable(on_commit_start):
            on_commit_start()

        def _update_outcome_from_saved(
            saved_msgs_list: list[dict[str, Any]],
            sent_bubbles_list: list[str],
            *,
            active_draft_id: str,
            burst_group_id: str | None = None,
        ) -> None:
            if not saved_msgs_list:
                return
            outcome["draft_id"] = active_draft_id
            outcome["content"] = "\n".join(sent_bubbles_list)
            outcome["saved_msg"] = saved_msgs_list[-1]
            outcome["saved_msgs"] = list(saved_msgs_list)
            outcome["trace_id"] = trace_id
            outcome["fallback_used"] = fallback_used
            outcome["fallback_from_model"] = fallback_from_model
            outcome["fallback_to_model"] = fallback_to_model
            if burst_group_id:
                outcome["burst_group_id"] = burst_group_id

        async def _persist_single_bubble(
            bubble_text: str,
            *,
            bubble_thought: str | None,
            bubble_raw_reasoning: str | None,
            bubble_meta: dict[str, Any] | None,
            saved_msgs_list: list[dict[str, Any]],
            sent_bubbles_list: list[str],
            active_draft_id: str,
            burst_group_id: str | None = None,
            world_guarded: bool | None = None,
            preserve_world_metadata: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            bubble_world_guarded = (
                is_world_guarded if world_guarded is None else bool(world_guarded)
            )
            effective_bubble_preserve = (
                preserve_world_metadata
                if isinstance(preserve_world_metadata, dict) and preserve_world_metadata
                else effective_preserve_meta
            )
            merged_bubble_meta = _merge_preserve_world_metadata(
                bubble_meta,
                effective_bubble_preserve,
                world_guarded=bubble_world_guarded,
                origin_world_id=origin_world_id,
                origin_world_created_at=origin_world_created_at,
                channel=channel,
                room_key=room_key,
            )
            append_kwargs: dict[str, Any] = {
                "channel": channel,
                "room_key": room_key,
                "room_id": effective_persist_room_id,
                "sender_type": "character",
                "sender_id": char_id,
                "visible_char_ids": visible_char_ids,
                "content": bubble_text,
                "thought_content": bubble_thought,
                "raw_reasoning": bubble_raw_reasoning,
                "is_proactive": is_proactive,
                "trace_id": trace_id,
            }
            if merged_bubble_meta and supports_metadata:
                append_kwargs["metadata"] = dict(merged_bubble_meta)
            if bubble_world_guarded and origin_world_id and supports_expected_world:
                append_kwargs["expected_world_id"] = origin_world_id
                append_kwargs["expected_world_created_at"] = origin_world_created_at
            append_task = asyncio.create_task(self.timeline_service.append_message(**append_kwargs))
            try:
                persisted = await asyncio.shield(append_task)
            except asyncio.CancelledError:
                persisted = await _await_shielded(append_task)
                if run_state is not None:
                    run_state.replacement_persisted = True
                saved_msgs_list.append(persisted)
                sent_bubbles_list.append(str(persisted["content"]))
                _update_outcome_from_saved(
                    saved_msgs_list,
                    sent_bubbles_list,
                    active_draft_id=active_draft_id,
                    burst_group_id=burst_group_id,
                )
                raise
            if run_state is not None:
                run_state.replacement_persisted = True
            saved_msgs_list.append(persisted)
            sent_bubbles_list.append(str(persisted["content"]))
            _update_outcome_from_saved(
                saved_msgs_list,
                sent_bubbles_list,
                active_draft_id=active_draft_id,
                burst_group_id=burst_group_id,
            )
            return persisted

        async def _attach_voice_meta_to_msg(msg_dict: dict[str, Any]) -> None:
            assert voice_plan is not None
            voice_meta: dict[str, Any] = {
                "voice_text": voice_plan["voice_text"],
                "voice_target_sec": voice_plan["target_sec"],
                "voice_source": voice_plan["source"],
                "voice_only": bool(voice_plan["voice_only"]),
            }
            await self._save_voice_message_meta(int(msg_dict["id"]), voice_meta)
            existing_meta = msg_dict.get("metadata")
            if isinstance(existing_meta, dict):
                msg_dict["metadata"] = {**voice_meta, **existing_meta}
            else:
                msg_dict["metadata"] = voice_meta
            # Transient live-push hint (not persisted in DB) so UI renders recording state on frame 1.
            msg_dict["audio_generating"] = True
            msg_dict["audio_target_sec"] = voice_plan["target_sec"]

        def _build_character_done_evt(
            did: str,
            msg_dict: dict[str, Any],
            *,
            burst_group_id: str | None = None,
            burst_index: int | None = None,
            burst_total: int | None = None,
        ) -> dict[str, Any]:
            evt_payload: dict[str, Any] = {
                "type": "character_done",
                "draft_id": did,
                "character_id": char_id,
                "message_id": msg_dict["id"],
                "seq": msg_dict["seq"],
                "content": msg_dict["content"],
                "thought_content": msg_dict["thought_content"],
                "message": msg_dict,
                "trace_id": trace_id,
                "fallback_used": fallback_used,
            }
            if fallback_from_model:
                evt_payload["fallback_from_model"] = fallback_from_model
            if fallback_to_model:
                evt_payload["fallback_to_model"] = fallback_to_model
            if is_followup:
                evt_payload["is_followup"] = True
                if followup_style:
                    evt_payload["followup_style"] = followup_style
            if burst_group_id:
                evt_payload["burst_group_id"] = burst_group_id
                evt_payload["burst_index"] = int(burst_index or 0)
                evt_payload["burst_total"] = int(burst_total or 1)
            return evt_payload

        async def _finalize_persisted_turn(
            saved_msgs_list: list[dict[str, Any]],
            sent_bubbles_list: list[str],
            *,
            voice_target_msg_id: int | None,
            interrupted_mid_burst: bool,
        ) -> None:
            if not saved_msgs_list:
                return
            last_saved_msg = saved_msgs_list[-1]
            combined_sent_text = "\n".join(sent_bubbles_list)

            await self.timeline_service.update_read_cursor(
                char_id,
                room_key,
                int(last_saved_msg["seq"]),
                spoke=True,
            )
            await self.timeline_service.update_read_cursor(
                char_id,
                "global",
                int(last_saved_msg["seq"]),
                spoke=True,
            )
            if channel == "phone" or room_key.startswith("phone:"):
                await self._clear_wakeup_pending(
                    char_id,
                    room_key,
                    up_to_seq=int(last_saved_msg["seq"]),
                )

            # 0-second immediate move dispatch (Scheme 2A) ONLY once per turn on authorized user-initiated turns
            immediate_move_applied = False
            if move_result.move is not None and not interrupted_mid_burst:
                is_together_move = _resolve_move_intent_together(move_result.move)
                can_execute_move = bool(
                    allow_immediate_move
                    and not is_tv_companion
                    and not is_proactive
                    and trigger_message_id is not None
                    and latest_user_msg_id is not None
                )
                if not can_execute_move:
                    logger.info(
                        "Ignored <move> tag on unauthorized turn: char=%s room_key=%s target=%r "
                        "together=%s allow_immediate_move=%s is_tv_companion=%s is_proactive=%s "
                        "trigger_message_id=%s latest_user_msg_id=%s",
                        char_id,
                        room_key,
                        move_result.move.target_room,
                        is_together_move,
                        allow_immediate_move,
                        is_tv_companion,
                        is_proactive,
                        trigger_message_id,
                        latest_user_msg_id,
                    )
                elif self.schedule_service is not None:
                    apply_move_fn = getattr(self.schedule_service, "apply_immediate_chat_move", None)
                    if callable(apply_move_fn):
                        if combined_sent_text.strip():
                            try:
                                from app.world.wardrobe_neatness import (
                                    apply_chat_reply_outfit_signal,
                                )

                                signal_trigger_msg_id = (
                                    int(latest_user_msg_id)
                                    if latest_user_msg_id is not None
                                    else int(last_saved_msg["id"])
                                )
                                outfit_signal_res = await apply_chat_reply_outfit_signal(
                                    self.db,
                                    char_id,
                                    combined_sent_text,
                                    trigger_message_id=signal_trigger_msg_id,
                                    ws_hub=self.ws_hub,
                                )
                                if outfit_signal_res is not None:
                                    logger.info(
                                        "Applied 0ms chat reply outfit signal before immediate <move>: "
                                        "char=%s reply_msg=%s signal=%s",
                                        char_id,
                                        last_saved_msg["id"],
                                        outfit_signal_res.get("signal")
                                        if isinstance(outfit_signal_res, dict)
                                        else None,
                                    )
                            except Exception as sig_exc:  # noqa: BLE001
                                logger.warning(
                                    "apply_chat_reply_outfit_signal failed before immediate <move> "
                                    "(non-blocking): char=%s reply_msg=%s err_type=%s",
                                    char_id,
                                    last_saved_msg["id"],
                                    type(sig_exc).__name__,
                                )
                        try:
                            raw_user_room = await self.db.get_config("user_room_id", None)
                            current_user_room_id = (
                                str(raw_user_room).strip()
                                if isinstance(raw_user_room, str) and raw_user_room.strip()
                                else None
                            )
                            move_kwargs: dict[str, Any] = {
                                "character_id": char_id,
                                "raw_target_room": move_result.move.target_room,
                                "user_room_id": current_user_room_id,
                                "channel": channel,
                                "trigger_message_id": latest_user_msg_id,
                                "reply_message_id": int(last_saved_msg["id"]),
                                "user_text": latest_user_text,
                                "reply_text": combined_sent_text,
                                "ws_hub": self.ws_hub,
                                "transit_service": self.transit_service,
                            }
                            if _accepts_kwarg(apply_move_fn, "together"):
                                move_kwargs["together"] = is_together_move
                            if _accepts_kwarg(apply_move_fn, "map_service"):
                                move_kwargs["map_service"] = self.map_service
                            move_res = await apply_move_fn(**move_kwargs)
                            outcome["immediate_move"] = move_res
                            is_joint_move = bool(
                                isinstance(move_res, dict) and move_res.get("joint_move")
                            )
                            user_moved = bool(
                                isinstance(move_res, dict) and move_res.get("user_moved")
                            )
                            if isinstance(move_res, dict) and (
                                bool(move_res.get("moved")) or is_joint_move
                            ):
                                immediate_move_applied = True
                                logger.info(
                                    "Immediate <move> tag applied (0s start): char=%s raw_target=%r target=%s "
                                    "from=%s channel=%s reply_msg=%s walking=%s together=%s joint_move=%s user_moved=%s",
                                    char_id,
                                    move_result.move.target_room,
                                    move_res.get("target_room_id"),
                                    move_res.get("from_room_id"),
                                    channel,
                                    last_saved_msg["id"],
                                    move_res.get("transit") is not None,
                                    is_together_move,
                                    is_joint_move,
                                    user_moved,
                                )
                            else:
                                logger.info(
                                    "Immediate <move> tag skipped: char=%s raw_target=%r together=%s "
                                    "user_moved=%s reason=%s",
                                    char_id,
                                    move_result.move.target_room,
                                    is_together_move,
                                    user_moved,
                                    move_res.get("skipped_reason") if isinstance(move_res, dict) else None,
                                )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "apply_immediate_chat_move failed for char=%s reply_msg=%s together=%s err_type=%s",
                                char_id,
                                last_saved_msg["id"],
                                is_together_move,
                                type(exc).__name__,
                            )

            # Async post-turn hooks: reinforce + M2 mood/schedule + M3 curate/summarize + M4 voice TTS (strictly ONCE per turn).
            epoch_row = await self.db.fetchone(
                "SELECT input_epoch FROM character_states WHERE character_id = ?",
                (char_id,),
            )
            expected_epoch = int(epoch_row["input_epoch"]) if epoch_row is not None else 0

            if latest_user_msg_id is None and not latest_user_text:
                logger.info(
                    "Post-turn hooks proceeding without triggering user message: char=%s room_key=%s",
                    char_id,
                    room_key,
                )

            effective_voice_plan: dict[str, Any] | None = None
            if voice_plan is not None:
                if voice_target_msg_id is not None:
                    effective_voice_plan = {**voice_plan, "message_id": int(voice_target_msg_id)}
                else:
                    logger.info(
                        "Skipped voice TTS for unsent interrupted burst bubble: char=%s room_key=%s",
                        char_id,
                        room_key,
                    )

            post_turn_reply_content = combined_sent_text
            if effective_voice_plan is not None and not effective_voice_plan.get("voice_only"):
                spoken_summary = clean_voice_transcript(str(effective_voice_plan.get("voice_text") or ""))
                if spoken_summary and spoken_summary not in post_turn_reply_content:
                    post_turn_reply_content = f"{post_turn_reply_content}\n{spoken_summary}".strip()

            effective_skip_revisor = bool(skip_schedule_revisor)
            if immediate_move_applied and not effective_skip_revisor:
                keep_for_future = _has_future_schedule_time_cue(latest_user_text, post_turn_reply_content)
                keep_for_promise_change_reason = ""
                if not keep_for_future:
                    try:
                        from app.world.promise_service import (
                            has_user_promise_cancel_cue,
                            has_user_promise_reschedule_cue,
                            list_pending_user_promises,
                        )

                        clean_reply_for_cue = clean_reply_for_schedule(post_turn_reply_content)
                        is_cancel_cue = has_user_promise_cancel_cue(latest_user_text)
                        is_reschedule_cue = has_user_promise_reschedule_cue(
                            latest_user_text,
                            clean_reply_for_cue,
                        )
                        if is_cancel_cue or is_reschedule_cue:
                            pending_for_char = await list_pending_user_promises(
                                self.db,
                                character_id=char_id,
                            )
                            if pending_for_char:
                                keep_for_promise_change_reason = (
                                    "user_promise_cancel" if is_cancel_cue else "user_promise_reschedule"
                                )
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(
                            "Skipped pending user promise cue check after immediate <move> (char=%s): %s",
                            char_id,
                            type(exc).__name__,
                        )

                if not keep_for_future and not keep_for_promise_change_reason:
                    effective_skip_revisor = True
                    logger.info(
                        "Skipping redundant post-turn schedule_revisor after immediate <move> tag: "
                        "char=%s room_key=%s target=%s reply_msg=%s",
                        char_id,
                        room_key,
                        move_result.move.target_room if move_result.move else None,
                        last_saved_msg["id"],
                    )
                else:
                    logger.info(
                        "Keeping post-turn schedule_revisor alongside immediate <move> tag due to %s: "
                        "char=%s room_key=%s reply_msg=%s",
                        keep_for_promise_change_reason or "future_time_cue",
                        char_id,
                        room_key,
                        last_saved_msg["id"],
                    )

            outcome["expected_epoch"] = expected_epoch
            outcome["trigger_message_id"] = latest_user_msg_id
            outcome["user_text"] = latest_user_text
            outcome["user_attachments"] = latest_user_attachments
            post_turn_spec: dict[str, Any] = {
                "char_id": char_id,
                "room_key": room_key,
                "user_text": latest_user_text,
                "trigger_message_id": latest_user_msg_id,
                "reply_message_id": int(last_saved_msg["id"]),
                "expected_epoch": expected_epoch,
                "manifest": composed.manifest,
                "is_followup": is_followup,
                "channel": channel,
                "reply_content": post_turn_reply_content,
                "voice_plan": effective_voice_plan,
                "skip_schedule_revisor": effective_skip_revisor,
            }
            if defer_post_turn_decision:
                # Start latency-sensitive non-decision hooks (voice TTS, reinforce, batch summarizer) immediately,
                # while deferring decision-gated hooks (mood, schedule_revisor, curate) to the room-level bundle.
                outcome["post_turn_spec"] = post_turn_spec
                self._schedule_post_turn(
                    **post_turn_spec,
                    include_immediate_hooks=True,
                    include_decision_hooks=False,
                )
            else:
                self._schedule_post_turn(**post_turn_spec)

        if not is_multi_burst:
            saved_msgs: list[dict[str, Any]] = []
            sent_bubbles: list[str] = []
            try:
                saved_msg = await _persist_single_bubble(
                    display_content,
                    bubble_thought=full_thought,
                    bubble_raw_reasoning=full_raw_reasoning,
                    bubble_meta=base_meta or None,
                    saved_msgs_list=saved_msgs,
                    sent_bubbles_list=sent_bubbles,
                    active_draft_id=draft_id,
                    world_guarded=is_world_guarded,
                    preserve_world_metadata=effective_preserve_meta,
                )
            except AppError as exc:
                if exc.code != "ERR_STALE_WORLD_INCARNATION":
                    raise
                logger.info(
                    "Discarded stale-world character reply on persist guard: "
                    "room_key=%s room_id=%s char=%s expected=(%s, %s) detail=%r",
                    room_key,
                    effective_persist_room_id,
                    char_id,
                    origin_world_id,
                    origin_world_created_at,
                    exc.detail,
                )
                outcome["aborted"] = True
                outcome["abort_reason"] = "stale_world_incarnation"
                outcome["saved_msg"] = None
                outcome["saved_msgs"] = []
                yield {
                    "type": "superseded",
                    "draft_id": draft_id,
                    "character_id": char_id,
                    "reason": "stale_world_incarnation",
                }
                return
            if tv_tag is not None:
                await self._persist_tv_message_tag(int(saved_msg["id"]), tv_tag)
            voice_target_msg_id: int | None = None
            if voice_plan is not None:
                await _attach_voice_meta_to_msg(saved_msg)
                voice_target_msg_id = int(saved_msg["id"])

            await _finalize_persisted_turn(
                saved_msgs,
                sent_bubbles,
                voice_target_msg_id=voice_target_msg_id,
                interrupted_mid_burst=False,
            )
            yield _build_character_done_evt(draft_id, saved_msg)
            return

        # Phone multi-bubble burst path (2..3 bubbles with natural typing pauses and interrupt safety).
        burst_group_id = f"burst_{uuid.uuid4().hex[:12]}"
        burst_total = len(burst_bubbles)
        voice_bubble_idx: int | None = (
            _resolve_voice_bubble_index(
                move_result.display_text,
                burst_bubbles,
                has_extracted_voice=(extracted_voice is not None),
            )
            if voice_plan is not None
            else None
        )
        saved_msgs = []
        sent_bubbles = []
        voice_target_msg_id = None
        interrupted_mid_burst = False

        # Bubble #1 (index=0): persist immediately and close initial draft_id with 0ms extra wait.
        bubble_0_meta = {
            **base_meta,
            "burst_group_id": burst_group_id,
            "burst_index": 0,
            "burst_total": burst_total,
        }
        try:
            saved_0 = await _persist_single_bubble(
                burst_bubbles[0],
                bubble_thought=full_thought,
                bubble_raw_reasoning=full_raw_reasoning,
                bubble_meta=bubble_0_meta,
                saved_msgs_list=saved_msgs,
                sent_bubbles_list=sent_bubbles,
                active_draft_id=draft_id,
                burst_group_id=burst_group_id,
                world_guarded=is_world_guarded,
                preserve_world_metadata=effective_preserve_meta,
            )
        except AppError as exc:
            if exc.code != "ERR_STALE_WORLD_INCARNATION":
                raise
            logger.info(
                "Discarded stale-world character burst bubble #0 on persist guard: "
                "room_key=%s room_id=%s char=%s expected=(%s, %s) detail=%r",
                room_key,
                effective_persist_room_id,
                char_id,
                origin_world_id,
                origin_world_created_at,
                exc.detail,
            )
            outcome["aborted"] = True
            outcome["abort_reason"] = "stale_world_incarnation"
            outcome["saved_msg"] = None
            outcome["saved_msgs"] = []
            yield {
                "type": "superseded",
                "draft_id": draft_id,
                "character_id": char_id,
                "reason": "stale_world_incarnation",
            }
            return
        if tv_tag is not None:
            await self._persist_tv_message_tag(int(saved_0["id"]), tv_tag)
        if voice_plan is not None and voice_bubble_idx == 0:
            await _attach_voice_meta_to_msg(saved_0)
            voice_target_msg_id = int(saved_0["id"])

        yield _build_character_done_evt(
            draft_id,
            saved_0,
            burst_group_id=burst_group_id,
            burst_index=0,
            burst_total=burst_total,
        )

        # Bubbles #2..#N (index=1..N-1): emit typing indicator -> cancellable delay -> delta -> persist -> done.
        for idx in range(1, burst_total):
            bubble_text = burst_bubbles[idx]
            if cancel_event is not None and cancel_event.is_set():
                interrupted_mid_burst = True
                logger.info(
                    "Phone burst interrupted before bubble #%d: room_key=%s char=%s "
                    "burst_group_id=%s sent_count=%d reason=%s",
                    idx,
                    room_key,
                    char_id,
                    burst_group_id,
                    len(saved_msgs),
                    cancel_reason_getter() if cancel_reason_getter else "interrupted",
                )
                break

            sub_draft_id = f"draft_{uuid.uuid4().hex[:10]}"
            sub_start_evt: dict[str, Any] = {
                "type": "character_start",
                "draft_id": sub_draft_id,
                "character_id": char_id,
                "character_name": char_name,
                "burst_group_id": burst_group_id,
                "burst_index": idx,
                "burst_total": burst_total,
            }
            if is_followup:
                sub_start_evt["is_followup"] = True
                if followup_style:
                    sub_start_evt["followup_style"] = followup_style
            yield sub_start_evt

            try:
                delay_s = max(0.0, float(self._burst_delay_fn(bubble_text)))
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "burst_delay_fn failed (%s); falling back to default delay",
                    type(exc).__name__,
                )
                delay_s = compute_burst_delay_seconds(bubble_text)

            if delay_s > 0.0:
                if cancel_event is not None:
                    try:
                        await asyncio.wait_for(cancel_event.wait(), timeout=delay_s)
                        interrupted_mid_burst = True
                        logger.info(
                            "Phone burst interrupted during typing delay: room_key=%s char=%s "
                            "burst_group_id=%s cancelled_index=%d sent_count=%d reason=%s",
                            room_key,
                            char_id,
                            burst_group_id,
                            idx,
                            len(saved_msgs),
                            cancel_reason_getter() if cancel_reason_getter else "interrupted",
                        )
                        break
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(delay_s)

            if cancel_event is not None and cancel_event.is_set():
                interrupted_mid_burst = True
                logger.info(
                    "Phone burst interrupted right after typing delay: room_key=%s char=%s "
                    "burst_group_id=%s cancelled_index=%d sent_count=%d reason=%s",
                    room_key,
                    char_id,
                    burst_group_id,
                    idx,
                    len(saved_msgs),
                    cancel_reason_getter() if cancel_reason_getter else "interrupted",
                )
                break

            yield {
                "type": "content_delta",
                "draft_id": sub_draft_id,
                "character_id": char_id,
                "delta": bubble_text,
            }

            if cancel_event is not None and cancel_event.is_set():
                interrupted_mid_burst = True
                logger.info(
                    "Phone burst interrupted after content_delta before persist: room_key=%s char=%s "
                    "burst_group_id=%s cancelled_index=%d sent_count=%d reason=%s",
                    room_key,
                    char_id,
                    burst_group_id,
                    idx,
                    len(saved_msgs),
                    cancel_reason_getter() if cancel_reason_getter else "interrupted",
                )
                break

            sub_meta = {
                **base_meta,
                "burst_group_id": burst_group_id,
                "burst_index": idx,
                "burst_total": burst_total,
            }
            try:
                saved_sub = await _persist_single_bubble(
                    bubble_text,
                    bubble_thought=None,
                    bubble_raw_reasoning=None,
                    bubble_meta=sub_meta,
                    saved_msgs_list=saved_msgs,
                    sent_bubbles_list=sent_bubbles,
                    active_draft_id=sub_draft_id,
                    burst_group_id=burst_group_id,
                    world_guarded=is_world_guarded,
                    preserve_world_metadata=effective_preserve_meta,
                )
            except AppError as exc:
                if exc.code != "ERR_STALE_WORLD_INCARNATION":
                    raise
                logger.info(
                    "Discarded stale-world character burst bubble #%d on persist guard: "
                    "room_key=%s room_id=%s char=%s burst_group_id=%s expected=(%s, %s) detail=%r",
                    idx,
                    room_key,
                    effective_persist_room_id,
                    char_id,
                    burst_group_id,
                    origin_world_id,
                    origin_world_created_at,
                    exc.detail,
                )
                outcome["aborted"] = True
                outcome["abort_reason"] = "stale_world_incarnation"
                yield {
                    "type": "superseded",
                    "draft_id": sub_draft_id,
                    "character_id": char_id,
                    "reason": "stale_world_incarnation",
                }
                return
            if voice_plan is not None and voice_bubble_idx == idx:
                await _attach_voice_meta_to_msg(saved_sub)
                voice_target_msg_id = int(saved_sub["id"])

            yield _build_character_done_evt(
                sub_draft_id,
                saved_sub,
                burst_group_id=burst_group_id,
                burst_index=idx,
                burst_total=burst_total,
            )

        await _finalize_persisted_turn(
            saved_msgs,
            sent_bubbles,
            voice_target_msg_id=voice_target_msg_id,
            interrupted_mid_burst=interrupted_mid_burst,
        )
        if interrupted_mid_burst:
            outcome["aborted"] = True
            yield _build_cancel_event()
            return

    async def _stream_llm_for_character(
        self,
        *,
        char_id: str,
        composed: ComposedPrompt,
        cancel_event: asyncio.Event | None = None,
        pre_request_guard: Callable[[], Any] | None = None,
    ) -> AsyncIterator[Any]:
        """Invoke llm_client streaming API cleanly with flexible adapter support."""
        if self.llm_client is None:
            raise AppError(
                "ERR_LLM_NOT_CONFIGURED",
                "大模型客户端尚未初始化",
                status_code=503,
            )

        method = (
            getattr(self.llm_client, "stream_chat", None)
            or getattr(self.llm_client, "chat_stream", None)
            or getattr(self.llm_client, "stream", None)
        )
        if method is None:
            raise AppError(
                "ERR_LLM_NOT_CONFIGURED",
                "大模型客户端缺少流式调用接口",
                status_code=500,
            )

        candidate_kwargs: dict[str, Any] = {
            "purpose": "chat_main",
            "system_prompt": composed.system_prompt,
            "messages": composed.messages,
            "manifest": composed.manifest,
            "character_id": char_id,
            "cancel_event": cancel_event,
            "pre_request_guard": pre_request_guard,
        }

        sig = inspect.signature(method)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if has_var_kw:
            call_kwargs = candidate_kwargs
        else:
            call_kwargs = {
                k: v for k, v in candidate_kwargs.items() if k in sig.parameters
            }

        stream_obj = method(**call_kwargs)
        if inspect.isawaitable(stream_obj):
            stream_obj = await stream_obj
        return stream_obj


def _normalize_llm_event(chunk: Any) -> dict[str, Any]:
    """Normalize dict or LLMStreamChunk into a uniform event dictionary."""
    if isinstance(chunk, dict):
        return chunk

    # Native support for app.llm.client.LLMStreamChunk(kind='thought'|'content'|'reset'|'done', delta, result, meta)
    kind = getattr(chunk, "kind", None)
    if kind is not None:
        result_dict: dict[str, Any] = {"type": str(kind)}
        delta = getattr(chunk, "delta", None)
        if delta is not None:
            result_dict["delta"] = delta
        meta = getattr(chunk, "meta", None)
        if isinstance(meta, dict) and meta:
            result_dict["meta"] = dict(meta)
        llm_result = getattr(chunk, "result", None)
        if llm_result is not None:
            for attr in (
                "content",
                "thought_content",
                "raw_reasoning",
                "trace_id",
                "model_id",
                "fallback_used",
                "primary_model_id",
                "fallback_from_trace_id",
            ):
                val = getattr(llm_result, attr, None)
                if val is not None:
                    result_dict[attr] = val
        return result_dict

    event_type = getattr(chunk, "type", None) or getattr(chunk, "event", None)
    if event_type:
        result: dict[str, Any] = {"type": str(event_type)}
        for attr in (
            "delta",
            "text",
            "content",
            "thought",
            "thought_content",
            "raw_reasoning",
            "trace_id",
            "model_id",
            "fallback_used",
            "primary_model_id",
            "fallback_from_trace_id",
            "meta",
            "code",
            "message",
            "detail",
            "error",
        ):
            val = getattr(chunk, attr, None)
            if val is not None:
                result[attr] = val
        return result

    if isinstance(chunk, str):
        return {"type": "content_delta", "delta": chunk}

    return {"type": "unknown", "raw": chunk}


async def _next_with_cancel(
    aiter: AsyncIterator[Any],
    cancel_event: asyncio.Event | None,
) -> tuple[bool, bool, Any]:
    """Fetch next item from async iterator, racing against cancel_event.

    Returns (cancelled, exhausted, item).
    """
    if cancel_event is None:
        try:
            item = await aiter.__anext__()
            return False, False, item
        except StopAsyncIteration:
            return False, True, None

    if cancel_event.is_set():
        return True, False, None

    next_task = asyncio.create_task(aiter.__anext__())
    cancel_task = asyncio.create_task(cancel_event.wait())
    try:
        done, pending = await asyncio.wait(
            {next_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in pending:
            try:
                await task
            except (asyncio.CancelledError, StopAsyncIteration):
                pass

        if cancel_task in done and cancel_event.is_set():
            if next_task in done and not next_task.cancelled():
                try:
                    next_task.result()
                except StopAsyncIteration:
                    pass
            return True, False, None

        try:
            item = next_task.result()
            return False, False, item
        except StopAsyncIteration:
            return False, True, None
    finally:
        if not next_task.done():
            next_task.cancel()
        if not cancel_task.done():
            cancel_task.cancel()
