"""Chat image generation core service: 0ms intent detection, 2A target resolution,
stateless chat_main prompt composition, and message-bound image orchestration.

Design guarantees:
- Pure 0ms local intent pre-filter distinguishing ``selfie`` vs ``scene`` while
  excluding non-image "生成*" phrases (e.g. 生成日程 / 生成衣橱 / 重新生成).
- Strict 2A target resolution for multi-character rooms: explicit single mention
  targets that character solo; unaddressed selfie picks latest responder solo;
  unaddressed multi-responder scene creates a multi-character frame anchored on
  the latest reply.
- Stateless ``chat_main`` prompt generation (zero tools, isolated from main chat
  KV cache, tagged with ``manifest.task == "chat_image_prompt"`` so the Prompt
  Inspector stays clean).
- Zero wasted LLM cost when the image generation engine is disabled (checked
  strictly before invoking ``chat_main``).
- Recall and ``input_epoch`` race fences before/after LLM calls and on atomic
  attachment persistence, with guaranteed WS ``message.image_failed`` cleanup.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import re
import time
from dataclasses import dataclass, field, fields as dataclass_fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from app.chat.timeline_service import detect_image_magic
from app.config import AppError
from app.db.database import Database
from app.image_gen.types import (
    MAX_DIRECTOR_REFERENCE_IMAGES,
    ImageGenRequest,
    normalize_prompt,
    supports_nai_char_reference,
)
from app.world import wardrobe_store

logger = logging.getLogger(__name__)

CHAT_IMAGE_MODES: tuple[str, ...] = ("auto", "scene", "selfie")
SCENE_FRAMING_MODES: tuple[str, ...] = ("pov_hands", "two_person", "solo_scene")
TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE: float = 0.60

_SCENE_FRAMING_MODE_SET = frozenset(SCENE_FRAMING_MODES)
_FRAMING_MODE_ALIASES: dict[str, str] = {
    "pov_hands": "pov_hands",
    "pov_hand": "pov_hands",
    "pov": "pov_hands",
    "first_person": "pov_hands",
    "first_person_hands": "pov_hands",
    "two_person": "two_person",
    "two_persons": "two_person",
    "duo": "two_person",
    "dual": "two_person",
    "couple": "two_person",
    "multi_person": "two_person",
    "two_char": "two_person",
    "2person": "two_person",
    "solo_scene": "solo_scene",
    "solo": "solo_scene",
    "single": "solo_scene",
    "single_person": "solo_scene",
    "third_person_solo": "solo_scene",
}
_MAX_NAI_CHAR_CAPTIONS = 6

_VALID_MODE_SET = frozenset(CHAT_IMAGE_MODES)

# Daily/idiomatic non-photo "拍" phrases masked out BEFORE photo/selfie intent matching
_NON_PHOTO_PAI_RE = re.compile(
    r"拍了拍|拍一拍|拍拍"
    r"|拍(?:了|一下|下|打|着)?(?:[你她他我]的?)?(?:头顶?|脑袋|脑门|肩膀?|后?背|桌子|桌面|桌|手掌?|掌|大腿|胸脯|胸口|屁股)"
    r"|拍马屁|拍电影|拍视频|拍戏|拍剧|拍段子|拍(?:个)?vlog|拍卖|拍拖|拍板|拍案"
    r"|节拍器?|合拍|半拍|慢半拍|抢拍|一拍即合"
    r"|(?:羽毛球|网球|乒乓球|球|苍蝇|蚊子)拍"
    r"|拍照(?:技术|水平|技巧|能力|风格|姿势)",
    re.IGNORECASE,
)

# Priority 1: explicit selfie triggers (longest-first; always selfie regardless of channel)
_SELFIE_PHRASES: tuple[str, ...] = (
    "生成一张自拍",
    "发一张自拍",
    "拍一张自拍",
    "来一张自拍",
    "拍张自拍照",
    "发张自拍照",
    "发张自拍",
    "拍张自拍",
    "来张自拍",
    "拍个自拍",
    "发个自拍",
    "给我自拍",
    "生成自拍",
    "自拍照",
    "发自拍",
    "拍自拍",
    "自拍",
)
_SELFIE_ASCII_RE = re.compile(r"(?<![a-z0-9])selfie(?:s)?(?![a-z0-9])", re.IGNORECASE)

# Natural Chinese "send me a photo / show your outfit" phrases -> always selfie
_SEND_PHOTO_SELFIE_PHRASES: tuple[str, ...] = (
    "发一张照片",
    "来一张照片",
    "拍给我看看",
    "发一张照",
    "来一张照",
    "发张照片",
    "来张照片",
    "拍照给我",
    "拍给我看",
    "看看你穿",
    "发照片",
    "发张照",
    "来张照",
)

# Outfit + photo pattern (e.g. "白桃今天穿啥衣服，拍一张我看看")
_OUTFIT_PHOTO_RE = re.compile(
    r"(?:穿啥|穿什么|穿的啥|穿的什么|穿搭|衣服|裙子|睡衣|家居服|对镜|镜前|照镜子)[^\n。！？!?]{0,16}拍"
    r"|拍(?:一张照片|一张照|张照片|张照|一张|个照|照)[^\n。！？!?]{0,14}"
    r"(?:穿啥|穿什么|穿搭|衣服|裙子|睡衣|家居服|对镜|镜前|我看看|给我看)"
)

# General photo phrases (phone or selfie/outfit context -> selfie; in_person without selfie cue -> scene)
_GENERAL_PHOTO_PHRASES: tuple[str, ...] = (
    "拍一张照片",
    "拍一张照",
    "拍张照片",
    "拍张照",
    "拍一张",
    "拍个照",
    "照一张",
)
_SELFIE_CONTEXT_CUE_RE = re.compile(
    r"自拍|对镜|镜前|照镜子|镜子|穿啥|穿什么|穿搭|衣服|裙子|睡衣|家居服|我看看|给我看|看看你|发我|发给我",
    re.IGNORECASE,
)

# Priority 2: short contextual follow-up nudges (ONLY trigger when recent_messages has photo context)
_CONTEXT_ONLY_MISSING_PHOTO_RE = re.compile(
    r"(?:怎么|咋)?没发(?:照片|图)|忘(?:了)?发(?:照片|图)|(?:照片|图)(?:咋)?没发"
)
_FOLLOWUP_PHOTO_RE = re.compile(
    r"(照片呢|图呢|图片呢|照片发来|照片发一下|发照片呀|怎么没发图|怎么没发照片|咋没发图|咋没发照片"
    r"|忘发照片|忘发图|忘了发照片|忘了发图|没发照片|没发图|照片没发|图没发|照片咋没发"
    r"|没收到照片|没看到图|没看到照片|照片在哪|图在哪)"
)
_RECENT_USER_PHOTO_CUE_RE = re.compile(
    r"照片|拍照|自拍|发图|拍一张|拍张照|拍个照|穿啥|穿什么|穿搭|画一张|图片|selfie",
    re.IGNORECASE,
)
_RECENT_CHAR_PHOTO_CUE_RE = re.compile(
    r"拍了一张|拍了张|拍了照|拍好|刚拍|拍照|自拍|照镜子|对镜|举起手机|拿起手机|镜头|咔嚓"
    r"|发过去|发给你|发来了|补发|传给你|照片|配图|画好了|画了一张",
    re.IGNORECASE,
)
_RECENT_SELFIE_HINT_RE = re.compile(
    r"自拍|照镜子|对镜|镜前|举起手机|拿起手机|镜头|穿啥|穿什么|穿搭|衣服|裙子|睡衣|拍了一张|拍了张|拍了照|拍照|照片|selfie",
    re.IGNORECASE,
)

# Auto-mode heuristics when manual button triggers with mode="auto"
_AUTO_SELFIE_CONTENT_RE = re.compile(
    r"自拍|对镜|镜前|照镜子|举起手机|拿起手机|举着手机|对着镜头|面对镜头|看向镜头"
    r"|前摄|前置摄像头|发照片|发张照|拍了一张|拍了张|拍给你看|发给你看|发过去[^\n。！？!?]{0,8}(?:照|图)"
    r"|selfie|mirror\s+selfie",
    re.IGNORECASE,
)

_SAFE_CHAR_ASSET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_CHAR_ASSET_EXTS: tuple[str, ...] = ("png", "jpg", "jpeg", "webp", "gif")

# Non-image "生成" phrases masked out before scene intent matching
_NON_IMAGE_GENERATE_RE = re.compile(
    r"(?:重新|重)生成"
    r"|生成[^\n，。！？,!?图画照]{0,4}(?:日程|衣橱|记忆|日记|总结|计划|语音|音频|失败|回复|消息)"
    r"|(?:日程|衣橱|记忆|日记|总结|计划|语音|音频)生成"
)

# Priority 2: scene triggers (longest-first)
_SCENE_STRONG_PHRASES: tuple[str, ...] = (
    "来一张图",
    "配一张图",
    "生成图片",
    "生成一张",
    "生成一幅",
    "生成个图",
    "生成张图",
    "画一张",
    "画一下",
    "画一幅",
    "画个图",
    "画幅图",
    "画张图",
    "帮我画",
    "给我画",
    "画出来",
    "来张图",
    "来幅图",
    "配张图",
    "生图",
    "出图",
)

_THOUGHT_BLOCK_RE = re.compile(
    r"<(?:thought|think)\b[^>]*>[\s\S]*?</(?:thought|think)>",
    re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*([\s\S]*?)\s*```$")
_PROMPT_LABEL_PREFIX_RE = re.compile(
    r"^(?:(?:positive\s+)?(?:image\s+)?prompt|tags?|output|description|画面提示词|提示词)\s*[:：]\s*",
    re.IGNORECASE,
)

# Boilerplate quality/artist/generic-style tags that conflict with active artist slots
_NAI_BOILERPLATE_TAGS = frozenset(
    {
        "best quality",
        "amazing quality",
        "very aesthetic",
        "masterpiece",
        "absurdres",
        "highres",
        "newest",
        "year 2024",
        "year 2025",
        "year 2026",
    }
)
_NAI_REDUNDANT_STYLE_TAGS = frozenset(
    {
        "anime style",
        "anime",
        "anime coloring",
        "anime illustration",
        "2d",
        "digital art",
        "digital illustration",
        "illustration",
        "high quality",
        "ultra detailed",
        "extremely detailed",
        "8k",
        "4k",
    }
)
_NAI_ARTIST_TAG_RE = re.compile(r"^(?:artist\s*:.*|by\s+[a-z0-9_ .-]+)$", re.IGNORECASE)

# Selfie/camera tags forbidden in scene mode; solo tags additionally forbidden in interactive scenes
_SCENE_FORBIDDEN_SELFIE_TAGS = frozenset(
    {
        "selfie",
        "taking selfie",
        "mirror selfie",
        "phone selfie",
        "phone camera",
        "front camera",
        "front camera pov",
        "smartphone camera",
        "camera phone",
        "holding phone",
        "holding smartphone",
        "arm outstretched",
        "outstretched arm",
        "selfie stick",
    }
)
_INTERACTION_FORBIDDEN_SOLO_TAGS = frozenset(
    {
        "solo",
        "solo focus",
        "1girl solo",
        "1boy solo",
    }
)
_POV_HANDS_TAG_KEYS = frozenset(
    {
        "pov hands",
        "pov hand",
        "headpat",
        "head pat",
        "hand on head",
        "hand on another's head",
        "hand on cheek",
        "hand on another's cheek",
        "pinching cheek",
        "holding hands",
        "petting",
        "feeding",
    }
)
_TWO_PERSON_TAG_KEYS = frozenset(
    {
        "2girls",
        "1boy",
        "2boys",
        "3girls",
        "multiple girls",
        "multiple boys",
        "couple",
        "kiss",
        "kissing",
        "french kiss",
        "hugging",
        "hug",
        "embrace",
        "embracing",
        "cuddling",
        "sitting on lap",
        "cheek-to-cheek",
        "head on shoulder",
        "holding each other",
    }
)

# Deterministic dialogue cues used ONLY as fallback when LLM omits structured JSON framing_mode
_TWO_PERSON_DIALOGUE_RE = re.compile(
    r"亲吻|亲亲|接吻|吮吻|吻住|吻上|吻了|贴上你的唇|唇瓣|舌尖[^\n。！？!?]{0,6}舔"
    r"|拥抱|抱抱|抱一抱|抱一下|抱住|抱紧|相拥|扑进(?:你|她|他)?怀里|钻进(?:你|她|他)?怀里|往你怀里|缩进你怀里"
    r"|贴贴|依偎|靠在你?肩|坐在你?腿|坐你?怀里|坐怀里|同床|共眠|共餐|并肩",
)
_POV_HANDS_DIALOGUE_RE = re.compile(
    r"摸头|摸摸头|揉头|揉揉头|揉脑袋|揉住脑袋|揉了揉[^\n。！？!?]{0,6}(?:头|脑袋|发顶)|揉揉|顺毛"
    r"|抚摸[^\n。！？!?]{0,6}(?:脸|头|发|颊)|摸脸|捏脸|捏了捏[^\n。！？!?]{0,6}脸|挑下巴"
    r"|牵手|牵住你的手|十指相扣|拉住你的手|握住你的手|喂你吃|喂食|揪住你?衣角|扯你?衣角",
)
_PROTAGONIST_INTIMATE_CUE_RE = re.compile(
    r"(?:亲|吻|抱|搂|靠|依偎|扑|钻|坐|贴|挽|牵|拉|握)[^\n。！？!?]{0,6}你(?:的?(?:怀里|腿上|肩|唇|脸|手|身旁|身边))?"
    r"|(?:和你|与你|跟你)[^\n。！？!?]{0,6}(?:一起|并肩|相拥|共餐|同床|贴贴|拥抱|接吻|亲吻)"
)

_WEIGHT_DOUBLE_COLON_RE = re.compile(r"^([+-]?\d*(?:\.\d+)?)::([\s\S]+)::$")
_TRAILING_COLON_WEIGHT_RE = re.compile(r":\s*[+-]?\d+(?:\.\d+)?\s*$")

_PERSONA_FEMALE_CUE_RE = re.compile(
    r"女孩|少女|女生|女性|女子|御姐|(?<![a-z0-9])(?:1girl|female|woman|girl)(?![a-z0-9])",
    re.IGNORECASE,
)
_PERSONA_MALE_CUE_RE = re.compile(
    r"男孩|少年|男生|男性|男子|大叔|青年男|(?<![a-z0-9])(?:1boy|male)(?![a-z0-9])",
    re.IGNORECASE,
)
_PERSONA_HAIR_COLOR_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"粉(?:色|红)?(?:长|短|中长|卷)?发"), "pink hair"),
    (re.compile(r"(?:浅蓝|天蓝)(?:色)?(?:长|短|中长|卷)?发"), "light blue hair"),
    (re.compile(r"蓝(?:色)?(?:长|短|中长|卷)?发"), "blue hair"),
    (re.compile(r"(?:银白|银)(?:色)?(?:长|短|中长|卷)?发"), "silver hair"),
    (re.compile(r"白(?:色)?(?:长|短|中长|卷)?发"), "white hair"),
    (re.compile(r"黑(?:色)?(?:长|短|中长|卷)?发"), "black hair"),
    (re.compile(r"金(?:色)?(?:长|短|中长|卷)?发"), "blonde hair"),
    (re.compile(r"(?:棕|褐|栗)(?:色)?(?:长|短|中长|卷)?发"), "brown hair"),
    (re.compile(r"(?:酒红|深红|红)(?:色)?(?:长|短|中长|卷)?发"), "red hair"),
    (re.compile(r"紫(?:色)?(?:长|短|中长|卷)?发"), "purple hair"),
    (re.compile(r"绿(?:色)?(?:长|短|中长|卷)?发"), "green hair"),
    (re.compile(r"灰(?:色)?(?:长|短|中长|卷)?发"), "grey hair"),
)
_PERSONA_VISUAL_PATTERNS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"中长发"), ("medium hair",)),
    (re.compile(r"(?<!中)长发"), ("long hair",)),
    (re.compile(r"短发"), ("short hair",)),
    (re.compile(r"双马尾"), ("twintails",)),
    (re.compile(r"(?<!双)马尾"), ("ponytail",)),
    (re.compile(r"卷发"), ("wavy hair",)),
    (re.compile(r"粉(?:色|框)?眼镜"), ("pink-framed eyewear", "glasses")),
    (re.compile(r"黑(?:色|框)?眼镜"), ("black-framed eyewear", "glasses")),
    (re.compile(r"金丝眼镜|圆框眼镜"), ("round eyewear", "glasses")),
    (re.compile(r"眼镜"), ("glasses",)),
    (re.compile(r"粉(?:色)?(?:眸|瞳|眼(?!镜))"), ("pink eyes",)),
    (re.compile(r"蓝(?:色)?(?:眸|瞳|眼(?!镜))"), ("blue eyes",)),
    (re.compile(r"(?:绯红|酒红|红)(?:色)?(?:眸|瞳|眼(?!镜))"), ("red eyes",)),
    (re.compile(r"(?:琥珀|金)(?:色)?(?:眸|瞳|眼(?!镜))"), ("amber eyes",)),
    (re.compile(r"(?:碧绿|绿)(?:色)?(?:眸|瞳|眼(?!镜))"), ("green eyes",)),
    (re.compile(r"紫(?:色)?(?:眸|瞳|眼(?!镜))"), ("purple eyes",)),
    (re.compile(r"黑(?:色)?(?:眸|瞳|眼(?!镜))"), ("black eyes",)),
)
_DISTINCT_TRAIT_TAG_RE = re.compile(
    r"\b(?:hair|ears|tail|horn|horns|wings|glasses|eyewear|headband|hairband|halo)\b",
    re.IGNORECASE,
)
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


@dataclass(slots=True)
class ComposedImagePrompt:
    """Structured prompt output produced for chat image generation."""

    prompt: str
    framing_mode: str = "solo_scene"
    char_captions: list[dict[str, Any]] = field(default_factory=list)
    char_reference_strength_override: float | None = None
    includes_protagonist: bool = False


_MIME_TO_EXT: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}

__all__ = [
    "CHAT_IMAGE_MODES",
    "SCENE_FRAMING_MODES",
    "TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE",
    "CHAT_IMAGE_PROMPT_ROUTE_CHAIN",
    "ComposedImagePrompt",
    "detect_chat_image_intent",
    "resolve_chat_image_target",
    "resolve_chat_image_prompt_purpose",
    "compose_image_prompt_with_chat_main",
    "build_image_prompt_with_chat_main",
    "generate_image_for_message",
    "generate_for_chat_message",
]

CHAT_IMAGE_PROMPT_ROUTE_CHAIN: tuple[str, ...] = (
    "chat_image_prompt",
    "utility_default",
    "chat_main",
)


# ---------------------------------------------------------------------------
# 1. 0ms Local Intent Pre-filter
# ---------------------------------------------------------------------------


def _is_phone_channel(channel: str | None) -> bool:
    if not isinstance(channel, str):
        return False
    lowered = channel.strip().lower()
    return lowered == "phone" or lowered.startswith("phone")


def _check_followup_context(
    current_text: str,
    *,
    channel: str | None,
    recent_messages: list[dict[str, Any]] | None,
) -> tuple[bool, str]:
    """Inspect last 2~4 recent messages to confirm whether a short photo follow-up nudge is valid."""
    if not recent_messages:
        return False, "selfie"

    is_phone = _is_phone_channel(channel)
    window = [m for m in list(recent_messages)[-4:] if isinstance(m, dict)]
    hit = False
    selfie_hint = is_phone
    prior_scene_only = False

    for msg in window:
        if msg.get("recalled_at") is not None:
            continue
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        stype = str(msg.get("sender_type") or "").strip().lower()
        # Avoid letting the current user nudge self-match if caller included it in recent_messages
        if stype == "user" and content == current_text:
            continue

        if stype == "user":
            prev_mode, _prev_reason = detect_chat_image_intent(
                content, channel=channel, recent_messages=None
            )
            if prev_mode == "selfie":
                hit = True
                selfie_hint = True
            elif prev_mode == "scene":
                hit = True
                prior_scene_only = True
            elif _RECENT_USER_PHOTO_CUE_RE.search(_NON_PHOTO_PAI_RE.sub(" ", content)):
                hit = True
                if _RECENT_SELFIE_HINT_RE.search(content):
                    selfie_hint = True
        elif stype == "character":
            cleaned_char = _NON_PHOTO_PAI_RE.sub(" ", content)
            if _RECENT_CHAR_PHOTO_CUE_RE.search(cleaned_char):
                hit = True
                if _RECENT_SELFIE_HINT_RE.search(cleaned_char):
                    selfie_hint = True
        else:
            cleaned_other = _NON_PHOTO_PAI_RE.sub(" ", content)
            if _RECENT_CHAR_PHOTO_CUE_RE.search(cleaned_other):
                hit = True
                if _RECENT_SELFIE_HINT_RE.search(cleaned_other):
                    selfie_hint = True

    if not hit:
        return False, "selfie"
    if selfie_hint:
        return True, "selfie"
    if prior_scene_only:
        return True, "scene"
    return True, "selfie" if is_phone else "scene"


def detect_chat_image_intent(
    user_text: str,
    *,
    channel: str | None = None,
    recent_messages: list[dict[str, Any]] | None = None,
) -> tuple[str | None, str]:
    """0ms local pre-filter detecting whether ``user_text`` requests a selfie or scene image.

    Returns ``("selfie", reason)``, ``("scene", reason)``, or ``(None, "no_match")``.
    Supports natural Chinese photo/outfit requests, daily "拍*" anti-false-positive masking,
    channel-aware classification, and short follow-up nudges backed by ``recent_messages``.
    """
    if not isinstance(user_text, str) or not user_text.strip():
        return None, "no_match"

    text = user_text.strip()
    is_phone = _is_phone_channel(channel)
    is_in_person = isinstance(channel, str) and channel.strip().lower() == "in_person"

    # Mask idiomatic non-photo "拍*" phrases first so "拍拍头"/"拍马屁"/"拍照技术" never false-trigger
    pai_masked = _NON_PHOTO_PAI_RE.sub(" ", text)

    # Priority 1a: explicit selfie phrases (always selfie)
    for phrase in _SELFIE_PHRASES:
        if phrase in pai_masked:
            return "selfie", f"selfie:{phrase}"
    if _SELFIE_ASCII_RE.search(pai_masked):
        return "selfie", "selfie:selfie"

    # Priority 1b: natural Chinese send-photo / outfit-check phrases (always selfie)
    # Defer negative "忘发照片/怎么没发照片" nudges to Priority 2 context check so they don't false-trigger alone.
    send_photo_candidate = _CONTEXT_ONLY_MISSING_PHOTO_RE.sub(" ", pai_masked)
    for phrase in _SEND_PHOTO_SELFIE_PHRASES:
        if phrase in send_photo_candidate:
            return "selfie", f"selfie:{phrase}"

    outfit_match = _OUTFIT_PHOTO_RE.search(send_photo_candidate)
    if outfit_match:
        return "selfie", f"selfie:outfit_photo:{outfit_match.group(0)[:16]}"

    # Priority 1c: general photo phrases (phone or selfie/outfit cue -> selfie; in-person -> scene)
    for phrase in _GENERAL_PHOTO_PHRASES:
        if phrase in send_photo_candidate:
            if is_phone or _SELFIE_CONTEXT_CUE_RE.search(send_photo_candidate) or not is_in_person:
                return "selfie", f"selfie:{phrase}"
            return "scene", f"scene:{phrase}"

    # Priority 2: short contextual follow-up nudges ("照片呢", "图呢", "怎么没发图", "忘发照片" ...)
    if len(text) <= 28:
        followup_match = _FOLLOWUP_PHOTO_RE.search(pai_masked)
        if followup_match:
            has_ctx, ctx_mode = _check_followup_context(
                text, channel=channel, recent_messages=recent_messages
            )
            if has_ctx:
                return ctx_mode, f"{ctx_mode}_followup:{followup_match.group(1)}"

    # Priority 3: scene mode (mask non-image "生成*" phrases with spaces first)
    sanitized = _NON_IMAGE_GENERATE_RE.sub(" ", pai_masked)

    for phrase in _SCENE_STRONG_PHRASES:
        if phrase in sanitized:
            return "scene", f"scene:{phrase}"

    if "生成" in sanitized:
        return "scene", "scene:生成"

    return None, "no_match"


# ---------------------------------------------------------------------------
# 2. 2A Target Resolution (Explicit Mention / Solo Selfie / Multi-Char Scene)
# ---------------------------------------------------------------------------


def _parse_aliases_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(a).strip() for a in raw if isinstance(a, str) and a.strip()]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(a).strip() for a in parsed if isinstance(a, str) and a.strip()]
        except (TypeError, ValueError):
            pass
    return []


def _dedupe_str_ids(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = str(item or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _find_mentioned_char_ids(
    user_text: str,
    candidate_chars: list[dict[str, Any]],
) -> list[str]:
    """Return distinct character IDs explicitly mentioned in ``user_text``."""
    text = user_text or ""
    if not text.strip() or not candidate_chars:
        return []
    text_lower = text.lower()

    tokens_by_char: dict[str, set[str]] = {}
    short_suffix_owners: dict[str, set[str]] = {}

    for ch in candidate_chars:
        cid = str(ch.get("id") or ch.get("character_id") or "").strip()
        if not cid:
            continue
        name = str(ch.get("name") or ch.get("character_name") or "").strip()
        aliases = _parse_aliases_list(ch.get("aliases")) or _parse_aliases_list(ch.get("aliases_json"))

        tokens = tokens_by_char.setdefault(cid, set())
        if name:
            tokens.add(name)
            # For 3~4 char Chinese full names (e.g. 林知夏), allow unique last-2-char given name
            if len(name) in (3, 4) and all("\u4e00" <= c <= "\u9fff" for c in name):
                short_suffix_owners.setdefault(name[-2:], set()).add(cid)
        for alias in aliases:
            if len(alias) >= 2 or (not alias.isascii() and len(alias) >= 1):
                tokens.add(alias)

    for suffix, owners in short_suffix_owners.items():
        if len(owners) == 1:
            only_cid = next(iter(owners))
            tokens_by_char[only_cid].add(suffix)

    matched: list[str] = []
    seen: set[str] = set()
    for ch in candidate_chars:
        cid = str(ch.get("id") or ch.get("character_id") or "").strip()
        if not cid or cid in seen:
            continue
        hit = False
        for tok in tokens_by_char.get(cid, ()):
            if tok.isascii():
                if len(tok) >= 2 and re.search(
                    rf"(?<![a-z0-9]){re.escape(tok.lower())}(?![a-z0-9])",
                    text_lower,
                ):
                    hit = True
                    break
            elif tok in text:
                hit = True
                break
        if hit:
            seen.add(cid)
            matched.append(cid)

    return matched


def resolve_chat_image_target(
    mode: str,
    user_text: str,
    reply_items: list[dict[str, Any]],
    room_chars: list[dict[str, Any]] | None = None,
    *,
    reply_to: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve target message, primary character, and optional companions per policy 2A.

    - Empty ``reply_items`` -> ``None``.
    - If ``user_text`` explicitly names 1 replying character (by name or alias),
      target that character's reply with ``companion_char_ids = []``.
    - Else if ``reply_to`` is a non-recalled quote of a replying character,
      lock onto that quoted character with ``companion_char_ids = []``.
    - Else if ``mode == "selfie"``, target the latest responder ``reply_items[-1]``
      with ``companion_char_ids = []`` (solo selfie).
    - Else (``mode == "scene"`` / ``"auto"``), anchor on ``reply_items[-1]`` and include all other
      distinct replying characters in ``companion_char_ids`` for a shared-frame scene.
    """
    normalized_mode = mode if mode in _VALID_MODE_SET else "scene"
    if not reply_items:
        logger.debug("resolve_chat_image_target skipped: empty reply_items (mode=%s)", normalized_mode)
        return None

    valid_replies: list[dict[str, Any]] = []
    for item in reply_items:
        if not isinstance(item, dict):
            continue
        raw_mid = item.get("message_id")
        cid = str(item.get("character_id") or "").strip()
        try:
            mid = int(raw_mid) if raw_mid is not None else 0
        except (TypeError, ValueError):
            mid = 0
        if mid > 0 and cid:
            valid_replies.append(
                {
                    "message_id": mid,
                    "character_id": cid,
                    "character_name": str(item.get("character_name") or "").strip(),
                    "content": str(item.get("content") or ""),
                }
            )

    if not valid_replies:
        logger.debug("resolve_chat_image_target skipped: no valid reply items (mode=%s)", normalized_mode)
        return None

    # Merge room_chars metadata with reply_items so name/alias matching always has full info
    char_meta_by_id: dict[str, dict[str, Any]] = {}
    for ch in room_chars or []:
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("id") or ch.get("character_id") or "").strip()
        if not cid:
            continue
        char_meta_by_id[cid] = {
            "id": cid,
            "name": str(ch.get("name") or ch.get("character_name") or "").strip(),
            "aliases": _parse_aliases_list(ch.get("aliases")) or _parse_aliases_list(ch.get("aliases_json")),
        }

    distinct_reply_cids = _dedupe_str_ids([r["character_id"] for r in valid_replies])
    reply_char_set = set(distinct_reply_cids)

    for item in valid_replies:
        cid = item["character_id"]
        if cid not in char_meta_by_id:
            char_meta_by_id[cid] = {
                "id": cid,
                "name": item["character_name"],
                "aliases": [],
            }
        elif not char_meta_by_id[cid]["name"] and item["character_name"]:
            char_meta_by_id[cid]["name"] = item["character_name"]

    # Match across all known room+reply chars so shared Chinese suffixes stay unambiguous
    all_candidates = list(char_meta_by_id.values())
    mentioned_all = _find_mentioned_char_ids(user_text or "", all_candidates)
    mentioned_repliers = [cid for cid in mentioned_all if cid in reply_char_set]

    def _latest_reply_for(char_id: str) -> dict[str, Any]:
        for r in reversed(valid_replies):
            if r["character_id"] == char_id:
                return r
        return valid_replies[-1]

    # Case 1: explicit single replying character named by user
    if len(mentioned_repliers) == 1:
        chosen_cid = mentioned_repliers[0]
        chosen = _latest_reply_for(chosen_cid)
        return {
            "message_id": chosen["message_id"],
            "character_id": chosen_cid,
            "companion_char_ids": [],
            "mode": normalized_mode,
        }

    # Case 1b: user did not name a character, but quoted a non-recalled message from a replying character
    if not mentioned_repliers and isinstance(reply_to, dict) and not reply_to.get("recalled"):
        if str(reply_to.get("sender_type") or "").strip() == "character":
            quoted_cid = str(reply_to.get("sender_id") or "").strip()
            if quoted_cid and quoted_cid in reply_char_set:
                chosen = _latest_reply_for(quoted_cid)
                return {
                    "message_id": chosen["message_id"],
                    "character_id": quoted_cid,
                    "companion_char_ids": [],
                    "mode": normalized_mode,
                }

    # Case 2: selfie mode -> always single-person selfie anchored on latest responder
    if normalized_mode == "selfie":
        if len(mentioned_repliers) >= 2:
            chosen = next(
                (r for r in reversed(valid_replies) if r["character_id"] in mentioned_repliers),
                valid_replies[-1],
            )
        else:
            chosen = valid_replies[-1]
        return {
            "message_id": chosen["message_id"],
            "character_id": chosen["character_id"],
            "companion_char_ids": [],
            "mode": "selfie",
        }

    # Case 3: scene/auto mode -> latest reply anchor + companions when >= 2 characters replied
    if len(mentioned_repliers) >= 2:
        chosen = next(
            (r for r in reversed(valid_replies) if r["character_id"] in mentioned_repliers),
            valid_replies[-1],
        )
        primary_cid = chosen["character_id"]
        companions = [cid for cid in mentioned_repliers if cid != primary_cid]
    else:
        chosen = valid_replies[-1]
        primary_cid = chosen["character_id"]
        companions = [cid for cid in distinct_reply_cids if cid != primary_cid]

    return {
        "message_id": chosen["message_id"],
        "character_id": primary_cid,
        "companion_char_ids": companions,
        "mode": normalized_mode,
    }


# ---------------------------------------------------------------------------
# 3. Stateless chat_main Prompt Composer for Image Generation
# ---------------------------------------------------------------------------


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    try:
        return dict(obj)
    except Exception:
        return {}


def _time_of_day_label(local_hour: int | None) -> str:
    if local_hour is None:
        return "未知时段"
    h = int(local_hour) % 24
    if 0 <= h <= 4:
        period = "深夜（室内暖灯或微弱月光）"
    elif 5 <= h <= 7:
        period = "清晨（柔和晨光）"
    elif 8 <= h <= 11:
        period = "上午（明亮自然日光）"
    elif 12 <= h <= 13:
        period = "中午（正午明亮日光）"
    elif 14 <= h <= 17:
        period = "下午（温暖斜射午后阳光）"
    elif 18 <= h <= 19:
        period = "傍晚（柔和黄昏暖色晚霞光）"
    else:
        period = "夜晚（温馨室内灯光与窗外夜色）"
    return f"{h:02d}:00 · {period}"


def _truncate_clean(text: str, max_chars: int) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if max_chars > 0 and len(cleaned) > max_chars:
        return cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def _format_outfit_section(outfit: dict[str, Any] | None) -> str:
    if not outfit:
        return "（未登记今日穿搭，请结合角色人设中的常驻着装风格与当前对话正文合理描绘）"
    parts: list[str] = []
    visual_tags = str(outfit.get("visual_tags") or "").strip()
    if visual_tags:
        parts.append(f"优先服装 visual_tags：{visual_tags}")
    name = str(outfit.get("name") or outfit.get("outfit_name") or "").strip()
    desc = str(outfit.get("description") or outfit.get("outfit_description") or "").strip()
    if name and desc and name not in desc:
        parts.append(f"中文穿搭描写：{name} — {desc}")
    elif desc or name:
        parts.append(f"中文穿搭描写：{desc or name}")
    acc = str(outfit.get("accessories_text") or "").strip()
    if acc:
        parts.append(f"配饰备注：{acc}")
    state_note = str(outfit.get("state_note") or "").strip()
    if state_note:
        parts.append(f"穿着状态：{state_note}")
    return "\n".join(parts) if parts else "（未登记今日穿搭）"


async def _load_user_persona(db: Database) -> dict[str, str]:
    """Load protagonist profile (name, description, appearance_tags, ref_image_*) from ``system_config.user_persona``."""
    empty: dict[str, str] = {
        "name": "你",
        "description": "",
        "appearance_tags": "",
        "ref_image_asset_id": "",
        "ref_image_etag": "",
    }
    try:
        raw = await db.get_config("user_persona", {})
    except Exception as exc:
        logger.warning("Chat image prompt user_persona lookup failed: %s", exc)
        return empty
    if isinstance(raw, dict):
        name = str(raw.get("name") or "").strip() or "你"
        description = str(raw.get("description") or "").strip()
        raw_tags = raw.get("appearance_tags")
        appearance_tags = normalize_prompt(raw_tags) if isinstance(raw_tags, str) else ""
        ref_image_asset_id = str(raw.get("ref_image_asset_id") or "").strip()
        ref_image_etag = str(raw.get("ref_image_etag") or "").strip()
        return {
            "name": name,
            "description": description,
            "appearance_tags": appearance_tags,
            "ref_image_asset_id": ref_image_asset_id,
            "ref_image_etag": ref_image_etag,
        }
    if isinstance(raw, str) and raw.strip():
        return {**empty, "description": raw.strip()}
    return empty


def _extract_persona_visual_tags(description: str) -> tuple[str, list[str]]:
    """Extract clean English visual tags and subject tag from ``user_persona.description``.

    Never blindly defaults to ``1boy``: respects feminine/masculine/neutral cues and only emits
    tags backed by explicit appearance text.
    """
    text = (description or "").strip()
    if not text:
        return "1other", []

    if _PERSONA_FEMALE_CUE_RE.search(text):
        subject = "1girl"
    elif _PERSONA_MALE_CUE_RE.search(text):
        subject = "1boy"
    else:
        subject = "1other"

    tags: list[str] = []
    seen: set[str] = set()
    for pat, hair_tag in _PERSONA_HAIR_COLOR_PATTERNS:
        if pat.search(text):
            seen.add(hair_tag.lower())
            tags.append(hair_tag)
            break

    for pat, mapped in _PERSONA_VISUAL_PATTERNS:
        if pat.search(text):
            for tag in mapped:
                key = tag.lower()
                if key not in seen:
                    seen.add(key)
                    tags.append(tag)

    # Also harvest explicit English Danbooru-style tags if user wrote English appearance traits
    for chunk in re.split(r"[,，、;；\n]+", text):
        cleaned = chunk.strip()
        if (
            cleaned
            and cleaned.isascii()
            and 2 <= len(cleaned) <= 40
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9 _'-]*", cleaned)
            and _DISTINCT_TRAIT_TAG_RE.search(cleaned)
        ):
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                tags.append(cleaned.lower())

    return subject, tags


def _build_image_system_prompt(
    *,
    mode: str,
    backend_type: str,
    has_companions: bool,
    has_user_persona: bool = False,
) -> str:
    is_tag_backend = backend_type in ("sta1n", "nai_native")

    if is_tag_backend:
        if mode == "selfie":
            selfie_format_rules = (
                "输出格式铁律（必须严格遵守）：\n"
                "1. 仅输出一行干净的英文逗号分隔 Danbooru/NovelAI 视觉标签（约 25~55 个标签）。\n"
                "2. 严禁输出任何画师名（如 artist:xxx / by xxx）、画质前缀"
                "（如 best quality, masterpiece, amazing quality, very aesthetic, absurdres, year 2024）"
                "与通用风格词（如 anime style），生图引擎会自动拼入用户激活的画风槽位。\n"
                "3. 严禁输出中文、解释文字、Markdown 代码块（```）、列表符号或 Prompt: 前缀。\n"
                "4. 外貌特征必须忠实于角色永久外貌基准（如提供了 appearance_tags，务必优先完整保留发色、发型、瞳色、物种特征与体型气质）及角色人设；"
                "服装优先采用今日穿搭的 visual_tags，若目标消息正文明确描写了换装、披衣或脱衣等即时变动，则以正文为准。"
            )
            return (
                "你是专业的动漫/二次元自拍画面视觉提示词提炼师。"
                "请根据角色人设、今日穿搭、当前所处房间环境光线、天气与近期对话，"
                "将目标角色回复转化为真实、自然、贴合角色性格的**单人女生自拍**英文标签串。\n\n"
                "自拍构图与动作要求：\n"
                "- 必须为单人自拍视角，包含核心标签：`1girl, solo, selfie, looking at viewer`。\n"
                "- 结合当前场景挑选最自然的自拍机位：`front camera pov` / `holding phone` / `mirror selfie` / `arm outstretched`，"
                "并搭配合适景别（`upper body` 或 `close-up` 或 `portrait`）。\n"
                "- 细致描绘贴合角色性格与本条消息语气的自然神态与自拍小动作"
                "（如轻笑、歪头、比耶、撩发、托腮、端着饮品、靠枕头等）。\n"
                "- 真实呈现角色此刻所在房间的背景陈设、随身小物件，以及符合当前时段与天气的光影氛围。\n\n"
                + selfie_format_rules
            )

        companion_note = (
            "当前房间存在同房同伴（见「同框同伴信息」）：若近期对话或目标回复涉及多人同框/同伴互动，"
            "请选 `two_person` 并在 `char_captions` 中清晰拆分每位角色的发色、瞳色、穿搭与互动位置；"
            "若目标回复明显是主角色与主角的二人近景亲密互动或手部互动，则以主角色与主角为画面焦点，不必强行把未参与的同伴塞进镜头。"
            if has_companions
            else "请严格结合「近期对话上下文」与「本次定格的目标角色回复」，在三大构图模式中精准三选一。"
        )
        persona_authority_note = (
            "【最高权威外貌规则】画面中涉及主角（对话中的「你」）时，主角的性别、身高、发色、眼镜等外貌特征"
            "**严格以「主角（对话中的「你」）」区块的 `user_persona`（尤其是永久英文外貌基准 `appearance_tags`）为最高权威**，"
            "覆盖角色设定（`<Role_Profile>`）中笼统的“男朋友/他/她”等默认泛称；"
            "绝不能无脑写成 `1boy`！（若提供了主角 `appearance_tags`，务必优先完整保留其中的英文视觉特征；"
            "例如主角设定为女性外貌（如长发、戴眼镜等）时，双人同框必须写 `2girls` 并完整保留其发色、发型、眼镜等外貌标签；"
            "仅当 `user_persona` 明确为男性外貌时才写 `1girl, 1boy`；若未提供外貌则用 `1girl, 1other, faceless partner, from behind` 或侧影。）"
            if has_user_persona
            else "【主角外貌规则】画面中涉及主角（对话中的「你」）时，严格以「主角（对话中的「你」）」区块为准，绝不可盲目硬套 `1boy`；若未提供具体外貌，可用 `1other, from behind` 或侧影自然呈现。"
        )
        return (
            "你是专业的动漫/二次元视觉分镜编剧与 NovelAI V4.5/V5 提示词架构师。"
            "请根据角色人设、今日穿搭、主角（对话中的「你」）真实外貌、房间环境光线、天气与近期对话，"
            "将目标角色回复定格为一幅富有临场感与互动张力的**场景画**（严禁退化成单人自拍！）。\n\n"
            f"## 构图三模式与判定铁律\n{companion_note}\n\n"
            "1. **`pov_hands`（第一人称 POV 手部互动）**：\n"
            "   - **何时选用**：最近对话或目标回复以主角的**手部轻触/局部互动**为主，如摸头、揉脑袋、揉揉、顺毛、抚摸脸颊、捏脸、挑下巴、牵手、十指相扣、递物、喂食、揪衣角等（不要求主角全身露脸）。\n"
            "   - **必须写法**：将 `pov, pov hands` + 具体互动动作 tag 置顶（如 `headpat, hand on another's head, petting, hand on cheek, pinching cheek, holding hands, from above, looking up`），"
            "生动描绘主角伸入画面的手以及角色对这只手的即时表情和动作反应（如脸红、眯眼蹭掌心、仰头微笑等）。\n"
            "   - **绝对禁词**：严禁出现 `solo`, `selfie`, `taking selfie`, `holding phone`, `phone camera`, `front camera`（`solo` 会抹掉 POV 手！）。\n"
            "   - `char_captions` 留空 `[]`。\n\n"
            "2. **`two_person`（双人/多人同框第三人称互动）**：\n"
            "   - **何时选用**：最近对话或目标回复包含**亲吻/亲亲/接吻/吮吻/拥抱/抱抱/扑进怀里/钻进怀里/贴贴/依偎/靠肩/坐腿/坐怀里/共餐/同床**等双人肢体亲密互动，或同房多角色同框互动。\n"
            "   - **必须写法**：必须两人（或多人）同框，**动作标签置顶（action-first）**："
            "`[人数与视角] -> [核心互动动作与表情] -> [景别与构图角度] -> [角色外貌与穿搭（按景别裁剪不可见部位）] -> [房间与光影]`；"
            "如 `2girls, kissing, french kiss, embracing, hugging, blush, closed eyes, from side, profile, upper body, ...`。\n"
            f"   - {persona_authority_note}\n"
            "   - **绝对禁词**：严禁出现 `solo`, `selfie`, `taking selfie`, `holding phone`, `phone camera`, `front camera`；"
            "避免无意义的 `looking at viewer`（除非剧情确实需要眼神交流，优先用 `eye contact` / `looking at another` / `from side` / `profile`）。\n"
            "   - **必须填充 `char_captions` 分槽**（按人物数量写 2 个或更多槽位）：把主角色与主角（或同伴）的外貌、穿搭、动作与坐标 `centers`（如左侧 `{\"x\": 0.35, \"y\": 0.5}`、右侧 `{\"x\": 0.65, \"y\": 0.5}`）分别隔离写入各自槽位，"
            "并在每个槽位的 `negative_caption` 中排除对方独特发色/兽耳/眼镜等特征，彻底防止 NAI 双人串色与串兽耳！可适当使用 `source#`/`target#`/`mutual#` 互动标签。\n\n"
            "3. **`solo_scene`（第三人称独处环境叙事）**：\n"
            "   - **何时选用**：**仅当**最近对话与目标回复**完全没有**与主角的任何肢体接触/手部互动/同框亲密互动、纯描述角色独自活动（看书、泡茶、看雨、整理房间等），且没有同伴共同入画时。\n"
            "   - **必须写法**：第三人称叙事构图 `1girl, solo` + 自然景别（`cowboy shot` / `full body` / `wide shot` / `upper body`）+ 具体动作与环境光影。\n"
            "   - **绝对禁词**：仍严禁出现 `selfie`, `taking selfie`, `phone camera`, `front camera`；尽量避免呆板自拍式的 `looking at viewer`。\n"
            "   - `char_captions` 留空 `[]`。\n\n"
            "## 输出格式铁律（必须严格遵守）\n"
            "1. **仅输出一个紧凑 JSON 对象**，严禁输出 Markdown 代码块（```）、中文解释或任何前后缀文字：\n"
            '   {"framing_mode": "pov_hands|two_person|solo_scene", "includes_protagonist": false, "prompt": "english, danbooru, tags...", "char_captions": [{"char_caption": "...", "centers": [{"x": 0.35, "y": 0.5}], "negative_caption": "..."}]}\n'
            "2. `includes_protagonist` 为布尔值：**仅当** `framing_mode == \"two_person\"` 且主角（对话中的「你」）本人全身/半身/侧影实际入画时为 `true`；"
            "在 `solo_scene`、`pov_hands`（仅第一人称伸手不露脸）、或仅同房 NPC 同伴与主角色同框而主角未入画时，必须为 `false`。\n"
            "3. `prompt` 为干净的英文逗号分隔 Danbooru/NovelAI 标签串（约 25~55 个标签），核心互动动作必须放最前。\n"
            "4. 严禁输出任何画师名（`artist:xxx` / `by xxx`）、画质词（`best quality`, `masterpiece`, `amazing quality`, `very aesthetic`, `absurdres`, `year 2024`）"
            "与通用风格词（`anime style`, `digital art`），生图引擎会自动拼入激活的画风槽位。\n"
            "5. 角色外貌忠实于 `appearance_tags`（但剥离其中可能残留的 `anime style` 以及当前景别不可见的部位标签）与角色人设；"
            "服装优先采用今日穿搭的 `visual_tags`，若目标消息明确描写换装或脱衣则以正文为准。"
        )

    # Natural-language English prompt for gpt_image
    if mode == "selfie":
        gpt_selfie_rules = (
            "Output Rules (strict):\n"
            "1. Output ONLY one concise, vivid English visual description paragraph (80-160 words).\n"
            "2. Do NOT output markdown code fences, labels like 'Prompt:', bullet points, or Chinese text.\n"
            "3. Stay faithful to the character's permanent physical traits (prioritize appearance_tags if provided) "
            "and today's outfit details unless the target reply explicitly describes changing clothes."
        )
        return (
            "You are a visual prompt writer for an anime/slice-of-life roleplay town. "
            "Turn the character's latest message into a natural, candid single-person girl's selfie description in English.\n"
            "Capture authentic front-camera POV or mirror selfie framing (upper body or close-up, looking at the camera), "
            "a personality-true expression and casual gesture matching her reply, her exact appearance and outfit, "
            "and the real room background with time-of-day and weather lighting.\n\n"
            + gpt_selfie_rules
        )

    return (
        "You are a visual scene director for an anime/slice-of-life roleplay town. "
        "Turn the character's latest reply and recent dialogue into a cohesive scene illustration description in English "
        "(NEVER a selfie or phone camera shot).\n\n"
        "Choose exactly one framing_mode based on the dialogue:\n"
        "- `pov_hands`: when the interaction centers on the protagonist's hands touching the character "
        "(headpat, ruffling hair, pinching cheek, holding hands, feeding). Show the protagonist's hand(s) entering from POV "
        "and the character's vivid reaction; NEVER make it a solo portrait or selfie.\n"
        "- `two_person`: when the interaction is an intimate two-person pose (kissing, hugging, cuddling, leaning into arms, "
        "sitting on lap, dining side-by-side) or includes same-room companion(s). Describe the action first and both people clearly. "
        "Treat `user_persona` (especially its English `appearance_tags` if provided) as the highest authority for the protagonist's gender and appearance (NEVER assume a default male look "
        "if `user_persona` specifies feminine, neutral, or specific hair/eyewear traits that override generic pronouns).\n"
        "- `solo_scene`: ONLY when there is zero physical interaction with the protagonist and no companion sharing the frame. "
        "Use a cinematic third-person narrative angle (no selfie, no phone camera).\n"
        "- Set `includes_protagonist` to `true` ONLY when `framing_mode` is `two_person` and the protagonist's body/face/profile appears in frame; "
        "always `false` for `solo_scene`, `pov_hands`, or NPC-companion-only scenes.\n\n"
        "Output ONLY one compact JSON object without markdown fences or extra text:\n"
        '{"framing_mode": "pov_hands|two_person|solo_scene", "includes_protagonist": false, "prompt": "80-160 word vivid English scene description", "char_captions": []}'
    )


def _strip_llm_wrappers(raw_text: str) -> str:
    text = str(raw_text or "").strip()
    if not text:
        return ""
    text = _THOUGHT_BLOCK_RE.sub("", text).strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    elif "```" in text:
        blocks = re.findall(r"```(?:[a-zA-Z0-9_-]*)\s*([\s\S]*?)```", text)
        if blocks and blocks[0].strip():
            text = blocks[0].strip()
    return text.strip()


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    if cleaned.startswith("{"):
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except (TypeError, ValueError):
            pass

    decoder = json.JSONDecoder()
    idx = cleaned.find("{")
    while idx != -1:
        try:
            parsed, _end = decoder.raw_decode(cleaned, idx)
            if isinstance(parsed, dict) and any(
                k in parsed
                for k in ("prompt", "base_prompt", "positive_prompt", "framing_mode", "includes_protagonist")
            ):
                return parsed
        except (TypeError, ValueError):
            pass
        idx = cleaned.find("{", idx + 1)
    return None


def _normalize_framing_mode(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    key = re.sub(r"[\s-]+", "_", raw.strip().lower())
    return _FRAMING_MODE_ALIASES.get(key)


def _split_top_level_tags(normalized: str) -> list[str]:
    """Split a normalized NAI tag string on top-level commas without breaking ``::...::`` or bracket weights."""
    if not normalized:
        return []
    tokens: list[str] = []
    buf: list[str] = []
    in_double_colon = False
    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0

    n = len(normalized)
    i = 0
    while i < n:
        ch = normalized[i]
        if ch == ":" and i + 1 < n and normalized[i + 1] == ":":
            if in_double_colon:
                buf.append("::")
                in_double_colon = False
                i += 2
                continue
            if normalized.find("::", i + 2) != -1:
                buf.append("::")
                in_double_colon = True
                i += 2
                continue
        if not in_double_colon:
            if ch == "(":
                paren_depth += 1
            elif ch == ")" and paren_depth > 0:
                paren_depth -= 1
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]" and bracket_depth > 0:
                bracket_depth -= 1
            elif ch == "{":
                brace_depth += 1
            elif ch == "}" and brace_depth > 0:
                brace_depth -= 1

        if (
            not in_double_colon
            and paren_depth == 0
            and bracket_depth == 0
            and brace_depth == 0
            and ch == ","
        ):
            tok = "".join(buf).strip()
            if tok:
                tokens.append(tok)
            buf.clear()
            i += 1
            continue

        buf.append(ch)
        i += 1

    if buf:
        tok = "".join(buf).strip()
        if tok:
            tokens.append(tok)
    return tokens


_BRACKET_PAIRS: dict[str, str] = {"{": "}", "[": "]", "(": ")"}
_MAX_TAG_FILTER_DEPTH = 16


def _has_enclosing_bracket_pair(text: str) -> bool:
    """Return True iff ``text[0]`` is an opening bracket whose matching closing bracket is ``text[-1]``."""
    if len(text) < 2:
        return False
    open_ch = text[0]
    close_ch = _BRACKET_PAIRS.get(open_ch)
    if close_ch is None or text[-1] != close_ch:
        return False

    depth = 0
    in_double_colon = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == ":" and i + 1 < n and text[i + 1] == ":":
            if in_double_colon:
                in_double_colon = False
                i += 2
                continue
            if text.find("::", i + 2) != -1:
                in_double_colon = True
                i += 2
                continue
        if not in_double_colon:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return i == n - 1
                if depth < 0:
                    return False
        i += 1
    return False


def _canonical_tag_key(tag: str) -> str:
    """Extract normalized lowercase tag key stripped of NAI weight wrappers for matching."""
    t = (tag or "").strip()
    if not t:
        return ""
    changed = True
    while changed and t:
        changed = False
        dc_match = _WEIGHT_DOUBLE_COLON_RE.fullmatch(t)
        if dc_match:
            t = dc_match.group(2).strip()
            changed = True
            continue
        if _has_enclosing_bracket_pair(t):
            open_ch = t[0]
            t = t[1:-1].strip()
            if open_ch == "(":
                t = _TRAILING_COLON_WEIGHT_RE.sub("", t).strip()
            changed = True
    t = t.replace("_", " ")
    t = re.sub(r"\s+", " ", t).strip().lower()
    return t


def _collect_canonical_tag_keys(tokens: list[str], *, _depth: int = 0) -> set[str]:
    """Collect canonical lowercase keys for every leaf tag, including inside weight/bracket blocks."""
    keys: set[str] = set()
    if _depth > _MAX_TAG_FILTER_DEPTH:
        return keys
    for tok in tokens:
        cleaned = (tok or "").strip()
        if not cleaned:
            continue
        dc_match = _WEIGHT_DOUBLE_COLON_RE.fullmatch(cleaned)
        if dc_match:
            inner_parts = _split_top_level_tags(dc_match.group(2).strip())
            keys.update(_collect_canonical_tag_keys(inner_parts, _depth=_depth + 1))
            continue
        if _has_enclosing_bracket_pair(cleaned):
            open_ch = cleaned[0]
            inner = cleaned[1:-1].strip()
            if open_ch == "(":
                inner = _TRAILING_COLON_WEIGHT_RE.sub("", inner).strip()
            inner_parts = _split_top_level_tags(inner)
            if len(inner_parts) > 1 or (
                len(inner_parts) == 1 and inner_parts[0] != cleaned
            ):
                keys.update(_collect_canonical_tag_keys(inner_parts, _depth=_depth + 1))
                continue
        key = _canonical_tag_key(cleaned)
        if key:
            keys.add(key)
    return keys


def _filter_tag_token(token: str, forbidden_keys: frozenset[str], *, _depth: int = 0) -> str:
    """Recursively filter a NAI tag token (including ``w::a, b::``, ``{a, b}``, ``((a, b))``, ``[a, b]``)."""
    cleaned = token.strip()
    if not cleaned:
        return ""
    if _depth >= _MAX_TAG_FILTER_DEPTH:
        key = _canonical_tag_key(cleaned)
        if not key or key in forbidden_keys or _NAI_ARTIST_TAG_RE.match(key):
            return ""
        return cleaned

    dc_match = _WEIGHT_DOUBLE_COLON_RE.fullmatch(cleaned)
    if dc_match:
        weight_prefix, inner = dc_match.group(1), dc_match.group(2)
        inner_parts = _split_top_level_tags(inner.strip())
        kept_parts: list[str] = []
        for part in inner_parts:
            filtered_part = _filter_tag_token(part, forbidden_keys, _depth=_depth + 1)
            if filtered_part:
                kept_parts.append(filtered_part)
        if not kept_parts:
            return ""
        return f"{weight_prefix}::{', '.join(kept_parts)}::"

    if _has_enclosing_bracket_pair(cleaned):
        open_ch, close_ch = cleaned[0], cleaned[-1]
        inner = cleaned[1:-1].strip()
        weight_suffix = ""
        if open_ch == "(":
            w_match = _TRAILING_COLON_WEIGHT_RE.search(inner)
            if w_match:
                weight_suffix = w_match.group(0).strip()
                inner = inner[: w_match.start()].strip()
        if not inner:
            return ""
        inner_parts = _split_top_level_tags(inner)
        kept_parts = []
        for part in inner_parts:
            filtered_part = _filter_tag_token(part, forbidden_keys, _depth=_depth + 1)
            if filtered_part:
                kept_parts.append(filtered_part)
        if not kept_parts:
            return ""
        return f"{open_ch}{', '.join(kept_parts)}{weight_suffix}{close_ch}"

    key = _canonical_tag_key(cleaned)
    if not key or key in forbidden_keys or _NAI_ARTIST_TAG_RE.match(key):
        return ""
    return cleaned


def _sanitize_nai_tags(
    raw_text: str,
    *,
    mode: str,
    framing_mode: str,
    ensure_pov_tags: bool = True,
) -> str:
    """Clean, deduplicate, and enforce framing-mode tag hygiene on NAI/Danbooru tag strings."""
    text = str(raw_text or "").strip()
    if not text:
        return ""
    text = _PROMPT_LABEL_PREFIX_RE.sub("", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "`"):
        text = text[1:-1].strip()

    lines = [re.sub(r"^\s*[-*•]\s*", "", ln).strip() for ln in text.splitlines() if ln.strip()]
    joined = ", ".join(lines)
    joined = joined.replace("，", ", ").replace("、", ", ").replace("；", ", ")
    normalized = normalize_prompt(joined)
    if not normalized:
        return ""

    raw_tokens = _split_top_level_tags(normalized)
    hard_forbidden: set[str] = set()
    if mode == "scene":
        hard_forbidden.update(_SCENE_FORBIDDEN_SELFIE_TAGS)
        if framing_mode in ("pov_hands", "two_person"):
            hard_forbidden.update(_INTERACTION_FORBIDDEN_SOLO_TAGS)

    all_forbidden = frozenset(_NAI_BOILERPLATE_TAGS | _NAI_REDUNDANT_STYLE_TAGS | hard_forbidden)

    kept: list[str] = []
    seen_keys: set[str] = set()
    for tok in raw_tokens:
        filtered = _filter_tag_token(tok, all_forbidden)
        if not filtered:
            continue
        key = _canonical_tag_key(filtered)
        if key and key in seen_keys:
            continue
        if key:
            seen_keys.add(key)
        kept.append(filtered)

    # Preserve non-forbidden content if model only returned boilerplate quality tags
    if not kept and raw_tokens:
        hard_set = frozenset(hard_forbidden)
        for tok in raw_tokens:
            filtered = _filter_tag_token(tok, hard_set)
            if filtered:
                kept.append(filtered)

    if ensure_pov_tags and mode == "scene" and framing_mode == "pov_hands" and kept:
        kept_keys = _collect_canonical_tag_keys(kept)
        has_pov = "pov" in kept_keys
        has_pov_hands = ("pov hands" in kept_keys) or ("pov hand" in kept_keys)
        if not has_pov and not has_pov_hands:
            kept = ["pov", "pov hands", *kept]
        elif has_pov and not has_pov_hands:
            pov_idx = next(
                (idx for idx, t in enumerate(kept) if "pov" in _collect_canonical_tag_keys([t])),
                0,
            )
            kept.insert(pov_idx + 1, "pov hands")
        elif has_pov_hands and not has_pov:
            kept.insert(0, "pov")

    return normalize_prompt(", ".join(kept))


def _sanitize_generated_prompt(
    raw_text: str,
    *,
    backend_type: str,
    mode: str = "selfie",
    framing_mode: str = "solo_scene",
) -> str:
    text = _strip_llm_wrappers(raw_text)
    if not text:
        return ""

    text = _PROMPT_LABEL_PREFIX_RE.sub("", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "`"):
        text = text[1:-1].strip()

    if backend_type in ("sta1n", "nai_native"):
        return _sanitize_nai_tags(text, mode=mode, framing_mode=framing_mode)

    # gpt_image: clean natural-language paragraph
    return re.sub(r"\s+", " ", text).strip()


def _clamp_center_coord(raw: Any, default: float) -> float:
    if isinstance(raw, bool) or raw is None:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return round(max(0.0, min(1.0, val)), 2)


def _default_center_for_slot(idx: int) -> list[dict[str, float]]:
    if idx == 0:
        return [{"x": 0.35, "y": 0.5}]
    if idx == 1:
        return [{"x": 0.65, "y": 0.5}]
    return [{"x": 0.5, "y": 0.5}]


def _normalize_char_captions(
    raw_captions: Any,
    *,
    mode: str,
    framing_mode: str,
) -> list[dict[str, Any]]:
    """Validate and sanitize NovelAI V4/V4.5/V5 ``char_captions`` entries for ``two_person`` scenes."""
    if mode != "scene" or framing_mode != "two_person" or not isinstance(raw_captions, list):
        return []

    normalized: list[dict[str, Any]] = []
    for item in raw_captions:
        if len(normalized) >= _MAX_NAI_CHAR_CAPTIONS:
            break
        if not isinstance(item, dict):
            continue
        raw_cap = item.get("char_caption")
        if raw_cap is None:
            raw_cap = item.get("caption")
        cleaned_cap = _sanitize_nai_tags(
            str(raw_cap or ""),
            mode="scene",
            framing_mode="two_person",
            ensure_pov_tags=False,
        )
        if not cleaned_cap:
            continue

        raw_centers = item.get("centers")
        if isinstance(raw_centers, dict):
            raw_centers = [raw_centers]
        norm_centers: list[dict[str, float]] = []
        if isinstance(raw_centers, list):
            for center in raw_centers:
                if not isinstance(center, dict):
                    continue
                if "x" in center or "y" in center:
                    norm_centers.append(
                        {
                            "x": _clamp_center_coord(center.get("x"), 0.5),
                            "y": _clamp_center_coord(center.get("y"), 0.5),
                        }
                    )
        if not norm_centers:
            norm_centers = _default_center_for_slot(len(normalized))

        raw_neg = item.get("negative_caption")
        if raw_neg is None:
            raw_neg = item.get("uc")
        cleaned_neg = normalize_prompt(str(raw_neg or ""))

        normalized.append(
            {
                "char_caption": cleaned_cap,
                "centers": norm_centers,
                "negative_caption": cleaned_neg,
            }
        )

    return normalized


def _infer_framing_mode_from_text(
    prompt_text: str,
    *,
    target_text: str,
    recent_messages: list[dict[str, Any]] | None,
    has_companions: bool,
) -> str:
    """Infer ``pov_hands`` / ``two_person`` / ``solo_scene`` when LLM falls back to plain text."""
    tag_keys = _collect_canonical_tag_keys(_split_top_level_tags(normalize_prompt(prompt_text)))
    if tag_keys & _POV_HANDS_TAG_KEYS or ("pov" in tag_keys and "solo" not in tag_keys):
        return "pov_hands"
    if tag_keys & _TWO_PERSON_TAG_KEYS:
        return "two_person"

    # Inspect latest user utterance and target character reply for physical interaction cues
    latest_user_text = ""
    for msg in reversed(list(recent_messages or [])):
        if isinstance(msg, dict) and str(msg.get("sender_type") or "") == "user":
            latest_user_text = str(msg.get("content") or "").strip()
            if latest_user_text:
                break

    user_has_two = bool(_TWO_PERSON_DIALOGUE_RE.search(latest_user_text))
    user_has_pov = bool(_POV_HANDS_DIALOGUE_RE.search(latest_user_text))
    target_has_two = bool(_TWO_PERSON_DIALOGUE_RE.search(target_text or ""))
    target_has_pov = bool(_POV_HANDS_DIALOGUE_RE.search(target_text or ""))

    if user_has_pov and not user_has_two:
        return "pov_hands"
    if user_has_two or target_has_two:
        return "two_person"
    if target_has_pov:
        return "pov_hands"
    if has_companions and "solo" not in tag_keys:
        return "two_person"
    return "solo_scene"


def _extract_distinct_trait_tags(source_tags: list[str], other_tags: list[str]) -> str:
    """Extract distinctive hair/ears/glasses trait tags present in ``source_tags`` but not ``other_tags``."""
    other_keys = {_canonical_tag_key(t) for t in other_tags}
    picked: list[str] = []
    seen: set[str] = set()
    for tag in source_tags:
        key = _canonical_tag_key(tag)
        if not key or key in other_keys or key in seen:
            continue
        if _DISTINCT_TRAIT_TAG_RE.search(key):
            seen.add(key)
            picked.append(tag)
    return normalize_prompt(", ".join(picked[:6]))


def _parse_optional_bool(raw: Any) -> bool | None:
    """Parse an optional JSON boolean value strictly (accepts bool or 'true'/'false' strings)."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    logger.warning(
        "Ignored malformed includes_protagonist value (%r, type=%s); falling back to deterministic inference",
        raw,
        type(raw).__name__,
    )
    return None


def _resolve_includes_protagonist(
    *,
    mode: str,
    framing_mode: str,
    raw_includes_protagonist: Any,
    companion_chars: list[dict[str, Any]],
    target_text: str,
    recent_messages: list[dict[str, Any]] | None,
    user_persona: dict[str, str],
) -> tuple[bool, str]:
    """Determine whether the protagonist's body/face appears in frame with explicit logging.

    Hard invariants:
    - ``mode == "selfie"`` -> ALWAYS ``False``.
    - ``framing_mode in ("solo_scene", "pov_hands")`` (any non-``two_person``) -> ALWAYS ``False``.
    - ``framing_mode == "two_person"`` -> honors explicit LLM ``includes_protagonist`` first;
      when omitted, deterministically infers based on companion presence and dialogue cues.
    """
    parsed_llm_flag = _parse_optional_bool(raw_includes_protagonist)

    if mode == "selfie":
        if parsed_llm_flag is True:
            logger.info("Overriding includes_protagonist=True -> False in selfie mode")
        return False, "selfie_mode"

    if framing_mode != "two_person":
        if parsed_llm_flag is True:
            logger.info(
                "Overriding includes_protagonist=True -> False for framing_mode=%s (strict non-two_person guard)",
                framing_mode,
            )
        return False, f"framing_{framing_mode}"

    if parsed_llm_flag is not None:
        logger.info("Resolved includes_protagonist=%s from LLM JSON (framing_mode=two_person)", parsed_llm_flag)
        return parsed_llm_flag, "llm_json"

    if not companion_chars:
        logger.info(
            "Inferred includes_protagonist=True for two_person scene (no same-room companions)"
        )
        return True, "inferred_no_companions"

    target_str = (target_text or "").strip()
    recent_window = [_as_dict(m) for m in list(recent_messages or [])[-3:]]
    combined_dialogue = f"{target_str} " + " ".join(
        str(m.get("content") or "") for m in recent_window
    )
    matched_comp_ids = _find_mentioned_char_ids(combined_dialogue, companion_chars)
    companion_id_set = {
        str(c.get("id") or "").strip() for c in companion_chars if str(c.get("id") or "").strip()
    }
    companion_spoke_recently = any(
        str(m.get("sender_type") or "") == "character"
        and str(m.get("sender_id") or "").strip() in companion_id_set
        for m in recent_window
    )

    latest_user_text = ""
    for msg in reversed(recent_window):
        if str(msg.get("sender_type") or "") == "user":
            candidate = str(msg.get("content") or "").strip()
            if candidate:
                latest_user_text = candidate
                break

    user_name = str(user_persona.get("name") or "").strip()
    protagonist_named = bool(user_name and user_name != "你" and user_name in combined_dialogue)
    user_mentioned_comp_ids = _find_mentioned_char_ids(latest_user_text, companion_chars)
    protagonist_physical_cue = bool(
        (
            _TWO_PERSON_DIALOGUE_RE.search(latest_user_text)
            and not user_mentioned_comp_ids
            and "你们" not in latest_user_text
        )
        or _PROTAGONIST_INTIMATE_CUE_RE.search(target_str)
        or (
            _TWO_PERSON_DIALOGUE_RE.search(target_str)
            and ("你" in target_str or protagonist_named)
        )
    )

    if protagonist_physical_cue:
        result, reason = True, "inferred_protagonist_interaction_cue"
    elif matched_comp_ids or companion_spoke_recently:
        result, reason = False, "inferred_companion_active"
    elif "你" in target_str or protagonist_named:
        result, reason = True, "inferred_protagonist_referenced"
    else:
        result, reason = False, "inferred_companion_present_fail_closed"

    logger.info(
        "Inferred includes_protagonist=%s for two_person scene with %d companion(s) "
        "(reason=%s, matched_companions=%s, user_mentioned_companions=%s, companion_spoke=%s)",
        result,
        len(companion_chars),
        reason,
        matched_comp_ids,
        user_mentioned_comp_ids,
        companion_spoke_recently,
    )
    return result, reason


def _build_protagonist_caption_tokens(user_persona: dict[str, str]) -> list[str]:
    """Build sanitized English NAI ``char_captions`` tokens for the protagonist.

    Prioritizes explicit ``user_persona.appearance_tags`` (vision-extracted or user-edited
    Danbooru tags) over weak regex guessing on ``description``, strips CJK/non-ASCII dirty
    tokens before injecting into NAI ``char_captions``, and ensures a subject tag leads the
    slot without ever blindly defaulting to ``1boy``.
    """
    raw_appearance = normalize_prompt(str(user_persona.get("appearance_tags") or ""))
    desc = str(user_persona.get("description") or "")

    if raw_appearance:
        cleaned_app = _sanitize_nai_tags(
            raw_appearance,
            mode="scene",
            framing_mode="two_person",
            ensure_pov_tags=False,
        )
        raw_tokens = _split_top_level_tags(cleaned_app)
        app_tokens = [
            tok for tok in raw_tokens if tok.isascii() and _ASCII_LETTER_RE.search(tok)
        ]
        dropped_count = len(raw_tokens) - len(app_tokens)
        if dropped_count > 0:
            logger.info(
                "Filtered %d non-ASCII/non-tag token(s) from user_persona.appearance_tags for NAI char_captions",
                dropped_count,
            )
        if app_tokens:
            app_keys = _collect_canonical_tag_keys(app_tokens)
            if app_keys & {"1girl", "1boy", "1other"}:
                return app_tokens
            combined_hint = f"{raw_appearance}, {desc}" if desc else raw_appearance
            subject_tag, _ = _extract_persona_visual_tags(combined_hint)
            return [subject_tag, *app_tokens]

    fallback_source = f"{raw_appearance}\n{desc}" if raw_appearance and desc else (raw_appearance or desc)
    subject_tag, user_visual_tags = _extract_persona_visual_tags(fallback_source)
    if not user_visual_tags:
        return []
    cleaned_user = _sanitize_nai_tags(
        ", ".join([subject_tag, *user_visual_tags]),
        mode="scene",
        framing_mode="two_person",
        ensure_pov_tags=False,
    )
    return _split_top_level_tags(cleaned_user)


def _synthesize_fallback_char_captions(
    *,
    primary_appearance_tags: str,
    primary_outfit: dict[str, Any] | None,
    user_persona: dict[str, str],
    companion_chars: list[dict[str, Any]],
    companion_outfits: dict[str, dict[str, Any] | None],
    target_text: str,
    recent_messages: list[dict[str, Any]] | None,
    includes_protagonist: bool | None = None,
) -> list[dict[str, Any]]:
    """Build safe 2-slot English ``char_captions`` when a ``two_person`` LLM reply omitted them.

    Never injects raw Chinese prose into NAI captions; returns ``[]`` if insufficient English
    visual cues exist so caller cleanly relies on the main prompt + softened reference strength.
    """
    primary_parts: list[str] = ["1girl"]
    if primary_appearance_tags:
        primary_parts.append(primary_appearance_tags)
    primary_outfit_tags = str((primary_outfit or {}).get("visual_tags") or "").strip()
    if primary_outfit_tags:
        primary_parts.append(primary_outfit_tags)

    cleaned_primary = _sanitize_nai_tags(
        ", ".join(primary_parts),
        mode="scene",
        framing_mode="two_person",
        ensure_pov_tags=False,
    )
    primary_tokens = _split_top_level_tags(cleaned_primary)
    if len(primary_tokens) < 2:
        return []

    # Decide whether slot 2 is the protagonist or a same-room companion
    combined_dialogue = f"{target_text or ''} " + " ".join(
        str(_as_dict(m).get("content") or "") for m in list(recent_messages or [])[-3:]
    )
    mentioned_companion: dict[str, Any] | None = None
    if companion_chars:
        matched_ids = _find_mentioned_char_ids(combined_dialogue, companion_chars)
        if matched_ids:
            mentioned_companion = next(
                (c for c in companion_chars if str(c.get("id") or "") == matched_ids[0]),
                None,
            )

    if includes_protagonist is None:
        protagonist_interaction = bool(
            _TWO_PERSON_DIALOGUE_RE.search(combined_dialogue)
            or _POV_HANDS_DIALOGUE_RE.search(combined_dialogue)
            or _PROTAGONIST_INTIMATE_CUE_RE.search(target_text or "")
            or "你" in (target_text or "")
        )
        use_companion = mentioned_companion is not None or (
            bool(companion_chars) and not protagonist_interaction
        )
        use_protagonist = not use_companion
    elif includes_protagonist:
        use_companion = False
        use_protagonist = True
    else:
        use_companion = bool(companion_chars)
        use_protagonist = False

    slot2_tokens: list[str] = []
    if use_companion and companion_chars:
        comp = mentioned_companion or companion_chars[0]
        comp_id = str(comp.get("id") or "").strip()
        comp_app = str(comp.get("appearance_tags") or "").strip()
        comp_outfit = companion_outfits.get(comp_id)
        comp_outfit_tags = str((comp_outfit or {}).get("visual_tags") or "").strip()
        comp_parts = ["1girl"]
        if comp_app:
            comp_parts.append(comp_app)
        if comp_outfit_tags:
            comp_parts.append(comp_outfit_tags)
        cleaned_comp = _sanitize_nai_tags(
            ", ".join(comp_parts),
            mode="scene",
            framing_mode="two_person",
            ensure_pov_tags=False,
        )
        slot2_tokens = _split_top_level_tags(cleaned_comp)
    elif use_protagonist:
        slot2_tokens = _build_protagonist_caption_tokens(user_persona)

    if len(slot2_tokens) < 2:
        return []

    slot1_neg = _extract_distinct_trait_tags(slot2_tokens, primary_tokens)
    slot2_neg = _extract_distinct_trait_tags(primary_tokens, slot2_tokens)
    return [
        {
            "char_caption": normalize_prompt(", ".join(primary_tokens)),
            "centers": [{"x": 0.35, "y": 0.5}],
            "negative_caption": slot1_neg,
        },
        {
            "char_caption": normalize_prompt(", ".join(slot2_tokens)),
            "centers": [{"x": 0.65, "y": 0.5}],
            "negative_caption": slot2_neg,
        },
    ]


def _parse_scene_prompt_response(
    raw_content: str,
    *,
    backend_type: str,
    target_text: str,
    recent_messages: list[dict[str, Any]] | None,
    has_companions: bool,
    primary_appearance_tags: str,
    primary_outfit: dict[str, Any] | None,
    user_persona: dict[str, str],
    companion_chars: list[dict[str, Any]],
    companion_outfits: dict[str, dict[str, Any] | None],
) -> ComposedImagePrompt:
    """Parse structured JSON or graceful plain-text LLM output for ``mode='scene'``."""
    is_tag_backend = backend_type in ("sta1n", "nai_native")
    stripped = _strip_llm_wrappers(raw_content)
    parsed_json = _extract_json_object(stripped)

    raw_prompt_str = ""
    raw_framing: Any = None
    raw_captions: Any = None
    raw_includes_protagonist: Any = None
    used_json = False

    if parsed_json is not None:
        used_json = True
        raw_framing = parsed_json.get("framing_mode")
        raw_captions = parsed_json.get("char_captions")
        raw_includes_protagonist = parsed_json.get("includes_protagonist")
        for key in ("prompt", "base_prompt", "positive_prompt"):
            val = parsed_json.get(key)
            if isinstance(val, str) and val.strip():
                raw_prompt_str = val.strip()
                break
            if isinstance(val, list):
                joined_items = ", ".join(str(x).strip() for x in val if str(x).strip())
                if joined_items:
                    raw_prompt_str = joined_items
                    break
    else:
        raw_prompt_str = stripped
        if stripped:
            logger.info(
                "Scene prompt LLM returned plain text instead of JSON; falling back gracefully (len=%d)",
                len(stripped),
            )

    framing_mode = _normalize_framing_mode(raw_framing)
    if framing_mode is None:
        framing_mode = _infer_framing_mode_from_text(
            raw_prompt_str,
            target_text=target_text,
            recent_messages=recent_messages,
            has_companions=has_companions,
        )

    includes_protagonist, _includes_reason = _resolve_includes_protagonist(
        mode="scene",
        framing_mode=framing_mode,
        raw_includes_protagonist=raw_includes_protagonist,
        companion_chars=companion_chars,
        target_text=target_text,
        recent_messages=recent_messages,
        user_persona=user_persona,
    )

    cleaned_prompt = _sanitize_generated_prompt(
        raw_prompt_str,
        backend_type=backend_type,
        mode="scene",
        framing_mode=framing_mode,
    )

    char_captions: list[dict[str, Any]] = []
    if is_tag_backend and framing_mode == "two_person":
        char_captions = _normalize_char_captions(
            raw_captions,
            mode="scene",
            framing_mode=framing_mode,
        )
        if len(char_captions) < 2:
            synthesized = _synthesize_fallback_char_captions(
                primary_appearance_tags=primary_appearance_tags,
                primary_outfit=primary_outfit,
                user_persona=user_persona,
                companion_chars=companion_chars,
                companion_outfits=companion_outfits,
                target_text=target_text,
                recent_messages=recent_messages,
                includes_protagonist=includes_protagonist,
            )
            if synthesized:
                logger.info(
                    "Synthesized fallback %d-slot char_captions for two_person scene "
                    "(used_json=%s llm_slots=%d includes_protagonist=%s)",
                    len(synthesized),
                    used_json,
                    len(char_captions),
                    includes_protagonist,
                )
                char_captions = synthesized
            elif len(char_captions) < 2:
                # Avoid incomplete 1-slot char_captions that could suppress the second character
                if char_captions:
                    logger.info(
                        "Dropped incomplete 1-slot char_captions in two_person scene; relying on base prompt"
                    )
                char_captions = []

    strength_override = (
        TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE if framing_mode == "two_person" else None
    )
    return ComposedImagePrompt(
        prompt=cleaned_prompt,
        framing_mode=framing_mode,
        char_captions=char_captions,
        char_reference_strength_override=strength_override,
        includes_protagonist=includes_protagonist,
    )


async def resolve_chat_image_prompt_purpose(db: Database) -> str:
    """Resolve effective route purpose in priority order: chat_image_prompt -> utility_default -> chat_main."""
    for candidate in CHAT_IMAGE_PROMPT_ROUTE_CHAIN:
        row = await db.fetchone(
            """
            SELECT mr.purpose
            FROM model_routes mr
            JOIN providers p ON p.id = mr.provider_id
            WHERE mr.purpose = ?
              AND mr.provider_id IS NOT NULL
              AND mr.model_id IS NOT NULL
              AND TRIM(mr.model_id) != ''
              AND p.enabled = 1
            LIMIT 1
            """,
            (candidate,),
        )
        if row is not None:
            return candidate
    return "chat_main"


async def compose_image_prompt_with_chat_main(
    db: Database,
    llm_client: Any,
    *,
    mode: str,
    backend_type: str,
    target_msg: dict[str, Any],
    primary_char: dict[str, Any],
    companion_chars: list[dict[str, Any]] | None = None,
    room_info: dict[str, Any] | None = None,
    weather_text: str = "",
    local_hour: int | None = None,
    recent_messages: list[dict[str, Any]] | None = None,
    reply_to: dict[str, Any] | None = None,
) -> ComposedImagePrompt:
    """Invoke stateless LLM route (chat_image_prompt -> utility_default -> chat_main) to compose
    a structured image prompt (including framing mode, ``char_captions``, and strength override)."""
    # Lazy import to avoid circular module dependency with schedule_service
    from app.world.schedule_service import _extract_persona_profile

    normalized_mode = "selfie" if mode == "selfie" else "scene"
    normalized_backend = str(backend_type or "sta1n").strip() or "sta1n"

    user_persona = await _load_user_persona(db)
    user_name = user_persona["name"]
    user_desc = user_persona["description"]
    user_appearance_tags = user_persona.get("appearance_tags", "")

    primary = _as_dict(primary_char)
    primary_id = str(primary.get("id") or target_msg.get("sender_id") or "").strip()
    primary_name = str(primary.get("name") or target_msg.get("sender_name") or primary_id or "角色").strip()
    primary_appearance_tags = str(primary.get("appearance_tags") or "").strip()
    primary_profile = _extract_persona_profile(str(primary.get("persona_text") or ""), max_chars=2400)
    if not primary_profile:
        primary_profile = str(primary.get("short_bio") or "").strip()

    primary_outfit: dict[str, Any] | None = None
    if primary_id:
        try:
            primary_outfit = await wardrobe_store.get_current_outfit(db, primary_id)
        except Exception as exc:
            logger.warning("Chat image prompt outfit lookup failed for %s: %s", primary_id, exc)

    norm_companions: list[dict[str, Any]] = []
    if normalized_mode == "scene" and companion_chars:
        seen_cids = {primary_id}
        for comp in companion_chars:
            cd = _as_dict(comp)
            cid = str(cd.get("id") or "").strip()
            if not cid or cid in seen_cids:
                continue
            seen_cids.add(cid)
            norm_companions.append(cd)

    companion_blocks: list[str] = []
    companion_outfits: dict[str, dict[str, Any] | None] = {}
    for idx, comp in enumerate(norm_companions, start=1):
        cid = str(comp.get("id") or "").strip()
        cname = str(comp.get("name") or cid).strip()
        c_appearance = str(comp.get("appearance_tags") or "").strip()
        cprofile = _extract_persona_profile(str(comp.get("persona_text") or ""), max_chars=1600)
        if not cprofile:
            cprofile = str(comp.get("short_bio") or "").strip()
        coutfit: dict[str, Any] | None = None
        try:
            coutfit = await wardrobe_store.get_current_outfit(db, cid)
        except Exception as exc:
            logger.warning("Chat image prompt companion outfit lookup failed for %s: %s", cid, exc)
        companion_outfits[cid] = coutfit
        c_lines = [f"### 同框同伴 {idx}：{cname}"]
        if c_appearance:
            c_lines.append(f"- 角色永久外貌基准（appearance_tags）：{c_appearance}")
        c_lines.append(f"- 角色设定：\n{cprofile or '（无详细设定）'}")
        c_lines.append(f"- 今日穿搭：\n{_format_outfit_section(coutfit)}")
        companion_blocks.append("\n".join(c_lines))

    effective_weather = (weather_text or "").strip()
    if not effective_weather:
        try:
            effective_weather = (await wardrobe_store.get_town_weather(db) or "").strip()
        except Exception as exc:
            logger.warning("Chat image prompt weather lookup failed: %s", exc)

    room = _as_dict(room_info)
    place_name = str(room.get("place_name") or target_msg.get("place_name") or "").strip()
    room_name = str(room.get("room_name") or room.get("name") or target_msg.get("room_name") or "").strip()
    place_desc = str(room.get("place_description") or "").strip()
    room_desc = str(room.get("room_description") or room.get("description") or "").strip()

    if place_name and room_name:
        location_label = f"{place_name} · {room_name}"
    else:
        location_label = room_name or place_name or "小镇房间"

    env_lines = [
        f"- 地点与房间：{location_label}",
        f"- 当前时段与光线：{_time_of_day_label(local_hour)}",
        f"- 今日天气：{effective_weather or '晴朗微风'}",
    ]
    if place_desc:
        env_lines.append(f"- 地点环境：{place_desc}")
    if room_desc:
        env_lines.append(f"- 房间陈设：{room_desc}")

    user_speaker_label = f"主角（{user_name}）" if user_name and user_name != "你" else "主角（你）"
    recent_list = list(recent_messages or [])[-6:]
    dialogue_lines: list[str] = []
    for msg in recent_list:
        md = _as_dict(msg)
        content = _truncate_clean(str(md.get("content") or ""), 280)
        if not content:
            continue
        stype = str(md.get("sender_type") or "")
        if stype == "user":
            speaker = user_speaker_label
        elif stype == "character":
            speaker = str(md.get("sender_name") or md.get("sender_id") or "角色")
        else:
            speaker = "系统"
        dialogue_lines.append(f"- {speaker}：{content}")

    target_content = str(target_msg.get("content") or "").strip()
    target_msg_id = target_msg.get("id")

    primary_lines = [f"## 主角色：{primary_name}"]
    if primary_appearance_tags:
        primary_lines.append(
            f"- 角色永久外貌基准（appearance_tags，请严格保留）：{primary_appearance_tags}"
        )
    primary_lines.append(f"- 角色设定（<Role_Profile>）：\n{primary_profile or '（无详细设定）'}")
    primary_lines.append(f"- 今日穿搭：\n{_format_outfit_section(primary_outfit)}")

    user_sections: list[str] = [
        f"## 生图任务\n- 模式：{'女生自拍（selfie）' if normalized_mode == 'selfie' else '场景画（scene）'}\n- 目标引擎：{normalized_backend}",
        "## 当前场景环境\n" + "\n".join(env_lines),
        "\n".join(primary_lines),
    ]
    if normalized_mode == "scene":
        safe_user_desc = (
            user_desc[:1200].rstrip() + ("…" if len(user_desc) > 1200 else "")
            if user_desc
            else ""
        )
        persona_lines = [
            "## 主角（对话中的「你」）",
            f"- 称呼：{user_name}",
        ]
        if user_appearance_tags:
            persona_lines.append(
                "- 主角永久英文外貌基准（appearance_tags，最高权威视觉标签，双人同框主角入画时务必优先完整保留）："
                f"{user_appearance_tags}"
            )
        if safe_user_desc:
            persona_lines.append(
                "- 真实设定与外貌特征（最高权威，覆盖角色设定中任何“男朋友/他/她”等默认泛称）：\n"
                f"{safe_user_desc}"
            )
        elif not user_appearance_tags:
            persona_lines.append(
                "- 真实设定与外貌特征：（未填写具体外貌；若双人同框需呈现主角，请勿凭空默认 `1boy`，"
                "可用 `1other, faceless partner, from behind` 或侧影自然呈现）"
            )
        user_sections.append("\n".join(persona_lines))

    if companion_blocks:
        user_sections.append("## 同框同伴信息（同房在场角色）\n" + "\n\n".join(companion_blocks))
    if dialogue_lines:
        user_sections.append("## 近期对话上下文（最近 6 条）\n" + "\n".join(dialogue_lines))
    if isinstance(reply_to, dict) and not reply_to.get("recalled"):
        quote_excerpt = _truncate_clean(str(reply_to.get("excerpt") or ""), 120)
        if quote_excerpt:
            quote_sender = str(reply_to.get("sender_name") or reply_to.get("sender_id") or "消息")
            user_sections.append(f"## 本轮引用的消息\n- {quote_sender}：{quote_excerpt}")

    output_instruction = (
        "请直接输出最终英文提示词，不要附加任何解释。"
        if normalized_mode == "selfie"
        else "请严格输出紧凑 JSON 对象（包含 framing_mode、includes_protagonist、prompt、char_captions），不要附加任何解释或 Markdown 代码块。"
    )
    user_sections.append(
        f"## 本次定格的目标角色回复（{primary_name}）\n"
        f"{target_content or '（无正文，请结合当前场景自然呈现）'}\n\n"
        f"{output_instruction}"
    )

    system_prompt = _build_image_system_prompt(
        mode=normalized_mode,
        backend_type=normalized_backend,
        has_companions=bool(norm_companions),
        has_user_persona=bool(user_desc or user_appearance_tags),
    )
    user_prompt = "\n\n".join(user_sections)

    preferred_purpose = await resolve_chat_image_prompt_purpose(db)
    start_idx = CHAT_IMAGE_PROMPT_ROUTE_CHAIN.index(preferred_purpose)
    candidate_purposes = CHAT_IMAGE_PROMPT_ROUTE_CHAIN[start_idx:]

    res: Any = None
    used_purpose = preferred_purpose
    for idx, cand_purpose in enumerate(candidate_purposes):
        manifest: dict[str, Any] = {
            "task": "chat_image_prompt",
            "route_purpose": cand_purpose,
            "mode": normalized_mode,
            "message_id": target_msg_id,
            "backend_type": normalized_backend,
            "character_id": primary_id,
            "companion_char_ids": [str(c.get("id") or "") for c in norm_companions],
        }
        try:
            res = await llm_client.complete(
                purpose=cand_purpose,
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                manifest=manifest,
                character_id=primary_id or None,
            )
            used_purpose = cand_purpose
            break
        except AppError as exc:
            is_last = idx == len(candidate_purposes) - 1
            if exc.code == "ERR_MODEL_ROUTE_UNCONFIGURED" and not is_last:
                logger.info(
                    "Chat image prompt route '%s' unconfigured; falling back to '%s'",
                    cand_purpose,
                    candidate_purposes[idx + 1],
                )
                continue
            raise

    raw_content = str(getattr(res, "content", "") or "")
    if normalized_mode == "selfie":
        cleaned_prompt = _sanitize_generated_prompt(
            raw_content,
            backend_type=normalized_backend,
            mode="selfie",
            framing_mode="selfie",
        )
        composed = ComposedImagePrompt(
            prompt=cleaned_prompt,
            framing_mode="selfie",
            char_captions=[],
            char_reference_strength_override=None,
            includes_protagonist=False,
        )
    else:
        composed = _parse_scene_prompt_response(
            raw_content,
            backend_type=normalized_backend,
            target_text=target_content,
            recent_messages=recent_list,
            has_companions=bool(norm_companions),
            primary_appearance_tags=primary_appearance_tags,
            primary_outfit=primary_outfit,
            user_persona=user_persona,
            companion_chars=norm_companions,
            companion_outfits=companion_outfits,
        )

    if not composed.prompt:
        logger.warning(
            "%s returned empty image prompt (message_id=%s char=%s mode=%s raw_len=%d)",
            used_purpose,
            target_msg_id,
            primary_id,
            normalized_mode,
            len(raw_content),
        )
        raise AppError(
            "ERR_CHAT_IMAGE_PROMPT_EMPTY",
            "模型未返回有效的生图提示词，请稍后重试",
            status_code=502,
            detail={"message_id": target_msg_id, "mode": normalized_mode, "purpose": used_purpose},
        )

    logger.info(
        "Built chat image prompt via %s (message_id=%s char=%s mode=%s framing=%s "
        "includes_protagonist=%s backend=%s companions=%d char_captions=%d "
        "ref_strength_override=%s len=%d)",
        used_purpose,
        target_msg_id,
        primary_id,
        normalized_mode,
        composed.framing_mode,
        composed.includes_protagonist,
        normalized_backend,
        len(norm_companions),
        len(composed.char_captions),
        composed.char_reference_strength_override,
        len(composed.prompt),
    )
    return composed


async def build_image_prompt_with_chat_main(
    db: Database,
    llm_client: Any,
    *,
    mode: str,
    backend_type: str,
    target_msg: dict[str, Any],
    primary_char: dict[str, Any],
    companion_chars: list[dict[str, Any]] | None = None,
    room_info: dict[str, Any] | None = None,
    weather_text: str = "",
    local_hour: int | None = None,
    recent_messages: list[dict[str, Any]] | None = None,
    reply_to: dict[str, Any] | None = None,
) -> str:
    """Backward-compatible wrapper returning only the composed prompt string."""
    composed = await compose_image_prompt_with_chat_main(
        db,
        llm_client,
        mode=mode,
        backend_type=backend_type,
        target_msg=target_msg,
        primary_char=primary_char,
        companion_chars=companion_chars,
        room_info=room_info,
        weather_text=weather_text,
        local_hour=local_hour,
        recent_messages=recent_messages,
        reply_to=reply_to,
    )
    return composed.prompt


# ---------------------------------------------------------------------------
# 4. End-to-End Message Image Generation Orchestrator
# ---------------------------------------------------------------------------


async def _broadcast_ws(ws_hub: Any, event_type: str, payload: dict[str, Any]) -> None:
    """Safely broadcast a WebSocket event, supporting both WSHub and 1-arg test stubs."""
    if ws_hub is None:
        return
    broadcast_fn = getattr(ws_hub, "broadcast", None)
    if not callable(broadcast_fn):
        return

    safe_payload = dict(payload)
    try:
        use_single_dict = False
        try:
            sig = inspect.signature(broadcast_fn)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if not has_varargs and len(positional) == 1:
                use_single_dict = True
        except (TypeError, ValueError):
            use_single_dict = False

        if use_single_dict:
            res = broadcast_fn({"type": event_type, "payload": safe_payload, **safe_payload})
        else:
            res = broadcast_fn(event_type, safe_payload)
        if inspect.isawaitable(res):
            await res
    except Exception as exc:  # noqa: BLE001
        logger.warning("ws_hub.broadcast(%s) failed: %s", event_type, exc)


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


async def _resolve_local_hour_and_date(db: Database, created_at: Any) -> tuple[int, str]:
    tz_name = str(await db.get_config("system_timezone", "Asia/Shanghai") or "Asia/Shanghai")
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        logger.warning("Invalid system_timezone=%r; falling back to UTC", tz_name)
        tz = ZoneInfo("UTC")
    utc_dt = _parse_iso_utc(created_at) or datetime.now(timezone.utc)
    local_dt = utc_dt.astimezone(tz)
    return local_dt.hour, local_dt.strftime("%Y-%m-%d")


async def _load_room_info(db: Database, room_id: str | None, char_id: str) -> dict[str, Any] | None:
    effective_room_id = (room_id or "").strip()
    if not effective_room_id and char_id:
        state_row = await db.fetchone(
            "SELECT room_id FROM character_states WHERE character_id = ?",
            (char_id,),
        )
        if state_row is not None and state_row["room_id"]:
            effective_room_id = str(state_row["room_id"]).strip()

    if not effective_room_id:
        return None

    row = await db.fetchone(
        """
        SELECT r.id AS room_id,
               r.name AS room_name,
               r.description AS room_description,
               tp.id AS place_id,
               tp.name AS place_name,
               tp.description AS place_description
        FROM rooms r
        JOIN town_places tp ON tp.id = r.place_id
        WHERE r.id = ?
        """,
        (effective_room_id,),
    )
    return dict(row) if row is not None else None


async def _load_recent_visible_messages(
    db: Database,
    *,
    room_key: str,
    character_id: str,
    upto_seq: int | None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    conditions = ["tm.room_key = ?", "tm.recalled_at IS NULL"]
    params: list[Any] = [room_key]
    if upto_seq is not None and upto_seq > 0:
        conditions.append("tm.seq <= ?")
        params.append(int(upto_seq))
    if character_id:
        conditions.append(
            "EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)"
        )
        params.append(character_id)
    params.append(max(1, int(limit)))

    rows = await db.fetchall(
        f"""
        SELECT tm.id, tm.seq, tm.sender_type, tm.sender_id, tm.content, tm.created_at,
               c.name AS sender_name
        FROM timeline_messages tm
        LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
        WHERE {" AND ".join(conditions)}
        ORDER BY tm.seq DESC
        LIMIT ?
        """,
        params,
    )
    return [dict(r) for r in reversed(rows)]


async def _verify_message_and_epoch(
    db: Database,
    *,
    message_id: int,
    char_id: str,
    expected_epoch: int | None,
    stage: str,
) -> None:
    msg_row = await db.fetchone(
        "SELECT recalled_at FROM timeline_messages WHERE id = ?",
        (int(message_id),),
    )
    if msg_row is None or msg_row["recalled_at"] is not None:
        logger.info(
            "Chat image generation aborted at stage=%s: message_id=%s missing or recalled",
            stage,
            message_id,
        )
        raise AppError(
            "ERR_MESSAGE_RECALLED",
            "该消息已撤回，已取消生图",
            status_code=409,
            detail={"message_id": int(message_id), "stage": stage},
        )

    if expected_epoch is not None:
        epoch_row = await db.fetchone(
            "SELECT input_epoch FROM character_states WHERE character_id = ?",
            (char_id,),
        )
        current_epoch = int(epoch_row["input_epoch"]) if epoch_row is not None else 0
        if current_epoch != int(expected_epoch):
            logger.info(
                "Chat image generation aborted at stage=%s due to stale input_epoch: "
                "message_id=%s char=%s expected=%d current=%d",
                stage,
                message_id,
                char_id,
                int(expected_epoch),
                current_epoch,
            )
            raise AppError(
                "ERR_STALE_TURN_EPOCH",
                "对话状态已更新，已取消过期的生图任务",
                status_code=409,
                detail={
                    "message_id": int(message_id),
                    "character_id": char_id,
                    "expected_epoch": int(expected_epoch),
                    "current_epoch": current_epoch,
                    "stage": stage,
                },
            )


def _resolve_effective_chat_image_mode(requested_mode: str, target_msg: dict[str, Any]) -> str:
    """Resolve ``auto`` into concrete ``selfie`` or ``scene``; strictly respect explicit modes."""
    if requested_mode in ("scene", "selfie"):
        return requested_mode

    room_key = str(target_msg.get("room_key") or "").strip().lower()
    channel = str(target_msg.get("channel") or "").strip().lower()
    if room_key.startswith("phone:") or _is_phone_channel(channel):
        return "selfie"

    content = str(target_msg.get("content") or "")
    if _AUTO_SELFIE_CONTENT_RE.search(content):
        return "selfie"
    return "scene"


def _load_character_reference_images(
    settings: Any,
    primary_char: dict[str, Any],
) -> list[tuple[bytes, str]]:
    """Safely load target character's ``ref_image_asset_id`` from ``data_dir/character-assets``."""
    raw_asset_id = str(primary_char.get("ref_image_asset_id") or "").strip()
    if not raw_asset_id:
        return []
    if not _SAFE_CHAR_ASSET_ID_RE.fullmatch(raw_asset_id):
        logger.warning(
            "Ignored invalid character ref_image_asset_id=%r for char=%s",
            raw_asset_id,
            primary_char.get("id"),
        )
        return []

    data_dir = getattr(settings, "data_dir", None)
    if data_dir is None:
        logger.warning(
            "Unable to load character reference image %s: settings.data_dir unavailable",
            raw_asset_id,
        )
        return []

    root = (Path(data_dir) / "character-assets").resolve()
    if not root.is_dir():
        logger.warning(
            "Character reference image directory missing while loading ref_image_asset_id=%s",
            raw_asset_id,
        )
        return []

    for ext in _CHAR_ASSET_EXTS:
        candidate = (root / f"{raw_asset_id}.{ext}").resolve()
        if candidate.parent != root or not candidate.is_file() or candidate.is_symlink():
            continue
        try:
            raw = candidate.read_bytes()
        except OSError as exc:
            logger.warning(
                "Failed reading character reference image %s for char=%s: %s",
                raw_asset_id,
                primary_char.get("id"),
                exc,
            )
            return []
        detected = detect_image_magic(raw)
        if detected is None:
            logger.warning(
                "Invalid image magic in character reference file %s for char=%s",
                candidate.name,
                primary_char.get("id"),
            )
            return []
        mime, _det_ext = detected
        return [(raw, mime)]

    logger.warning(
        "Character reference image file not found on disk: ref_image_asset_id=%s char=%s",
        raw_asset_id,
        primary_char.get("id"),
    )
    return []


async def _load_same_room_companion_chars(
    db: Database,
    *,
    room_id: str,
    primary_char_id: str,
) -> list[dict[str, Any]]:
    """Fallback lookup for other enabled characters currently present in the same physical room."""
    clean_room_id = (room_id or "").strip()
    if not clean_room_id:
        return []
    rows = await db.fetchall(
        """
        SELECT c.*
        FROM characters c
        JOIN character_states cs ON cs.character_id = c.id
        WHERE c.enabled = 1
          AND cs.room_id = ?
          AND c.id != ?
        ORDER BY c.sort_order ASC, c.id ASC
        """,
        (clean_room_id, primary_char_id),
    )
    return [dict(r) for r in rows]


def _resolve_effective_nai_model(raw_cfg: dict[str, Any]) -> str:
    """Resolve the NAI model that will actually execute (including active artist slot override)."""
    nai_cfg = raw_cfg.get("nai_native") if isinstance(raw_cfg.get("nai_native"), dict) else {}
    default_model = str(nai_cfg.get("model") or "nai-diffusion-4-5-full").strip() or "nai-diffusion-4-5-full"
    if bool(raw_cfg.get("enable_artist_slots")):
        raw_slots = raw_cfg.get("artist_slots")
        active_id = str(raw_cfg.get("active_artist_slot") or "").strip()
        if isinstance(raw_slots, list) and raw_slots:
            matched_slot = next(
                (s for s in raw_slots if isinstance(s, dict) and str(s.get("id") or "").strip() == active_id),
                raw_slots[0] if isinstance(raw_slots[0], dict) else None,
            )
            if isinstance(matched_slot, dict):
                slot_model = str(matched_slot.get("model") or "").strip()
                if slot_model:
                    return slot_model
    return default_model


def _load_user_reference_image(
    settings: Any,
    user_persona: dict[str, str],
) -> tuple[bytes, str] | None:
    """Safely load protagonist's ``ref_image_asset_id`` via ``app.world.user_assets.load_user_asset_bytes``."""
    raw_asset_id = str(user_persona.get("ref_image_asset_id") or "").strip()
    if not raw_asset_id:
        return None
    if settings is None:
        logger.warning(
            "Unable to load protagonist reference image %s: settings unavailable",
            raw_asset_id,
        )
        return None

    user_assets_dir = getattr(settings, "user_assets_dir", None)
    if user_assets_dir is None:
        data_dir = getattr(settings, "data_dir", None)
        if data_dir is None:
            logger.warning(
                "Unable to load protagonist reference image %s: settings.user_assets_dir unavailable",
                raw_asset_id,
            )
            return None
        user_assets_dir = Path(data_dir) / "user-assets"
    else:
        user_assets_dir = Path(user_assets_dir)

    try:
        from app.world.user_assets import load_user_asset_bytes
    except ImportError as exc:
        logger.warning(
            "Unable to load protagonist reference image %s: app.world.user_assets unavailable (%s)",
            raw_asset_id,
            exc,
        )
        return None

    try:
        raw = load_user_asset_bytes(user_assets_dir, raw_asset_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed loading protagonist reference image %s from %s: %s",
            raw_asset_id,
            user_assets_dir,
            exc,
        )
        return None

    if not raw:
        logger.warning(
            "Protagonist reference image not found or empty: ref_image_asset_id=%s dir=%s",
            raw_asset_id,
            user_assets_dir,
        )
        return None

    detected = detect_image_magic(raw)
    if detected is None:
        logger.warning(
            "Invalid image magic in protagonist reference image %s (bytes=%d)",
            raw_asset_id,
            len(raw),
        )
        return None

    mime, _det_ext = detected
    return raw, mime


async def _apply_user_reference_gate(
    db: Database,
    *,
    settings: Any,
    raw_cfg: dict[str, Any],
    backend_type: str,
    effective_mode: str,
    composed: ComposedImagePrompt,
    primary_ref_images: list[tuple[bytes, str]],
    message_id: int,
) -> tuple[list[tuple[bytes, str]], bool]:
    """Strictly gate Track 2 protagonist pixel reference image appending.

    Appends protagonist reference image ONLY when ALL 5 conditions hold:
    1. ``effective_mode == "scene"``
    2. ``composed.framing_mode == "two_person"``
    3. ``composed.includes_protagonist is True``
    4. Active backend is ``nai_native`` with ``enable_char_reference=True``,
       ``enable_user_char_reference=True``, and a 4.5+/5 model supporting ``director_reference_*``
    5. ``user_persona.ref_image_asset_id`` is non-empty and loads valid image bytes.

    Preserves strict order ``[primary_char_ref, user_ref]`` (or ``[user_ref]`` if primary has none),
    bounded by ``MAX_DIRECTOR_REFERENCE_IMAGES``, and logs every skipped/gated branch clearly.
    """
    refs = list(primary_ref_images)
    if not (
        effective_mode == "scene"
        and composed.framing_mode == "two_person"
        and composed.includes_protagonist is True
    ):
        if effective_mode == "scene":
            logger.debug(
                "Protagonist pixel reference gated off (message_id=%s mode=%s framing=%s includes_protagonist=%s)",
                message_id,
                effective_mode,
                composed.framing_mode,
                composed.includes_protagonist,
            )
        return refs, False

    user_persona = await _load_user_persona(db)
    user_asset_id = user_persona.get("ref_image_asset_id", "")
    if not user_asset_id:
        return refs, False

    has_appearance_tags = bool(user_persona.get("appearance_tags"))
    nai_cfg = raw_cfg.get("nai_native") if isinstance(raw_cfg.get("nai_native"), dict) else {}
    enable_char_ref = bool(nai_cfg.get("enable_char_reference", True))
    enable_user_char_ref = bool(nai_cfg.get("enable_user_char_reference", False))
    effective_nai_model = _resolve_effective_nai_model(raw_cfg)

    if backend_type != "nai_native":
        logger.info(
            "Skipping protagonist pixel reference image (message_id=%s asset_id=%s): "
            "active_backend=%s does not support director_reference; relying on appearance_tags/persona only "
            "(has_appearance_tags=%s)",
            message_id,
            user_asset_id,
            backend_type,
            has_appearance_tags,
        )
        return refs, False

    if not enable_char_ref:
        logger.info(
            "Skipping protagonist pixel reference image (message_id=%s asset_id=%s): "
            "nai_native.enable_char_reference=False; relying on appearance_tags/persona only "
            "(has_appearance_tags=%s)",
            message_id,
            user_asset_id,
            has_appearance_tags,
        )
        return refs, False

    if not enable_user_char_ref:
        logger.info(
            "Skipping protagonist pixel reference image (message_id=%s asset_id=%s): "
            "nai_native.enable_user_char_reference=False; injected appearance_tags/persona text only "
            "(has_appearance_tags=%s)",
            message_id,
            user_asset_id,
            has_appearance_tags,
        )
        return refs, False

    if not supports_nai_char_reference(effective_nai_model):
        logger.info(
            "Skipping protagonist pixel reference image (message_id=%s asset_id=%s): "
            "model=%s does not support NAI 4.5+/5 director_reference; relying on appearance_tags/persona only "
            "(has_appearance_tags=%s)",
            message_id,
            user_asset_id,
            effective_nai_model,
            has_appearance_tags,
        )
        return refs, False

    if len(refs) >= MAX_DIRECTOR_REFERENCE_IMAGES:
        logger.warning(
            "Skipping protagonist pixel reference image (message_id=%s asset_id=%s): "
            "reference_images already reached MAX_DIRECTOR_REFERENCE_IMAGES=%d",
            message_id,
            user_asset_id,
            MAX_DIRECTOR_REFERENCE_IMAGES,
        )
        return refs, False

    user_ref = _load_user_reference_image(settings, user_persona)
    if user_ref is None:
        return refs, False

    refs.append(user_ref)
    logger.info(
        "Appended protagonist pixel reference image to NAI director_reference_images "
        "(message_id=%s asset_id=%s total_refs=%d primary_has_ref=%s model=%s)",
        message_id,
        user_asset_id,
        len(refs),
        len(primary_ref_images) > 0,
        effective_nai_model,
    )
    return refs, True


def _build_image_gen_request(
    *,
    prompt: str,
    kind: str,
    reference_images: list[tuple[bytes, str]],
    framing_mode: str | None = None,
    char_captions: list[dict[str, Any]] | None = None,
    char_reference_strength_override: float | None = None,
    includes_protagonist: bool = False,
    user_reference_included: bool = False,
) -> ImageGenRequest:
    """Construct ``ImageGenRequest`` with optional scene framing, NAI ``char_captions``, and strength override."""
    extra: dict[str, Any] = {}
    if framing_mode in _SCENE_FRAMING_MODE_SET:
        extra["scene_framing_mode"] = framing_mode

    req_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "kind": kind,
        "reference_images": list(reference_images),
        "extra": extra,
    }
    req_field_names = {f.name for f in dataclass_fields(ImageGenRequest)}
    if "char_captions" in req_field_names and char_captions:
        req_kwargs["char_captions"] = list(char_captions)
    if (
        "char_reference_strength_override" in req_field_names
        and char_reference_strength_override is not None
    ):
        req_kwargs["char_reference_strength_override"] = float(char_reference_strength_override)
    if "includes_protagonist" in req_field_names:
        req_kwargs["includes_protagonist"] = bool(includes_protagonist)
    if "user_reference_included" in req_field_names:
        req_kwargs["user_reference_included"] = bool(user_reference_included)
    return ImageGenRequest(**req_kwargs)


async def generate_image_for_message(
    db: Database,
    llm_client: Any,
    image_gen_service: Any,
    timeline_service: Any,
    ws_hub: Any,
    *,
    message_id: int,
    mode: str = "auto",
    companion_char_ids: list[str] | None = None,
    expected_epoch: int | None = None,
    reply_to: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate an image for a character chat message, persist attachment, and broadcast WS events."""
    started_mono = time.monotonic()

    # 1. Validate mode
    if mode not in _VALID_MODE_SET:
        raise AppError(
            "ERR_INVALID_IMAGE_MODE",
            f"不支持的生图模式：{mode}（仅支持 auto / scene / selfie）",
            status_code=400,
            detail={"mode": mode, "allowed": list(CHAT_IMAGE_MODES)},
        )

    # 2. Check image_gen enabled switch strictly BEFORE invoking chat_main (zero wasted LLM cost)
    if image_gen_service is None:
        logger.info(
            "Chat image generation rejected: image_gen_service unavailable (message_id=%s mode=%s)",
            message_id,
            mode,
        )
        raise AppError(
            "ERR_IMAGE_GEN_DISABLED",
            "请先在「设置 → 生图引擎」开启生图引擎开关",
            status_code=400,
        )

    raw_cfg = await image_gen_service.get_raw_config()
    if not bool(raw_cfg.get("enabled")):
        logger.info(
            "Chat image generation blocked: image_gen disabled (message_id=%s mode=%s)",
            message_id,
            mode,
        )
        raise AppError(
            "ERR_IMAGE_GEN_DISABLED",
            "请先在「设置 → 生图引擎」开启生图引擎开关",
            status_code=400,
        )

    backend_type = str(raw_cfg.get("active_backend") or "sta1n")
    validate_backend_fn = getattr(image_gen_service, "validate_backend_configured", None)
    if callable(validate_backend_fn):
        backend_type = validate_backend_fn(raw_cfg, backend=backend_type)

    if llm_client is None:
        raise AppError(
            "ERR_LLM_UNAVAILABLE",
            "主对话模型客户端未初始化，无法生成图片提示词",
            status_code=503,
        )

    # 3. Validate target message, character, and optional expected_epoch
    target_msg = await timeline_service.get_message(int(message_id))
    if target_msg is None:
        raise AppError(
            "ERR_MESSAGE_NOT_FOUND",
            f"消息不存在：{message_id}",
            status_code=404,
            detail={"message_id": int(message_id)},
        )

    if target_msg.get("recalled_at") is not None:
        raise AppError(
            "ERR_MESSAGE_RECALLED",
            "该消息已撤回，无法生成图片",
            status_code=409,
            detail={"message_id": int(message_id)},
        )

    if target_msg.get("sender_type") != "character":
        raise AppError(
            "ERR_INVALID_IMAGE_TARGET",
            "仅支持为角色消息生成图片",
            status_code=400,
            detail={"message_id": int(message_id), "sender_type": target_msg.get("sender_type")},
        )

    char_id = str(target_msg.get("sender_id") or "").strip()
    room_key = str(target_msg.get("room_key") or "")
    if not char_id:
        raise AppError(
            "ERR_INVALID_IMAGE_TARGET",
            "目标消息缺少角色标识",
            status_code=400,
            detail={"message_id": int(message_id)},
        )

    primary_row = await db.fetchone("SELECT * FROM characters WHERE id = ?", (char_id,))
    if primary_row is None:
        raise AppError(
            "ERR_CHARACTER_NOT_FOUND",
            f"角色不存在：{char_id}",
            status_code=404,
            detail={"character_id": char_id},
        )
    primary_char = dict(primary_row)

    effective_mode = _resolve_effective_chat_image_mode(mode, target_msg)
    image_kind = "chat_selfie" if effective_mode == "selfie" else "chat_scene"
    logger.info(
        "Chat image generation mode resolved: requested=%s effective=%s kind=%s message_id=%s room_key=%s char=%s",
        mode,
        effective_mode,
        image_kind,
        message_id,
        room_key,
        char_id,
    )

    await _verify_message_and_epoch(
        db,
        message_id=int(message_id),
        char_id=char_id,
        expected_epoch=expected_epoch,
        stage="pre_generate",
    )

    # 4. Broadcast WS message.image_generating (any subsequent failure must broadcast image_failed)
    await _broadcast_ws(
        ws_hub,
        "message.image_generating",
        {
            "room_key": room_key,
            "message_id": int(message_id),
            "character_id": char_id,
            "mode": effective_mode,
        },
    )

    try:
        room_info = await _load_room_info(db, target_msg.get("room_id"), char_id)

        # Collect companion characters for multi-character scenes (with physical-room DB fallback
        # when caller omitted companion_char_ids, while preserving explicit empty list from 2A policy)
        companion_chars: list[dict[str, Any]] = []
        if effective_mode == "scene":
            if companion_char_ids is not None:
                clean_comp_ids = [
                    cid for cid in _dedupe_str_ids(list(companion_char_ids)) if cid != char_id
                ]
                if clean_comp_ids:
                    placeholders = ",".join("?" for _ in clean_comp_ids)
                    comp_rows = await db.fetchall(
                        f"SELECT * FROM characters WHERE id IN ({placeholders})",
                        tuple(clean_comp_ids),
                    )
                    row_map = {str(r["id"]): dict(r) for r in comp_rows}
                    companion_chars = [row_map[cid] for cid in clean_comp_ids if cid in row_map]
            else:
                is_phone_msg = _is_phone_channel(target_msg.get("channel")) or room_key.strip().lower().startswith(
                    "phone:"
                )
                if not is_phone_msg:
                    physical_room_id = str(target_msg.get("room_id") or "").strip()
                    if not physical_room_id and room_key.startswith("room:"):
                        physical_room_id = room_key[5:].strip()
                    if not physical_room_id and isinstance(room_info, dict):
                        physical_room_id = str(room_info.get("room_id") or "").strip()
                    if physical_room_id:
                        companion_chars = await _load_same_room_companion_chars(
                            db,
                            room_id=physical_room_id,
                            primary_char_id=char_id,
                        )
                        if companion_chars:
                            logger.info(
                                "Auto-discovered %d same-room companion(s) for scene image: "
                                "message_id=%s room_id=%s primary=%s companions=%s",
                                len(companion_chars),
                                message_id,
                                physical_room_id,
                                char_id,
                                [str(c.get("id") or "") for c in companion_chars],
                            )

        local_hour, local_date = await _resolve_local_hour_and_date(db, target_msg.get("created_at"))
        weather_text = ""
        try:
            weather_text = (await wardrobe_store.get_town_weather(db, local_date=local_date) or "").strip()
        except Exception as exc:
            logger.warning("Chat image town weather lookup failed: %s", exc)

        recent_messages = await _load_recent_visible_messages(
            db,
            room_key=room_key,
            character_id=char_id,
            upto_seq=target_msg.get("seq"),
            limit=6,
        )

        # 5. Compose structured prompt with stateless route, then re-verify fences before generating image
        composed = await compose_image_prompt_with_chat_main(
            db,
            llm_client,
            mode=effective_mode,
            backend_type=backend_type,
            target_msg=target_msg,
            primary_char=primary_char,
            companion_chars=companion_chars,
            room_info=room_info,
            weather_text=weather_text,
            local_hour=local_hour,
            recent_messages=recent_messages,
            reply_to=reply_to,
        )
        prompt_text = composed.prompt

        await _verify_message_and_epoch(
            db,
            message_id=int(message_id),
            char_id=char_id,
            expected_epoch=expected_epoch,
            stage="post_prompt",
        )

        effective_settings = getattr(image_gen_service, "settings", None) or getattr(
            timeline_service, "settings", None
        )
        primary_ref_images = _load_character_reference_images(effective_settings, primary_char)
        ref_images, user_ref_appended = await _apply_user_reference_gate(
            db,
            settings=effective_settings,
            raw_cfg=raw_cfg,
            backend_type=backend_type,
            effective_mode=effective_mode,
            composed=composed,
            primary_ref_images=primary_ref_images,
            message_id=int(message_id),
        )

        scene_framing_mode = composed.framing_mode if effective_mode == "scene" else None
        effective_includes_protagonist = bool(
            effective_mode == "scene" and composed.includes_protagonist
        )
        img_req = _build_image_gen_request(
            prompt=prompt_text,
            kind=image_kind,
            reference_images=ref_images,
            framing_mode=scene_framing_mode,
            char_captions=composed.char_captions,
            char_reference_strength_override=composed.char_reference_strength_override,
            includes_protagonist=effective_includes_protagonist,
            user_reference_included=user_ref_appended,
        )

        gen_result = await image_gen_service.generate_image(
            prompt=img_req,
            character_id=char_id,
            message_id=int(message_id),
            kind=image_kind,
            reference_images=ref_images,
            pinned=False,
        )
        images = gen_result.get("images") if isinstance(gen_result, dict) else None
        if not isinstance(images, list) or not images or not isinstance(images[0], dict):
            raise AppError(
                "ERR_IMAGE_GEN_EMPTY_RESULT",
                "生图引擎未返回有效图片结果",
                status_code=502,
                detail={"message_id": int(message_id)},
            )

        # 6. Map first generated image to ChatAttachment and atomically append to timeline message
        first_img = images[0]
        asset_id = str(first_img.get("asset_id") or first_img.get("id") or "").strip()
        if not asset_id:
            raise AppError(
                "ERR_IMAGE_GEN_EMPTY_RESULT",
                "生图引擎返回的图片缺少资产 ID",
                status_code=502,
                detail={"message_id": int(message_id)},
            )
        mime_type = str(first_img.get("mime_type") or first_img.get("mime") or "image/png")
        ext = _MIME_TO_EXT.get(mime_type.lower(), "png")
        url = str(first_img.get("url") or f"/api/image-gen/assets/{asset_id}")
        byte_size = int(first_img.get("bytes") or 0)
        width = first_img.get("width")
        height = first_img.get("height")
        final_prompt = str(gen_result.get("final_prompt") or prompt_text)
        seed = gen_result.get("seed")
        elapsed_ms = int(gen_result.get("elapsed_ms") or int((time.monotonic() - started_mono) * 1000))

        raw_char_ref_used = gen_result.get("char_reference_used")
        char_ref_used: bool | None = (
            bool(raw_char_ref_used) if isinstance(raw_char_ref_used, bool) else None
        )
        raw_char_ref_degraded = gen_result.get("char_reference_degraded")
        char_ref_degraded = (
            bool(raw_char_ref_degraded) if isinstance(raw_char_ref_degraded, bool) else False
        )
        raw_char_ref_mode = gen_result.get("char_reference_mode")
        char_ref_mode = (
            raw_char_ref_mode.strip()
            if isinstance(raw_char_ref_mode, str) and raw_char_ref_mode.strip()
            else None
        )
        raw_char_ref_reason = gen_result.get("char_reference_degrade_reason")
        char_ref_degrade_reason = (
            raw_char_ref_reason.strip()
            if isinstance(raw_char_ref_reason, str) and raw_char_ref_reason.strip()
            else None
        )
        raw_char_ref_count = gen_result.get("char_reference_count")
        char_ref_count: int | None = (
            int(raw_char_ref_count)
            if isinstance(raw_char_ref_count, int)
            and not isinstance(raw_char_ref_count, bool)
            and raw_char_ref_count >= 0
            else None
        )
        raw_user_ref_included = gen_result.get("user_reference_included")
        effective_user_ref_included = (
            bool(raw_user_ref_included) if isinstance(raw_user_ref_included, bool) else False
        )
        char_ref_fields: dict[str, Any] = {
            "char_reference_used": char_ref_used,
            "char_reference_count": char_ref_count,
            "char_reference_degraded": char_ref_degraded,
            "char_reference_mode": char_ref_mode,
            "char_reference_degrade_reason": char_ref_degrade_reason,
            "user_reference_included": effective_user_ref_included,
        }

        attachment: dict[str, Any] = {
            "id": asset_id,
            "asset_id": asset_id,
            "url": url,
            "mime": mime_type,
            "bytes": byte_size,
            "width": width,
            "height": height,
            "filename": f"{asset_id}.{ext}",
            "source": "generated",
            "mode": effective_mode,
            "image_prompt": final_prompt,
            "seed": seed,
            **char_ref_fields,
        }

        try:
            await timeline_service.append_message_attachment(int(message_id), attachment)
        except Exception:
            # Clean up generated_images.message_id binding if message was recalled concurrently
            try:
                await db.execute_write(
                    "UPDATE generated_images SET message_id = NULL WHERE id = ?",
                    (asset_id,),
                )
            except Exception as cleanup_exc:
                logger.warning(
                    "Failed unbinding generated_images.message_id for asset=%s after append failure: %s",
                    asset_id,
                    cleanup_exc,
                )
            raise

        # 7. Broadcast WS message.image_ready
        await _broadcast_ws(
            ws_hub,
            "message.image_ready",
            {
                "room_key": room_key,
                "message_id": int(message_id),
                "character_id": char_id,
                "mode": effective_mode,
                "attachment": attachment,
                "final_prompt": final_prompt,
                "elapsed_ms": elapsed_ms,
                **char_ref_fields,
            },
        )

        logger.info(
            "Chat image ready: message_id=%s char=%s mode=%s framing=%s includes_protagonist=%s "
            "kind=%s asset_id=%s ref_count=%d effective_ref_count=%s user_ref_included=%s "
            "char_captions=%d char_ref_strength_override=%s "
            "char_ref_used=%s char_ref_degraded=%s char_ref_mode=%s elapsed_ms=%d",
            message_id,
            char_id,
            effective_mode,
            scene_framing_mode,
            effective_includes_protagonist,
            image_kind,
            asset_id,
            len(ref_images),
            char_ref_count,
            effective_user_ref_included,
            len(composed.char_captions),
            composed.char_reference_strength_override,
            char_ref_used,
            char_ref_degraded,
            char_ref_mode,
            elapsed_ms,
        )
        return {
            "ok": True,
            "message_id": int(message_id),
            "room_key": room_key,
            "character_id": char_id,
            "mode": effective_mode,
            "scene_framing_mode": scene_framing_mode,
            "includes_protagonist": effective_includes_protagonist,
            "kind": image_kind,
            "attachment": attachment,
            "final_prompt": final_prompt,
            "elapsed_ms": elapsed_ms,
            **char_ref_fields,
        }
    except Exception as exc:
        err_msg = exc.message if isinstance(exc, AppError) else (str(exc) or type(exc).__name__)
        if isinstance(exc, AppError):
            logger.warning(
                "Chat image generation failed (message_id=%s char=%s mode=%s code=%s): %s",
                message_id,
                char_id,
                effective_mode,
                exc.code,
                exc.message,
            )
        else:
            logger.exception(
                "Unexpected chat image generation error (message_id=%s char=%s mode=%s)",
                message_id,
                char_id,
                effective_mode,
            )
        await _broadcast_ws(
            ws_hub,
            "message.image_failed",
            {
                "room_key": room_key,
                "message_id": int(message_id),
                "character_id": char_id,
                "mode": effective_mode,
                "error": err_msg,
            },
        )
        raise


generate_for_chat_message = generate_image_for_message
