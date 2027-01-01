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
import sqlite3
import time
from dataclasses import dataclass, field, fields as dataclass_fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from app.chat.timeline_service import detect_image_magic
from app.chat.window_summary import (
    check_message_world_ownership,
    extract_directed_scene_ids,
    extract_room_ids_from_message,
    is_ordinary_shared_phone_message,
    load_directed_scene_world_map,
    load_room_world_map,
    load_world_created_at,
)
from app.config import AppError
try:
    from app.db.database import Database, get_world_switch_generation
except ImportError:  # pragma: no cover - defensive fallback
    from app.db.database import Database

    def get_world_switch_generation(db: Any) -> int:
        getter = getattr(db, "get_world_switch_generation", None)
        if callable(getter):
            try:
                return int(getter())
            except Exception:  # noqa: BLE001
                return 0
        return 0
from app.db.migrations import BUILTIN_TIDE_TOWN_META, BUILTIN_TIDE_TOWN_WORLD_ID
from app.image_gen.types import (
    DEFAULT_NEGATIVE_PROMPT,
    MAX_DIRECTOR_REFERENCE_IMAGES,
    MOSS_MAX_NEGATIVE_CHARS,
    MOSS_MAX_REFERENCES,
    NAI_CHAR_REF_DEFAULT_FIDELITY,
    NAI_CHAR_REF_DEFAULT_STRENGTH,
    ImageGenRequest,
    ReferenceImageSpec,
    normalize_prompt,
    supports_nai_char_reference,
)
from app.world import wardrobe_store
from app.world.wardrobe_state import visual_outfit, wear_state

logger = logging.getLogger(__name__)

CHAT_IMAGE_MODES: tuple[str, ...] = ("auto", "scene", "selfie")
SCENE_FRAMING_MODES: tuple[str, ...] = ("pov_hands", "two_person", "solo_scene")
TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE: float = 0.60
TRYON_SINGLE_CHAR_REF_STRENGTH_MIN: float = 0.75
TRYON_SINGLE_CHAR_REF_STRENGTH_MAX: float = 0.90
NON_TRYON_OUTFIT_SINGLE_STRENGTH_MAX: float = 0.82
NON_TRYON_OUTFIT_V45_FIDELITY: float = 0.60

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
_SAFE_WARDROBE_ASSET_ID_RE = re.compile(r"^wa_[A-Za-z0-9_-]{8,48}$")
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

_SCENE_ANCHOR_MAX_CHARS = 400

# Empty-room / anti-human tags strictly stripped from room bg_prompt and chat image prompts
_SCENE_ANCHOR_ANTI_HUMAN_TAGS: frozenset[str] = frozenset(
    {
        "no humans",
        "no human",
        "nobody",
        "empty",
        "empty room",
        "empty interior",
        "empty space",
        "empty house",
        "empty cafe",
        "empty bedroom",
        "empty kitchen",
        "empty bathroom",
        "empty living room",
        "empty hall",
        "empty scene",
        "empty place",
        "empty street",
        "empty shop",
        "no people",
        "no person",
        "no persons",
        "no character",
        "no characters",
        "no one",
        "without people",
        "without humans",
        "without human",
        "without characters",
        "without character",
        "without person",
        "without persons",
        "without anyone",
        "uninhabited",
        "deserted",
        "scenery only",
    }
)
_SCENE_ANCHOR_ANTI_HUMAN_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:humans?|people|characters?|persons?|one|figures?|subjects?)"
    r"|nobody"
    r"|without\s+(?:people|humans?|characters?|persons?|anyone)"
    r"|empty\s+(?:room|interior|space|house|cafe|bedroom|kitchen|bathroom|living\s+room|hall|scene|place|street|shop|bookstore|park|building)"
    r"|uninhabited|deserted"
    r"|devoid\s+of\s+(?:people|humans?|life)"
    r"|(?:zero|0)\s*(?:humans?|people|girls?|boys?|characters?)"
    r"|(?:people|human)[-\s]+free"
    r")\b",
    re.IGNORECASE,
)

# Quality, medium, map-perspective, and UI-meta tags that conflict with chat portrait/artist slots
_SCENE_ANCHOR_CONFLICT_EXACT_TAGS: frozenset[str] = frozenset(
    {
        *_NAI_BOILERPLATE_TAGS,
        *_NAI_REDUNDANT_STYLE_TAGS,
        "aesthetic",
        "high resolution",
        "watercolor",
        "watercolor (medium)",
        "watercolor medium",
        "watercolor painting",
        "watercolor illustration",
        "watercolor paper texture",
        "delicate watercolor paper texture",
        "paper texture",
        "colored pencil",
        "colored pencil (medium)",
        "colored pencil illustration",
        "storybook illustration",
        "storybook style",
        "warm storybook style",
        "ghibli-inspired",
        "hand-painted",
        "hand painted",
        "hand-painted anime background art",
        "hand-painted watercolor",
        "hand-painted storybook illustration",
        "anime background",
        "anime background art",
        "background art",
        "scenery",
        "painterly illustration",
        "oil painting",
        "ink wash",
        "chinese ink wash painting",
        "2d top-down",
        "2d top down",
        "top-down",
        "top down",
        "bird's-eye view",
        "birds-eye view",
        "bird's eye view",
        "birds eye view",
        "overhead view",
        "aerial view",
        "isometric",
        "architectural cutaway",
        "cutaway",
        "cutaway floorplan",
        "floorplan",
        "floor plan",
        "diorama",
        "map",
        "town map",
        "village diorama",
        "no text",
        "no letters",
        "no watermark",
        "no ui",
        "no ui overlay",
        "no hud",
        "no logo",
        "no signature",
        "no label",
        "no labels",
        "no caption",
        "no captions",
        "border",
        "frame",
        "white border",
        "black border",
        "ui frame",
        "watermark",
        "signature",
        "logo",
        "ui",
        "hud",
        "speech bubble",
    }
)
_SCENE_ANCHOR_CONFLICT_PATTERN_RE = re.compile(
    r"\b(?:"
    r"watercolor|colored\s+pencil|storybook|background\s+art|anime\s+background"
    r"|hand[-\s]+painted|painterly|paper\s+texture"
    r"|(?:2d\s+)?top[-\s]+down|bird'?s?[-\s]+eye(?:\s+view)?|overhead\s+view|aerial\s+view"
    r"|architectural\s+cutaway|cutaway|floor\s*plans?|dioramas?"
    r"|town\s+map|village\s+map|world\s+map|map\s+legend|compass\s+rose|grid\s+lines?"
    r"|no\s+(?:text|letters|watermark|ui(?:\s+overlay)?|hud|logo|signature|labels?|captions?|words?|signage)"
    r")\b",
    re.IGNORECASE,
)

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

# ---------------------------------------------------------------------------
# Deterministic Outfit Guard & Default-Clothing Negative Exclusion Vocabulary
# ---------------------------------------------------------------------------

_UPPER_ONLY_FRAMING_MODES: frozenset[str] = frozenset(
    {"selfie", "upper_body", "upper body", "close_up", "close-up", "portrait", "headshot", "bust"}
)
_PROMPT_UPPER_CROP_TAG_KEYS: frozenset[str] = frozenset(
    {
        "selfie",
        "mirror selfie",
        "upper body",
        "close-up",
        "close up",
        "portrait",
        "headshot",
        "face focus",
        "cowboy shot",
        "bust",
    }
)
_FOOTWEAR_LEGWEAR_TAG_RE = re.compile(
    r"\b(?:"
    r"shoes?|boots?|ankle\s+boots?|knee\s+boots?|thigh\s+boots?|rain\s+boots?"
    r"|heels?|high\s+heels?|stilettos?|pumps|loafers?|sneakers?|trainers?"
    r"|sandals?|slippers?|flats?|ballet\s+flats?|mary\s+janes?|oxfords?|clogs?|footwear"
    r"|socks?|ankle\s+socks?|knee\s+socks?|crew\s+socks?|loose\s+socks?|thigh-?high\s+socks?"
    r"|thighhighs?|thigh-?highs?|stockings?|tights|pantyhose|legwear|garter\s+belt|garter\s+straps?"
    r"|barefoot|anklet"
    r")\b",
    re.IGNORECASE,
)

# Permanent body / framing / non-garment tags that must NEVER be mistaken for clothing.
_NON_GARMENT_TRAIT_RE = re.compile(
    r"\b(?:"
    r"hair|ponytail|twintails|braid|braids|ahoge|bangs|eyes?|eyelashes|eyebrows|pupils"
    r"|ears?|tail|wings?|horns?|halo|fangs?|freckles|mole|beauty\s+mark|skin|blush"
    r"|glasses|eyewear|sunglasses|hairpin|hairclip|hairband|headband|hair\s+ribbon|hair\s+bow"
    r"|necklace|choker|earrings?|bracelet|ring|handbag|backpack|purse|umbrella|parasol"
    r"|background|lighting|window|room|sofa|bed|chair|table|book|teacup|coffee|phone|camera"
    r")\b",
    re.IGNORECASE,
)

_GARMENT_FAMILY_PATTERNS: dict[str, re.Pattern[str]] = {
    "lolita": re.compile(
        r"\b(?:gothic\s+lolita|sweet\s+lolita|classic\s+lolita|lolita(?:\s+dress|\s+fashion)?)\b",
        re.IGNORECASE,
    ),
    "gown": re.compile(
        r"\b(?:evening\s+gown|ball\s*gown|wedding\s+dress|formal\s+gown|gown)\b",
        re.IGNORECASE,
    ),
    "maid": re.compile(
        r"\b(?:maid(?:\s+outfit|\s+dress|\s+uniform|\s+apron|\s+headdress)?)\b",
        re.IGNORECASE,
    ),
    "uniform": re.compile(
        r"\b(?:school\s+uniform|sailor\s+uniform|serafuku|sailor\s+dress|jk\s+uniform|seifuku)\b",
        re.IGNORECASE,
    ),
    "traditional": re.compile(
        r"\b(?:kimono|yukata|hanfu|cheongsam|qipao|china\s+dress)\b",
        re.IGNORECASE,
    ),
    "dress": re.compile(
        r"\b(?:dress|sundress|minidress|maxi\s+dress|one-?piece\s+dress|pinafore(?:\s+dress)?)\b",
        re.IGNORECASE,
    ),
    "hoodie": re.compile(r"\b(?:hoodie|sweatshirt)\b", re.IGNORECASE),
    "sweater": re.compile(r"\b(?:sweater|pullover|knitwear|turtleneck)\b", re.IGNORECASE),
    "cardigan": re.compile(r"\b(?:cardigan)\b", re.IGNORECASE),
    "shirt": re.compile(
        r"\b(?:shirt|blouse|t-?shirt|tee|camisole|tank\s+top|crop\s+top|polo\s+shirt)\b",
        re.IGNORECASE,
    ),
    "outerwear": re.compile(
        r"\b(?:jacket|coat|trench\s+coat|wool\s+coat|down\s+jacket|parka|windbreaker|blazer|suit|waistcoat|vest|cape|cloak|poncho)\b",
        re.IGNORECASE,
    ),
    "skirt": re.compile(
        r"\b(?:skirt|miniskirt|mini\s+skirt|pleated\s+skirt|long\s+skirt|plaid\s+skirt|pencil\s+skirt)\b",
        re.IGNORECASE,
    ),
    "pants": re.compile(
        r"\b(?:jeans|denim\s+jeans|pants|trousers|slacks|sweatpants|cargo\s+pants|jogger\s+pants|shorts|denim\s+shorts|hotpants|leggings)\b",
        re.IGNORECASE,
    ),
    "tracksuit": re.compile(
        r"\b(?:tracksuit|sportswear|gym\s+uniform|athletic\s+wear|jersey)\b",
        re.IGNORECASE,
    ),
    "sleepwear": re.compile(
        r"\b(?:pajamas?|pyjamas?|nightgown|nightdress|sleepwear|bathrobe|loungewear)\b",
        re.IGNORECASE,
    ),
    "swimwear": re.compile(
        r"\b(?:swimsuit|bikini|school\s+swimsuit|one-?piece\s+swimsuit|swimwear)\b",
        re.IGNORECASE,
    ),
    "apron": re.compile(r"\b(?:apron)\b", re.IGNORECASE),
    "jumpsuit": re.compile(r"\b(?:overalls|jumpsuit|romper|bodysuit|leotard)\b", re.IGNORECASE),
}

# Mutually exclusive cross-category garment conflicts (always minus active outfit families so
# valid layering like hoodie+skirt or cardigan+dress is never stripped).
_GARMENT_CONFLICT_FAMILIES: dict[str, frozenset[str]] = {
    "lolita": frozenset({"hoodie", "pants", "tracksuit", "sleepwear", "swimwear", "uniform", "traditional", "maid"}),
    "gown": frozenset({"hoodie", "sweater", "cardigan", "pants", "skirt", "tracksuit", "sleepwear", "swimwear", "uniform", "traditional", "maid"}),
    "maid": frozenset({"hoodie", "pants", "tracksuit", "sleepwear", "swimwear", "uniform", "traditional", "lolita", "gown"}),
    "uniform": frozenset({"hoodie", "pants", "tracksuit", "sleepwear", "swimwear", "lolita", "gown", "maid", "traditional", "dress"}),
    "traditional": frozenset({"hoodie", "pants", "tracksuit", "sleepwear", "swimwear", "lolita", "gown", "maid", "uniform", "dress"}),
    "dress": frozenset({"hoodie", "pants", "tracksuit", "sleepwear", "swimwear", "uniform", "traditional"}),
    "skirt": frozenset({"pants", "tracksuit", "sleepwear", "swimwear", "traditional", "lolita", "gown", "maid"}),
    "hoodie": frozenset({"dress", "gown", "lolita", "maid", "uniform", "traditional", "sleepwear", "swimwear"}),
    "sweater": frozenset({"hoodie", "gown", "lolita", "maid", "uniform", "traditional", "sleepwear", "swimwear"}),
    "cardigan": frozenset({"hoodie", "gown", "lolita", "maid", "traditional", "sleepwear", "swimwear", "tracksuit"}),
    "pants": frozenset({"dress", "gown", "skirt", "lolita", "maid", "uniform", "traditional", "sleepwear", "swimwear"}),
    "tracksuit": frozenset({"dress", "gown", "skirt", "lolita", "maid", "uniform", "traditional", "sleepwear", "swimwear", "cardigan"}),
    "sleepwear": frozenset({"dress", "gown", "lolita", "maid", "uniform", "traditional", "pants", "skirt", "tracksuit", "swimwear", "outerwear"}),
    "swimwear": frozenset({"dress", "gown", "lolita", "maid", "uniform", "traditional", "hoodie", "sweater", "cardigan", "outerwear", "skirt", "pants", "tracksuit", "sleepwear"}),
}
_UPPER_GARMENT_FAMILIES: frozenset[str] = frozenset({"sweater", "cardigan", "shirt", "hoodie"})

# English garment phrase extractor for persona_text (captures optional style/color modifiers + garment).
_EN_PERSONA_GARMENT_PHRASE_RE = re.compile(
    r"(?<![a-z0-9_-])"
    r"(?:(?:gothic|sweet|classic|black|white|red|crimson|burgundy|blue|navy|pink|pastel|green|yellow|cream|ivory|beige|grey|gray|purple|lavender|brown|plaid|striped|floral|frilled|lace|knitted|knit|oversized|cropped|long|short|sleeveless|pleated|denim|leather|wool|school|sailor|maid|evening|wedding|summer|winter|casual|formal|sport|sports|gym|off-shoulder|silk|velvet|cat-?ear|cat\s+ear|bunny-?ear|rabbit-?ear|bear-?ear)\s+){0,3}"
    r"(?:gothic\s+lolita\s+dress|sweet\s+lolita\s+dress|lolita\s+dress|gothic\s+lolita"
    r"|maid\s+(?:outfit|dress|uniform|apron)|school\s+uniform|sailor\s+uniform|serafuku"
    r"|evening\s+gown|wedding\s+dress|ball\s*gown|trench\s+coat|wool\s+coat|down\s+jacket"
    r"|pleated\s+skirt|mini\s+skirt|long\s+skirt|plaid\s+skirt|denim\s+jeans|denim\s+shorts"
    r"|sundress|minidress|dress|gown|hoodie|sweatshirt|sweater|pullover|cardigan"
    r"|jacket|coat|blazer|suit|kimono|yukata|hanfu|cheongsam|qipao|pajamas?|nightgown|bathrobe"
    r"|swimsuit|bikini|tracksuit|sportswear|overalls|jumpsuit|blouse|t-?shirt|shirt|camisole"
    r"|skirt|miniskirt|jeans|trousers|pants|shorts|apron|cape|cloak|turtleneck|vest)"
    r"(?![a-z0-9_-])",
    re.IGNORECASE,
)

# Ordered Chinese garment patterns (specific color/style variants before generic fallbacks)
# used both to extract default persona clothing and to detect overlap with Chinese-only current outfits.
_ZH_GARMENT_EXTRACTION_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"哥特(?:风|式)?洛丽塔(?:连衣裙|洋装|裙)?|哥特(?:连衣)?裙"), "gothic lolita dress", "lolita"),
    (re.compile(r"甜美洛丽塔(?:连衣裙|洋装|裙)?|洛丽塔(?:连衣裙|洋装|裙)|lolita裙", re.IGNORECASE), "lolita dress", "lolita"),
    (re.compile(r"女仆装|女仆裙|女仆服"), "maid outfit", "maid"),
    (re.compile(r"水手服"), "sailor uniform", "uniform"),
    (re.compile(r"校服|学院制服|学生制服|jk制服", re.IGNORECASE), "school uniform", "uniform"),
    (re.compile(r"汉服"), "hanfu", "traditional"),
    (re.compile(r"旗袍"), "cheongsam", "traditional"),
    (re.compile(r"和服|浴衣"), "kimono", "traditional"),
    (re.compile(r"晚礼服|礼服裙|礼服"), "evening gown", "gown"),
    (re.compile(r"黑色?西装"), "black suit", "outerwear"),
    (re.compile(r"西装|小西装"), "suit", "outerwear"),
    (re.compile(r"白色?.{0,3}卫衣"), "white hoodie", "hoodie"),
    (re.compile(r"黑色?.{0,3}卫衣"), "black hoodie", "hoodie"),
    (re.compile(r"粉色?.{0,3}卫衣"), "pink hoodie", "hoodie"),
    (re.compile(r"灰色?.{0,3}卫衣"), "grey hoodie", "hoodie"),
    (re.compile(r"(?:连帽)?卫衣"), "hoodie", "hoodie"),
    (re.compile(r"风衣"), "trench coat", "outerwear"),
    (re.compile(r"大衣"), "coat", "outerwear"),
    (re.compile(r"夹克|外套"), "jacket", "outerwear"),
    (re.compile(r"针织开衫|开衫"), "cardigan", "cardigan"),
    (re.compile(r"毛衣|针织衫"), "sweater", "sweater"),
    (re.compile(r"白(?:色)?衬[衫衣]"), "white shirt", "shirt"),
    (re.compile(r"黑(?:色)?衬[衫衣]"), "black shirt", "shirt"),
    (re.compile(r"衬[衫衣]"), "shirt", "shirt"),
    (re.compile(r"t恤", re.IGNORECASE), "t-shirt", "shirt"),
    (re.compile(r"黑色?.{0,3}连衣裙|黑裙子?"), "black dress", "dress"),
    (re.compile(r"白色?.{0,3}连衣裙|白裙子?"), "white dress", "dress"),
    (re.compile(r"碎花(?:连衣)?裙"), "floral dress", "dress"),
    (re.compile(r"连衣裙|洋装"), "dress", "dress"),
    (re.compile(r"百褶裙"), "pleated skirt", "skirt"),
    (re.compile(r"短裙|半身裙|长裙|格纹裙|格子裙"), "skirt", "skirt"),
    (re.compile(r"牛仔短裤"), "denim shorts", "pants"),
    (re.compile(r"牛仔裤"), "jeans", "pants"),
    (re.compile(r"运动裤|休闲裤|阔腿裤|长裤"), "pants", "pants"),
    (re.compile(r"短裤|热裤"), "shorts", "pants"),
    (re.compile(r"运动服|运动装"), "tracksuit", "tracksuit"),
    (re.compile(r"睡裙"), "nightgown", "sleepwear"),
    (re.compile(r"睡衣|家居服"), "pajamas", "sleepwear"),
    (re.compile(r"浴袍"), "bathrobe", "sleepwear"),
    (re.compile(r"围裙"), "apron", "apron"),
    (re.compile(r"比基尼"), "bikini", "swimwear"),
    (re.compile(r"泳衣|泳装"), "swimsuit", "swimwear"),
    (re.compile(r"斗篷|披风"), "cloak", "outerwear"),
)

# Leading tokens skipped when choosing front insertion slot for reinforced outfit tags.
_LEADING_HEADER_TAG_KEYS: frozenset[str] = frozenset(
    {
        "1girl",
        "1boy",
        "1other",
        "2girls",
        "2boys",
        "3girls",
        "multiple girls",
        "multiple boys",
        "couple",
        "solo",
        "solo focus",
        "selfie",
        "mirror selfie",
        "front camera pov",
        "holding phone",
        "looking at viewer",
        "looking at another",
        "eye contact",
        "pov",
        "pov hands",
        "pov hand",
        "headpat",
        "head pat",
        "hand on another's head",
        "hand on head",
        "hand on cheek",
        "pinching cheek",
        "holding hands",
        "petting",
        "feeding",
        "kissing",
        "kiss",
        "french kiss",
        "hugging",
        "hug",
        "embrace",
        "embracing",
        "cuddling",
        "upper body",
        "close-up",
        "close up",
        "portrait",
        "headshot",
        "cowboy shot",
        "full body",
        "wide shot",
        "from above",
        "from below",
        "from side",
        "from behind",
        "profile",
        "standing",
        "sitting",
    }
)
_LEADING_PHYSICAL_TRAIT_RE = re.compile(
    r"\b(?:hair|ponytail|twintails|braids?|bangs|ahoge|eyes?|ears?|tail|horns?|wings?|halo|glasses|eyewear)\b",
    re.IGNORECASE,
)
_TAG_STOPWORDS: frozenset[str] = frozenset({"a", "an", "the", "with", "and", "of", "in", "on", "to"})


@dataclass(slots=True)
class ComposedImagePrompt:
    """Structured prompt output produced for chat image generation."""

    prompt: str
    framing_mode: str = "solo_scene"
    char_captions: list[dict[str, Any]] = field(default_factory=list)
    char_reference_strength_override: float | None = None
    includes_protagonist: bool = False
    resolved_world_id: str = ""
    resolved_world_created_at: str = ""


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
    "TRYON_SINGLE_CHAR_REF_STRENGTH_MIN",
    "TRYON_SINGLE_CHAR_REF_STRENGTH_MAX",
    "NON_TRYON_OUTFIT_SINGLE_STRENGTH_MAX",
    "NON_TRYON_OUTFIT_V45_FIDELITY",
    "CHAT_IMAGE_PROMPT_ROUTE_CHAIN",
    "ComposedImagePrompt",
    "apply_post_turn_image_decision",
    "detect_chat_image_intent",
    "extract_scene_anchor_from_bg_prompt",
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


# 0ms local negation guard: blocks explicit refusal of selfie/photo/image generation
# (clause-scoped so "别害羞，发张自拍" or "别发自拍，画一张场景图" still work naturally).
_IMAGE_CLAUSE_SPLIT_RE = re.compile(
    r"[，,。！？!?;；\n]+|(?=(?:但是|但|不过|而是|改为|换成|改成|倒是可以|还是给我|可以给我))"
)
_IMAGE_NEGATION_RE = re.compile(
    r"(?:"
    r"(?:先|暂时|还是|千万|可|拜托|请|今天|这次|这回|现在|以后|都|也)?"
    r"(?:别再|不要再|不用再|不准再|不许再|别|不要|不用|不准|不许|不需要|不必|无须|无需|停止|暂停|禁止|不想(?:再|看|要|让你|叫你|麻烦你)?)"
    r"(?:再|老是?|总是?|一直|继续|乱|瞎|随便|特意|专门|先|多|给我|帮我|替我|发我|发给我|跟我|对我|朝我|把[^，,。！？!?;；\n]{1,8}){0,2}"
    r"(?:"
    r"(?:发|拍|来|给|配|生成)?(?:一张|一幅|张|个|幅|什么|任何|那些|这些|那种|这种|(?:你|她|他|你们)?的){0,2}(?:自拍照?|照片|配图|图片|生图|出图)"
    r"|(?:发|来|配|生成)(?:一张|一幅|张|个|幅|什么|任何|那些|这些|那种|这种|(?:你|她|他|你们)?的){0,2}(?:照|图)"
    r"|生成(?:了|啦|吧)?"
    r"|拍(?:照|一张|张照|个照|自拍|了|啦|吧|我|你|$)"
    r"|照(?:一张|相)"
    r"|(?:帮我|给我)?画(?:一张|一下|一幅|个图|幅图|张图|出来|画|图|了|啦|吧|$)"
    r"|看看你穿"
    r")"
    r")"
    r"|(?:\b(?:don'?t|do\s+not|please\s+don'?t|stop|no|never)\s+"
    r"(?:(?:sending|send|taking|take|drawing|draw|generating|generate|making|make|posting|post|showing|show|snapping|snap|creating|create)\s+)?"
    r"(?:me\s+)?(?:a\s+|an\s+|any\s+|more\s+|your\s+)?(?:selfies?|photos?|pictures?|images?)\b)",
    re.IGNORECASE,
)


def _mask_negated_image_clauses(text: str) -> tuple[str, bool]:
    """Mask clauses expressing explicit image-generation refusal; return ``(masked_text, had_negation)``."""
    clauses = _IMAGE_CLAUSE_SPLIT_RE.split(text)
    had_negation = False
    kept: list[str] = []
    for clause in clauses:
        if not clause:
            continue
        if _IMAGE_NEGATION_RE.search(clause):
            had_negation = True
            kept.append(" ")
        else:
            kept.append(clause)
    return " ".join(kept), had_negation


def _verdict_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def apply_post_turn_image_decision(
    pre_decision: Any,
    fallback_mode: str | None,
    fallback_reason: str,
) -> tuple[str | None, str, str | None]:
    """Apply an optional PostTurnImageVerdict over the 0ms local image intent fallback.

    Returns ``(effective_mode, effective_reason, preferred_target_char_id)``.
    - When ``pre_decision`` is absent (or lacks ``should_generate``), passes through
      ``(fallback_mode, fallback_reason, None)`` unchanged.
    - When ``should_generate`` is False, returns ``(None, "decision_rejected", None)``.
    - When ``should_generate`` is True, adopts ``image_mode`` (``"selfie"`` / ``"scene"``,
      falling back to ``fallback_mode or "scene"``) and optional ``target_char_id``.
    """
    if pre_decision is None:
        return fallback_mode, fallback_reason, None

    raw_should = _verdict_field(pre_decision, "should_generate", None)
    if raw_should is None:
        return fallback_mode, fallback_reason, None

    trace_id = _verdict_field(pre_decision, "trace_id", None)
    noul_generate = _verdict_field(pre_decision, "noul_generate", None)

    if not bool(raw_should):
        logger.info(
            "Chat image intent rejected by post-turn decision model: "
            "fallback_mode=%r fallback_reason=%r noul_generate=%r trace_id=%r",
            fallback_mode,
            fallback_reason,
            noul_generate,
            trace_id,
        )
        return None, "decision_rejected", None

    raw_mode = str(_verdict_field(pre_decision, "image_mode", "") or "").strip().lower()
    if raw_mode in ("selfie", "scene"):
        effective_mode = raw_mode
    else:
        fb_clean = str(fallback_mode or "").strip().lower()
        effective_mode = fb_clean if fb_clean in ("selfie", "scene") else "scene"

    raw_target = _verdict_field(pre_decision, "target_char_id", None)
    preferred_target_char_id = (
        str(raw_target).strip() if isinstance(raw_target, str) and raw_target.strip() else None
    )
    logger.info(
        "Chat image intent confirmed by post-turn decision model: "
        "mode=%s target_char_id=%r fallback_mode=%r noul_generate=%r trace_id=%r",
        effective_mode,
        preferred_target_char_id,
        fallback_mode,
        noul_generate,
        trace_id,
    )
    return effective_mode, "decision_confirmed", preferred_target_char_id


def detect_chat_image_intent(
    user_text: str,
    *,
    channel: str | None = None,
    recent_messages: list[dict[str, Any]] | None = None,
) -> tuple[str | None, str]:
    """0ms local pre-filter detecting whether ``user_text`` requests a selfie or scene image.

    Returns ``("selfie", reason)``, ``("scene", reason)``, ``(None, "negated")``, or ``(None, "no_match")``.
    Supports explicit refusal negation guards, natural Chinese photo/outfit requests, daily "拍*"
    anti-false-positive masking, channel-aware classification, and short follow-up nudges backed by
    ``recent_messages``.
    """
    if not isinstance(user_text, str) or not user_text.strip():
        return None, "no_match"

    text = user_text.strip()
    is_phone = _is_phone_channel(channel)
    is_in_person = isinstance(channel, str) and channel.strip().lower() == "in_person"

    # Mask idiomatic non-photo "拍*" and non-image "生成*" phrases BEFORE negation/intent matching
    pai_masked = _NON_PHOTO_PAI_RE.sub(" ", text)
    non_img_masked = _NON_IMAGE_GENERATE_RE.sub(" ", pai_masked)

    # 0ms local negation guard: mask clauses that explicitly refuse image/photo/selfie generation
    effective_text, had_negation = _mask_negated_image_clauses(non_img_masked)

    # Priority 1a: explicit selfie phrases (always selfie)
    for phrase in _SELFIE_PHRASES:
        if phrase in effective_text:
            return "selfie", f"selfie:{phrase}"
    if _SELFIE_ASCII_RE.search(effective_text):
        return "selfie", "selfie:selfie"

    # Priority 1b: natural Chinese send-photo / outfit-check phrases (always selfie)
    # Defer negative "忘发照片/怎么没发照片" nudges to Priority 2 context check so they don't false-trigger alone.
    send_photo_candidate = _CONTEXT_ONLY_MISSING_PHOTO_RE.sub(" ", effective_text)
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
        followup_match = _FOLLOWUP_PHOTO_RE.search(effective_text)
        if followup_match:
            has_ctx, ctx_mode = _check_followup_context(
                text, channel=channel, recent_messages=recent_messages
            )
            if has_ctx:
                return ctx_mode, f"{ctx_mode}_followup:{followup_match.group(1)}"

    # Priority 3: scene mode
    for phrase in _SCENE_STRONG_PHRASES:
        if phrase in effective_text:
            return "scene", f"scene:{phrase}"

    if "生成" in effective_text:
        return "scene", "scene:生成"

    if had_negation:
        logger.info("Chat image intent blocked by 0ms local negation guard: preview=%r", text[:60])
        return None, "negated"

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
    preferred_target_char_id: str | None = None,
) -> dict[str, Any] | None:
    """Resolve target message, primary character, and optional companions per policy 2A.

    - Empty ``reply_items`` -> ``None``.
    - If ``user_text`` explicitly names 1 replying character (by name or alias),
      target that character's reply with ``companion_char_ids = []``.
    - Else if ``reply_to`` is a non-recalled quote of a replying character,
      lock onto that quoted character with ``companion_char_ids = []``.
    - Else if unaddressed/unquoted and ``preferred_target_char_id`` is a valid replying
      character ID (or ``"group_scene"`` for non-selfie scenes), honor the decision hint.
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

    # Case 1c: optional post-turn decision target hint (only when not explicitly named or quoted)
    clean_preferred = (
        str(preferred_target_char_id).strip()
        if isinstance(preferred_target_char_id, str) and preferred_target_char_id.strip()
        else None
    )
    if not mentioned_repliers and clean_preferred:
        if clean_preferred in reply_char_set:
            chosen = _latest_reply_for(clean_preferred)
            return {
                "message_id": chosen["message_id"],
                "character_id": clean_preferred,
                "companion_char_ids": [],
                "mode": normalized_mode,
            }
        if clean_preferred == "group_scene":
            if normalized_mode != "selfie":
                chosen = valid_replies[-1]
                primary_cid = chosen["character_id"]
                companions = [cid for cid in distinct_reply_cids if cid != primary_cid]
                return {
                    "message_id": chosen["message_id"],
                    "character_id": primary_cid,
                    "companion_char_ids": companions,
                    "mode": normalized_mode,
                }
            logger.debug(
                "resolve_chat_image_target ignored preferred_target_char_id='group_scene' in solo selfie mode"
            )
        else:
            logger.debug(
                "resolve_chat_image_target ignored invalid/non-replying preferred_target_char_id=%r (repliers=%s)",
                clean_preferred,
                distinct_reply_cids,
            )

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
    if wear_state(outfit) == 'empty':
        return '当前穿戴已明确清空，忽略历史服装和人设默认服装，不补服装标签。仅取面部特写，身体保持画外或由被褥完整遮挡。'
    if not outfit:
        return "（未登记今日穿搭，请结合角色人设中的常驻着装风格与当前对话正文合理描绘）"
    parts: list[str] = []
    visual_tags = str(outfit.get("visual_tags") or "").strip()
    if visual_tags:
        parts.append(
            f"必用服装 visual_tags（最高服装权威，覆盖 <Role_Profile> 默认穿着，务必完整保留关键颜色、材质与款式）：{visual_tags}"
        )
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
    world_name: str = "",
    visual_style_prompt: str = "",
    genre_style: str = "",
) -> str:
    is_tag_backend = backend_type in ("sta1n", "nai_native")
    clean_world_name = str(world_name or "").strip()
    clean_visual_style = str(visual_style_prompt or "").strip()
    clean_genre = str(genre_style or "").strip()

    if is_tag_backend:
        world_style_block = ""
        if clean_visual_style:
            genre_hint = f"（世界观风格类型：{clean_genre}）" if clean_genre else ""
            world_label = f"「{clean_world_name}」" if clean_world_name else "当前自定义世界"
            world_style_block = (
                f"【当前世界画风与视觉基调】当前世界为{world_label}{genre_hint}，"
                f"世界视觉基调：`{clean_visual_style}`。"
                "请将契合该世界观的场景质感、建筑环境、光影氛围与风格元素自然融入标签中"
                "（仍勿输出泛化画质前缀与画师名）。\n\n"
            )
        if mode == "selfie":
            selfie_format_rules = (
                "输出格式铁律（必须严格遵守）：\n"
                "1. 仅输出一行干净的英文逗号分隔 Danbooru/NovelAI 视觉标签（约 25~55 个标签）。\n"
                "2. 严禁输出任何画师名（如 artist:xxx / by xxx）、画质前缀"
                "（如 best quality, masterpiece, amazing quality, very aesthetic, absurdres, year 2024）"
                "与通用风格词（如 anime style），生图引擎会自动拼入用户激活的画风槽位。\n"
                "3. 严禁输出中文、解释文字、Markdown 代码块（```）、列表符号或 Prompt: 前缀。\n"
                "4. 外貌特征必须忠实于角色永久外貌基准（如提供了 appearance_tags，务必优先完整保留发色、发型、瞳色、物种特征与体型气质）及角色人设；"
                "【最高服装铁律】`<Role_Profile>` 中提及的默认穿着一律忽略，人物服装**必须严格以「今日穿搭」及其英文 `visual_tags` 为准**，"
                "且把核心服装标签放在角色描述靠前位置，不得偷懒删减关键颜色、材质与款式（自拍半身/近景镜头可略去不可见的鞋袜，若目标消息正文明确描写即时换装、披衣或脱衣变动则以正文为准）。"
            )
            selfie_role_intro = (
                f"你是专业的「{clean_world_name or '角色扮演世界'}」自拍画面视觉提示词提炼师。"
                if clean_visual_style
                else "你是专业的动漫/二次元自拍画面视觉提示词提炼师。"
            )
            return (
                f"{selfie_role_intro}"
                "请根据角色人设、今日穿搭、当前所处房间环境光线、天气与近期对话，"
                "将目标角色回复转化为真实、自然、贴合角色性格的**单人女生自拍**英文标签串。\n\n"
                + world_style_block
                + "自拍构图与动作要求：\n"
                "- 必须为单人自拍视角，包含核心标签：`1girl, solo, selfie, looking at viewer`。\n"
                "- 结合当前场景挑选最自然的自拍机位：`front camera pov` / `holding phone` / `mirror selfie` / `arm outstretched`，"
                "并搭配合适景别（`upper body` 或 `close-up` 或 `portrait`）。\n"
                "- 细致描绘贴合角色性格与本条消息语气的自然神态与自拍小动作"
                "（如轻笑、歪头、比耶、撩发、托腮、端着饮品、靠枕头等）。\n"
                "- 真实呈现角色此刻所在房间的背景陈设、随身小物件，以及符合当前时段与天气的光影氛围；"
                "若提供了「固定场景视觉锚点 (Room Fixed Decor)」，须优先保持该房间固定的建筑装潢、家具、材质与标志性摆设以保证场景一致性，"
                "但须结合当前对话时间/氛围自然调整光线与镜头，并严禁省略人物或引入 `no humans` / 水彩绘本等破坏角色画风的词。\n\n"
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
        scene_role_intro = (
            f"你是专业的「{clean_world_name or '角色扮演世界'}」视觉分镜编剧与 NovelAI V4.5/V5 提示词架构师。"
            if clean_visual_style
            else "你是专业的动漫/二次元视觉分镜编剧与 NovelAI V4.5/V5 提示词架构师。"
        )
        return (
            f"{scene_role_intro}"
            "请根据角色人设、今日穿搭、主角（对话中的「你」）真实外貌、房间环境光线、天气与近期对话，"
            "将目标角色回复定格为一幅富有临场感与互动张力的**场景画**（严禁退化成单人自拍！）。\n\n"
            + world_style_block
            + f"## 构图三模式与判定铁律\n{companion_note}\n\n"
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
            "5. 角色外貌忠实于 `appearance_tags`（但剥离其中可能残留的 `anime style`、旧默认衣物词以及当前景别不可见的部位标签）与角色人设；"
            "【最高服装铁律】`<Role_Profile>` 中提及的默认穿着一律忽略，人物服装**必须严格以「今日穿搭」及其英文 `visual_tags` 为准**，"
            "且把核心服装标签放在角色描述（及 `char_captions` 对应角色槽位）靠前位置，不得偷懒删减关键颜色、材质与款式（仅当目标消息明确描写换装或脱衣变动时以正文为准）。\n"
            "6. 【房间场景一致性】若当前场景环境提供了「固定场景视觉锚点 (Room Fixed Decor)」，"
            "请优先保持该房间固定的建筑装潢、家具、材质与标志性摆设以保证场景一致性，同时结合当前对话时间/天气/氛围自然调整光线与镜头，"
            "并严禁省略人物或引入 `no humans` / 水彩绘本/俯视平面图等破坏角色画风的词。"
        )

    # Natural-language English prompt for gpt_image / moss_image
    if clean_visual_style:
        genre_part = f", genre: {clean_genre}" if clean_genre else ""
        gpt_world_setting = (
            f'the roleplay world "{clean_world_name or "custom world"}"'
            f" (visual style: {clean_visual_style}{genre_part})"
        )
        gpt_style_instruction = (
            f"Weave the world's visual style ({clean_visual_style}) naturally into the lighting, materials, and atmosphere.\n"
        )
    elif clean_genre and clean_genre != "slice_of_life":
        gpt_world_setting = (
            f'a {clean_genre} roleplay world ("{clean_world_name}")'
            if clean_world_name
            else f"a {clean_genre} roleplay world"
        )
        gpt_style_instruction = ""
    else:
        gpt_world_setting = "an anime/slice-of-life roleplay town"
        gpt_style_instruction = ""

    if mode == "selfie":
        gpt_selfie_rules = (
            "Output Rules (strict):\n"
            "1. Output ONLY one concise, vivid English visual description paragraph (80-160 words).\n"
            "2. Do NOT output markdown code fences, labels like 'Prompt:', bullet points, or Chinese text.\n"
            "3. Stay faithful to the character's permanent physical traits (prioritize appearance_tags if provided). "
            "IGNORE any default clothing mentioned in `<Role_Profile>`: the character's clothing MUST strictly follow "
            "today's outfit and its English `visual_tags` (keeping exact colors, fabrics, and silhouette prominently near "
            "the start of the character description, unless the target reply explicitly describes changing clothes).\n"
            "4. When 'Room Fixed Decor' is provided in the scene environment, prioritize preserving the room's fixed "
            "architecture, furniture, materials, and signature props for scene consistency while naturally adapting "
            "lighting and camera framing to the current time of day and dialogue mood; NEVER omit the character or "
            "introduce `no humans` / empty-room / watercolor storybook or top-down map terms that clash with character art."
        )
        return (
            f"You are a visual prompt writer for {gpt_world_setting}. "
            "Turn the character's latest message into a natural, candid single-person girl's selfie description in English.\n"
            f"{gpt_style_instruction}"
            "Capture authentic front-camera POV or mirror selfie framing (upper body or close-up, looking at the camera), "
            "a personality-true expression and casual gesture matching her reply, her exact appearance and outfit, "
            "and the real room background with time-of-day and weather lighting.\n\n"
            + gpt_selfie_rules
        )

    return (
        f"You are a visual scene director for {gpt_world_setting}. "
        "Turn the character's latest reply and recent dialogue into a cohesive scene illustration description in English "
        "(NEVER a selfie or phone camera shot).\n"
        f"{gpt_style_instruction}\n"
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
        "always `false` for `solo_scene`, `pov_hands`, or NPC-companion-only scenes.\n"
        "- STRICT OUTFIT AUTHORITY: IGNORE any default clothing mentioned in `<Role_Profile>`. Every character's clothing "
        "MUST strictly follow their 'today's outfit' section and English `visual_tags` (preserving key colors, materials, "
        "and silhouette prominently near the front of each character description, unless the reply explicitly describes changing clothes).\n"
        "- ROOM SCENE CONSISTENCY: When 'Room Fixed Decor' is provided in the scene environment, prioritize keeping that room's "
        "fixed architecture, furniture, materials, and signature props for visual continuity, while naturally adapting lighting "
        "and camera framing to the current dialogue time, weather, and mood; NEVER omit characters or introduce `no humans` / "
        "empty-room / watercolor storybook or top-down map styles that conflict with character art.\n\n"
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


def _unwrap_scene_anchor_tokens(token: str, *, _depth: int = 0) -> list[str]:
    """Recursively unwrap NAI weight/bracket wrappers (``1.1::...::``, ``(tag:1.2)``, ``{tag}``)
    and flatten inner comma-separated tags into clean plain phrases."""
    cleaned = (token or "").strip().strip("\"'`").strip()
    if not cleaned:
        return []
    if _depth >= _MAX_TAG_FILTER_DEPTH:
        return [cleaned]

    dc_match = _WEIGHT_DOUBLE_COLON_RE.fullmatch(cleaned)
    if dc_match:
        inner = dc_match.group(2).strip()
        if not inner:
            return []
        out: list[str] = []
        for part in _split_top_level_tags(inner):
            out.extend(_unwrap_scene_anchor_tokens(part, _depth=_depth + 1))
        return out

    if _has_enclosing_bracket_pair(cleaned):
        open_ch = cleaned[0]
        inner = cleaned[1:-1].strip()
        if open_ch == "(":
            inner = _TRAILING_COLON_WEIGHT_RE.sub("", inner).strip()
        if not inner:
            return []
        out = []
        for part in _split_top_level_tags(inner):
            out.extend(_unwrap_scene_anchor_tokens(part, _depth=_depth + 1))
        return out

    return [cleaned]


def extract_scene_anchor_from_bg_prompt(
    bg_prompt: str,
    *,
    max_chars: int = _SCENE_ANCHOR_MAX_CHARS,
) -> str:
    """Extract character-safe fixed room decor tags from ``rooms.bg_prompt``.

    Unwraps NAI weight/bracket syntax (e.g. ``1.1::watercolor (medium)::`` or
    ``1.2::warm oak table::``), strictly strips empty-room/anti-human phrases
    (``no humans``, ``nobody``, ``empty room``, ``no people``, ``without humans``,
    ``uninhabited``, ``deserted``, etc.) and conflicting quality/medium/map-view/UI
    prefixes, preserves concrete architecture/furniture/materials/props, deduplicates
    case-insensitively, and safely bounds output length to ``max_chars`` (default 400).
    """
    if not isinstance(bg_prompt, str) or not bg_prompt.strip():
        return ""

    text = bg_prompt.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("，", ", ").replace("、", ", ").replace("；", ", ").replace("。", ", ")
    text = text.replace("\n", ", ").replace(";", ", ")
    # Split sentence-ending periods (e.g. GPT_IMAGE_NO_PEOPLE_SUFFIX) without breaking decimal weights like 1.1::...::
    text = re.sub(r"\.+(?=\s|$)", ", ", text)
    normalized = normalize_prompt(text)
    if not normalized:
        return ""

    raw_tokens = _split_top_level_tags(normalized)
    kept: list[str] = []
    seen_keys: set[str] = set()
    cur_len = 0
    limit = max(0, int(max_chars))

    for raw_tok in raw_tokens:
        for plain in _unwrap_scene_anchor_tokens(raw_tok):
            clean_tok = re.sub(r"\s+", " ", plain).strip().strip(".,;").strip()
            if not clean_tok:
                continue
            key = _canonical_tag_key(clean_tok)
            if not key:
                continue

            if key in _SCENE_ANCHOR_ANTI_HUMAN_TAGS or _SCENE_ANCHOR_ANTI_HUMAN_RE.search(key):
                continue

            if (
                key in _SCENE_ANCHOR_CONFLICT_EXACT_TAGS
                or _NAI_ARTIST_TAG_RE.match(key)
                or _SCENE_ANCHOR_CONFLICT_PATTERN_RE.search(key)
            ):
                continue

            if key in seen_keys:
                continue

            if limit > 0:
                sep_len = 2 if kept else 0
                if cur_len + sep_len + len(clean_tok) > limit:
                    if not kept:
                        truncated = clean_tok[:limit]
                        if len(clean_tok) > limit and " " in truncated:
                            candidate = truncated.rsplit(" ", 1)[0].rstrip(" ,;.")
                            if candidate:
                                truncated = candidate
                        truncated = truncated.rstrip(" ,;.")
                        if truncated:
                            kept.append(truncated)
                    break
                cur_len += sep_len + len(clean_tok)

            seen_keys.add(key)
            kept.append(clean_tok)

    return ", ".join(kept)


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
    hard_forbidden: set[str] = set(_SCENE_ANCHOR_ANTI_HUMAN_TAGS)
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

    # gpt_image / moss_image: clean natural-language paragraph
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


# ---------------------------------------------------------------------------
# 3b. Deterministic Outfit Tag Enforcement & Default-Clothing Negative Exclusion
# ---------------------------------------------------------------------------


def _has_explicit_non_default_outfit(outfit: dict[str, Any] | None) -> bool:
    """Whether the current snapshot overrides the default outfit."""
    if wear_state(outfit) == 'empty':
        return True
    if not isinstance(outfit, dict):
        return False
    category = str(outfit.get("category") or "").strip().lower()
    if category == "accessory":
        return False
    for key in ("visual_tags", "description", "outfit_description", "name", "outfit_name"):
        val = outfit.get(key)
        if isinstance(val, str) and val.strip():
            return True
    return False


async def _resolve_primary_outfit_with_item(
    db: Database,
    char_id: str,
    *,
    preloaded_outfit: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load character's ``current_outfit`` and hydrate latest metadata from its linked ``wardrobe_item``."""
    outfit: dict[str, Any] | None = dict(preloaded_outfit) if isinstance(preloaded_outfit, dict) else None
    if outfit is None and char_id:
        try:
            loaded = await wardrobe_store.get_current_outfit(db, char_id)
            if isinstance(loaded, dict):
                outfit = dict(loaded)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Chat image outfit lookup failed for char=%s: %s", char_id, exc)
            return None, None

    if not outfit:
        return None, None

    if wear_state(outfit) == 'empty':
        return visual_outfit(outfit), None

    wardrobe_item: dict[str, Any] | None = None
    wardrobe_item_id = str(outfit.get("wardrobe_item_id") or "").strip()
    if wardrobe_item_id and char_id:
        try:
            item = await wardrobe_store.get_wardrobe_item(db, wardrobe_item_id, character_id=char_id)
            if isinstance(item, dict):
                wardrobe_item = dict(item)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Chat image wardrobe_item lookup failed for char=%s item_id=%s: %s",
                char_id,
                wardrobe_item_id,
                exc,
            )

    if wardrobe_item is not None:
        outfit_aid = str(outfit.get("image_asset_id") or "").strip()
        outfit_style = str(outfit.get("image_style") or "").strip()
        item_aid = str(wardrobe_item.get("image_asset_id") or "").strip()
        item_style = str(wardrobe_item.get("image_style") or "").strip()
        item_cat = str(wardrobe_item.get("category") or "").strip()
        item_vtags = str(wardrobe_item.get("visual_tags") or "").strip()

        if item_aid and (not outfit_aid or (item_style == "character_tryon" and outfit_style != "character_tryon")):
            outfit["image_asset_id"] = item_aid
            outfit_aid = item_aid
        if item_style and (not outfit_style or outfit_aid == item_aid):
            outfit["image_style"] = item_style
        if item_cat:
            outfit["category"] = item_cat
        if item_vtags and not str(outfit.get("visual_tags") or "").strip():
            outfit["visual_tags"] = item_vtags

    # Same projection as the companion path: recovery data never reaches a visual prompt.
    return visual_outfit(outfit), wardrobe_item


def _detect_garment_families(canonical_text: str) -> set[str]:
    """Return matching garment family IDs from ``_GARMENT_FAMILY_PATTERNS`` for a canonical lowercase string."""
    text = (canonical_text or "").strip().lower()
    if not text:
        return set()
    matched: set[str] = set()
    for fam, pat in _GARMENT_FAMILY_PATTERNS.items():
        if pat.search(text):
            matched.add(fam)
    return matched


def _extract_outfit_garment_families_and_keys(
    outfit: dict[str, Any] | None,
) -> tuple[set[str], set[str]]:
    """Collect active garment families and canonical keys from an outfit's English tags and Chinese description."""
    if not isinstance(outfit, dict):
        return set(), set()

    families: set[str] = set()
    keys: set[str] = set()

    vtags = str(outfit.get("visual_tags") or "").strip()
    if vtags:
        for tok in _split_top_level_tags(normalize_prompt(vtags)):
            key = _canonical_tag_key(tok)
            if not key:
                continue
            keys.add(key)
            families.update(_detect_garment_families(key))

    text_blobs = " ".join(
        str(outfit.get(k) or "").strip()
        for k in ("name", "outfit_name", "description", "outfit_description")
        if str(outfit.get(k) or "").strip()
    )
    if text_blobs:
        for match in _EN_PERSONA_GARMENT_PHRASE_RE.finditer(text_blobs):
            phrase = _canonical_tag_key(match.group(0))
            if phrase:
                keys.add(phrase)
                families.update(_detect_garment_families(phrase))
        for pat, en_tag, fam in _ZH_GARMENT_EXTRACTION_PATTERNS:
            if pat.search(text_blobs):
                keys.add(en_tag)
                families.add(fam)
                families.update(_detect_garment_families(en_tag))

    return families, keys


def _extract_default_outfit_negative_tags(
    primary_char: dict[str, Any],
    current_outfit: dict[str, Any] | None,
    *,
    max_tags: int = 8,
) -> list[str]:
    """Extract default portrait clothing tags from ``appearance_tags`` and ``persona_text`` to suppress
    in Case B (non-tryon fallback), strictly excluding anything overlapping with ``current_outfit``."""
    if not isinstance(primary_char, dict) or not _has_explicit_non_default_outfit(current_outfit):
        return []

    current_families, current_keys = _extract_outfit_garment_families_and_keys(current_outfit)
    candidates: list[str] = []
    seen_candidates: set[str] = set()
    covered_zh_families: set[str] = set()

    def _queue_candidate(raw_tag: str, *, from_zh: bool = False, zh_family: str = "") -> None:
        key = _canonical_tag_key(raw_tag)
        if not key or not key.isascii() or len(key) > 48:
            return
        if _NON_GARMENT_TRAIT_RE.search(key) and not _detect_garment_families(key):
            return
        cand_families = _detect_garment_families(key)
        if not cand_families:
            return
        if key in seen_candidates or any(key in existing for existing in candidates):
            return
        if from_zh and zh_family and zh_family in covered_zh_families and " " not in key:
            return
        seen_candidates.add(key)
        candidates.append(key)
        covered_zh_families.update(cand_families)
        if zh_family:
            covered_zh_families.add(zh_family)

    # 1. English garment tags in character.appearance_tags
    raw_app = str(primary_char.get("appearance_tags") or "").strip()
    if raw_app:
        for tok in _split_top_level_tags(normalize_prompt(raw_app)):
            key = _canonical_tag_key(tok)
            if key and _detect_garment_families(key):
                _queue_candidate(key)

    # 2. English garment phrases & Chinese garment cues in character.persona_text
    raw_persona = str(primary_char.get("persona_text") or "").strip()
    if raw_persona:
        for match in _EN_PERSONA_GARMENT_PHRASE_RE.finditer(raw_persona):
            phrase = _canonical_tag_key(match.group(0))
            if phrase and _detect_garment_families(phrase):
                _queue_candidate(phrase)
        for pat, en_tag, fam in _ZH_GARMENT_EXTRACTION_PATTERNS:
            if pat.search(raw_persona):
                _queue_candidate(en_tag, from_zh=True, zh_family=fam)

    # 3. Filter out any candidate that conflicts/overlaps with what the character is currently wearing.
    # Require garment-family roots on current_keys before substring matching so standalone color
    # modifiers (e.g. 'black' in 'black, hoodie, trousers') never wipe 'black gothic lolita dress'.
    current_garment_keys = {ck for ck in current_keys if _detect_garment_families(ck)}
    result: list[str] = []
    for cand in candidates:
        if cand in current_garment_keys or any(
            cand in ck or ck in cand for ck in current_garment_keys
        ):
            continue
        cand_families = _detect_garment_families(cand)
        if cand_families & current_families:
            continue
        result.append(cand)
        if len(result) >= max_tags:
            break

    return result


def _append_negative_prompt_tags(
    base_negative: str,
    extra_tags: list[str],
    *,
    max_chars: int = 7900,
) -> str:
    """Safely append deduplicated comma-separated exclusion tags onto ``base_negative``."""
    clean_extra = [normalize_prompt(t) for t in (extra_tags or []) if isinstance(t, str) and t.strip()]
    clean_extra = [t for t in clean_extra if t]
    if not clean_extra:
        return base_negative

    base_clean = (base_negative or "").strip().rstrip(",").strip()
    existing_keys = (
        _collect_canonical_tag_keys(_split_top_level_tags(normalize_prompt(base_clean)))
        if base_clean
        else set()
    )
    appended: list[str] = []
    current_len = len(base_clean)
    for tag in clean_extra:
        key = _canonical_tag_key(tag)
        if not key or key in existing_keys:
            continue
        addition = f", {tag}" if (base_clean or appended) else tag
        if current_len + len(addition) > max_chars:
            logger.warning(
                "Skipped appending negative outfit tag %r: would exceed %d-char negative_prompt ceiling",
                tag,
                max_chars,
            )
            break
        existing_keys.add(key)
        appended.append(tag)
        current_len += len(addition)

    if not appended:
        return base_negative
    if not base_clean:
        return ", ".join(appended)
    return f"{base_clean}, {', '.join(appended)}"


def _parse_clean_outfit_visual_tags(outfit_visual_tags: str) -> list[str]:
    """Parse and deduplicate clean ASCII English Danbooru tags from ``outfit_visual_tags``."""
    raw = str(outfit_visual_tags or "").strip()
    if not raw:
        return []
    cleaned = _sanitize_nai_tags(
        raw,
        mode="selfie",
        framing_mode="selfie",
        ensure_pov_tags=False,
    )
    if not cleaned:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for tok in _split_top_level_tags(cleaned):
        if not tok.isascii() or not _ASCII_LETTER_RE.search(tok):
            continue
        key = _canonical_tag_key(tok)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(tok)
    return out


def _should_skip_footwear_legwear(
    framing_mode: str,
    prompt_keys: set[str],
    extra_keys: set[str] | None = None,
) -> bool:
    """Return True when framing is selfie/upper-body/close-up and footwear/legwear should be skipped."""
    norm_framing = re.sub(r"[\s-]+", "_", str(framing_mode or "").strip().lower())
    if norm_framing in _UPPER_ONLY_FRAMING_MODES:
        return True
    all_keys = set(prompt_keys)
    if extra_keys:
        all_keys.update(extra_keys)
    if "full body" in all_keys:
        return False
    if norm_framing == "pov_hands":
        return True
    return bool(all_keys & _PROMPT_UPPER_CROP_TAG_KEYS)


def _compute_conflict_garment_families(outfit_tags: list[str]) -> tuple[set[str], set[str]]:
    """Compute active and mutually-exclusive garment families for ``outfit_tags``."""
    active_families: set[str] = set()
    for tok in outfit_tags:
        active_families.update(_detect_garment_families(_canonical_tag_key(tok)))

    conflict_families: set[str] = set()
    for fam in active_families:
        conflict_families.update(_GARMENT_CONFLICT_FAMILIES.get(fam, frozenset()))

    # Complete top + skirt combo (e.g. cardigan/blouse + pleated skirt) also conflicts with one-piece dress/hoodie
    if "skirt" in active_families and (active_families & _UPPER_GARMENT_FAMILIES):
        conflict_families.add("dress")
        conflict_families.add("hoodie")

    # Never mark any family actually worn in the current outfit as conflicting (preserves valid layering!)
    conflict_families -= active_families
    return active_families, conflict_families


def _filter_conflicting_outfit_token(
    token: str,
    conflict_families: set[str],
    protected_keys: set[str],
    stripped_out: list[str],
    *,
    _depth: int = 0,
) -> str:
    """Recursively strip stale cross-category garment tags while preserving NAI weight wrappers."""
    cleaned = (token or "").strip()
    if not cleaned or not conflict_families:
        return cleaned

    if _depth < _MAX_TAG_FILTER_DEPTH:
        dc_match = _WEIGHT_DOUBLE_COLON_RE.fullmatch(cleaned)
        if dc_match:
            weight_prefix, inner = dc_match.group(1), dc_match.group(2)
            inner_parts = _split_top_level_tags(inner.strip())
            kept_parts = [
                fp
                for part in inner_parts
                if (
                    fp := _filter_conflicting_outfit_token(
                        part,
                        conflict_families,
                        protected_keys,
                        stripped_out,
                        _depth=_depth + 1,
                    )
                )
            ]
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
            inner_parts = _split_top_level_tags(inner)
            if len(inner_parts) > 1 or (len(inner_parts) == 1 and inner_parts[0] != cleaned):
                kept_parts = [
                    fp
                    for part in inner_parts
                    if (
                        fp := _filter_conflicting_outfit_token(
                            part,
                            conflict_families,
                            protected_keys,
                            stripped_out,
                            _depth=_depth + 1,
                        )
                    )
                ]
                if not kept_parts:
                    return ""
                return f"{open_ch}{', '.join(kept_parts)}{weight_suffix}{close_ch}"

    key = _canonical_tag_key(cleaned)
    if not key or key in protected_keys:
        return cleaned
    if _NON_GARMENT_TRAIT_RE.search(key) and not _detect_garment_families(key):
        return cleaned
    tok_families = _detect_garment_families(key)
    if tok_families and (tok_families & conflict_families):
        stripped_out.append(cleaned)
        return ""
    return cleaned


def _significant_tag_words(canonical_key: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", canonical_key.lower())
    return [w for w in words if w not in _TAG_STOPWORDS]


def _is_outfit_tag_covered(outfit_tag: str, existing_keys: set[str]) -> bool:
    """Return True if ``outfit_tag`` (including key color/material modifiers) is covered by ``existing_keys``."""
    okey = _canonical_tag_key(outfit_tag)
    if not okey:
        return True
    if okey in existing_keys:
        return True
    if any(okey in ek for ek in existing_keys):
        return True

    target_words = _significant_tag_words(okey)
    if not target_words:
        return True

    for ek in existing_keys:
        ek_words = _significant_tag_words(ek)
        if not ek_words:
            continue
        if all(
            any(
                ew == tw or (len(tw) >= 4 and len(ew) >= 4 and (ew.startswith(tw) or tw.startswith(ew)))
                for ew in ek_words
            )
            for tw in target_words
        ):
            return True
    return False


def _find_outfit_insertion_index(tokens: list[str]) -> int:
    """Find front-loaded character-description insertion index right after subject/framing/physical headers."""
    max_scan = min(len(tokens), 8)
    idx = 0
    while idx < max_scan:
        key = _canonical_tag_key(tokens[idx])
        if not key:
            idx += 1
            continue
        if key in _LEADING_HEADER_TAG_KEYS:
            idx += 1
            continue
        if _LEADING_PHYSICAL_TRAIT_RE.search(key) and not _detect_garment_families(key):
            idx += 1
            continue
        break
    return idx


def _enforce_outfit_visual_tags(
    prompt_text: str,
    outfit_visual_tags: str,
    framing_mode: str = "solo_scene",
    *,
    _extra_framing_keys: set[str] | None = None,
) -> str:
    """Deterministic post-LLM outfit guard (pure Python, zero extra LLM calls):

    1. Strips unmistakably conflicting cross-category stale garment tags (e.g. ``hoodie``/``jeans``
       when wearing a ``dress``/``maid``/``lolita``, or ``gothic lolita``/``evening gown`` when
       wearing a ``hoodie``/``sweater``/``jeans``) while preserving valid layering and accessories.
    2. Filters out footwear/legwear tags in ``selfie`` / ``upper_body`` / ``close-up`` shots so
       forced ``boots``/``shoes`` never break close-up framing.
    3. When the LLM omits >50% of applicable outfit tags OR drops any core primary garment tag,
       deterministically prepends the missing outfit tags near the front of the character description.
    """
    norm_prompt = normalize_prompt(str(prompt_text or ""))
    if not norm_prompt:
        return ""

    outfit_tags = _parse_clean_outfit_visual_tags(outfit_visual_tags)
    if not outfit_tags:
        return norm_prompt

    prompt_tokens = _split_top_level_tags(norm_prompt)
    if not prompt_tokens:
        return norm_prompt

    protected_keys = {_canonical_tag_key(t) for t in outfit_tags if _canonical_tag_key(t)}
    _active_families, conflict_families = _compute_conflict_garment_families(outfit_tags)

    stripped_conflicts: list[str] = []
    cleaned_tokens: list[str] = []
    for tok in prompt_tokens:
        filtered = _filter_conflicting_outfit_token(
            tok,
            conflict_families,
            protected_keys,
            stripped_conflicts,
        )
        if filtered:
            cleaned_tokens.append(filtered)

    if stripped_conflicts:
        logger.info(
            "Stripped %d conflicting stale garment tag(s) from prompt (framing=%s): %s",
            len(stripped_conflicts),
            framing_mode,
            stripped_conflicts,
        )

    existing_keys = _collect_canonical_tag_keys(cleaned_tokens)
    skip_footwear = _should_skip_footwear_legwear(framing_mode, existing_keys, _extra_framing_keys)

    applicable_tags: list[str] = []
    skipped_footwear_tags: list[str] = []
    for tag in outfit_tags:
        key = _canonical_tag_key(tag)
        if skip_footwear and _FOOTWEAR_LEGWEAR_TAG_RE.search(key):
            skipped_footwear_tags.append(tag)
            continue
        applicable_tags.append(tag)

    if skipped_footwear_tags:
        logger.debug(
            "Skipped %d footwear/legwear outfit tag(s) for framing=%s: %s",
            len(skipped_footwear_tags),
            framing_mode,
            skipped_footwear_tags,
        )

    if not applicable_tags:
        return normalize_prompt(", ".join(cleaned_tokens))

    missing_tags = [t for t in applicable_tags if not _is_outfit_tag_covered(t, existing_keys)]
    missing_primary = [
        t for t in missing_tags if bool(_detect_garment_families(_canonical_tag_key(t)))
    ]

    if missing_tags and (len(missing_tags) > (len(applicable_tags) / 2.0) or bool(missing_primary)):
        insert_idx = _find_outfit_insertion_index(cleaned_tokens)
        cleaned_tokens[insert_idx:insert_idx] = missing_tags
        logger.info(
            "Reinforced %d missing outfit visual_tags at index=%d (framing=%s missing_primary=%d): %s",
            len(missing_tags),
            insert_idx,
            framing_mode,
            len(missing_primary),
            missing_tags,
        )

    return normalize_prompt(", ".join(cleaned_tokens))


def _extract_distinct_appearance_traits(appearance_tags: str) -> set[str]:
    """Extract canonical distinct appearance traits (hair/eyes/ears/glasses) from ``appearance_tags``."""
    if not (appearance_tags or "").strip():
        return set()
    traits: set[str] = set()
    for token in _split_top_level_tags(normalize_prompt(appearance_tags)):
        key = _canonical_tag_key(token)
        if key and _DISTINCT_TRAIT_TAG_RE.search(key):
            traits.add(key)
    return traits


def _find_primary_char_caption_index(
    char_captions: list[dict[str, Any]],
    primary_appearance_tags: str,
) -> int:
    """Identify which ``char_captions`` slot belongs to the primary character (defaults to 0)."""
    if len(char_captions) <= 1 or not (primary_appearance_tags or "").strip():
        return 0
    primary_traits = _extract_distinct_appearance_traits(primary_appearance_tags)
    if not primary_traits:
        return 0

    best_idx = 0
    best_score = -1
    for idx, slot in enumerate(char_captions):
        cap_keys = _collect_canonical_tag_keys(
            _split_top_level_tags(normalize_prompt(str(slot.get("char_caption") or "")))
        )
        score = sum(1 for tr in primary_traits if tr in cap_keys or any(tr in ck for ck in cap_keys))
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx if best_score > 0 else 0


def _match_companion_for_caption_slot(
    slot_caption: str,
    companion_chars: list[dict[str, Any]],
    *,
    target_text: str,
    recent_messages: list[dict[str, Any]] | None,
    allow_single_fallback: bool = True,
) -> dict[str, Any] | None:
    """Match a non-primary ``char_captions`` slot to its corresponding same-room companion.

    Matches by distinct appearance traits in ``slot_caption`` first (breaking ties via recent
    dialogue mention), then by unambiguous dialogue mention (same logic as
    ``_synthesize_fallback_char_captions``). In multi-companion rooms, returns ``None`` rather
    than guessing ``companion_chars[0]`` so outfits are never misassigned across companions.
    """
    if not companion_chars:
        return None

    combined_dialogue = f"{target_text or ''} " + " ".join(
        str(_as_dict(m).get("content") or "") for m in list(recent_messages or [])[-3:]
    )
    mentioned_ids = _find_mentioned_char_ids(combined_dialogue, companion_chars)
    mentioned_set = set(mentioned_ids)

    cap_keys = _collect_canonical_tag_keys(
        _split_top_level_tags(normalize_prompt(str(slot_caption or "")))
    )
    if cap_keys:
        best_score = 0
        top_matches: list[dict[str, Any]] = []
        for comp in companion_chars:
            comp_traits = _extract_distinct_appearance_traits(str(comp.get("appearance_tags") or ""))
            if not comp_traits:
                continue
            score = sum(
                1 for tr in comp_traits if tr in cap_keys or any(tr in ck for ck in cap_keys)
            )
            if score > best_score:
                best_score = score
                top_matches = [comp]
            elif score > 0 and score == best_score:
                top_matches.append(comp)
        if len(top_matches) == 1:
            return top_matches[0]
        if len(top_matches) > 1:
            mentioned_top = [
                c for c in top_matches if str(c.get("id") or "").strip() in mentioned_set
            ]
            if len(mentioned_top) == 1:
                return mentioned_top[0]
            logger.info(
                "Skipped companion char_captions outfit reinforcement: ambiguous appearance tie (%d companions)",
                len(top_matches),
            )
            return None

    if len(mentioned_ids) == 1:
        return next(
            (c for c in companion_chars if str(c.get("id") or "").strip() == mentioned_ids[0]),
            None,
        )

    if allow_single_fallback and len(companion_chars) == 1:
        return companion_chars[0]

    logger.info(
        "Skipped companion char_captions outfit reinforcement in multi-companion room "
        "(companions=%d, mentioned=%s): no unambiguous companion match for slot",
        len(companion_chars),
        mentioned_ids,
    )
    return None


def _enforce_outfit_visual_tags_on_char_captions(
    char_captions: list[dict[str, Any]],
    *,
    primary_outfit_visual_tags: str,
    framing_mode: str = "two_person",
    base_prompt_text: str = "",
    primary_slot_index: int = 0,
    companion_slot_visual_tags: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Apply deterministic outfit tag reinforcement directly onto character-specific ``v4_prompt.char_captions`` slots."""
    if not char_captions:
        return []

    base_keys = _collect_canonical_tag_keys(
        _split_top_level_tags(normalize_prompt(str(base_prompt_text or "")))
    )
    extra_map = dict(companion_slot_visual_tags or {})
    if 0 <= primary_slot_index < len(char_captions) and (primary_outfit_visual_tags or "").strip():
        extra_map[primary_slot_index] = primary_outfit_visual_tags

    updated: list[dict[str, Any]] = []
    for idx, slot in enumerate(char_captions):
        slot_copy = dict(slot)
        vtags = extra_map.get(idx, "")
        if vtags and str(slot_copy.get("char_caption") or "").strip():
            slot_copy["char_caption"] = _enforce_outfit_visual_tags(
                str(slot_copy["char_caption"]),
                vtags,
                framing_mode,
                _extra_framing_keys=base_keys,
            )
        updated.append(slot_copy)
    return updated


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

    if is_tag_backend:
        primary_outfit_vtags = (
            str((primary_outfit or {}).get("visual_tags") or "").strip()
            if _has_explicit_non_default_outfit(primary_outfit)
            else ""
        )
        if framing_mode == "two_person" and char_captions:
            primary_slot_idx = _find_primary_char_caption_index(char_captions, primary_appearance_tags)
            companion_slot_vtags: dict[int, str] = {}
            if not includes_protagonist and companion_chars and len(char_captions) >= 2:
                allow_single = len(companion_chars) == 1
                remaining_companions = list(companion_chars)
                for comp_slot_idx, slot in enumerate(char_captions):
                    if comp_slot_idx == primary_slot_idx or not remaining_companions:
                        continue
                    matched_comp = _match_companion_for_caption_slot(
                        str(slot.get("char_caption") or ""),
                        remaining_companions,
                        target_text=target_text,
                        recent_messages=recent_messages,
                        allow_single_fallback=allow_single,
                    )
                    if matched_comp is None:
                        continue
                    comp_id = str(matched_comp.get("id") or "").strip()
                    remaining_companions = [
                        c for c in remaining_companions if str(c.get("id") or "").strip() != comp_id
                    ]
                    comp_outfit = companion_outfits.get(comp_id)
                    if _has_explicit_non_default_outfit(comp_outfit):
                        comp_vtags = str((comp_outfit or {}).get("visual_tags") or "").strip()
                        if comp_vtags:
                            companion_slot_vtags[comp_slot_idx] = comp_vtags
            if primary_outfit_vtags or companion_slot_vtags:
                char_captions = _enforce_outfit_visual_tags_on_char_captions(
                    char_captions,
                    primary_outfit_visual_tags=primary_outfit_vtags,
                    framing_mode=framing_mode,
                    base_prompt_text=cleaned_prompt,
                    primary_slot_index=primary_slot_idx,
                    companion_slot_visual_tags=companion_slot_vtags,
                )
        elif primary_outfit_vtags:
            cleaned_prompt = _enforce_outfit_visual_tags(
                cleaned_prompt,
                primary_outfit_vtags,
                framing_mode,
            )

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
    expected_world_id: str | None = None,
    expected_world_created_at: str | None = None,
) -> ComposedImagePrompt:
    """Invoke stateless LLM route (chat_image_prompt -> utility_default -> chat_main) to compose
    a structured image prompt (including framing mode, ``char_captions``, and strength override)."""
    # Lazy import to avoid circular module dependency with schedule_service
    from app.world.schedule_service import _extract_persona_profile

    normalized_mode = "selfie" if mode == "selfie" else "scene"
    normalized_backend = str(backend_type or "sta1n").strip() or "sta1n"

    # P1-R6-03 / P1-R7-04: Pin & verify a single world incarnation and target provenance before any work.
    exp_wid = str(expected_world_id or "").strip()
    exp_wca = str(expected_world_created_at or "").strip()
    init_gen = get_world_switch_generation(db)
    target_probe, target_is_db, target_is_shared_phone = await _resolve_target_provenance_probe(
        db, target_msg
    )
    if exp_wid:
        active_world_id, active_world_created_at = await _verify_chat_image_world_incarnation(
            db,
            expected_world_id=exp_wid,
            expected_world_created_at=exp_wca,
            target_msg=target_msg,
            target_is_shared_phone=target_is_shared_phone,
            stage="compose_entry",
            verify_target_ownership=False,
        )
    else:
        try:
            active_world_id, active_world_created_at = await _resolve_active_world_context(db)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Chat image compose_image_prompt initial active world resolution raised %s "
                "for target id=%r: %s",
                type(exc).__name__,
                target_msg.get("id"),
                exc,
            )
            active_world_id, active_world_created_at = "", ""
        if not active_world_id and (
            not target_is_shared_phone
            or (db is not None and callable(getattr(db, "get_config", None)))
        ):
            logger.warning(
                "Chat image compose_image_prompt fail-closed: unable to confirm active world "
                "for target id=%r room_key=%r shared_phone=%s",
                target_msg.get("id"),
                target_probe.get("room_key"),
                target_is_shared_phone,
            )
            raise AppError(
                "ERR_STALE_WORLD_INCARNATION",
                "无法确认当前活跃世界，已安全中止生图",
                status_code=409,
                detail={
                    "message_id": _extract_optional_int_id(target_msg.get("id")),
                    "stage": "compose_initial_world_resolve",
                },
            )

    if active_world_id and not target_is_shared_phone:
        target_ok, target_reason = await _check_single_message_world_ownership(
            db,
            target_probe,
            active_world_id=active_world_id,
            active_world_created_at=active_world_created_at,
            authoritative_db=target_is_db,
        )
        if not target_ok:
            logger.info(
                "Chat image compose_image_prompt blocked cross-world/orphan target message "
                "id=%r active_world_id=%s (%s)",
                target_msg.get("id"),
                active_world_id,
                target_reason,
            )
            raise AppError(
                "ERR_CROSS_WORLD_MESSAGE",
                "该消息不属于当前活跃世界，无法生成图片提示词",
                status_code=409,
                detail={
                    "message_id": _extract_optional_int_id(target_msg.get("id")),
                    "active_world_id": active_world_id,
                    "reason": target_reason,
                },
            )
        if get_world_switch_generation(db) != init_gen:
            logger.info(
                "Chat image compose_image_prompt aborted due to concurrent world switch "
                "during entry check: id=%r active_world_id=%s",
                target_msg.get("id"),
                active_world_id,
            )
            raise AppError(
                "ERR_STALE_WORLD_INCARNATION",
                "当前活跃世界已切换或重建，已取消过期的生图任务",
                status_code=409,
                detail={
                    "message_id": _extract_optional_int_id(target_msg.get("id")),
                    "stage": "compose_entry_gen",
                    "expected_world_id": active_world_id,
                    "expected_world_created_at": active_world_created_at or None,
                },
            )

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

    primary_outfit, _primary_wardrobe_item = await _resolve_primary_outfit_with_item(
        db,
        primary_id,
    )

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
        coutfit = visual_outfit(coutfit)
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

    world_name = str(BUILTIN_TIDE_TOWN_META.get("name") or "潮汐小镇")
    world_visual_style = ""
    world_genre_style = str(BUILTIN_TIDE_TOWN_META.get("genre_style") or "slice_of_life")
    if callable(getattr(db, "fetchone", None)):
        try:
            lookup_wid = active_world_id or BUILTIN_TIDE_TOWN_WORLD_ID
            wrow = await db.fetchone(
                "SELECT name, visual_style_prompt, genre_style, created_at FROM worlds WHERE id = ?",
                (lookup_wid,),
            )
            if wrow is None and exp_wid:
                logger.info(
                    "Chat image compose_image_prompt aborted: pinned world_id=%s no longer exists",
                    exp_wid,
                )
                raise AppError(
                    "ERR_STALE_WORLD_INCARNATION",
                    "原世界已删除或重建，已取消过期的生图任务",
                    status_code=409,
                    detail={
                        "message_id": _extract_optional_int_id(target_msg.get("id")),
                        "stage": "compose_world_lookup",
                        "expected_world_id": exp_wid,
                        "expected_world_created_at": exp_wca or None,
                    },
                )
            if wrow is not None and exp_wid and active_world_created_at:
                row_wca = str(dict(wrow).get("created_at") or "").strip()
                if row_wca != active_world_created_at:
                    logger.info(
                        "Chat image compose_image_prompt aborted: pinned world_id=%s recreated "
                        "(expected_created_at=%s current_created_at=%s)",
                        exp_wid,
                        active_world_created_at,
                        row_wca or None,
                    )
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "原世界已删除或重建，已取消过期的生图任务",
                        status_code=409,
                        detail={
                            "message_id": _extract_optional_int_id(target_msg.get("id")),
                            "stage": "compose_world_lookup",
                            "expected_world_id": exp_wid,
                            "expected_world_created_at": active_world_created_at,
                            "current_world_created_at": row_wca or None,
                        },
                    )
            if wrow is None and not exp_wid and lookup_wid != BUILTIN_TIDE_TOWN_WORLD_ID:
                wrow = await db.fetchone(
                    "SELECT name, visual_style_prompt, genre_style, created_at FROM worlds WHERE id = ?",
                    (BUILTIN_TIDE_TOWN_WORLD_ID,),
                )
            if wrow is not None:
                if wrow["name"] and str(wrow["name"]).strip():
                    world_name = str(wrow["name"]).strip()
                world_visual_style = str(wrow["visual_style_prompt"] or "").strip()
                world_genre_style = str(wrow["genre_style"] or world_genre_style).strip()
        except AppError:
            raise
        except sqlite3.OperationalError as exc:
            logger.debug("worlds lookup unavailable during compose_image_prompt: %s", exc)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Unexpected worlds lookup error during compose_image_prompt: err_type=%s",
                type(exc).__name__,
            )

    raw_target_mid = _extract_optional_int_id(target_msg.get("id"))
    has_db_target_id = raw_target_mid is not None and callable(getattr(db, "fetchone", None))
    is_db_backed_shared_phone = target_is_shared_phone and (target_is_db or has_db_target_id)

    room = _as_dict(room_info)
    room_wid = str(room.get("world_id") or "").strip()
    room_wca = str(room.get("world_created_at") or "").strip()
    room_rid = str(room.get("room_id") or room.get("id") or "").strip()
    if active_world_id and not room_wid and room_rid:
        room_wmap = await load_room_world_map(db, [room_rid])
        room_wid = str(room_wmap.get(room_rid) or "").strip()
    if active_world_id and room and (
        (room_wid and room_wid != active_world_id)
        or (active_world_created_at and room_wca and room_wca != active_world_created_at)
        or (is_db_backed_shared_phone and active_world_created_at and not room_wca)
    ):
        logger.info(
            "Chat image compose_image_prompt ignored cross-world/unverified room_info "
            "(room_id=%r room_world=(%s, %s) active_world=(%s, %s) db_shared=%s)",
            room_rid or None,
            room_wid or None,
            room_wca or None,
            active_world_id,
            active_world_created_at or None,
            is_db_backed_shared_phone,
        )
        room = {}

    target_room_fallback_ok = True
    fresh_shared_room_id = ""
    fresh_shared_place_name = ""
    fresh_shared_room_name = ""
    fresh_shared_place_desc = ""
    fresh_shared_room_desc = ""
    fresh_shared_bg_prompt = ""
    if active_world_id and target_is_shared_phone:
        if target_is_db or has_db_target_id:
            # P1-R13-01 / P1-R14-01 / P1-R14-02: For DB-backed shared-phone messages, NEVER fall back
            # to pre-pin caller dict `room_name`/`place_name` or pre-pin `target_probe["room_id"]`.
            # Re-read authoritative `room_id` + room/place metadata strictly AFTER pinning the active
            # world incarnation, treating missing rows, NULL room_id, foreign worlds, or DB errors as untrusted.
            target_room_fallback_ok = False
            if raw_target_mid is not None and callable(getattr(db, "fetchone", None)):
                try:
                    fresh_row = await db.fetchone(
                        """
                        SELECT tm.room_id AS room_id,
                               r.name AS room_name,
                               r.description AS room_description,
                               r.bg_prompt AS room_bg_prompt,
                               tp.name AS place_name,
                               tp.description AS place_description,
                               tp.world_id AS world_id
                        FROM timeline_messages tm
                        LEFT JOIN rooms r ON r.id = tm.room_id
                        LEFT JOIN town_places tp ON tp.id = r.place_id
                        WHERE tm.id = ?
                        """,
                        (int(raw_target_mid),),
                    )
                except sqlite3.OperationalError as exc:
                    logger.warning(
                        "Chat image compose_image_prompt failed refreshing shared-phone room_id "
                        "for message_id=%s: %s",
                        raw_target_mid,
                        exc,
                    )
                    fresh_row = None
                if fresh_row is not None:
                    rid_val = str(fresh_row["room_id"] or "").strip()
                    wid_val = str(fresh_row["world_id"] or "").strip()
                    if rid_val and wid_val == active_world_id:
                        fresh_shared_room_id = rid_val
                        fresh_shared_room_name = str(fresh_row["room_name"] or "").strip()
                        fresh_shared_place_name = str(fresh_row["place_name"] or "").strip()
                        fresh_shared_room_desc = str(fresh_row["room_description"] or "").strip()
                        fresh_shared_place_desc = str(fresh_row["place_description"] or "").strip()
                        fresh_shared_bg_prompt = str(fresh_row["room_bg_prompt"] or "").strip()
        else:
            target_incidental_rid = str(target_msg.get("room_id") or "").strip()
            if target_incidental_rid:
                inc_map = await load_room_world_map(db, [target_incidental_rid])
                inc_wid = inc_map.get(target_incidental_rid)
                # P1-R12-01: Treat BOTH foreign-world AND missing/deleted room mappings as untrusted.
                if inc_wid != active_world_id:
                    logger.info(
                        "Chat image compose_image_prompt ignored untrusted/deleted incidental room_id=%s "
                        "on shared phone target id=%r (room_world_id=%s active_world_id=%s)",
                        target_incidental_rid,
                        target_msg.get("id"),
                        inc_wid,
                        active_world_id,
                    )
                    target_room_fallback_ok = False
                else:
                    fresh_shared_room_id = target_incidental_rid

    place_name = str(
        room.get("place_name")
        or fresh_shared_place_name
        or (target_msg.get("place_name") if target_room_fallback_ok else "")
        or ""
    ).strip()
    room_name = str(
        room.get("room_name")
        or room.get("name")
        or fresh_shared_room_name
        or (target_msg.get("room_name") if target_room_fallback_ok else "")
        or ""
    ).strip()
    place_desc = str(room.get("place_description") or fresh_shared_place_desc or "").strip()
    room_desc = str(
        room.get("room_description") or room.get("description") or fresh_shared_room_desc or ""
    ).strip()

    if "room_bg_prompt" in room or "bg_prompt" in room:
        room_bg_prompt = str(room.get("room_bg_prompt") or room.get("bg_prompt") or "").strip()
    elif fresh_shared_bg_prompt:
        room_bg_prompt = fresh_shared_bg_prompt
    else:
        room_bg_prompt = ""
        lookup_room_id = str(
            room.get("room_id")
            or room.get("id")
            or (
                fresh_shared_room_id
                if (active_world_id and target_is_shared_phone)
                else (target_msg.get("room_id") if target_room_fallback_ok else "")
            )
            or ""
        ).strip()
        if lookup_room_id:
            try:
                if active_world_id:
                    bg_row = await db.fetchone(
                        """
                        SELECT r.bg_prompt
                        FROM rooms r
                        JOIN town_places tp ON tp.id = r.place_id
                        WHERE r.id = ? AND tp.world_id = ?
                        """,
                        (lookup_room_id, active_world_id),
                    )
                else:
                    bg_row = await db.fetchone(
                        "SELECT bg_prompt FROM rooms WHERE id = ?",
                        (lookup_room_id,),
                    )
                if bg_row is not None and bg_row["bg_prompt"]:
                    room_bg_prompt = str(bg_row["bg_prompt"]).strip()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Chat image prompt room bg_prompt lookup failed for room_id=%s: %s",
                    lookup_room_id,
                    exc,
                )
    room_scene_anchor = extract_scene_anchor_from_bg_prompt(room_bg_prompt)

    if place_name and room_name:
        location_label = f"{place_name} · {room_name}"
    else:
        location_label = room_name or place_name or world_name

    env_lines = [
        f"- 地点与房间：{location_label}",
        f"- 当前时段与光线：{_time_of_day_label(local_hour)}",
        f"- 今日天气：{effective_weather or '晴朗微风'}",
    ]
    if world_visual_style:
        env_lines.append(f"- 当前世界与视觉画风：{world_name}（{world_visual_style}）")
    if place_desc:
        env_lines.append(f"- 地点环境：{place_desc}")
    if room_desc:
        env_lines.append(f"- 房间陈设：{room_desc}")
    if room_scene_anchor:
        env_lines.append(f"- 固定场景视觉锚点 (Room Fixed Decor)：{room_scene_anchor}")

    user_speaker_label = f"主角（{user_name}）" if user_name and user_name != "你" else "主角（你）"
    filtered_recent = await _filter_recent_messages_for_active_world(
        db,
        recent_messages,
        active_world_id=active_world_id,
        active_world_created_at=active_world_created_at,
        character_id=primary_id,
        context_label="compose_image_prompt",
    )
    recent_list = filtered_recent[-6:]
    sanitized_reply_to = await _sanitize_reply_to_for_image_prompt(
        db,
        reply_to,
        active_world_id=active_world_id,
        active_world_created_at=active_world_created_at,
        room_key=str(target_msg.get("room_key") or "").strip() or None,
        character_id=primary_id or None,
        context_label="compose_image_prompt",
    )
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
    if isinstance(sanitized_reply_to, dict) and not sanitized_reply_to.get("recalled"):
        quote_excerpt = _truncate_clean(str(sanitized_reply_to.get("excerpt") or ""), 120)
        if quote_excerpt:
            quote_sender = str(
                sanitized_reply_to.get("sender_name") or sanitized_reply_to.get("sender_id") or "消息"
            )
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
        world_name=world_name,
        visual_style_prompt=world_visual_style,
        genre_style=world_genre_style,
    )
    user_prompt = "\n\n".join(user_sections)

    preferred_purpose = await resolve_chat_image_prompt_purpose(db)
    start_idx = CHAT_IMAGE_PROMPT_ROUTE_CHAIN.index(preferred_purpose)
    candidate_purposes = CHAT_IMAGE_PROMPT_ROUTE_CHAIN[start_idx:]

    res: Any = None
    used_purpose = preferred_purpose
    complete_supports_guard = _supports_kwarg(llm_client.complete, "pre_request_guard")
    for idx, cand_purpose in enumerate(candidate_purposes):
        # P1-R6-03 / P1-R7-04 / P1-R8-03: Final pre-LLM world incarnation & target ownership
        # barrier plus real-HTTP pre_request_guard (closing async resolve_route/fallback gaps).
        pre_prompt_gen = get_world_switch_generation(db)
        if active_world_id or not target_is_shared_phone:
            await _verify_chat_image_world_incarnation(
                db,
                expected_world_id=active_world_id,
                expected_world_created_at=active_world_created_at,
                target_msg=target_msg,
                target_is_shared_phone=target_is_shared_phone,
                stage="pre_prompt_llm",
                verify_target_ownership=not target_is_shared_phone,
            )
        prompt_pre_request_guard: Callable[[], Any] | None = None
        if active_world_id or not target_is_shared_phone:
            prompt_pre_request_guard = _make_chat_image_dispatch_guard(
                db,
                expected_gen=pre_prompt_gen,
                expected_world_id=active_world_id,
                expected_world_created_at=active_world_created_at,
                target_msg=target_msg,
                target_is_shared_phone=target_is_shared_phone,
                stage="pre_prompt_llm_dispatch",
                message_id=_extract_optional_int_id(target_msg_id),
            )
        manifest: dict[str, Any] = {
            "task": "chat_image_prompt",
            "route_purpose": cand_purpose,
            "mode": normalized_mode,
            "message_id": target_msg_id,
            "backend_type": normalized_backend,
            "character_id": primary_id,
            "companion_char_ids": [str(c.get("id") or "") for c in norm_companions],
        }
        complete_kwargs: dict[str, Any] = {
            "purpose": cand_purpose,
            "system_prompt": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "manifest": manifest,
            "character_id": primary_id or None,
        }
        if prompt_pre_request_guard is not None and complete_supports_guard:
            complete_kwargs["pre_request_guard"] = prompt_pre_request_guard
        try:
            res = await llm_client.complete(**complete_kwargs)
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
        if normalized_backend in ("sta1n", "nai_native") and _has_explicit_non_default_outfit(primary_outfit):
            primary_outfit_vtags = str((primary_outfit or {}).get("visual_tags") or "").strip()
            if primary_outfit_vtags:
                cleaned_prompt = _enforce_outfit_visual_tags(
                    cleaned_prompt,
                    primary_outfit_vtags,
                    "selfie",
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

    composed.resolved_world_id = active_world_id
    composed.resolved_world_created_at = active_world_created_at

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
    expected_world_id: str | None = None,
    expected_world_created_at: str | None = None,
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
        expected_world_id=expected_world_id,
        expected_world_created_at=expected_world_created_at,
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


async def _resolve_active_world_context(db: Any) -> tuple[str, str]:
    """Resolve a generation-stable `(active_world_id, active_world_created_at)` snapshot."""
    if db is None:
        return "", ""
    get_cfg = getattr(db, "get_config", None)
    if not callable(get_cfg):
        return "", ""

    for _attempt in range(4):
        gen_before = get_world_switch_generation(db)
        try:
            raw_wid = await get_cfg("active_world_id", BUILTIN_TIDE_TOWN_WORLD_ID)
        except sqlite3.OperationalError as exc:
            logger.warning("active_world_id lookup unavailable in chat_image: %s", exc)
            return "", ""
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed resolving active_world_id in chat_image: err_type=%s",
                type(exc).__name__,
            )
            return "", ""

        active_world_id = (
            raw_wid.strip()
            if isinstance(raw_wid, str) and raw_wid.strip()
            else BUILTIN_TIDE_TOWN_WORLD_ID
        )
        worlds_table_missing = False
        try:
            if callable(getattr(db, "fetchone", None)):
                wrow = await db.fetchone(
                    "SELECT created_at FROM worlds WHERE id = ?",
                    (active_world_id,),
                )
                active_world_created_at = (
                    str(wrow["created_at"]).strip()
                    if wrow is not None and wrow["created_at"] is not None
                    else ""
                )
            else:
                active_world_created_at = await load_world_created_at(db, active_world_id)
                wrow = {"created_at": active_world_created_at} if active_world_created_at else None
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                logger.debug("worlds table unavailable in chat_image: %s", exc)
                active_world_created_at = ""
                worlds_table_missing = True
            else:
                logger.warning(
                    "Failed resolving worlds.created_at in chat_image for world_id=%r: %s",
                    active_world_id,
                    exc,
                )
                return "", ""
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed resolving worlds.created_at in chat_image for world_id=%r: err_type=%s",
                active_world_id,
                type(exc).__name__,
            )
            return "", ""

        if get_world_switch_generation(db) != gen_before:
            continue

        # P2-R12-01: On real databases with a `worlds` table, require BOTH world_id AND a
        # non-empty `created_at` incarnation timestamp; reject missing rows or blank timestamps
        # rather than returning a half-pinned `(world_id, "")` pair.
        if not worlds_table_missing and not active_world_created_at:
            logger.warning(
                "Incomplete active world incarnation in chat_image (world_id=%r missing row or blank created_at)",
                active_world_id,
            )
            return "", ""

        return active_world_id, active_world_created_at

    logger.warning(
        "Failed stabilizing active world snapshot in chat_image after concurrent world switches"
    )
    return "", ""


async def _load_single_active_world_incarnation(db: Any) -> tuple[str, str]:
    """Read `(active_world_id, active_world_created_at)` in a single atomic SQLite SELECT.

    Eliminates any async yield gap between reading `system_config.active_world_id` and reading
    `worlds.created_at`. Falls back to `_resolve_active_world_context(db)` only for non-SQLite
    stubs lacking `fetchone` or minimal test schemas missing `worlds`/`system_config`.
    """
    if db is None:
        return "", ""
    fetchone = getattr(db, "fetchone", None)
    if not callable(fetchone):
        return await _resolve_active_world_context(db)

    try:
        row = await fetchone(
            """
            SELECT
                sc.value_json AS raw_active_world_id,
                w.created_at AS world_created_at
            FROM (SELECT 1) AS _anchor
            LEFT JOIN system_config sc ON sc.key = 'active_world_id'
            LEFT JOIN worlds w ON w.id = COALESCE(
                NULLIF(
                    TRIM(
                        CASE
                            WHEN sc.value_json IS NULL THEN ''
                            WHEN json_valid(sc.value_json) THEN
                                CASE
                                    WHEN json_type(sc.value_json) = 'text'
                                        THEN json_extract(sc.value_json, '$')
                                    ELSE ''
                                END
                            ELSE sc.value_json
                        END
                    ),
                    ''
                ),
                ?
            )
            """,
            (BUILTIN_TIDE_TOWN_WORLD_ID,),
        )
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "no such table" in msg or "no such function" in msg:
            logger.debug("Single-query active world lookup falling back: %s", exc)
            return await _resolve_active_world_context(db)
        logger.warning("Single-query active world lookup failed in chat_image: %s", exc)
        return "", ""
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Unexpected error in single-query active world lookup: err_type=%s",
            type(exc).__name__,
        )
        return "", ""

    if row is None:
        return "", ""

    raw_val = row["raw_active_world_id"]
    active_world_id = BUILTIN_TIDE_TOWN_WORLD_ID
    if isinstance(raw_val, str) and raw_val.strip():
        try:
            parsed = json.loads(raw_val)
        except (TypeError, ValueError):
            parsed = raw_val
        if isinstance(parsed, str) and parsed.strip():
            active_world_id = parsed.strip()

    raw_wca = row["world_created_at"]
    active_world_created_at = str(raw_wca).strip() if raw_wca is not None else ""
    return active_world_id, active_world_created_at


async def _load_pinned_world_incarnation(db: Any, world_id: str) -> tuple[bool, str]:
    """Read ``(exists, created_at)`` for a pinned world row in a single SQLite SELECT.

    Fails closed with ``ERR_STALE_WORLD_INCARNATION`` (409) when the database handle is
    unavailable or raises ``sqlite3.OperationalError``.
    """
    wid = str(world_id or "").strip()
    if not wid:
        return False, ""
    if db is None:
        raise AppError(
            "ERR_STALE_WORLD_INCARNATION",
            "无法确认原世界状态，已取消过期的生图任务",
            status_code=409,
            detail={
                "expected_world_id": wid,
                "reason": "pinned_world_lookup_unavailable",
            },
        )
    sql = "SELECT id, created_at FROM worlds WHERE id = ?"
    try:
        fetchone = getattr(db, "fetchone", None)
        if callable(fetchone):
            row = await fetchone(sql, (wid,))
        elif callable(getattr(db, "execute", None)):
            async with db.execute(sql, (wid,)) as cur:
                row = await cur.fetchone()
        else:
            raise AppError(
                "ERR_STALE_WORLD_INCARNATION",
                "无法确认原世界状态，已取消过期的生图任务",
                status_code=409,
                detail={
                    "expected_world_id": wid,
                    "reason": "pinned_world_lookup_unavailable",
                },
            )
    except AppError:
        raise
    except sqlite3.OperationalError as exc:
        logger.warning(
            "Chat image pinned world incarnation lookup failed (fail-closed) for world_id=%r: %s",
            wid,
            exc,
        )
        raise AppError(
            "ERR_STALE_WORLD_INCARNATION",
            "无法确认原世界状态，已取消过期的生图任务",
            status_code=409,
            detail={
                "expected_world_id": wid,
                "reason": "pinned_world_lookup_failed",
            },
        ) from exc

    if row is None:
        return False, ""
    return True, str(row["created_at"] or "").strip()


async def _load_provenance_maps_for_messages(
    db: Any,
    items: list[tuple[dict[str, Any], bool]],
) -> tuple[dict[str, str], dict[str, str]]:
    """Batch-load `(room_world_map, scene_world_map)` for `(msg_dict, authoritative_db)` pairs."""
    room_ids: set[str] = set()
    scene_ids: set[str] = set()
    for msg, authoritative_db in items:
        meta_src = (
            msg.get("metadata_json")
            if authoritative_db
            else (msg.get("metadata") if msg.get("metadata") is not None else msg.get("metadata_json"))
        )
        if not is_ordinary_shared_phone_message(
            channel=msg.get("channel"),
            room_key=msg.get("room_key"),
            metadata=meta_src,
        ):
            room_ids.update(
                extract_room_ids_from_message(
                    msg,
                    db_room_id=msg.get("room_id"),
                    db_room_key=msg.get("room_key"),
                    authoritative_db=authoritative_db,
                )
            )
        scene_ids.update(
            extract_directed_scene_ids(
                msg,
                db_metadata_json=msg.get("metadata_json") if authoritative_db else None,
                db_room_key=msg.get("room_key"),
                authoritative_db=authoritative_db,
            )
        )
    room_world_map = await load_room_world_map(db, room_ids) if room_ids else {}
    scene_world_map = await load_directed_scene_world_map(db, scene_ids) if scene_ids else {}
    return room_world_map, scene_world_map


def _check_message_with_maps(
    msg: dict[str, Any],
    *,
    active_world_id: str,
    active_world_created_at: str,
    room_world_map: dict[str, str],
    scene_world_map: dict[str, str],
    authoritative_db: bool,
) -> tuple[bool, str]:
    """Run fail-closed world ownership check using preloaded room & directed-scene maps."""
    if not active_world_id:
        return True, ""
    return check_message_world_ownership(
        msg,
        target_world_id=active_world_id,
        target_world_created_at=active_world_created_at,
        room_world_map=room_world_map,
        scene_world_map=scene_world_map,
        db_room_id=msg.get("room_id"),
        db_room_key=msg.get("room_key"),
        db_metadata_json=msg.get("metadata_json") if authoritative_db else None,
        db_channel=msg.get("channel"),
        authoritative_db=authoritative_db,
    )


async def _check_single_message_world_ownership(
    db: Any,
    msg_row: dict[str, Any],
    *,
    active_world_id: str,
    active_world_created_at: str,
    authoritative_db: bool = True,
) -> tuple[bool, str]:
    """Fail-closed world provenance check for a single DB-backed or inline message dict."""
    if not active_world_id:
        return True, ""
    room_world_map, scene_world_map = await _load_provenance_maps_for_messages(
        db, [(msg_row, authoritative_db)]
    )
    return _check_message_with_maps(
        msg_row,
        active_world_id=active_world_id,
        active_world_created_at=active_world_created_at,
        room_world_map=room_world_map,
        scene_world_map=scene_world_map,
        authoritative_db=authoritative_db,
    )


def _extract_optional_int_id(raw_id: Any) -> int | None:
    if raw_id is None or isinstance(raw_id, bool):
        return None
    try:
        return int(raw_id)
    except (TypeError, ValueError):
        return None


async def _resolve_target_provenance_probe(
    db: Any,
    target_msg: dict[str, Any],
) -> tuple[dict[str, Any], bool, bool]:
    """Return ``(probe_row, authoritative_db, target_is_shared_phone)`` for ``target_msg``.

    Prefers the authoritative ``timeline_messages`` row when ``target_msg["id"]`` exists in SQLite
    so callers cannot strip metadata to bypass provenance checks.
    """
    msg_dict = _as_dict(target_msg)
    mid = _extract_optional_int_id(msg_dict.get("id"))
    if mid is not None and callable(getattr(db, "fetchone", None)):
        try:
            row = await db.fetchone(
                """
                SELECT id, channel, room_id, room_key, recalled_at, metadata_json, reply_to_message_id
                FROM timeline_messages
                WHERE id = ?
                """,
                (mid,),
            )
            if row is not None:
                probe = dict(row)
                is_shared = is_ordinary_shared_phone_message(
                    channel=probe.get("channel"),
                    room_key=probe.get("room_key"),
                    metadata=probe.get("metadata_json"),
                )
                return probe, True, is_shared
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                logger.debug(
                    "timeline_messages lookup unavailable for target_msg id=%s: %s",
                    mid,
                    exc,
                )
            else:
                # P1-R14-02: Fail closed on genuine database errors rather than silently
                # downgrading a DB-backed target into an untrusted caller dictionary.
                logger.warning(
                    "Chat image target provenance lookup failed for message_id=%s: %s",
                    mid,
                    exc,
                )
                raise AppError(
                    "ERR_STALE_WORLD_INCARNATION",
                    "无法校验目标消息归属，已安全中止生图",
                    status_code=409,
                    detail={
                        "message_id": mid,
                        "reason": "target_provenance_lookup_failed",
                    },
                ) from exc

    meta_sources: list[Any] = []
    if msg_dict.get("metadata") is not None:
        meta_sources.append(msg_dict.get("metadata"))
    if msg_dict.get("metadata_json") is not None:
        meta_sources.append(msg_dict.get("metadata_json"))
    if not meta_sources:
        meta_sources.append(None)

    is_shared = all(
        is_ordinary_shared_phone_message(
            channel=msg_dict.get("channel"),
            room_key=msg_dict.get("room_key"),
            metadata=meta_src,
        )
        for meta_src in meta_sources
    )
    return msg_dict, False, is_shared


async def _verify_chat_image_world_incarnation(
    db: Any,
    *,
    expected_world_id: str,
    expected_world_created_at: str,
    target_msg: dict[str, Any],
    target_is_shared_phone: bool,
    stage: str,
    message_id: int | None = None,
    verify_target_ownership: bool = True,
) -> tuple[str, str]:
    """Verify target ownership and pinned world incarnation with a synchronous generation barrier.

    Order of checks (P1-R7-04):
    1. Snapshot `gen_before = get_world_switch_generation(db)` synchronously at entry.
    2. Complete ALL async target-row reload and provenance map queries (`timeline_messages`,
       `rooms`, `directed_scenes`) FIRST.
    3. Execute the SINGLE final active-world / incarnation lookup LAST.
    4. Evaluate target provenance ownership synchronously from preloaded maps (zero awaits).
    5. Perform a final pure synchronous check `get_world_switch_generation(db) != gen_before`
       immediately before returning (zero awaits after step 3).

    - For world-scoped / world-tagged targets (``target_is_shared_phone=False``):
      requires the currently active world to match ``(expected_world_id, expected_world_created_at)``
      exactly, requires zero concurrent world switches during this barrier, and re-verifies target
      message provenance. Any mismatch or missing world context raises
      ``ERR_STALE_WORLD_INCARNATION`` (409).
    - For ordinary untagged shared phone DM/group targets (``target_is_shared_phone=True``):
      preserves cross-world switch compatibility (normal selfies keep working if active world
      switches while the pinned world still exists), while enforcing a bounded generation-stable
      seqlock loop over ``_load_pinned_world_incarnation()`` so concurrent switch+delete or
      switch+delete+recreate of the pinned world is deterministically rejected with zero awaits
      after the final stable generation check.
    """
    exp_wid = str(expected_world_id or "").strip()
    exp_wca = str(expected_world_created_at or "").strip()
    msg_id_val = (
        int(message_id)
        if message_id is not None
        else _extract_optional_int_id(_as_dict(target_msg).get("id"))
    )
    if not exp_wid:
        if not target_is_shared_phone:
            logger.warning(
                "Chat image fail-closed at stage=%s: missing expected_world_id for "
                "world-scoped target message_id=%s",
                stage,
                msg_id_val,
            )
            raise AppError(
                "ERR_STALE_WORLD_INCARNATION",
                "无法确认当前活跃世界，已安全中止生图",
                status_code=409,
                detail={
                    "message_id": msg_id_val,
                    "stage": stage,
                },
            )
        return "", ""

    # 1. Synchronous world-switch generation snapshot BEFORE any async DB query.
    gen_before = get_world_switch_generation(db)

    # 2. Complete all async target reload and provenance map queries FIRST.
    probe: dict[str, Any] | None = None
    is_db = False
    probe_is_shared = target_is_shared_phone
    room_world_map: dict[str, str] = {}
    scene_world_map: dict[str, str] = {}
    if verify_target_ownership:
        probe, is_db, probe_is_shared = await _resolve_target_provenance_probe(db, target_msg)
        if not probe_is_shared:
            room_world_map, scene_world_map = await _load_provenance_maps_for_messages(
                db, [(probe, is_db)]
            )

    effective_is_shared = target_is_shared_phone and probe_is_shared

    # 3. Execute the SINGLE final active-world / incarnation verification query LAST.
    if not effective_is_shared:
        current_wid, current_wca = await _load_single_active_world_incarnation(db)
        if not current_wid or current_wid != exp_wid or (exp_wca and current_wca != exp_wca):
            logger.info(
                "Chat image aborted at stage=%s due to stale world incarnation: "
                "message_id=%s expected=(%s, %s) current=(%s, %s)",
                stage,
                msg_id_val,
                exp_wid,
                exp_wca or None,
                current_wid or None,
                current_wca or None,
            )
            raise AppError(
                "ERR_STALE_WORLD_INCARNATION",
                "当前活跃世界已切换或重建，已取消过期的生图任务",
                status_code=409,
                detail={
                    "message_id": msg_id_val,
                    "stage": stage,
                    "expected_world_id": exp_wid,
                    "expected_world_created_at": exp_wca or None,
                    "current_world_id": current_wid or None,
                    "current_world_created_at": current_wca or None,
                },
            )
        effective_wca = exp_wca or current_wca
    else:
        stable_pinned_wca = ""
        pinned_stable = False
        for _attempt in range(4):
            pinned_gen_before = get_world_switch_generation(db)
            pinned_exists, pinned_wca = await _load_pinned_world_incarnation(db, exp_wid)
            if not pinned_exists or (exp_wca and pinned_wca != exp_wca):
                logger.info(
                    "Chat image aborted at stage=%s because pinned world incarnation disappeared/recreated: "
                    "message_id=%s expected=(%s, %s) exists=%s pinned_created_at=%s",
                    stage,
                    msg_id_val,
                    exp_wid,
                    exp_wca or None,
                    pinned_exists,
                    pinned_wca or None,
                )
                raise AppError(
                    "ERR_STALE_WORLD_INCARNATION",
                    "原世界已删除或重建，已取消过期的生图任务",
                    status_code=409,
                    detail={
                        "message_id": msg_id_val,
                        "stage": stage,
                        "expected_world_id": exp_wid,
                        "expected_world_created_at": exp_wca or None,
                        "current_world_created_at": pinned_wca or None,
                        "reason": (
                            "world_deleted" if not pinned_exists else "world_incarnation_mismatch"
                        ),
                    },
                )
            if get_world_switch_generation(db) == pinned_gen_before:
                stable_pinned_wca = pinned_wca
                pinned_stable = True
                break
        if not pinned_stable:
            logger.info(
                "Chat image aborted at stage=%s because pinned world generation remained unstable "
                "across seqlock retries: message_id=%s expected=(%s, %s)",
                stage,
                msg_id_val,
                exp_wid,
                exp_wca or None,
            )
            raise AppError(
                "ERR_STALE_WORLD_INCARNATION",
                "世界状态正在并发变更，已取消过期的生图任务",
                status_code=409,
                detail={
                    "message_id": msg_id_val,
                    "stage": stage,
                    "expected_world_id": exp_wid,
                    "expected_world_created_at": exp_wca or None,
                    "reason": "pinned_world_generation_unstable",
                },
            )
        effective_wca = exp_wca or stable_pinned_wca

    # 4. Pure synchronous provenance ownership evaluation (ZERO awaits after step 3).
    if verify_target_ownership and probe is not None and not probe_is_shared:
        target_ok, target_reason = _check_message_with_maps(
            probe,
            active_world_id=exp_wid,
            active_world_created_at=effective_wca,
            room_world_map=room_world_map,
            scene_world_map=scene_world_map,
            authoritative_db=is_db,
        )
        if not target_ok:
            logger.info(
                "Chat image aborted at stage=%s due to target provenance mismatch: "
                "message_id=%s expected=(%s, %s) reason=%s",
                stage,
                msg_id_val,
                exp_wid,
                effective_wca or None,
                target_reason,
            )
            raise AppError(
                "ERR_STALE_WORLD_INCARNATION",
                "目标消息不再属于当前世界，已取消过期的生图任务",
                status_code=409,
                detail={
                    "message_id": msg_id_val,
                    "stage": stage,
                    "expected_world_id": exp_wid,
                    "expected_world_created_at": effective_wca or None,
                    "reason": target_reason,
                },
            )

    # 5. Pure synchronous final generation barrier immediately before return (ZERO awaits).
    if not effective_is_shared and get_world_switch_generation(db) != gen_before:
        logger.info(
            "Chat image aborted at stage=%s due to concurrent world switch generation bump: "
            "message_id=%s expected=(%s, %s) gen_before=%d gen_after=%d",
            stage,
            msg_id_val,
            exp_wid,
            effective_wca or None,
            gen_before,
            get_world_switch_generation(db),
        )
        raise AppError(
            "ERR_STALE_WORLD_INCARNATION",
            "当前活跃世界已切换或重建，已取消过期的生图任务",
            status_code=409,
            detail={
                "message_id": msg_id_val,
                "stage": stage,
                "expected_world_id": exp_wid,
                "expected_world_created_at": effective_wca or None,
            },
        )

    return exp_wid, effective_wca


def _make_chat_image_dispatch_guard(
    db: Any,
    *,
    expected_gen: int,
    expected_world_id: str,
    expected_world_created_at: str,
    target_msg: dict[str, Any],
    target_is_shared_phone: bool,
    stage: str,
    message_id: int | None = None,
) -> Callable[[], Any]:
    """Build an async pre-dispatch guard for real LLM HTTP / ImageGen provider calls.

    - For world-scoped targets (``target_is_shared_phone=False``): runs a pure synchronous
      generation fast-check, re-verifies DB incarnation & target ownership via
      ``_verify_chat_image_world_incarnation(..., verify_target_ownership=True)``, and ends
      with a pure synchronous generation barrier (ZERO awaits after).
    - For ordinary shared phone targets (``target_is_shared_phone=True``): only verifies the
      pinned world incarnation was not deleted/recreated (preserving cross-world switch exemption).
    """
    exp_wid = str(expected_world_id or "").strip()
    exp_wca = str(expected_world_created_at or "").strip()
    msg_id_val = (
        int(message_id)
        if message_id is not None
        else _extract_optional_int_id(_as_dict(target_msg).get("id"))
    )

    def _assert_gen_unchanged(phase: str) -> None:
        cur_gen = get_world_switch_generation(db)
        if cur_gen != expected_gen:
            logger.info(
                "Chat image dispatch aborted at stage=%s (%s) due to world switch generation bump: "
                "message_id=%s expected=(%s, %s) gen_before=%d gen_after=%d",
                stage,
                phase,
                msg_id_val,
                exp_wid or None,
                exp_wca or None,
                expected_gen,
                cur_gen,
            )
            raise AppError(
                "ERR_STALE_WORLD_INCARNATION",
                "当前活跃世界已切换或重建，已取消过期的生图任务",
                status_code=409,
                detail={
                    "message_id": msg_id_val,
                    "stage": stage,
                    "expected_world_id": exp_wid or None,
                    "expected_world_created_at": exp_wca or None,
                },
            )

    async def _guard() -> None:
        if not target_is_shared_phone:
            _assert_gen_unchanged("pre_verify")
            await _verify_chat_image_world_incarnation(
                db,
                expected_world_id=exp_wid,
                expected_world_created_at=exp_wca,
                target_msg=target_msg,
                target_is_shared_phone=False,
                stage=stage,
                message_id=msg_id_val,
                verify_target_ownership=True,
            )
            _assert_gen_unchanged("post_verify")
        elif exp_wid:
            await _verify_chat_image_world_incarnation(
                db,
                expected_world_id=exp_wid,
                expected_world_created_at=exp_wca,
                target_msg=target_msg,
                target_is_shared_phone=True,
                stage=stage,
                message_id=msg_id_val,
                verify_target_ownership=False,
            )

    return _guard


async def _filter_recent_messages_for_active_world(
    db: Any,
    messages: list[dict[str, Any]] | None,
    *,
    active_world_id: str,
    active_world_created_at: str,
    character_id: str = "",
    context_label: str = "compose_image_prompt",
) -> list[dict[str, Any]]:
    """Defense-in-depth world provenance filter on caller-provided `recent_messages`."""
    if not messages:
        return []
    raw_items = [_as_dict(m) for m in messages if m is not None]
    if not raw_items or not active_world_id:
        return raw_items

    unique_ids = sorted(
        {mid for item in raw_items if (mid := _extract_optional_int_id(item.get("id"))) is not None}
    )
    db_rows_by_id: dict[int, dict[str, Any]] = {}
    if unique_ids and callable(getattr(db, "fetchall", None)):
        placeholders = ",".join("?" for _ in unique_ids)
        try:
            db_rows = await db.fetchall(
                f"""
                SELECT id, channel, room_id, room_key, recalled_at, metadata_json
                FROM timeline_messages
                WHERE id IN ({placeholders})
                """,
                tuple(unique_ids),
            )
            db_rows_by_id = {int(r["id"]): dict(r) for r in db_rows}
        except sqlite3.OperationalError as exc:
            logger.debug(
                "timeline_messages unavailable during %s world provenance check: %s",
                context_label,
                exc,
            )

    probe_pairs: list[tuple[dict[str, Any], bool]] = []
    for item in raw_items:
        mid = _extract_optional_int_id(item.get("id"))
        db_row = db_rows_by_id.get(mid) if mid is not None else None
        probe_pairs.append((db_row, True) if db_row is not None else (item, False))

    room_world_map, scene_world_map = await _load_provenance_maps_for_messages(db, probe_pairs)

    kept: list[dict[str, Any]] = []
    for item, (probe, is_db) in zip(raw_items, probe_pairs):
        if is_db and probe.get("recalled_at") is not None:
            logger.info(
                "Chat image %s dropped recalled message id=%r for character_id=%s",
                context_label,
                probe.get("id"),
                character_id or "<unspecified>",
            )
            continue
        ok, reason = _check_message_with_maps(
            probe,
            active_world_id=active_world_id,
            active_world_created_at=active_world_created_at,
            room_world_map=room_world_map,
            scene_world_map=scene_world_map,
            authoritative_db=is_db,
        )
        if not ok:
            logger.info(
                "Chat image %s dropped cross-world/orphan message id=%r seq=%r "
                "character_id=%s active_world_id=%s (%s)",
                context_label,
                item.get("id"),
                item.get("seq"),
                character_id or "<unspecified>",
                active_world_id,
                reason,
            )
            continue
        kept.append(item)
    return kept


async def _sanitize_reply_to_for_image_prompt(
    db: Any,
    reply_to: dict[str, Any] | None,
    *,
    active_world_id: str,
    active_world_created_at: str,
    room_key: str | None = None,
    character_id: str | None = None,
    context_label: str = "chat_image",
) -> dict[str, Any] | None:
    """Validate quoted `reply_to` against recall, room/visibility, and active world ownership.

    Strips cross-world, orphan, recalled, missing, or non-visible quotes with INFO logging so
    foreign-world context never reaches the image prompt LLM.
    """
    if not isinstance(reply_to, dict) or reply_to.get("recalled"):
        return None

    raw_qid = reply_to.get("id")
    quoted_id: int | None = None
    if raw_qid is not None and not isinstance(raw_qid, bool):
        try:
            quoted_id = int(raw_qid)
        except (TypeError, ValueError):
            logger.info(
                "Chat image %s stripped reply_to with invalid id=%r (room_key=%r)",
                context_label,
                raw_qid,
                room_key,
            )
            return None

    if quoted_id is not None and callable(getattr(db, "fetchone", None)):
        try:
            qrow = await db.fetchone(
                """
                SELECT id, seq, channel, room_id, room_key, visible_char_ids_json,
                       recalled_at, metadata_json
                FROM timeline_messages
                WHERE id = ?
                """,
                (quoted_id,),
            )
        except sqlite3.OperationalError as exc:
            logger.debug(
                "timeline_messages unavailable while validating reply_to id=%s (%s): %s",
                quoted_id,
                context_label,
                exc,
            )
            return None
        if qrow is None:
            logger.info(
                "Chat image %s stripped missing/deleted reply_to id=%s "
                "(room_key=%r active_world_id=%s)",
                context_label,
                quoted_id,
                room_key,
                active_world_id,
            )
            return None
        if qrow["recalled_at"] is not None:
            logger.info(
                "Chat image %s stripped recalled reply_to id=%s (room_key=%r)",
                context_label,
                quoted_id,
                room_key,
            )
            return None
        q_room_key = str(qrow["room_key"] or "").strip()
        if room_key and q_room_key and q_room_key != str(room_key).strip():
            logger.info(
                "Chat image %s stripped cross-room reply_to id=%s "
                "(target_room_key=%r quote_room_key=%r)",
                context_label,
                quoted_id,
                room_key,
                q_room_key,
            )
            return None
        if character_id:
            try:
                parsed_vis = json.loads(qrow["visible_char_ids_json"] or "[]")
            except (TypeError, ValueError):
                parsed_vis = []
            if not isinstance(parsed_vis, list) or character_id not in {
                str(v) for v in parsed_vis if v
            }:
                logger.info(
                    "Chat image %s stripped non-visible reply_to id=%s for character_id=%s",
                    context_label,
                    quoted_id,
                    character_id,
                )
                return None
        if active_world_id:
            ok, reason = await _check_single_message_world_ownership(
                db,
                dict(qrow),
                active_world_id=active_world_id,
                active_world_created_at=active_world_created_at,
                authoritative_db=True,
            )
            if not ok:
                logger.info(
                    "Chat image %s stripped cross-world/orphan reply_to id=%s "
                    "(room_key=%r active_world_id=%s reason=%s)",
                    context_label,
                    quoted_id,
                    room_key,
                    active_world_id,
                    reason,
                )
                return None
        return dict(reply_to)

    if active_world_id:
        ok, reason = await _check_single_message_world_ownership(
            db,
            reply_to,
            active_world_id=active_world_id,
            active_world_created_at=active_world_created_at,
            authoritative_db=False,
        )
        if not ok:
            logger.info(
                "Chat image %s stripped cross-world/orphan inline reply_to "
                "(active_world_id=%s reason=%s)",
                context_label,
                active_world_id,
                reason,
            )
            return None
    return dict(reply_to)


async def _load_room_info(
    db: Database,
    room_id: str | None,
    char_id: str,
    *,
    active_world_id: str | None = None,
) -> dict[str, Any] | None:
    target_world = str(active_world_id or "").strip()

    async def _fetch_room(rid: str) -> dict[str, Any] | None:
        row = await db.fetchone(
            """
            SELECT r.id AS room_id,
                   r.name AS room_name,
                   r.description AS room_description,
                   r.bg_prompt AS room_bg_prompt,
                   tp.id AS place_id,
                   tp.name AS place_name,
                   tp.description AS place_description,
                   tp.world_id AS world_id,
                   w.created_at AS world_created_at
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            LEFT JOIN worlds w ON w.id = tp.world_id
            WHERE r.id = ?
            """,
            (rid,),
        )
        return dict(row) if row is not None else None

    explicit_room_id = (room_id or "").strip()
    if explicit_room_id:
        explicit_info = await _fetch_room(explicit_room_id)
        if explicit_info is not None:
            room_wid = str(explicit_info.get("world_id") or "").strip()
            if not target_world or not room_wid or room_wid == target_world:
                return explicit_info
            logger.info(
                "Chat image _load_room_info ignored cross-world incidental room_id=%s "
                "(room_world_id=%s active_world_id=%s char=%s); falling back to current room",
                explicit_room_id,
                room_wid,
                target_world,
                char_id,
            )

    if char_id:
        state_row = await db.fetchone(
            "SELECT room_id FROM character_states WHERE character_id = ?",
            (char_id,),
        )
        if state_row is not None and state_row["room_id"]:
            fallback_rid = str(state_row["room_id"]).strip()
            if fallback_rid and fallback_rid != explicit_room_id:
                fallback_info = await _fetch_room(fallback_rid)
                if fallback_info is not None:
                    fb_wid = str(fallback_info.get("world_id") or "").strip()
                    if not target_world or not fb_wid or fb_wid == target_world:
                        return fallback_info
                    logger.info(
                        "Chat image _load_room_info skipped cross-world state room_id=%s "
                        "(room_world_id=%s active_world_id=%s char=%s)",
                        fallback_rid,
                        fb_wid,
                        target_world,
                        char_id,
                    )

    return None


async def _load_recent_visible_messages(
    db: Database,
    *,
    room_key: str,
    character_id: str,
    upto_seq: int | None,
    limit: int = 6,
    active_world_id: str | None = None,
    active_world_created_at: str | None = None,
) -> list[dict[str, Any]]:
    target_limit = max(1, int(limit))
    resolved_world_id = str(active_world_id or "").strip()
    if not resolved_world_id:
        resolved_world_id, resolved_world_created_at = await _resolve_active_world_context(db)
    elif active_world_created_at is None:
        resolved_world_created_at = await load_world_created_at(db, resolved_world_id)
    else:
        resolved_world_created_at = str(active_world_created_at).strip()

    base_conditions = ["tm.room_key = ?", "tm.recalled_at IS NULL"]
    base_params: list[Any] = [room_key]
    if upto_seq is not None and int(upto_seq) > 0:
        base_conditions.append("tm.seq <= ?")
        base_params.append(int(upto_seq))
    if character_id:
        base_conditions.append(
            "EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)"
        )
        base_params.append(character_id)

    page_size = max(target_limit * 4, 24)
    cursor_before_seq: int | None = None
    kept_desc: list[dict[str, Any]] = []
    dropped_count = 0

    while len(kept_desc) < target_limit:
        conditions = list(base_conditions)
        params = list(base_params)
        if cursor_before_seq is not None:
            conditions.append("tm.seq < ?")
            params.append(cursor_before_seq)
        params.append(page_size)

        rows = await db.fetchall(
            f"""
            SELECT tm.id, tm.seq, tm.channel, tm.room_id, tm.room_key,
                   tm.sender_type, tm.sender_id, tm.content,
                   tm.reply_to_message_id, tm.metadata_json, tm.created_at,
                   c.name AS sender_name
            FROM timeline_messages tm
            LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
            WHERE {" AND ".join(conditions)}
            ORDER BY tm.seq DESC
            LIMIT ?
            """,
            params,
        )
        if not rows:
            break

        page_dicts = [dict(r) for r in rows]
        if resolved_world_id:
            room_world_map, scene_world_map = await _load_provenance_maps_for_messages(
                db, [(item, True) for item in page_dicts]
            )
            for item in page_dicts:
                ok, reason = _check_message_with_maps(
                    item,
                    active_world_id=resolved_world_id,
                    active_world_created_at=resolved_world_created_at,
                    room_world_map=room_world_map,
                    scene_world_map=scene_world_map,
                    authoritative_db=True,
                )
                if not ok:
                    dropped_count += 1
                    logger.info(
                        "Chat image _load_recent_visible_messages dropped cross-world/orphan message "
                        "id=%r seq=%r room_key=%r character_id=%s active_world_id=%s (%s)",
                        item.get("id"),
                        item.get("seq"),
                        item.get("room_key"),
                        character_id or "<unspecified>",
                        resolved_world_id,
                        reason,
                    )
                    continue
                kept_desc.append(item)
                if len(kept_desc) >= target_limit:
                    break
        else:
            kept_desc.extend(page_dicts[: target_limit - len(kept_desc)])
            break

        if len(rows) < page_size:
            break
        oldest_seq = int(rows[-1]["seq"])
        if cursor_before_seq is not None and oldest_seq >= cursor_before_seq:
            break
        cursor_before_seq = oldest_seq

    if dropped_count > 0:
        logger.info(
            "Chat image _load_recent_visible_messages excluded %d cross-world/orphan message(s) "
            "for room_key=%r character_id=%s active_world_id=%s (kept=%d/%d)",
            dropped_count,
            room_key,
            character_id or "<unspecified>",
            resolved_world_id,
            len(kept_desc),
            target_limit,
        )

    # Validate any reply_to_message_id carried on kept rows against active world provenance
    if kept_desc and resolved_world_id:
        quoted_ids = sorted(
            {
                rt_id
                for item in kept_desc
                if (rt_id := _extract_optional_int_id(item.get("reply_to_message_id"))) is not None
            }
        )
        if quoted_ids:
            q_placeholders = ",".join("?" for _ in quoted_ids)
            q_rows = await db.fetchall(
                f"""
                SELECT id, channel, room_id, room_key, recalled_at, metadata_json
                FROM timeline_messages
                WHERE id IN ({q_placeholders})
                """,
                tuple(quoted_ids),
            )
            q_by_id = {int(r["id"]): dict(r) for r in q_rows}
            q_room_map, q_scene_map = await _load_provenance_maps_for_messages(
                db, [(qd, True) for qd in q_by_id.values()]
            )

            for item in kept_desc:
                rt_id = _extract_optional_int_id(item.get("reply_to_message_id"))
                if rt_id is None:
                    continue
                qd = q_by_id.get(rt_id)
                if qd is None or qd.get("recalled_at") is not None:
                    logger.info(
                        "Chat image _load_recent_visible_messages scrubbed missing/recalled "
                        "reply_to_message_id=%s on message id=%r",
                        rt_id,
                        item.get("id"),
                    )
                    item["reply_to_message_id"] = None
                    continue
                q_ok, q_reason = _check_message_with_maps(
                    qd,
                    active_world_id=resolved_world_id,
                    active_world_created_at=resolved_world_created_at,
                    room_world_map=q_room_map,
                    scene_world_map=q_scene_map,
                    authoritative_db=True,
                )
                if not q_ok:
                    logger.info(
                        "Chat image _load_recent_visible_messages scrubbed cross-world/orphan "
                        "reply_to_message_id=%s on message id=%r active_world_id=%s (%s)",
                        rt_id,
                        item.get("id"),
                        resolved_world_id,
                        q_reason,
                    )
                    item["reply_to_message_id"] = None

    return list(reversed(kept_desc))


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


def _load_wardrobe_tryon_image(
    settings: Any,
    asset_id: str,
    *,
    char_id: Any = None,
) -> tuple[bytes, str] | None:
    """Safely load a wardrobe try-on asset (``wa_*``) from ``wardrobe-assets`` on disk."""
    clean_aid = str(asset_id or "").strip()
    if not clean_aid:
        return None
    if not _SAFE_WARDROBE_ASSET_ID_RE.fullmatch(clean_aid):
        logger.warning(
            "Ignored invalid wardrobe try-on image_asset_id=%r for char=%s",
            clean_aid,
            char_id,
        )
        return None
    if settings is None:
        logger.warning(
            "Unable to load wardrobe try-on asset %s for char=%s: settings unavailable",
            clean_aid,
            char_id,
        )
        return None

    candidate_path: Path | None = None
    if getattr(settings, "wardrobe_assets_dir", None) is not None:
        try:
            resolved = wardrobe_store.resolve_wardrobe_asset(settings, clean_aid)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed resolving wardrobe try-on asset %s for char=%s: %s",
                clean_aid,
                char_id,
                exc,
            )
            resolved = None
        if resolved is not None:
            candidate_path = resolved[0]
    else:
        data_dir = getattr(settings, "data_dir", None)
        if data_dir is not None:
            root = (Path(data_dir) / "wardrobe-assets").resolve()
            if root.is_dir():
                for ext in _CHAR_ASSET_EXTS:
                    cand = (root / f"{clean_aid}.{ext}").resolve()
                    if cand.parent == root and cand.is_file() and not cand.is_symlink():
                        candidate_path = cand
                        break

    if candidate_path is None or not candidate_path.is_file() or candidate_path.is_symlink():
        logger.warning(
            "Wardrobe try-on asset file not found on disk: asset_id=%s char=%s",
            clean_aid,
            char_id,
        )
        return None

    try:
        raw = candidate_path.read_bytes()
    except OSError as exc:
        logger.warning(
            "Failed reading wardrobe try-on asset %s for char=%s: %s",
            clean_aid,
            char_id,
            exc,
        )
        return None

    detected = detect_image_magic(raw)
    if detected is None:
        logger.warning(
            "Invalid image magic in wardrobe try-on asset %s for char=%s",
            candidate_path.name,
            char_id,
        )
        return None

    mime, _det_ext = detected
    return raw, mime


@dataclass(slots=True)
class _PrimaryReferencePlan:
    """Resolved primary character reference image(s), typed ReferenceImageSpec list, and Case B negative prompt."""

    reference_images: list[tuple[bytes, str]] = field(default_factory=list)
    reference_specs: list[ReferenceImageSpec] = field(default_factory=list)
    used_tryon: bool = False
    negative_prompt: str = ""
    excluded_default_outfit_tags: list[str] = field(default_factory=list)


def _resolve_nai_char_ref_defaults(raw_cfg: dict[str, Any]) -> tuple[float, float]:
    """Read configured NAI ``char_reference_strength`` and ``char_reference_fidelity`` safely."""
    nai_cfg = raw_cfg.get("nai_native") if isinstance(raw_cfg.get("nai_native"), dict) else {}

    raw_strength = nai_cfg.get("char_reference_strength", NAI_CHAR_REF_DEFAULT_STRENGTH)
    if isinstance(raw_strength, bool):
        cfg_strength = NAI_CHAR_REF_DEFAULT_STRENGTH
    else:
        try:
            cfg_strength = float(raw_strength)
            if not math.isfinite(cfg_strength):
                cfg_strength = NAI_CHAR_REF_DEFAULT_STRENGTH
        except (TypeError, ValueError):
            cfg_strength = NAI_CHAR_REF_DEFAULT_STRENGTH

    raw_fidelity = nai_cfg.get("char_reference_fidelity", NAI_CHAR_REF_DEFAULT_FIDELITY)
    if isinstance(raw_fidelity, bool):
        cfg_fidelity = NAI_CHAR_REF_DEFAULT_FIDELITY
    else:
        try:
            cfg_fidelity = float(raw_fidelity)
            if not math.isfinite(cfg_fidelity):
                cfg_fidelity = NAI_CHAR_REF_DEFAULT_FIDELITY
        except (TypeError, ValueError):
            cfg_fidelity = NAI_CHAR_REF_DEFAULT_FIDELITY

    return cfg_strength, cfg_fidelity


def _build_primary_reference_plan(
    *,
    settings: Any,
    primary_char: dict[str, Any],
    primary_outfit: dict[str, Any] | None,
    raw_cfg: dict[str, Any],
    effective_mode: str,
    framing_mode: str,
    backend_type: str = "nai_native",
) -> _PrimaryReferencePlan:
    """Resolve Case A (try-on single-image replacement) vs Case B (default portrait + outfit-change guard).

    - Case A: ``image_style == "character_tryon"`` and ``category != "accessory"`` and asset exists on disk ->
      uses try-on full-body reference directly with ``role="character_mainoutfit"``, ``source_tag="outfit_tryon"``,
      ``strength = 0.60`` in ``two_person`` or clamped ``[0.75, 0.90]`` in solo/selfie/pov_hands, and NO
      default-clothing negative prompt exclusion.
    - Case B: falls back to character's default portrait (``role="character"``, ``source_tag="character_default"``);
      when wearing an explicit non-default outfit, softens V4.5 ``fidelity = min(cfg_fidelity, 0.60)``, softens
      solo ``strength = min(cfg_strength, 0.82)``, and appends non-overlapping default-outfit exclusion tags to
      ``negative_prompt`` (using ``moss_image.negative_prompt`` capped at 800 chars for ``moss_image`` without
      mixing in NAI ``DEFAULT_NEGATIVE_PROMPT``).
    """
    is_two_person = effective_mode == "scene" and framing_mode == "two_person"
    cfg_strength, cfg_fidelity = _resolve_nai_char_ref_defaults(raw_cfg)
    char_id = primary_char.get("id")

    outfit_asset_id = str((primary_outfit or {}).get("image_asset_id") or "").strip()
    outfit_style = str((primary_outfit or {}).get("image_style") or "").strip()
    outfit_category = str((primary_outfit or {}).get("category") or "").strip().lower()

    # Case A: Full-body try-on reference image replaces default character portrait
    if outfit_style == "character_tryon" and outfit_category != "accessory" and outfit_asset_id:
        tryon_loaded = _load_wardrobe_tryon_image(settings, outfit_asset_id, char_id=char_id)
        if tryon_loaded is not None:
            tryon_bytes, tryon_mime = tryon_loaded
            if is_two_person:
                tryon_strength = TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE
            else:
                tryon_strength = round(
                    min(
                        max(cfg_strength, TRYON_SINGLE_CHAR_REF_STRENGTH_MIN),
                        TRYON_SINGLE_CHAR_REF_STRENGTH_MAX,
                    ),
                    3,
                )
            spec = ReferenceImageSpec(
                image_bytes=tryon_bytes,
                role="character_mainoutfit",
                strength=tryon_strength,
                fidelity=None,
                source_tag="outfit_tryon",
                mime=tryon_mime,
            )
            logger.info(
                "Using wardrobe try-on reference image for chat image (char=%s asset_id=%s mode=%s "
                "framing=%s role=character_mainoutfit strength=%s)",
                char_id,
                outfit_asset_id,
                effective_mode,
                framing_mode,
                tryon_strength,
            )
            return _PrimaryReferencePlan(
                reference_images=[(tryon_bytes, tryon_mime)],
                reference_specs=[spec],
                used_tryon=True,
                negative_prompt="",
                excluded_default_outfit_tags=[],
            )
        logger.warning(
            "Wardrobe try-on asset %s unavailable on disk for char=%s; falling back to Case B default portrait",
            outfit_asset_id,
            char_id,
        )

    # Case B: Fallback to character default portrait + outfit-change-friendly params & default-outfit UC
    default_refs = _load_character_reference_images(settings, primary_char)
    has_explicit_outfit = _has_explicit_non_default_outfit(primary_outfit)
    specs: list[ReferenceImageSpec] = []
    for raw_bytes, mime in default_refs:
        if has_explicit_outfit:
            spec_strength: float | None = (
                TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE
                if is_two_person
                else round(min(cfg_strength, NON_TRYON_OUTFIT_SINGLE_STRENGTH_MAX), 3)
            )
            spec_fidelity: float | None = round(min(cfg_fidelity, NON_TRYON_OUTFIT_V45_FIDELITY), 3)
        else:
            spec_strength = TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE if is_two_person else None
            spec_fidelity = None
        specs.append(
            ReferenceImageSpec(
                image_bytes=raw_bytes,
                role="character",
                strength=spec_strength,
                fidelity=spec_fidelity,
                source_tag="character_default",
                mime=mime,
            )
        )

    excluded_tags: list[str] = []
    merged_negative = ""
    if has_explicit_outfit:
        excluded_tags = _extract_default_outfit_negative_tags(primary_char, primary_outfit)
        if excluded_tags:
            if backend_type == "moss_image":
                moss_cfg = raw_cfg.get("moss_image") if isinstance(raw_cfg.get("moss_image"), dict) else {}
                raw_moss_neg = moss_cfg.get("negative_prompt")
                base_neg = raw_moss_neg.strip() if isinstance(raw_moss_neg, str) else ""
                if len(base_neg) > MOSS_MAX_NEGATIVE_CHARS:
                    logger.warning(
                        "Truncating oversized moss_image.negative_prompt (%d -> <=%d chars) "
                        "before Case B outfit exclusion (char=%s)",
                        len(base_neg),
                        MOSS_MAX_NEGATIVE_CHARS,
                        char_id,
                    )
                    prefix = base_neg[:MOSS_MAX_NEGATIVE_CHARS]
                    last_comma = max(prefix.rfind(","), prefix.rfind("，"))
                    base_neg = (prefix[:last_comma] if last_comma > 0 else prefix).rstrip(" ,，").strip()
                merged_negative = _append_negative_prompt_tags(
                    base_neg,
                    excluded_tags,
                    max_chars=MOSS_MAX_NEGATIVE_CHARS,
                )
            elif backend_type in ("sta1n", "nai_native"):
                raw_base_neg = raw_cfg.get("negative_prompt")
                base_neg = raw_base_neg if isinstance(raw_base_neg, str) else DEFAULT_NEGATIVE_PROMPT
                merged_negative = _append_negative_prompt_tags(base_neg, excluded_tags)
            else:
                logger.debug(
                    "Skipping Case B default-outfit negative_prompt merge for backend=%s "
                    "(char=%s excluded_tags=%s)",
                    backend_type,
                    char_id,
                    excluded_tags,
                )
            logger.info(
                "Case B outfit-change fallback active (char=%s backend=%s mode=%s framing=%s "
                "has_default_ref=%s excluded_default_outfit_tags=%s)",
                char_id,
                backend_type,
                effective_mode,
                framing_mode,
                bool(default_refs),
                excluded_tags,
            )
        elif default_refs:
            logger.info(
                "Case B outfit-change fallback active (char=%s backend=%s mode=%s framing=%s "
                "strength=%s fidelity=%s)",
                char_id,
                backend_type,
                effective_mode,
                framing_mode,
                specs[0].strength if specs else None,
                specs[0].fidelity if specs else None,
            )

    return _PrimaryReferencePlan(
        reference_images=default_refs,
        reference_specs=specs,
        used_tryon=False,
        negative_prompt=merged_negative,
        excluded_default_outfit_tags=excluded_tags,
    )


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
    4. Active backend supports multi-reference character consistency:
       - ``nai_native`` with ``enable_char_reference=True``, ``enable_user_char_reference=True``,
         and a 4.5+/5 model supporting ``director_reference_*``; OR
       - ``moss_image`` with ``enable_char_reference=True`` and ``enable_user_char_reference=True``.
    5. ``user_persona.ref_image_asset_id`` is non-empty and loads valid image bytes.

    Preserves strict order ``[primary_char_ref, user_ref]`` (or ``[user_ref]`` if primary has none),
    bounded by ``MAX_DIRECTOR_REFERENCE_IMAGES`` / ``MOSS_MAX_REFERENCES``, and logs every
    skipped/gated branch clearly.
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

    if backend_type == "moss_image":
        moss_cfg = raw_cfg.get("moss_image") if isinstance(raw_cfg.get("moss_image"), dict) else {}
        enable_char_ref = bool(moss_cfg.get("enable_char_reference", True))
        enable_user_char_ref = bool(moss_cfg.get("enable_user_char_reference", False))

        if not enable_char_ref:
            logger.info(
                "Skipping protagonist pixel reference image (message_id=%s asset_id=%s): "
                "moss_image.enable_char_reference=False; relying on appearance_tags/persona only "
                "(has_appearance_tags=%s)",
                message_id,
                user_asset_id,
                has_appearance_tags,
            )
            return refs, False

        if not enable_user_char_ref:
            logger.info(
                "Skipping protagonist pixel reference image (message_id=%s asset_id=%s): "
                "moss_image.enable_user_char_reference=False; injected appearance_tags/persona text only "
                "(has_appearance_tags=%s)",
                message_id,
                user_asset_id,
                has_appearance_tags,
            )
            return refs, False

        if len(refs) >= MOSS_MAX_REFERENCES:
            logger.warning(
                "Skipping protagonist pixel reference image (message_id=%s asset_id=%s): "
                "reference_images already reached MOSS_MAX_REFERENCES=%d",
                message_id,
                user_asset_id,
                MOSS_MAX_REFERENCES,
            )
            return refs, False

        user_ref = _load_user_reference_image(settings, user_persona)
        if user_ref is None:
            return refs, False

        refs.append(user_ref)
        logger.info(
            "Appended protagonist pixel reference image to MOSS edit reference_images "
            "(message_id=%s asset_id=%s total_refs=%d primary_has_ref=%s)",
            message_id,
            user_asset_id,
            len(refs),
            len(primary_ref_images) > 0,
        )
        return refs, True

    if backend_type != "nai_native":
        logger.info(
            "Skipping protagonist pixel reference image (message_id=%s asset_id=%s): "
            "active_backend=%s does not support reference images; relying on appearance_tags/persona only "
            "(has_appearance_tags=%s)",
            message_id,
            user_asset_id,
            backend_type,
            has_appearance_tags,
        )
        return refs, False

    nai_cfg = raw_cfg.get("nai_native") if isinstance(raw_cfg.get("nai_native"), dict) else {}
    enable_char_ref = bool(nai_cfg.get("enable_char_reference", True))
    enable_user_char_ref = bool(nai_cfg.get("enable_user_char_reference", False))
    effective_nai_model = _resolve_effective_nai_model(raw_cfg)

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


def _is_user_reference_allowed_in_config(raw_cfg: dict[str, Any], backend_type: str) -> tuple[bool, str]:
    """Return ``(allowed, reason)`` for whether ``raw_cfg`` currently permits protagonist pixel reference."""
    if backend_type == "moss_image":
        moss_cfg = raw_cfg.get("moss_image") if isinstance(raw_cfg.get("moss_image"), dict) else {}
        if not bool(moss_cfg.get("enable_char_reference", True)):
            return False, "moss_image.enable_char_reference=False"
        if not bool(moss_cfg.get("enable_user_char_reference", False)):
            return False, "moss_image.enable_user_char_reference=False"
        return True, "ok"

    if backend_type == "nai_native":
        nai_cfg = raw_cfg.get("nai_native") if isinstance(raw_cfg.get("nai_native"), dict) else {}
        if not bool(nai_cfg.get("enable_char_reference", True)):
            return False, "nai_native.enable_char_reference=False"
        if not bool(nai_cfg.get("enable_user_char_reference", False)):
            return False, "nai_native.enable_user_char_reference=False"
        effective_model = _resolve_effective_nai_model(raw_cfg)
        if not supports_nai_char_reference(effective_model):
            return False, f"nai_native.model={effective_model} unsupported"
        return True, "ok"

    return False, f"backend={backend_type} unsupported"


def _build_image_gen_request(
    *,
    prompt: str,
    kind: str,
    reference_images: list[tuple[bytes, str]],
    reference_specs: list[ReferenceImageSpec] | None = None,
    negative_prompt: str = "",
    backend_override: str | None = None,
    framing_mode: str | None = None,
    char_captions: list[dict[str, Any]] | None = None,
    char_reference_strength_override: float | None = None,
    includes_protagonist: bool = False,
    user_reference_included: bool = False,
) -> ImageGenRequest:
    """Construct ``ImageGenRequest`` with optional scene framing, pinned ``backend_override``,
    typed ``reference_specs``, customized ``negative_prompt``, NAI ``char_captions``, and strength override."""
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
    if "negative_prompt" in req_field_names and isinstance(negative_prompt, str) and negative_prompt.strip():
        req_kwargs["negative_prompt"] = negative_prompt
    if "backend_override" in req_field_names and isinstance(backend_override, str) and backend_override.strip():
        req_kwargs["backend_override"] = backend_override.strip()
    if "reference_specs" in req_field_names and reference_specs:
        req_kwargs["reference_specs"] = list(reference_specs)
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


def _supports_kwarg(fn: Any, name: str) -> bool:
    """Check whether callable ``fn`` accepts keyword argument ``name`` (or ``**kwargs``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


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

    # P1-R5-01 / P1-R6-03 / P1-R7-04: Authoritatively snapshot world incarnation & verify target ownership once.
    effective_target_msg = dict(target_msg)
    effective_mode = _resolve_effective_chat_image_mode(mode, effective_target_msg)
    init_gen = get_world_switch_generation(db)
    target_probe, target_is_db, target_is_shared_phone = await _resolve_target_provenance_probe(
        db, effective_target_msg
    )
    try:
        origin_world_id, origin_world_created_at = await _resolve_active_world_context(db)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Chat image initial active world resolution raised %s "
            "(message_id=%s room_key=%r char=%s): %s",
            type(exc).__name__,
            message_id,
            room_key,
            char_id,
            exc,
        )
        origin_world_id, origin_world_created_at = "", ""

    # P1-R11-01 / P2-R12-01: On a real DB supporting `get_config`, require a complete pinned
    # `(origin_world_id, origin_world_created_at)` incarnation BEFORE loading ANY world-dependent
    # prompt context (including `_load_room_info()`). Ordinary shared-phone targets get one
    # immediate recovery attempt for one-shot transient DB faults; fail closed if still incomplete.
    has_real_world_db = db is not None and callable(getattr(db, "get_config", None))
    has_worlds_query = has_real_world_db and callable(getattr(db, "fetchone", None))
    origin_incomplete = (not origin_world_id) or (has_worlds_query and not origin_world_created_at)
    if origin_incomplete and target_is_shared_phone and has_real_world_db:
        try:
            origin_world_id, origin_world_created_at = await _resolve_active_world_context(db)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Chat image shared-phone active world recovery raised %s "
                "(message_id=%s room_key=%r char=%s): %s",
                type(exc).__name__,
                message_id,
                room_key,
                char_id,
                exc,
            )
            origin_world_id, origin_world_created_at = "", ""
        origin_incomplete = (not origin_world_id) or (has_worlds_query and not origin_world_created_at)

    if origin_incomplete and (not target_is_shared_phone or has_real_world_db):
        logger.warning(
            "Chat image generation fail-closed: unable to confirm complete active world incarnation "
            "for target message_id=%s room_key=%r char=%s shared_phone=%s origin=(%r, %r)",
            message_id,
            room_key,
            char_id,
            target_is_shared_phone,
            origin_world_id,
            origin_world_created_at,
        )
        err = AppError(
            "ERR_STALE_WORLD_INCARNATION",
            "无法确认当前活跃世界，已安全中止生图",
            status_code=409,
            detail={
                "message_id": int(message_id),
                "stage": "initial_world_resolve",
            },
        )
        await _broadcast_ws(
            ws_hub,
            "message.image_failed",
            {
                "room_key": room_key,
                "message_id": int(message_id),
                "character_id": char_id,
                "mode": effective_mode,
                "error": err.message,
            },
        )
        raise err

    if origin_world_id:
        target_ok, target_reason = await _check_single_message_world_ownership(
            db,
            target_probe,
            active_world_id=origin_world_id,
            active_world_created_at=origin_world_created_at,
            authoritative_db=target_is_db,
        )
        if not target_ok:
            logger.info(
                "Chat image generation blocked for cross-world/orphan target message "
                "id=%s room_key=%r char=%s active_world_id=%s (%s)",
                message_id,
                room_key,
                char_id,
                origin_world_id,
                target_reason,
            )
            raise AppError(
                "ERR_CROSS_WORLD_MESSAGE",
                "该消息不属于当前活跃世界，无法生成图片",
                status_code=409,
                detail={
                    "message_id": int(message_id),
                    "active_world_id": origin_world_id,
                    "reason": target_reason,
                },
            )
        if not target_is_shared_phone and get_world_switch_generation(db) != init_gen:
            logger.info(
                "Chat image generation aborted due to concurrent world switch during initial check: "
                "message_id=%s room_key=%r char=%s origin_world_id=%s",
                message_id,
                room_key,
                char_id,
                origin_world_id,
            )
            err = AppError(
                "ERR_STALE_WORLD_INCARNATION",
                "当前活跃世界已切换或重建，已取消过期的生图任务",
                status_code=409,
                detail={
                    "message_id": int(message_id),
                    "stage": "initial_world_check",
                    "expected_world_id": origin_world_id,
                    "expected_world_created_at": origin_world_created_at or None,
                },
            )
            await _broadcast_ws(
                ws_hub,
                "message.image_failed",
                {
                    "room_key": room_key,
                    "message_id": int(message_id),
                    "character_id": char_id,
                    "mode": effective_mode,
                    "error": err.message,
                },
            )
            raise err

        # P1-R12-01: For ordinary shared-phone targets, ALWAYS discard pre-pin joined room_name /
        # place_name loaded by `timeline_service.get_message()` before the origin incarnation was
        # pinned, and re-verify `room_id` against the authoritative post-pin DB row & active world
        # mapping (treating missing/deleted room mappings as untrusted).
        if target_is_shared_phone:
            effective_target_msg["room_name"] = None
            effective_target_msg["place_name"] = None
            post_pin_rid = str(effective_target_msg.get("room_id") or "").strip()
            if callable(getattr(db, "fetchone", None)):
                try:
                    fresh_rid_row = await db.fetchone(
                        "SELECT room_id FROM timeline_messages WHERE id = ?",
                        (int(message_id),),
                    )
                    if fresh_rid_row is not None:
                        post_pin_rid = str(fresh_rid_row["room_id"] or "").strip()
                        effective_target_msg["room_id"] = post_pin_rid or None
                except sqlite3.OperationalError:
                    post_pin_rid = ""
                    effective_target_msg["room_id"] = None
            if post_pin_rid:
                incidental_map = await load_room_world_map(db, [post_pin_rid])
                incidental_wid = incidental_map.get(post_pin_rid)
                if incidental_wid != origin_world_id:
                    logger.info(
                        "Chat image cleared untrusted/deleted incidental room_id=%s on shared message id=%s "
                        "(room_world_id=%s active_world_id=%s)",
                        post_pin_rid,
                        message_id,
                        incidental_wid,
                        origin_world_id,
                    )
                    effective_target_msg["room_id"] = None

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
        # P1-R6-03 / P1-R7-04 / P2-R12-01 Fence 1: Re-verify world incarnation after async WS
        # broadcast before any DB/LLM work, retaining the verified incarnation pair.
        if origin_world_id or not target_is_shared_phone:
            origin_world_id, origin_world_created_at = await _verify_chat_image_world_incarnation(
                db,
                expected_world_id=origin_world_id,
                expected_world_created_at=origin_world_created_at,
                target_msg=effective_target_msg,
                target_is_shared_phone=target_is_shared_phone,
                stage="post_image_generating",
                message_id=int(message_id),
                verify_target_ownership=not target_is_shared_phone,
            )

        room_info = await _load_room_info(
            db,
            effective_target_msg.get("room_id"),
            char_id,
            active_world_id=origin_world_id,
        )
        if isinstance(room_info, dict) and origin_world_created_at and not room_info.get("world_created_at"):
            room_info = {**room_info, "world_created_at": origin_world_created_at}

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
                is_phone_msg = _is_phone_channel(effective_target_msg.get("channel")) or room_key.strip().lower().startswith(
                    "phone:"
                )
                if not is_phone_msg:
                    physical_room_id = str(effective_target_msg.get("room_id") or "").strip()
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

        local_hour, local_date = await _resolve_local_hour_and_date(
            db, effective_target_msg.get("created_at")
        )
        weather_text = ""
        try:
            weather_text = (await wardrobe_store.get_town_weather(db, local_date=local_date) or "").strip()
        except Exception as exc:
            logger.warning("Chat image town weather lookup failed: %s", exc)

        # Scrub any cross-world/orphan quote embedded on target_msg or passed via reply_to
        if effective_target_msg.get("reply_to") is not None:
            sanitized_target_rt = await _sanitize_reply_to_for_image_prompt(
                db,
                effective_target_msg.get("reply_to"),
                active_world_id=origin_world_id,
                active_world_created_at=origin_world_created_at,
                room_key=room_key,
                character_id=char_id,
                context_label="generate_image_target_reply_to",
            )
            effective_target_msg["reply_to"] = sanitized_target_rt
            if sanitized_target_rt is None:
                effective_target_msg["reply_to_message_id"] = None

        sanitized_reply_to = await _sanitize_reply_to_for_image_prompt(
            db,
            reply_to,
            active_world_id=origin_world_id,
            active_world_created_at=origin_world_created_at,
            room_key=room_key,
            character_id=char_id,
            context_label="generate_image_for_message",
        )

        recent_messages = await _load_recent_visible_messages(
            db,
            room_key=room_key,
            character_id=char_id,
            upto_seq=effective_target_msg.get("seq"),
            limit=6,
            active_world_id=origin_world_id,
            active_world_created_at=origin_world_created_at,
        )

        # 5. Compose structured prompt with stateless route, then re-verify fences before generating image
        composed = await compose_image_prompt_with_chat_main(
            db,
            llm_client,
            mode=effective_mode,
            backend_type=backend_type,
            target_msg=effective_target_msg,
            primary_char=primary_char,
            companion_chars=companion_chars,
            room_info=room_info,
            weather_text=weather_text,
            local_hour=local_hour,
            recent_messages=recent_messages,
            reply_to=sanitized_reply_to,
            expected_world_id=origin_world_id or None,
            expected_world_created_at=origin_world_created_at or None,
        )
        prompt_text = composed.prompt

        # P1-R10-01: Retain any world incarnation recovered during prompt composition so a
        # transient initial world lookup error can never silently disable downstream fences or
        # transactional attachment enforcement for shared-phone targets.
        composed_wid = str(getattr(composed, "resolved_world_id", "") or "").strip()
        composed_wca = str(getattr(composed, "resolved_world_created_at", "") or "").strip()
        if not origin_world_id and composed_wid:
            origin_world_id = composed_wid
            origin_world_created_at = composed_wca
        elif (
            origin_world_id
            and not origin_world_created_at
            and composed_wid == origin_world_id
            and composed_wca
        ):
            origin_world_created_at = composed_wca

        # P1-R6-03 / P1-R7-04 / P1-R9-02 Fence 3a: Re-verify world incarnation after prompt LLM
        # before building reference plan (including pinned world verification for shared phone).
        if not target_is_shared_phone or origin_world_id:
            await _verify_chat_image_world_incarnation(
                db,
                expected_world_id=origin_world_id,
                expected_world_created_at=origin_world_created_at,
                target_msg=effective_target_msg,
                target_is_shared_phone=target_is_shared_phone,
                stage="post_prompt",
                message_id=int(message_id),
                verify_target_ownership=not target_is_shared_phone,
            )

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
        primary_outfit, _primary_wardrobe_item = await _resolve_primary_outfit_with_item(db, char_id)
        effective_framing_mode = composed.framing_mode if effective_mode == "scene" else "selfie"
        primary_ref_plan = _build_primary_reference_plan(
            settings=effective_settings,
            primary_char=primary_char,
            primary_outfit=primary_outfit,
            raw_cfg=raw_cfg,
            effective_mode=effective_mode,
            framing_mode=effective_framing_mode,
            backend_type=backend_type,
        )
        ref_images, user_ref_appended = await _apply_user_reference_gate(
            db,
            settings=effective_settings,
            raw_cfg=raw_cfg,
            backend_type=backend_type,
            effective_mode=effective_mode,
            composed=composed,
            primary_ref_images=primary_ref_plan.reference_images,
            message_id=int(message_id),
        )
        ref_specs: list[ReferenceImageSpec] = list(primary_ref_plan.reference_specs)
        if user_ref_appended and len(ref_images) > len(primary_ref_plan.reference_images):
            user_bytes, user_mime = ref_images[-1]
            ref_specs.append(
                ReferenceImageSpec(
                    image_bytes=user_bytes,
                    role="character",
                    strength=TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE,
                    fidelity=None,
                    source_tag="user_persona",
                    mime=user_mime,
                )
            )

        # Re-check latest reference permission immediately before dispatch so concurrent
        # config toggles during async prompt composition can never leak protagonist photos.
        if user_ref_appended and callable(getattr(image_gen_service, "get_raw_config", None)):
            latest_cfg: dict[str, Any] | None = None
            try:
                latest_res = image_gen_service.get_raw_config()
                latest_resolved = await latest_res if inspect.isawaitable(latest_res) else latest_res
                if isinstance(latest_resolved, dict):
                    latest_cfg = latest_resolved
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed refreshing image_gen config before dispatch (message_id=%s backend=%s): %s; "
                    "fail-closed stripping protagonist reference image",
                    message_id,
                    backend_type,
                    type(exc).__name__,
                )
            if latest_cfg is None:
                ref_specs = [spec for spec in ref_specs if spec.source_tag != "user_persona"]
                ref_images = list(primary_ref_plan.reference_images)
                user_ref_appended = False
            else:
                still_allowed, revoke_reason = _is_user_reference_allowed_in_config(latest_cfg, backend_type)
                if not still_allowed:
                    logger.warning(
                        "Revoked protagonist pixel reference image before dispatch "
                        "(message_id=%s backend=%s reason=%s)",
                        message_id,
                        backend_type,
                        revoke_reason,
                    )
                    ref_specs = [spec for spec in ref_specs if spec.source_tag != "user_persona"]
                    ref_images = list(primary_ref_plan.reference_images)
                    user_ref_appended = False

        scene_framing_mode = composed.framing_mode if effective_mode == "scene" else None
        effective_includes_protagonist = bool(
            effective_mode == "scene" and composed.includes_protagonist
        )
        custom_negative_prompt = primary_ref_plan.negative_prompt
        img_req = _build_image_gen_request(
            prompt=prompt_text,
            kind=image_kind,
            reference_images=ref_images,
            reference_specs=ref_specs or None,
            negative_prompt=custom_negative_prompt,
            backend_override=backend_type,
            framing_mode=scene_framing_mode,
            char_captions=composed.char_captions,
            char_reference_strength_override=composed.char_reference_strength_override,
            includes_protagonist=effective_includes_protagonist,
            user_reference_included=user_ref_appended,
        )

        gen_call_kwargs: dict[str, Any] = {
            "prompt": img_req,
            "character_id": char_id,
            "message_id": int(message_id),
            "kind": image_kind,
            "reference_images": ref_images,
            "pinned": False,
        }
        gen_fn = image_gen_service.generate_image
        if _supports_kwarg(gen_fn, "backend_override"):
            gen_call_kwargs["backend_override"] = backend_type
        if ref_specs and _supports_kwarg(gen_fn, "reference_specs"):
            gen_call_kwargs["reference_specs"] = ref_specs
        if custom_negative_prompt and _supports_kwarg(gen_fn, "negative_prompt"):
            gen_call_kwargs["negative_prompt"] = custom_negative_prompt

        # P1-R6-03 / P1-R7-04 / P1-R8-04 / P1-R9-02 Fence 3b: Final incarnation barrier strictly
        # immediately before invoking image_gen backend plus real-provider pre_dispatch_guard
        # (closing async get_raw_config() window inside ImageGenService.generate_image for both
        # world-scoped targets and pinned shared-phone worlds).
        if not target_is_shared_phone or origin_world_id:
            pre_img_gen = get_world_switch_generation(db)
            await _verify_chat_image_world_incarnation(
                db,
                expected_world_id=origin_world_id,
                expected_world_created_at=origin_world_created_at,
                target_msg=effective_target_msg,
                target_is_shared_phone=target_is_shared_phone,
                stage="pre_image_gen",
                message_id=int(message_id),
                verify_target_ownership=not target_is_shared_phone,
            )
            if _supports_kwarg(gen_fn, "pre_dispatch_guard"):
                gen_call_kwargs["pre_dispatch_guard"] = _make_chat_image_dispatch_guard(
                    db,
                    expected_gen=pre_img_gen,
                    expected_world_id=origin_world_id,
                    expected_world_created_at=origin_world_created_at,
                    target_msg=effective_target_msg,
                    target_is_shared_phone=target_is_shared_phone,
                    stage="pre_image_gen_dispatch",
                    message_id=int(message_id),
                )

        gen_result = await gen_fn(**gen_call_kwargs)
        images = gen_result.get("images") if isinstance(gen_result, dict) else None
        generated_asset_ids: list[str] = []
        if isinstance(images, list):
            for img_item in images:
                if isinstance(img_item, dict):
                    aid = str(img_item.get("asset_id") or img_item.get("id") or "").strip()
                    if aid and aid not in generated_asset_ids:
                        generated_asset_ids.append(aid)

        async def _unbind_generated_assets() -> None:
            if not generated_asset_ids:
                return
            try:
                placeholders = ",".join("?" for _ in generated_asset_ids)
                await db.execute_write(
                    f"UPDATE generated_images SET message_id = NULL WHERE id IN ({placeholders})",
                    tuple(generated_asset_ids),
                )
            except Exception as cleanup_exc:
                logger.warning(
                    "Failed unbinding generated_images.message_id for assets=%s after append failure: %s",
                    generated_asset_ids,
                    cleanup_exc,
                )

        if not isinstance(images, list) or not images or not isinstance(images[0], dict):
            await _unbind_generated_assets()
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
            await _unbind_generated_assets()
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
        raw_char_ref_roles = gen_result.get("char_ref_roles")
        char_ref_roles: list[str] = (
            [str(r) for r in raw_char_ref_roles if isinstance(r, str) and r.strip()]
            if isinstance(raw_char_ref_roles, list)
            else []
        )
        raw_char_ref_sources = gen_result.get("char_ref_sources")
        char_ref_sources: list[str] = (
            [str(s) for s in raw_char_ref_sources if isinstance(s, str) and s.strip()]
            if isinstance(raw_char_ref_sources, list)
            else []
        )
        raw_v5_caption_degraded = gen_result.get("v5_caption_degraded")
        v5_caption_degraded = (
            bool(raw_v5_caption_degraded) if isinstance(raw_v5_caption_degraded, bool) else False
        )
        char_ref_fields: dict[str, Any] = {
            "char_reference_used": char_ref_used,
            "char_reference_count": char_ref_count,
            "char_reference_degraded": char_ref_degraded,
            "char_reference_mode": char_ref_mode,
            "char_reference_degrade_reason": char_ref_degrade_reason,
            "user_reference_included": effective_user_ref_included,
            "char_ref_roles": char_ref_roles,
            "char_ref_sources": char_ref_sources,
            "v5_caption_degraded": v5_caption_degraded,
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
            # P1-R6-03 / P1-R7-04 / P1-R9-02 Fence 4: Final incarnation barrier strictly before
            # binding image attachment to timeline, backed by transactional expected_world_id /
            # expected_world_created_at enforcement inside `append_message_attachment`.
            if not target_is_shared_phone or origin_world_id:
                await _verify_chat_image_world_incarnation(
                    db,
                    expected_world_id=origin_world_id,
                    expected_world_created_at=origin_world_created_at,
                    target_msg=effective_target_msg,
                    target_is_shared_phone=target_is_shared_phone,
                    stage="pre_attach",
                    message_id=int(message_id),
                    verify_target_ownership=not target_is_shared_phone,
                )
            append_fn = timeline_service.append_message_attachment
            append_kwargs: dict[str, Any] = {}
            if origin_world_id:
                if _supports_kwarg(append_fn, "expected_world_id"):
                    append_kwargs["expected_world_id"] = origin_world_id
                if _supports_kwarg(append_fn, "expected_world_created_at"):
                    append_kwargs["expected_world_created_at"] = origin_world_created_at or None
            await append_fn(int(message_id), attachment, **append_kwargs)
        except Exception:
            # P2-R10-01: Unbind EVERY generated_images row produced by this operation (including
            # secondary images in multi-image provider results) when attachment fails or is stale.
            await _unbind_generated_assets()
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
