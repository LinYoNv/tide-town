"""Hourly dynamic 24h schedule engine, interactive diff-patch revisor, and prompt context builder.

Design guarantees:
- Strict three-part principle ("planned / subjective / confirmed execution"): newly generated slots
  always start with status='planned' and execution_receipt=NULL; never fabricate completion.
- Strictly routes LLM calls through cheap utility routes ('schedule_planner', 'schedule_revisor'),
  never touching 'chat_main'.
- 0ms fast local pre-filter for non-schedule chitchat (0 LLM calls).
- Triple safety fences on interactive revisions: input_epoch staleness check, past-hour guard,
  user lock guard, plus valid room check — every skip/drop is logged structurally.
- Zero hard coupling to sibling M2 modules (calendar_context, state_service, ws_hub): all optional
  dependencies are injected with clean lightweight fallbacks.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_META, BUILTIN_TIDE_TOWN_WORLD_ID
from app.memory.classifier import extract_memory_date_tag, extract_planned_target_date
from app.world import free_dressing, wardrobe_store, weather_codes, weather_service
from app.world.wardrobe_state import free_layers_readiness
from app.world.calendar_context import build_calendar_summary, get_calendar_context, get_local_now
from app.world.household_meal_planner import (
    HouseholdGroup,
    ensure_household_meal_plan,
    find_duplicate_meal_cooking_conflicts,
    format_household_meal_plan_for_character,
    format_peer_household_kitchen_text,
    is_household_meal_reference_slot,
    is_independent_cooking_slot,
    load_cached_household_meal_plan,
    order_household_members_for_date,
    resolve_household_groups,
)
from app.world.map_service import get_active_world_id
from app.world.promise_service import (
    extract_fallback_promises_from_revisions,
    has_user_promise_cancel_cue,
    has_user_promise_notify_cue,
    has_user_promise_reschedule_cue,
    list_pending_user_promises,
    normalize_promise_item,
    upsert_user_promises,
)
from app.world.rest_gate import (
    DEFAULT_IN_PERSON_SLEEP_PROTECT_MINUTES,
    MANUAL_WAKE_HOLD_CONFIG_KEY,
    has_active_wake_or_hot_chat_hold,
)
from app.world.state_service import CARE_WARMTH_LABEL, format_mood_whisper
from app.world.transit_service import FAST_SUMMON_WALK_SOURCES, RoomArrivalEvent

try:
    import jieba

    jieba.setLogLevel(logging.WARNING)
    _HAS_JIEBA = True
except Exception:  # pragma: no cover - jieba is declared in pyproject.toml
    _HAS_JIEBA = False

logger = logging.getLogger(__name__)

_WEEKDAY_CN: tuple[str, ...] = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
_VALID_SLOT_STATUSES = frozenset({"planned", "in_progress", "completed", "modified", "skipped"})
_VALID_ACTIVITY_BASIS = frozenset({"planned", "observed", "confirmed"})
VALID_START_MINUTES: tuple[int, ...] = (0, 15, 30, 45)
VALID_DURATION_MINUTES: tuple[int, ...] = (15, 30, 45, 60)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_ROLE_PROFILE_RE = re.compile(r"<Role_Profile\b[^>]*>([\s\S]*?)</Role_Profile>", re.IGNORECASE)
_OUTPUT_CONTRACT_RE = re.compile(r"<output_contract\b[^>]*>[\s\S]*?</output_contract>", re.IGNORECASE)
_OUTPUT_CONSTRAINTS_RE = re.compile(
    r"<Output_Constraints\b[^>]*>[\s\S]*?(?:</Output_Constraints>|$)", re.IGNORECASE
)

# ---------------------------------------------------------------------------
# 0ms Intent Pre-filter & On-Demand Self-Timeline Detection
# ---------------------------------------------------------------------------

_IMMEDIATE_SCHEDULE_TIME_KEYWORDS: tuple[str, ...] = (
    "现在去",
    "现在就去",
    "马上",
    "立刻",
    "这就",
    "此刻",
)

# Future-oriented scheduling time cues shared by Gate 1 pre-filtering AND
# post-<move> future-appointment detection (`has_future_schedule_time_cue`).
# Deliberately excludes immediate cues ("现在过来" / "快来" / "马上来") and bare
# duration phrases ("待一会儿") so immediate summons do not falsely force revisor runs.
_FUTURE_SCHEDULE_TIME_KEYWORDS: tuple[str, ...] = (
    "待会",
    "待会儿",
    "等会",
    "等会儿",
    "等一下",
    "等下",
    "稍后",
    "晚点",
    "晚些",
    "下午",
    "上午",
    "中午",
    "傍晚",
    "晚上",
    "今晚",
    "今夜",
    "明天",
    "明早",
    "明晚",
    "明午",
    "后天",
    "大后天",
    "下周",
    "几点",
    "点钟",
    "半小时后",
    "半个小时",
    "小时后",
    "一刻钟",
    "十五分钟",
    "15分钟",
    "30分钟",
    "45分钟",
    "分钟后",
    "周末",
    "改天",
)

_SCHEDULE_TIME_KEYWORDS: tuple[str, ...] = (
    *_FUTURE_SCHEDULE_TIME_KEYWORDS,
    "一会儿",
    *_IMMEDIATE_SCHEDULE_TIME_KEYWORDS,
)

_SCHEDULE_ACTION_KEYWORDS: tuple[str, ...] = (
    "别去",
    "不去",
    "改去",
    "改在",
    "改到",
    "一起去",
    "一起",
    "陪我",
    "陪你",
    "等我",
    "等你",
    "约好",
    "换件衣服",
    "换衣服",
    "换身衣服",
    "出发吧",
    "去吧",
    "留在",
    "回客厅",
    "回家",
    "回来",
    "回去",
    "回房",
    "回房间",
    "回屋",
    "回卧室",
    "飞奔",
    "奔回家",
    "赶回来",
    "赶过去",
    "过来找",
    "去找你",
    "来找你",
    "出去陪",
    "出门",
    "这就去",
    "这就来",
    "马上去",
    "马上来",
    "马上到",
    "立刻去",
    "立刻来",
    "先去",
    "见个面",
    "碰面",
    "汇合",
    "会合",
    "推迟",
    "提前",
    "我房间",
    "我卧室",
    "来我屋",
    "睡我屋",
    "过夜",
    "留宿",
    "一起睡",
    "回房睡",
    "去我房",
)

_SCHEDULE_MOVEMENT_RE = re.compile(
    r"(?:我去|我就去|我这就去|我马上去|我现在去|我现在就去|我过来|我过去|"
    r"这就过去|这就过来|过去找你|过来找你|去.{0,4}找你|来.{0,4}找你|"
    r"出去.{0,4}陪你|来陪你|去陪你|"
    r"(?<!望过)(?<!看过)(?<![望看])(?:去厨房|去客厅|去公园|去书店|去咖啡馆|去浴室|去卧室|去地下室|下地下室|去密室))"
)

# User-side colloquial summon keywords (never applied to character static RP replies so phrases like
# '坐下来看画册' do not false-trigger Gate 1).
_USER_SUMMON_KEYWORDS: tuple[str, ...] = (
    "快来",
    "快过来",
    "过来一下",
    "过来吧",
    "过来",
    "快点来",
    "快点过来",
    "速来",
    "来一下",
    "来找我",
    "找我",
    "来我这",
    "到我这",
    "来这边",
    "来我这边",
    "快下来",
    "快上来",
    "下来吧",
    "上来吧",
)

_NON_SUMMON_DOWN_UP_PREV = (
    "坐躺趴蹲停静慢放留写记画拍摘脱换存省暗沉冷降掉滑滚塌流滴挂披垂低弯俯仰抬举提拿端搬抱扛背拉拽推扯拖踩踏爬蹦跳飞漂浮飘升涨跟赶追补加拼凑合交送传发递给带买吃喝吞咽忍"
)
_USER_DIRECTIONAL_SUMMON_RE = re.compile(
    rf"(?<![{_NON_SUMMON_DOWN_UP_PREV}])(?:下来|上来)"
)

# Short directional summons that are unambiguous summons when sent over phone while character is in
# another room, but may be casual same-room conversation in face-to-face chat (e.g. '下楼吧').
_PHONE_CROSS_ROOM_SUMMON_RE = re.compile(
    r"(?:快下楼|快上楼|下楼吧|上楼吧|下楼|上楼|(?<![起醒下上回进出原从向])(?:来吧|来嘛|来下|过来下))"
)

# Character reply-side immediate movement/summon acceptance cues.
_REPLY_SUMMON_KEYWORDS: tuple[str, ...] = (
    "我来了",
    "这就去",
    "这就过来",
    "我下来了",
    "我上来了",
    "走过来了",
    "在路上",
    "马上到",
    "这就到",
    "去你那边",
    "来你那边",
)
_REPLY_SUMMON_RE = re.compile(
    rf"(?<![{_NON_SUMMON_DOWN_UP_PREV}])(?:下来啦|上来啦)"
    r"|(?<![坐躺趴蹲停静慢放留写记画拍摘脱换存省醒起下上进出])来啦"
    r"|(?<![都已早刚天时岁年日夜雨风气梦痛哭笑闹忙间经久半])过去了"
)

_IN_PERSON_JOINT_MOVE_PHRASES: tuple[str, ...] = (
    "一起去",
    "一起下楼",
    "一起上楼",
    "一起回",
    "一起走",
    "一起过去",
    "一起过来",
    "一块去",
    "一块儿去",
    "一同去",
    "陪我去",
    "陪你去",
    "跟我去",
    "跟我一起",
    "跟我下楼",
    "跟我上楼",
    "带我去",
    "带你去",
    "带我下楼",
    "带你下楼",
    "抱下去",
    "抱我下去",
    "抱你下去",
    "抱过去",
    "扶我下去",
    "牵你去",
    "牵我去",
    "咱们一起",
    "我们一起",
    "咱俩一起",
    "咱俩去",
    "咱俩下楼",
    "咱俩上楼",
    "我们去",
    "我们下楼",
    "我们上楼",
)
_IN_PERSON_JOINT_MOVE_RE = re.compile(
    r"(?:一起|一块儿?|一同).{0,4}(?:去|回|下楼|上楼|下来|上来|走|过去|过来)"
    r"|陪(?:我|你).{0,4}(?:去|回|下楼|上楼|下来|上来|走|过去|过来)"
)

_ROOM_LABEL_SEP_RE = re.compile(r"[\s·•/\-—]+")

_EXPLICIT_CLOCK_RE = re.compile(
    r"(?:(?<!有)(?<!这)(?<!那)(?<!差)(?<!早)(?<!晚)(?:\d{1,2}|[两三四五六七八九十]{1,3})\s*[点時](?:钟|半|整|\d{1,2})?)"
    r"|(?:(?<![0-9A-Za-z])(?:[01]?\d|2[0-3])[:：][0-5]\d(?![0-9A-Za-z]))"
)

_FUTURE_RELATIVE_TIME_RE = re.compile(
    r"(?:"
    r"过\s*(?:一?会儿?|半个?小时|(?:\d+|[一二两三四五六七八九十几]+)\s*(?:个)?(?:分钟|小时))"
    r"|(?:\d+|[一二两三四五六七八九十几半]+)\s*(?:个)?(?:分钟|小时)\s*(?:后|之后|以后)"
    r"|一?会儿?\s*(?:后|之后|以后|再|去)"
    r")"
)


def has_future_schedule_time_cue(user_text: str, reply_text: str = "") -> bool:
    """Return True when user_text or reply_text mentions a future schedule time or promise-to-notify cue.

    Single-source future-intent classifier shared between turn orchestration (deciding whether a
    post-turn ``schedule_revisor`` pass is still needed after an immediate ``<move>`` tag) and
    schedule pre-filtering. Covers relative delays (15分钟后 / 分钟后 / 半小时后 / 小时后 / 过会儿),
    deferred markers (稍后 / 待会 / 等下 / 晚上 / 明天 / 下午), explicit clock times (3点 / 14:30),
    and explicit user-promise notification cues (煮好叫我 / 煮好叫你 / 发消息提醒我), while NOT
    misclassifying pure immediate summons (现在过来 / 快来 / 马上来) or negations (不用叫我).
    """
    for raw in (user_text, reply_text):
        if not isinstance(raw, str):
            continue
        text = raw.strip()
        if not text:
            continue
        for kw in _FUTURE_SCHEDULE_TIME_KEYWORDS:
            if kw in text:
                return True
        if _EXPLICIT_CLOCK_RE.search(text) or _FUTURE_RELATIVE_TIME_RE.search(text):
            return True

    clean_user = user_text.strip() if isinstance(user_text, str) else ""
    clean_reply = strip_inner_monologue_blocks(reply_text) if isinstance(reply_text, str) and reply_text else ""
    if has_user_promise_notify_cue(clean_user, clean_reply):
        return True
    return False

_SELF_TIMELINE_DIRECT_PHRASES: tuple[str, ...] = (
    "你今天干嘛",
    "今天干嘛",
    "今天干了什么",
    "今天做了什么",
    "今天都干了",
    "今天都做了",
    "今天去哪",
    "今天去了哪",
    "今天忙什么",
    "今天忙啥",
    "上午去哪",
    "上午去了哪",
    "上午干嘛",
    "上午干了什么",
    "上午做了什么",
    "早上去哪",
    "早上干嘛",
    "早上做了什么",
    "中午去哪",
    "中午干嘛",
    "刚才在做什么",
    "刚才干嘛",
    "刚才去哪",
    "刚才干什么",
    "刚刚去哪",
    "刚刚在做什么",
    "刚刚在干嘛",
    "你刚去哪",
    "今天的行踪",
    "今日行踪",
)

_SELF_TIMELINE_COMBO_RE = re.compile(
    r"(?:今天|今日|上午|早上|清晨|中午|刚才|刚刚|这一天|前半天).{0,6}"
    r"(?:干嘛|干了什么|做了什么|做啥|干啥|去哪|去了哪|在哪|在干嘛|在做什么|忙什么|忙啥)"
)

_MOTIF_CN_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,6}")
_MOTIF_VERB_PHRASE_RE = re.compile(
    r"(?:喝|吃|点|做|煮|烤|买|泡|品尝|享用|来|配)"
    r"(?:一杯|一份|一碗|一块|一盘|一壶|些|点)?"
    r"([\u4e00-\u9fff]{2,5}?)(?=[配和与跟的了，。、；！\s]|$)"
)

_MOTIF_LEXICON: tuple[str, ...] = (
    "抹茶拿铁", "抹茶", "拿铁", "美式", "冰美式", "热美式", "卡布奇诺", "手冲", "手冲咖啡",
    "生椰拿铁", "摩卡", "焦糖玛奇朵", "热可可", "奶茶", "柠檬茶", "乌龙茶", "花茶", "果茶",
    "草莓蛋糕", "提拉米苏", "舒芙蕾", "马卡龙", "可颂", "牛角包", "吐司", "三明治", "华夫饼",
    "松饼", "布丁", "曲奇", "芝士蛋糕", "蛋挞", "司康", "泡芙", "意面", "拉面", "乌冬面",
    "咖喱饭", "咖喱", "蛋包饭", "红烧肉", "火锅", "烤肉", "寿喜烧", "关东煮", "牛排", "沙拉",
    "披萨", "寿司", "炸鸡", "汉堡", "饺子", "馄饨", "包子", "煎蛋", "炒饭", "煲仔饭",
    "打游戏", "桌游", "拼图", "写生", "水彩", "素描", "烘焙", "插花", "瑜伽", "慢跑", "骑行",
    "看电影", "追剧", "听黑胶", "弹吉他", "弹钢琴", "园艺", "逛街",
)
if _HAS_JIEBA:
    for _lex_word in _MOTIF_LEXICON:
        jieba.add_word(_lex_word, freq=10000)

_MOTIF_STOPWORDS = frozenset(
    {
        "休息",
        "睡觉",
        "睡眠",
        "入睡",
        "熟睡",
        "起床",
        "醒来",
        "洗漱",
        "整理",
        "收拾",
        "发呆",
        "放松",
        "准备",
        "继续",
        "慢慢",
        "一下",
        "一会",
        "一会儿",
        "一杯",
        "一份",
        "一碗",
        "一块",
        "一盘",
        "一壶",
        "一个",
        "一点",
        "品尝",
        "享用",
        "靠窗",
        "窗边",
        "出门",
        "回家",
        "小时",
        "今天",
        "上午",
        "下午",
        "晚上",
        "中午",
        "早上",
        "清晨",
        "深夜",
        "房间",
        "客厅",
        "厨房",
        "卧室",
        "浴室",
        "咖啡馆",
        "公园",
        "书店",
        "主角的家",
        "自己",
        "计划",
        "活动",
        "日常",
        "时间",
        "安静",
        "简单",
        "轻松",
        "稍微",
        "顺便",
        "以及",
        "或者",
        "然后",
        "开始",
        "结束",
        "早餐",
        "午餐",
        "晚餐",
        "早饭",
        "午饭",
        "晚饭",
        "吃饭",
        "用餐",
        "喝水",
        "小憩",
        "散步",
        "聊天",
        "待着",
        "坐着",
        "看看",
        "听听",
    }
)

_VALID_SLEEP_STATES = frozenset({"asleep", "drowsy", "awake"})

# Non-sleep compounds containing '睡'/'眠'/'休'/'困' that must never trigger sleep/drowsy.
_SLEEP_FALSE_POSITIVE_RE = re.compile(
    r"(?:换下|脱下|脱掉|脱|换上|穿上|换|穿|洗|叠|晒|整理|买|挑|选)?(?:睡衣|睡裙|睡袍|睡裤|睡帽|睡袋|睡毯|睡垫|睡床)"
    r"|睡眠面膜|睡眠眼罩|睡眠喷雾|睡眠仪|睡眠监测|睡眠记录|睡眠质量|睡眠报告|睡眠不足|睡眠习惯|睡眠时间|睡眠曲|睡眠音乐"
    r"|助眠香薰|助眠茶|助眠音乐|安眠药|睡莲|睡姿|电脑休眠|手机休眠|设备休眠"
    r"|午休室|午休区|休息室|休息区|休闲|休假|休整|双休|公休|调休|退休|装修|维修"
    r"|困扰|困难|困境|困局|困住|围困|贫困|脱困|被.{0,3}困"
    r"|刚睡醒|半睡醒|没睡醒|睡醒|难以入睡|无法入睡|难入睡|入睡困难|难以入眠|无法入眠"
    r"|睡不着|睡不踏实|睡不沉|失眠|熬夜不睡|熬夜"
    r"|不想睡觉|不想睡|还没睡|没睡觉|没睡着|没睡好|不睡觉|不用睡|别睡|不午睡|没午睡|不补觉|不补眠"
    r"|晚点再睡|待会儿再睡|待会再睡|等会儿再睡|等会再睡|一会儿再睡|一会再睡"
    r"|睡过头|睡完|睡饱|睡足|睡够|午睡后|午休后|午睡醒来|午休醒来|补觉醒来|补眠醒来"
    r"|昨晚睡|昨夜睡|昨天睡"
)

# Explicit insomnia / anti-sleep expressions that block late-night soft-rest fallback.
_EXPLICIT_NOT_ASLEEP_RE = re.compile(
    r"睡不着|失眠|熬夜不睡|不想睡觉|不想睡|还没睡|没睡觉|没睡着|不睡觉|不用睡|别睡|不午睡|没午睡|不补觉|不补眠"
    r"|难以入睡|无法入睡|难入睡|入睡困难|难以入眠|无法入眠"
)

# Negated wake-up expressions that must not falsely trigger wake-up/awake classification.
_NEGATED_WAKEUP_RE = re.compile(
    r"(?:"
    r"(?:丝毫|完全|一点也|全然|根本|压根|也|都|仍|依然|还)?"
    r"(?:没有|没|未|不愿|不肯|不想|不再|不会|不能|不|别|免得|防止|怕|懒得|难以|无法)"
    r"(?:被[^，。！？；、\n]{0,16})?"
    r"(?:吵醒|叫醒|惊醒|闹醒|弄醒|晃醒|震醒|醒来|醒过来|睡醒|转醒|苏醒|醒|起床|起身|下床|睁眼|清醒)"
    r"|不想起床|不起床|没起床|赖床不起|起不来|没睡醒"
    r")"
)

# Sleeping through until natural waking is not evidence that the character has woken yet.
_SLEEP_TO_NATURAL_WAKE_RE = re.compile(r"(?:一觉)?睡(?:到|至)自然醒|一觉到自然醒")

# Negated phone/message actions must not override an explicit sleep description as awake.
_NEGATED_AWAKE_ACTIVITY_RE = re.compile(
    r"(?:一点也|也|还|仍|依然)?(?:没有|没|未|不想|不愿|懒得|不去|不|别)(?:玩手机|刷手机|看手机|回消息|发消息)"
)

# Pre-sleep / about-to-sleep cues: signal 'drowsy' and mask inner sleep verbs so
# phrases like "准备睡觉" or "睡觉前护肤" are never misclassified as already 'asleep'.
_PRE_SLEEP_RE = re.compile(
    r"(?:睡觉前|入睡前|入眠前|睡眠前|就寝前|安睡前|午睡前|午休前|临睡前|临睡|睡前)"
    r"|(?:睡觉准备|入睡准备|就寝准备)"
    r"|(?:(?:正准备|正打算|准备|打算|快要|即将|正要|快)(?:睡个好觉|睡个懒觉|睡个午觉|睡个回笼觉|睡个觉"
    r"|深度睡眠|睡觉|入睡|入眠|就寝|午睡|午休|补觉|补眠|小憩|小睡|休息|歇息|睡着|睡了|睡))"
    r"|酝酿睡意|哄睡"
)

# Explicit wake-up / getting-up indicators -> always 'awake'.
_WAKEUP_KEYWORDS: tuple[str, ...] = (
    "起床", "起身", "起早", "醒来", "刚醒", "睡醒", "清醒", "下床",
    "睁眼", "伸懒腰", "伸个懒腰", "自然醒", "叫醒", "吵醒",
)

# Explicit awake activities -> 'awake' (takes priority over ambiguous rest/drowsy/nap cues).
_AWAKE_ACTIVITY_KEYWORDS: tuple[str, ...] = (
    # Hygiene, dressing, bedding chores
    "洗漱", "刷牙", "洗脸", "漱口", "梳头", "梳妆", "化妆", "卸妆",
    "换下睡衣", "脱下睡衣", "脱睡衣", "穿睡衣", "换上睡衣", "换睡衣",
    "换衣服", "换衣", "更衣", "穿衣", "整理仪容",
    "整理床铺", "铺床", "叠被子", "叠被", "收拾床铺", "晒被子", "换床单",
    "泡澡", "洗澡", "淋浴", "冲澡", "热水澡", "吹头发", "洗头",
    # Screen, reading, study, work, hobbies
    "玩手机", "刷手机", "看手机", "回消息", "发消息",
    "看书", "看一会儿书", "看会书", "翻书", "阅读", "读书", "看小说", "看杂志", "看绘本", "看漫画",
    "看电影", "看片", "看剧", "追剧", "看视频", "刷视频", "看电视",
    "打游戏", "玩游戏", "桌游", "拼图", "听歌", "唱歌",
    "画画", "画草图", "写生", "素描", "水彩", "弹吉他", "弹钢琴",
    "写日记", "写随笔", "写作业", "学习", "工作", "办公", "开会",
    # Dining & drinks
    "吃饭", "吃早饭", "吃早餐", "吃午饭", "吃午餐", "吃晚饭", "吃晚餐",
    "吃早午餐", "吃夜宵", "吃宵夜", "用餐", "享用早", "享用午", "享用晚",
    "做饭", "做早饭", "做早餐", "做午饭", "做晚饭", "煮饭", "煮茶", "煮面", "烘焙",
    "喝茶", "喝咖啡", "喝热饮", "喝奶茶", "喝可可", "下午茶",
    # Exercise, outings, socializing, chores
    "散步", "慢跑", "跑步", "晨跑", "夜跑", "运动", "健身", "瑜伽", "骑行",
    "出门", "逛街", "购物", "买菜", "采风", "聊天", "闲聊", "聊会儿", "聊会", "陪聊",
    "打扫", "大扫除", "做家务", "洗衣服", "晾衣服", "做手工", "插花", "园艺",
    "整理房间", "整理桌面", "收拾房间", "收拾东西", "整理小物", "整理随身", "规划今日",
)

# All-day (0..23) unambiguous active-sleep keywords -> 'asleep'.
_ASLEEP_STRONG_KEYWORDS: tuple[str, ...] = (
    "深度睡眠", "深层睡眠", "睡眠", "睡觉", "入睡", "入眠", "熟睡",
    "补眠", "补觉", "补个觉", "补个眠", "回笼觉", "睡懒觉", "睡大觉",
    "睡午觉", "睡回笼觉", "睡个好觉", "睡个懒觉", "睡个午觉", "睡个回笼觉", "睡个觉",
    "酣睡", "沉睡", "深眠", "安眠", "安睡", "休眠", "浅眠", "浅睡",
    "接着睡", "继续睡", "再睡一会儿", "再睡一会", "再睡会", "赖床睡",
    "睡到自然醒", "睡至自然醒", "一觉到自然醒",
    "睡着", "睡熟", "睡一会儿", "睡一会", "睡了一会儿", "睡了一会",
    "午睡", "打盹", "打个盹", "打瞌睡", "眯一会", "眯一会儿", "眯了一会", "眯了一会儿", "眯一下", "小睡",
    "就寝", "入梦", "梦乡", "好眠",
)

# All-day nap/rest-sleep keywords -> 'asleep' unless contradicted by explicit awake activity.
_ASLEEP_NAP_KEYWORDS: tuple[str, ...] = (
    "午休", "小憩", "歇午觉", "午间小歇",
)

# Drowsy / winding-down / lingering-in-bed cues -> 'drowsy' (unless awake or already asleep).
_DROWSY_KEYWORDS: tuple[str, ...] = (
    "犯困", "困倦", "发困", "好困", "很困", "有点困", "略困", "困了", "困得",
    "倦意", "睡意", "打哈欠", "哈欠", "眼皮打架", "昏昏欲睡", "睡眼惺忪",
    "迷迷糊糊", "半梦半醒", "赖床", "赖在床上", "赖在被窝",
    "钻进被窝", "窝在被窝", "盖好被子", "暖被窝",
    "熄灯准备", "关灯准备",
)

# Intimate / companion awake interaction cues: NEVER override an explicit active-sleep term
# (e.g. "依偎着一起入睡" still classifies as 'asleep'), but when no explicit sleep term is present,
# they block late-night soft fallbacks so cozy cuddling/companionship never locks the character asleep.
_COMPANION_INTERACTION_KEYWORDS: tuple[str, ...] = (
    "依偎", "贴贴", "撒娇", "抱抱", "搂抱", "腻歪",
    "赖在怀里", "窝在怀里", "取暖", "哄着",
    "说悄悄话", "陪对方", "陪用户", "陪你",
)

# Late-night (hour <= 7 or hour >= 22) unambiguous lights-out bedtime fallback -> 'asleep'
# only when no awake, drowsy, companion interaction, or explicit insomnia/anti-sleep signal is present.
_ASLEEP_NIGHT_FALLBACK_KEYWORDS: tuple[str, ...] = (
    "熄灯安睡", "熄灯入睡", "熄灯睡觉", "熄灯躺下", "熄灯就寝",
    "关灯安睡", "关灯入睡", "关灯睡觉", "关灯躺下", "关灯就寝",
    "安歇", "歇下",
)

# Late-night (hour <= 7 or hour >= 22) soft rest cues -> 'drowsy' (never hard-lock 'asleep').
_DROWSY_NIGHT_REST_KEYWORDS: tuple[str, ...] = (
    "休息", "歇息", "卧床", "熄灯",
)


_REPLY_PLACE_MOVE_PREFIX = (
    r"(?:出门去|前往|赶往|溜去|跑去|走进|步入|踏入|返回|下到|上到|登上|(?<![望看])过去(?!的)|(?<![望看传])过来(?!的)|"
    r"(?<![望看过])去(?!的)|"
    r"(?<![看听闻提聊想梦感拿买吃收遇找])到(?!的)|"
    r"回(?![忆想复答头顾眸的])|"
    r"(?<![起下本原后从向醒传过])来(?!的))"
    r"[^，。！？；：、（）()【】「」在着\n]{0,6}"
)
_PLACE_NAME_SPLIT_RE = re.compile(r"[·•/—\-]+")


def _build_place_room_match_names(valid_rooms: dict[str, dict[str, Any]]) -> list[str]:
    """Build dynamic place/room match terms from the currently active world's enabled rooms."""
    names: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        cleaned = str(raw or "").strip()
        if len(cleaned) >= 2 and cleaned not in seen:
            seen.add(cleaned)
            names.append(cleaned)

    for info in valid_rooms.values():
        rname = str(info.get("room_name") or "").strip()
        pname = str(info.get("place_name") or "").strip()
        _add(rname)
        _add(pname)
        for full in (rname, pname):
            if _PLACE_NAME_SPLIT_RE.search(full):
                for seg in _PLACE_NAME_SPLIT_RE.split(full):
                    _add(seg)
    return names


def _match_place_movement_trigger(text: str, place_room_names: Iterable[str]) -> str | None:
    """Match movement-verb + room/place combinations without triggering on bare static mentions."""
    present_names: list[str] = []
    seen: set[str] = set()
    for name in place_room_names:
        cleaned = (name or "").strip()
        if len(cleaned) >= 2 and cleaned not in seen and cleaned in text:
            seen.add(cleaned)
            present_names.append(cleaned)
    if not present_names:
        return None
    present_names.sort(key=len, reverse=True)
    names_alt = "|".join(re.escape(n) for n in present_names)
    move_place_match = re.search(f"{_REPLY_PLACE_MOVE_PREFIX}(?:{names_alt})", text)
    if move_place_match:
        return f"place_move:{move_place_match.group(0)}"
    return None


def _match_schedule_revision_trigger(
    text: str,
    place_room_names: Iterable[str] = (),
    *,
    allow_bare_place_names: bool = True,
    include_user_summon: bool = True,
    include_phone_cross_room_summon: bool = False,
    include_user_promise_notify: bool = True,
) -> str | None:
    """Return the first matched 0ms intent trigger tag, or None for pure chitchat.

    When ``allow_bare_place_names`` is False (used for character replies), bare static room/place
    mentions (e.g. '正在客厅看画册') are ignored unless paired with an explicit movement verb.
    """
    if not text or not text.strip():
        return None

    for kw in _SCHEDULE_TIME_KEYWORDS:
        if kw in text:
            return f"time:{kw}"
    for kw in _SCHEDULE_ACTION_KEYWORDS:
        if kw in text:
            return f"action:{kw}"
    move_match = _SCHEDULE_MOVEMENT_RE.search(text)
    if move_match:
        return f"movement:{move_match.group(0)}"
    if include_user_summon:
        for kw in _USER_SUMMON_KEYWORDS:
            if kw in text:
                return f"summon:{kw}"
        dir_match = _USER_DIRECTIONAL_SUMMON_RE.search(text)
        if dir_match:
            return f"summon:{dir_match.group(0)}"
    if include_phone_cross_room_summon:
        phone_match = _PHONE_CROSS_ROOM_SUMMON_RE.search(text)
        if phone_match:
            return f"phone_summon:{phone_match.group(0)}"
    clock_match = _EXPLICIT_CLOCK_RE.search(text)
    if clock_match:
        return f"clock:{clock_match.group(0)}"

    place_move = _match_place_movement_trigger(text, place_room_names)
    if place_move is not None:
        return place_move

    if allow_bare_place_names:
        for name in place_room_names:
            cleaned = (name or "").strip()
            if len(cleaned) >= 2 and cleaned in text:
                return f"place_room:{cleaned}"

    if include_user_promise_notify and has_user_promise_notify_cue(text, ""):
        return "user_promise_notify"

    return None


_INNER_MONOLOGUE_BLOCK_RE = re.compile(r"【[^【】]*】")

_COMPANION_USER_ACTIVITY_PHRASES: tuple[str, ...] = (
    "和用户一起",
    "与用户一起",
    "跟用户一起",
    "陪用户",
    "被用户抱",
    "被抱下楼",
    "被抱去",
    "一起下楼",
    "一起上楼",
    "一起去",
    "一起回",
)


def strip_inner_monologue_blocks(text: str) -> str:
    """Strip character inner-monologue blocks wrapped in 【...】 (up to 16 passes for nested brackets)."""
    if not isinstance(text, str) or not text:
        return ""
    current = text
    for _ in range(16):
        updated = _INNER_MONOLOGUE_BLOCK_RE.sub("", current)
        if updated == current:
            break
        current = updated
    return current.strip()


def _parse_bool_flag(raw: Any) -> bool:
    """Parse flexible boolean flags (`True`, `1`, `'true'`/`'1'`/`'yes'`) conservatively."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw == 1
    if isinstance(raw, str):
        return raw.strip().lower() in ("true", "1", "yes")
    return False


def _is_companion_with_user_revision(companions: Sequence[str], activity: str) -> bool:
    """Return True if a revision implies moving or acting together with the user."""
    for comp in companions or ():
        if str(comp or "").strip().lower() == "user":
            return True
    act = str(activity or "").strip()
    if not act:
        return False
    return any(phrase in act for phrase in _COMPANION_USER_ACTIVITY_PHRASES)


def _detect_in_person_joint_move_cue(user_text: str, reply_text: str) -> str | None:
    """Return matched joint-move cue if same-room in-person dialogue indicates going together with user."""
    cleaned_reply = strip_inner_monologue_blocks(reply_text or "")
    for sample in (user_text or "", cleaned_reply):
        if not sample:
            continue
        for phrase in _IN_PERSON_JOINT_MOVE_PHRASES:
            if phrase in sample:
                return phrase
        match = _IN_PERSON_JOINT_MOVE_RE.search(sample)
        if match:
            return match.group(0)
    return None


def _resolve_room_id_from_raw(
    raw_target: str,
    valid_rooms: dict[str, dict[str, Any]],
    *,
    user_room_id: str | None = None,
    allow_user_alias: bool = False,
) -> tuple[str | None, str]:
    """Resolve an active-world enabled room_id from an ID, optional user alias, or exact unique Chinese name.

    Returns ``(resolved_room_id, reason_or_via)``. Ambiguous duplicate room names are never guessed.
    """
    raw = str(raw_target or "").strip()
    if not raw:
        return None, "empty_room"
    if allow_user_alias and raw.lower() in ("user", "current_user", "user_room"):
        clean_ur = str(user_room_id or "").strip()
        if clean_ur and clean_ur in valid_rooms:
            return clean_ur, "user_alias"
        return None, "invalid_user_room"
    if raw in valid_rooms:
        return raw, "exact_id"
    raw_lower = raw.lower()
    lower_hits = [rid for rid in valid_rooms if rid.lower() == raw_lower]
    if len(lower_hits) == 1:
        return lower_hits[0], "case_insensitive_id"

    norm_raw = _ROOM_LABEL_SEP_RE.sub("", raw)
    full_hits: list[str] = []
    for rid, info in valid_rooms.items():
        pname = str(info.get("place_name") or "").strip()
        rname = str(info.get("room_name") or "").strip()
        if not rname:
            continue
        if pname and _ROOM_LABEL_SEP_RE.sub("", f"{pname}{rname}") == norm_raw:
            full_hits.append(rid)
    if len(full_hits) == 1:
        return full_hits[0], "exact_place_room_name"
    if len(full_hits) > 1:
        logger.warning(
            "Ambiguous place+room name %r matched multiple rooms %s; refusing to guess",
            raw,
            full_hits,
        )
        return None, "ambiguous_room_name"

    name_hits = [
        rid
        for rid, info in valid_rooms.items()
        if str(info.get("room_name") or "").strip() == raw
    ]
    if len(name_hits) == 1:
        return name_hits[0], "exact_room_name"
    if len(name_hits) > 1:
        logger.warning(
            "Ambiguous room name %r matched multiple rooms %s; refusing to guess",
            raw,
            name_hits,
        )
        return None, "ambiguous_room_name"
    return None, "invalid_room"


def _supports_disable_thinking_kwarg(complete_fn: Any) -> bool:
    """Return True when ``complete_fn`` accepts ``disable_thinking`` or ``**kwargs``."""
    try:
        sig = inspect.signature(complete_fn)
        return "disable_thinking" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return True


def _match_reply_schedule_revision_trigger(
    reply_content: str,
    place_room_names: Iterable[str] = (),
    *,
    user_text: str = "",
) -> str | None:
    """0ms trigger detector for character replies (requires explicit intent, promise notify, or movement+place)."""
    cleaned_reply = strip_inner_monologue_blocks(reply_content)
    if not cleaned_reply:
        return None
    base_hit = _match_schedule_revision_trigger(
        cleaned_reply,
        place_room_names,
        allow_bare_place_names=False,
        include_user_summon=False,
        include_phone_cross_room_summon=False,
        include_user_promise_notify=False,
    )
    if base_hit is not None:
        return base_hit
    for kw in _REPLY_SUMMON_KEYWORDS:
        if kw in cleaned_reply:
            return f"reply_summon:{kw}"
    reply_re_hit = _REPLY_SUMMON_RE.search(cleaned_reply)
    if reply_re_hit:
        return f"reply_summon:{reply_re_hit.group(0)}"
    if has_user_promise_notify_cue(user_text, cleaned_reply):
        return "user_promise_notify"
    return None


def needs_schedule_revision(
    text: str,
    place_room_names: Iterable[str] = (),
    *,
    reply_content: str = "",
    channel: str | None = None,
    is_cross_room: bool = False,
) -> bool:
    """0ms local rule pre-filter detecting whether user_text or reply_content may alter schedule/outfit.

    Returns False for pure chitchat and static RP room descriptions (0 LLM calls).
    """
    is_phone_cross_room = str(channel or "").strip().lower() == "phone" and bool(is_cross_room)
    if (
        _match_schedule_revision_trigger(
            text,
            place_room_names,
            include_phone_cross_room_summon=is_phone_cross_room,
        )
        is not None
    ):
        return True
    if (
        reply_content
        and _match_reply_schedule_revision_trigger(reply_content, place_room_names, user_text=text) is not None
    ):
        return True
    return False


# ---------------------------------------------------------------------------
# 15-Minute Sub-Slot Formatting, Lookup & Live State Sync Primitives
# ---------------------------------------------------------------------------


def floor_quarter_minute(minute: int) -> int:
    """Snap a minute value (clamped to 0..59) down to its 15-minute quarter boundary (0/15/30/45)."""
    return (max(0, min(59, int(minute))) // 15) * 15


def format_slot_time_label(hour: int, start_minute: int = 0, duration_minutes: int = 60) -> str:
    """Render 'HH:00' for full-hour slots, or 'HH:MM–HH:MM' for sub-hour segments."""
    h = int(hour)
    sm = int(start_minute)
    dm = int(duration_minutes)
    if sm == 0 and dm == 60:
        return f"{h:02d}:00"
    end_total = sm + dm
    if end_total >= 60:
        end_str = f"{h + 1:02d}:00"
    else:
        end_str = f"{h:02d}:{end_total:02d}"
    return f"{h:02d}:{sm:02d}–{end_str}"


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(key, default)
    try:
        val = row[key]
        return default if val is None and key in ("start_minute", "duration_minutes") else val
    except (KeyError, IndexError, TypeError):
        return default


async def _conn_fetchone(conn: Any, sql: str, params: tuple[Any, ...] = ()) -> Any:
    if hasattr(conn, "fetchone"):
        return await conn.fetchone(sql, params)
    async with conn.execute(sql, params) as cur:
        return await cur.fetchone()


async def _conn_fetchall(conn: Any, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
    if hasattr(conn, "fetchall"):
        return list(await conn.fetchall(sql, params))
    async with conn.execute(sql, params) as cur:
        return list(await cur.fetchall())


# ---------------------------------------------------------------------------
# Companion Identity Normalization & Peer Detach Helpers
# ---------------------------------------------------------------------------

DEFAULT_PEER_REWRITE_TIMEOUT_SECONDS: float = 20.0
DEFAULT_COORDINATED_CHAR_TIMEOUT_SECONDS: float = 150.0
_ASCII_TOKEN_RE = re.compile(r"^[A-Za-z0-9_]+$")
_SOLO_FRAGMENT_FALLBACK_ACTS: frozenset[str] = frozenset(
    {
        "聊天",
        "闲聊",
        "谈心",
        "说话",
        "聊聊",
        "说说话",
        "见面",
        "碰面",
        "汇合",
        "会合",
        "约会",
        "相处",
        "一起相处",
        "一起",
        "一块",
        "一块儿",
        "一同",
        "共同",
        "待着",
        "待会儿",
        "待一会",
        "玩",
        "玩耍",
        "逛",
        "陪伴",
        "陪着",
        "同行",
    }
)


async def _load_character_identity_index(
    db_or_conn: Any,
    *,
    enabled_only: bool = False,
) -> dict[str, Any]:
    """Load character identity index (id, name, unique aliases) for companion normalization & peer matching.

    Rules:
    - Exact ``id`` (case-insensitive fallback) always maps canonically to itself.
    - ``name`` maps to ``id`` when unique across characters (never collides with another character's id/name).
    - ``alias`` (from ``characters.aliases_json``) maps to ``id`` only when unique across all characters
      and not colliding with another character's ``id`` or ``name`` (or ``"user"``).
    - Colliding names/aliases are recorded in ``ambiguous_tokens`` and excluded from unique lookup.
    - Pass ``enabled_only=True`` during active planning/revision so disabled/archived residents' names
      or aliases are never matched into other residents' newly planned companion schedules.
    """
    sql = (
        "SELECT id, name, aliases_json FROM characters WHERE enabled = 1 ORDER BY sort_order ASC, id ASC"
        if enabled_only
        else "SELECT id, name, aliases_json FROM characters ORDER BY sort_order ASC, id ASC"
    )
    rows = await _conn_fetchall(db_or_conn, sql)
    by_id: dict[str, dict[str, Any]] = {}
    id_lower_to_id: dict[str, str] = {}
    name_owners: dict[str, set[str]] = {}
    alias_owners: dict[str, set[str]] = {}
    raw_aliases_by_id: dict[str, list[str]] = {}

    for row in rows:
        cid = str(_row_get(row, "id", "") or "").strip()
        if not cid:
            continue
        name = str(_row_get(row, "name", "") or "").strip()
        raw_aliases = _parse_json_list(_row_get(row, "aliases_json", "[]"))
        aliases: list[str] = []
        seen_a: set[str] = set()
        for item in raw_aliases:
            if not isinstance(item, str):
                continue
            tok = item.strip()
            if not tok:
                continue
            tok_low = tok.lower()
            if tok_low == "user" or tok_low in seen_a:
                continue
            seen_a.add(tok_low)
            aliases.append(tok)

        by_id[cid] = {
            "id": cid,
            "name": name,
            "aliases": aliases,
            "unique_aliases": [],
            "match_tokens": [],
        }
        id_lower_to_id[cid.lower()] = cid
        if name and name.lower() != "user":
            name_owners.setdefault(name.lower(), set()).add(cid)
        raw_aliases_by_id[cid] = aliases
        for alias in aliases:
            alias_owners.setdefault(alias.lower(), set()).add(cid)

    token_to_id: dict[str, str] = {}
    ambiguous_tokens: set[str] = set()

    # 1. Exact IDs have highest precedence
    for cid_low, cid in id_lower_to_id.items():
        token_to_id[cid_low] = cid

    # 2. Unique names
    for name_low, owners in name_owners.items():
        if len(owners) > 1:
            ambiguous_tokens.add(name_low)
            logger.debug(
                "companion identity index skipped colliding character name=%r owners=%s",
                name_low,
                sorted(owners),
            )
            continue
        if name_low in id_lower_to_id:
            continue
        owner_cid = next(iter(owners))
        token_to_id[name_low] = owner_cid

    # 3. Unique aliases (must not collide across multiple characters or another character's id/name)
    for cid, aliases in raw_aliases_by_id.items():
        unique_aliases: list[str] = []
        for alias in aliases:
            a_low = alias.lower()
            if a_low == "user":
                continue
            if a_low in id_lower_to_id and id_lower_to_id[a_low] != cid:
                ambiguous_tokens.add(a_low)
                logger.debug(
                    "companion identity index skipped alias colliding with another character id: alias=%r char=%s",
                    alias,
                    cid,
                )
                continue
            n_owners = name_owners.get(a_low)
            if n_owners is not None and n_owners != {cid}:
                ambiguous_tokens.add(a_low)
                logger.debug(
                    "companion identity index skipped alias colliding with another character name: alias=%r char=%s owners=%s",
                    alias,
                    cid,
                    sorted(n_owners),
                )
                continue
            a_owners = alias_owners.get(a_low, set())
            if len(a_owners) > 1:
                ambiguous_tokens.add(a_low)
                logger.debug(
                    "companion identity index skipped colliding alias=%r owners=%s",
                    alias,
                    sorted(a_owners),
                )
                continue
            unique_aliases.append(alias)
            token_to_id.setdefault(a_low, cid)

        info = by_id[cid]
        info["unique_aliases"] = unique_aliases

        # Text match tokens: unique name (len >= 2) + unique aliases (len >= 2), longest-first
        match_tokens: list[str] = []
        seen_mt: set[str] = set()
        cand_name = info["name"]
        if cand_name and len(cand_name) >= 2 and cand_name.lower() not in ambiguous_tokens:
            match_tokens.append(cand_name)
            seen_mt.add(cand_name.lower())
        for ua in unique_aliases:
            if len(ua) >= 2 and ua.lower() not in seen_mt:
                match_tokens.append(ua)
                seen_mt.add(ua.lower())
        match_tokens.sort(key=len, reverse=True)
        info["match_tokens"] = match_tokens

    return {
        "by_id": by_id,
        "id_lower_to_id": id_lower_to_id,
        "token_to_id": token_to_id,
        "ambiguous_tokens": ambiguous_tokens,
    }


def _resolve_companion_token(raw_token: Any, identity_index: dict[str, Any]) -> str:
    """Resolve a single companion token to 'user', canonical character_id, or preserved custom string."""
    if not isinstance(raw_token, str):
        raw_token = str(raw_token or "")
    tok = raw_token.strip()
    if not tok:
        return ""
    tok_low = tok.lower()
    if tok_low == "user":
        return "user"
    by_id = identity_index.get("by_id") or {}
    if tok in by_id:
        return tok
    id_lower_to_id = identity_index.get("id_lower_to_id") or {}
    if tok_low in id_lower_to_id:
        return str(id_lower_to_id[tok_low])
    token_to_id = identity_index.get("token_to_id") or {}
    if tok_low in token_to_id:
        return str(token_to_id[tok_low])
    return tok


def _normalize_companion_tokens(
    raw_companions: Any,
    identity_index: dict[str, Any],
    *,
    self_char_id: str | None = None,
) -> list[str]:
    """Normalize companion_with entries into canonical character IDs while preserving 'user' and custom strings.

    - Keeps ``"user"`` verbatim.
    - Maps matching character ``id`` / unique ``name`` / unique ``alias`` to canonical ``character_id``.
    - Leaves colliding/ambiguous aliases unmapped (preserved verbatim, avoiding mis-binding).
    - Drops ``self_char_id`` to prevent self-companion loops.
    - Preserves unknown custom strings, deduplicated in original order.
    """
    if raw_companions is None:
        return []
    if isinstance(raw_companions, str):
        items: list[Any] = _parse_json_list(raw_companions)
    elif isinstance(raw_companions, (list, tuple)):
        items = list(raw_companions)
    else:
        return []

    clean_self = str(self_char_id).strip() if self_char_id else None
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item is None:
            continue
        resolved = _resolve_companion_token(item, identity_index)
        if not resolved:
            continue
        if clean_self and resolved == clean_self:
            logger.debug(
                "_normalize_companion_tokens dropped self-reference token=%r for self_char_id=%s",
                item,
                clean_self,
            )
            continue
        if resolved not in seen:
            seen.add(resolved)
            result.append(resolved)
    return result


def _companion_tokens_contain_character(
    raw_companions: Any,
    target_char_id: str,
    identity_index: dict[str, Any],
) -> bool:
    """Return True iff raw_companions contains target_char_id (via id, unique name, or unique alias)."""
    clean_target = str(target_char_id or "").strip()
    if not clean_target:
        return False
    normalized = _normalize_companion_tokens(raw_companions, identity_index)
    return clean_target in normalized


def _remove_character_from_companions(
    raw_companions: Any,
    departed_char_id: str,
    identity_index: dict[str, Any],
    *,
    self_char_id: str | None = None,
) -> tuple[list[str], bool]:
    """Remove all tokens resolving to departed_char_id and normalize remaining companions."""
    clean_departed = str(departed_char_id or "").strip()
    if raw_companions is None:
        return [], False
    items = _parse_json_list(raw_companions) if isinstance(raw_companions, str) else list(raw_companions)
    clean_self = str(self_char_id).strip() if self_char_id else None
    cleaned: list[str] = []
    seen: set[str] = set()
    removed = False
    for item in items:
        if item is None:
            continue
        resolved = _resolve_companion_token(item, identity_index)
        if not resolved:
            continue
        if clean_departed and resolved == clean_departed:
            removed = True
            continue
        if clean_self and resolved == clean_self:
            continue
        if resolved not in seen:
            seen.add(resolved)
            cleaned.append(resolved)
    return cleaned, removed


def _get_character_text_match_tokens(character_id: str, identity_index: dict[str, Any]) -> list[str]:
    """Return length-descending text match tokens (unique name >=2 chars + unique aliases >=2 chars)."""
    info = (identity_index.get("by_id") or {}).get(character_id)
    if not info:
        return []
    return list(info.get("match_tokens") or [])


def _compile_token_pattern(token: str) -> re.Pattern[str]:
    if _ASCII_TOKEN_RE.match(token):
        return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", re.IGNORECASE)
    return re.compile(re.escape(token))


def _text_mentions_any_token(text: str, tokens: Sequence[str]) -> bool:
    if not text or not tokens:
        return False
    for tok in tokens:
        if not tok or len(tok) < 2:
            continue
        if _ASCII_TOKEN_RE.match(tok):
            if _compile_token_pattern(tok).search(text):
                return True
        elif tok in text:
            return True
    return False


def _strip_departed_companion_text(
    activity: str,
    detail_note: str,
    tokens: Sequence[str],
    *,
    room_name: str = "",
) -> tuple[str, str]:
    """Deterministic Step 1 cleanup removing references to a departed companion from activity & detail_note.

    Guarantees:
    - Never returns an empty activity (falls back to a natural solo activity in ``room_name``).
    - Returned activity and detail_note never retain any token from ``tokens``.
    - Clears ``detail_note`` when strongly bound to the departed companion.
    """
    valid_tokens = sorted(
        {str(t).strip() for t in tokens if isinstance(t, str) and len(t.strip()) >= 2},
        key=len,
        reverse=True,
    )
    fallback_activity = (
        f"独自在{room_name.strip()}休息片刻"
        if room_name and room_name.strip()
        else "独自在房间休息片刻"
    )
    orig_act = str(activity or "").strip()
    orig_detail = str(detail_note or "").strip()

    if not valid_tokens:
        return (orig_act or fallback_activity), orig_detail

    tok_alternatives = [
        (rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])" if _ASCII_TOKEN_RE.match(t) else re.escape(t))
        for t in valid_tokens
    ]
    tok_group = "(?:" + "|".join(tok_alternatives) + ")"

    # --- Clean activity ---
    if not _text_mentions_any_token(orig_act, valid_tokens):
        cleaned_act = orig_act or fallback_activity
    else:
        cleaned = orig_act
        # 1. Preserve peer co-companions in lists: "和苏晴、米娅一起" -> "和米娅一起", "和米娅、苏晴一起" -> "和米娅一起"
        cleaned = re.sub(
            rf"(?<=[和跟与同陪拉约找携]){tok_group}\s*(?:[、]|以及|还有)\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            rf"\s*(?:[、]|以及|还有)\s*{tok_group}",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        # 2. Strip companion preposition/verb phrases: "和B一起 / 跟B / 与B / 陪B / 偶遇B / 拉着B"
        cleaned = re.sub(
            rf"(?:正在|正|继续|顺便|约好)?(?:和|跟|与|同|陪着?|拉着?|约着?|找|叫上|带上|携|偶遇|碰见|遇到)\s*{tok_group}\s*(?:一起|一块儿?|一同|共同|并肩|顺便|并|边走边)?",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        # 3. If token still remains (e.g., "等B过来，先看书" or "给B泡茶"), drop clauses mentioning B
        if _text_mentions_any_token(cleaned, valid_tokens):
            clauses = [c.strip() for c in re.split(r"[，,；;。！？!?\n]+", cleaned) if c.strip()]
            kept_clauses = [c for c in clauses if not _text_mentions_any_token(c, valid_tokens)]
            cleaned = "，".join(kept_clauses)

        # 4. Polish residual glue words & punctuation
        cleaned = re.sub(
            r"^(?:一起|一块儿?|一同|共同|并肩|并且|并|顺便|继续|的|地|着|[，,、；;。：:\s])+",
            "",
            cleaned,
        )
        cleaned = re.sub(r"(?:[，,、；;：:\s]|以及|还有|和|跟|与)+$", "", cleaned)
        cleaned = re.sub(r"[，,、；;]{2,}", "，", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

        # Remove dangling "一起/一块/一同" when no remaining companion preposition exists
        if cleaned and not re.search(r"[和跟与同陪]", cleaned):
            cleaned = re.sub(r"(?:一起|一块儿?|一同|共同|并肩)", "", cleaned).strip()
            cleaned = re.sub(r"^[，,、；;。：:\s]+|[，,、；;：:\s]+$", "", cleaned)

        core = re.sub(r"[\s，,。；;、！？!?:：\-—~～·()（）【】「」]+", "", cleaned)
        has_other_companion_hint = bool(re.search(r"[和跟与同陪]", cleaned))
        if (
            not cleaned
            or len(core) < 2
            or _text_mentions_any_token(cleaned, valid_tokens)
            or (not has_other_companion_hint and core in _SOLO_FRAGMENT_FALLBACK_ACTS)
        ):
            cleaned_act = fallback_activity
        else:
            cleaned_act = _truncate_clean(cleaned, 60) or fallback_activity

    # --- Clean detail_note ---
    if not orig_detail or not _text_mentions_any_token(orig_detail, valid_tokens):
        cleaned_detail = orig_detail
    else:
        clauses = [c.strip() for c in re.split(r"[。！？!?;；\n]+", orig_detail) if c.strip()]
        kept = [c for c in clauses if not _text_mentions_any_token(c, valid_tokens)]
        joined = "；".join(kept).strip()
        detail_core = re.sub(r"[\s，,。；;、！？!?:：\-—~～·()（）【】「」]+", "", joined)
        if not joined or len(detail_core) < 4 or _text_mentions_any_token(joined, valid_tokens):
            cleaned_detail = ""
        else:
            cleaned_detail = _truncate_clean(joined, 120)

    return cleaned_act, cleaned_detail


def _split_interval_into_hour_windows(
    local_date: str,
    hour: int,
    start_minute: int,
    duration_minutes: int,
) -> list[tuple[str, int, int, int]]:
    """Split an arbitrary (local_date, hour, start_minute, duration_minutes) into per-hour [sm, sm+dm) windows."""
    if duration_minutes <= 0:
        return []
    base_date = date.fromisoformat(local_date)
    total_start = int(hour) * 60 + int(start_minute)
    total_end = total_start + int(duration_minutes)
    windows: list[tuple[str, int, int, int]] = []
    cursor = total_start
    while cursor < total_end:
        day_offset, min_in_day = divmod(cursor, 1440)
        win_hour, win_sm = divmod(min_in_day, 60)
        next_hour_boundary = ((cursor // 60) + 1) * 60
        seg_end = min(total_end, next_hour_boundary)
        win_dm = seg_end - cursor
        if win_dm > 0:
            win_date = (base_date + timedelta(days=day_offset)).isoformat()
            windows.append((win_date, win_hour, win_sm, win_dm))
        cursor = seg_end
    return windows


def _collect_overlapping_peer_detach_specs(
    before_segs: Sequence[dict[str, Any]],
    written_segs: Sequence[dict[str, Any]],
    *,
    local_date: str,
    hour: int,
    new_room_id: str | None,
    new_companions: Sequence[str],
    identity_index: dict[str, Any],
    self_char_id: str,
) -> list[dict[str, Any]]:
    """Build per-overlap peer detach specs from upsert_hour_segment before/written segments."""
    clean_new_room = str(new_room_id).strip() if new_room_id else None
    new_comp_norm = _normalize_companion_tokens(new_companions, identity_index, self_char_id=self_char_id)
    new_peer_set = {tok for tok in new_comp_norm if tok != "user"}
    specs: list[dict[str, Any]] = []

    for wseg in written_segs:
        w_sm = int(wseg.get("start_minute") or 0)
        w_dm = int(wseg.get("duration_minutes") or 60)
        w_end = w_sm + w_dm
        matched_any_before = False
        for bseg in before_segs:
            b_sm = int(bseg.get("start_minute") or 0)
            b_dm = int(bseg.get("duration_minutes") or 60)
            b_end = b_sm + b_dm
            ov_sm = max(w_sm, b_sm)
            ov_end = min(w_end, b_end)
            if ov_end <= ov_sm:
                continue
            matched_any_before = True
            b_old_room = str(bseg.get("room_id")).strip() if bseg.get("room_id") else None
            raw_b_comp = bseg.get("companion_with_json")
            if raw_b_comp is None:
                raw_b_comp = bseg.get("companion_with", [])
            b_old_comps = _normalize_companion_tokens(raw_b_comp, identity_index, self_char_id=self_char_id)
            old_peer_set = {tok for tok in b_old_comps if tok != "user"}
            removed_peers = old_peer_set - new_peer_set
            if b_old_room != clean_new_room or removed_peers:
                specs.append(
                    {
                        "local_date": local_date,
                        "hour": int(hour),
                        "start_minute": ov_sm,
                        "duration_minutes": ov_end - ov_sm,
                        "old_room_id": b_old_room,
                        "new_room_id": clean_new_room,
                        "old_companions": b_old_comps,
                        "new_companions": new_comp_norm,
                    }
                )
        if not matched_any_before and clean_new_room is not None:
            specs.append(
                {
                    "local_date": local_date,
                    "hour": int(hour),
                    "start_minute": w_sm,
                    "duration_minutes": w_dm,
                    "old_room_id": None,
                    "new_room_id": clean_new_room,
                    "old_companions": [],
                    "new_companions": new_comp_norm,
                }
            )
    return specs


def serialize_slot_row(
    row: Any,
    *,
    has_interaction_revision: bool | None = None,
    last_revision_reason: str | None = None,
) -> dict[str, Any]:
    """Serialize a schedule_slots row/dict with full 15-minute sub-slot metadata."""
    h = int(_row_get(row, "hour", 0))
    raw_sm = _row_get(row, "start_minute", 0)
    raw_dm = _row_get(row, "duration_minutes", 60)
    sm = int(raw_sm) if raw_sm is not None else 0
    dm = int(raw_dm) if raw_dm is not None else 60

    raw_comp = _row_get(row, "companion_with_json", None)
    if raw_comp is None:
        raw_comp = _row_get(row, "companion_with", [])
    companions = [str(x) for x in _parse_json_list(raw_comp)]

    activity_val = str(_row_get(row, "activity", ""))
    detail_val = str(_row_get(row, "detail_note", "") or "")
    slot_sleep_state = infer_sleep_state(h, activity_val, detail_val)

    data: dict[str, Any] = {
        "id": int(_row_get(row, "id", 0)),
        "character_id": str(_row_get(row, "character_id", "")),
        "local_date": str(_row_get(row, "local_date", "")),
        "hour": h,
        "start_minute": sm,
        "duration_minutes": dm,
        "end_minute": sm + dm,
        "time_label": format_slot_time_label(h, sm, dm),
        "room_id": _row_get(row, "room_id", None),
        "room_name": str(_row_get(row, "room_name", "") or ""),
        "place_id": str(_row_get(row, "place_id", "") or ""),
        "place_name": str(_row_get(row, "place_name", "") or ""),
        "activity": activity_val,
        "detail_note": detail_val,
        "sleep_state": slot_sleep_state,
        "is_sleep": slot_sleep_state == "asleep",
        "companion_with": companions,
        "status": str(_row_get(row, "status", "planned")),
        "execution_receipt": _row_get(row, "execution_receipt", None),
        "source": str(_row_get(row, "source", "daily_gen")),
        "locked_by_user": bool(_row_get(row, "locked_by_user", False)),
        "updated_at": str(_row_get(row, "updated_at", "")),
    }
    if has_interaction_revision is not None:
        data["has_interaction_revision"] = bool(has_interaction_revision)
        data["last_revision_reason"] = last_revision_reason
    elif last_revision_reason is not None:
        data["last_revision_reason"] = last_revision_reason
    return data


async def get_active_slot_for_time(
    conn: Any,
    character_id: str,
    local_date: str,
    hour: int,
    minute: int,
) -> Any:
    """Return the active schedule_slots row covering (hour, minute), falling back to latest in that hour."""
    clamped_min = max(0, min(59, int(minute)))
    h = int(hour)
    row = await _conn_fetchone(
        conn,
        """
        SELECT * FROM schedule_slots
        WHERE character_id = ? AND local_date = ? AND hour = ?
          AND start_minute <= ? AND ? < (start_minute + duration_minutes)
        ORDER BY start_minute DESC
        LIMIT 1
        """,
        (character_id, local_date, h, clamped_min, clamped_min),
    )
    if row is not None:
        return row
    return await _conn_fetchone(
        conn,
        """
        SELECT * FROM schedule_slots
        WHERE character_id = ? AND local_date = ? AND hour = ?
        ORDER BY start_minute DESC
        LIMIT 1
        """,
        (character_id, local_date, h),
    )


def is_superseded_transit_payload(payload: Any) -> bool:
    """Return True when ``start_walk`` signalled a superseded/skipped race outcome rather than a real transit."""
    return isinstance(payload, dict) and bool(payload.get("superseded"))


async def cancel_walk_safe(
    transit_svc: Any,
    character_id: str,
    *,
    reason: str | None = None,
    expected_walk_id: str | None = None,
) -> Any:
    """Invoke ``transit_svc.cancel_walk`` while remaining backward-compatible with narrower stub signatures."""
    cancel_fn = getattr(transit_svc, "cancel_walk", None)
    if not callable(cancel_fn):
        return None
    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(cancel_fn)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if reason is not None and (has_var_kw or "reason" in sig.parameters):
            kwargs["reason"] = reason
        if expected_walk_id is not None and (
            has_var_kw or "expected_walk_id" in sig.parameters
        ):
            kwargs["expected_walk_id"] = expected_walk_id
    except (TypeError, ValueError):
        pass
    res = cancel_fn(character_id, **kwargs)
    if inspect.isawaitable(res):
        return await res
    return res


def invalidate_pending_walks_safe(
    transit_svc: Any,
    character_id: str,
    *,
    reason: str = "stay_in_room",
) -> None:
    """Safely invalidate any unregistered lock-free walk evaluation for ``character_id`` (T37)."""
    if transit_svc is None:
        return
    invalidate_fn = getattr(transit_svc, "invalidate_pending_walks", None)
    if not callable(invalidate_fn):
        return
    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(invalidate_fn)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if has_var_kw or "reason" in sig.parameters:
            kwargs["reason"] = reason
    except (TypeError, ValueError):
        pass
    try:
        invalidate_fn(character_id, **kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "invalidate_pending_walks failed for char=%s reason=%s err_type=%s",
            character_id,
            reason,
            type(exc).__name__,
        )


def resolve_reroute_origin_for_active_transit(
    active_transit: dict[str, Any],
    target_room_id: str,
    *,
    fallback_origin_room_id: str | None = None,
) -> tuple[str, str | None]:
    """Determine how to reroute an active transit toward ``target_room_id``.

    Returns ``("cancel_origin", None)`` when the character is still in the ``dressing`` phase
    and ``target_room_id`` returns to ``from_room_id`` (must cancel rather than synthesize a
    fake return walk from an unreached ``to_room_id``), or ``("reroute", origin_room_id)``
    with the physically accurate origin room.
    """
    phase = str(active_transit.get("phase") or "").strip().lower()
    from_room = str(active_transit.get("from_room_id") or "").strip()
    if phase == "dressing":
        if from_room and str(target_room_id) == from_room:
            return "cancel_origin", None
        origin = from_room or str(fallback_origin_room_id or "").strip()
        return "reroute", origin
    return "reroute", str(active_transit.get("to_room_id") or "").strip()


async def sync_character_state_from_slot(
    conn: Any,
    character_id: str,
    slot: Any,
    *,
    now_iso: str | None = None,
    activity_basis: str | None = None,
    defer_room_move: bool = False,
    preserve_awake_from_asleep: bool = False,
    target_preserved_sleep: str = "drowsy",
    preserve_reason: str | None = None,
) -> dict[str, Any]:
    """Atomically sync character_states (room_id, activity_text, sleep_state, activity_basis, updated_at) from a slot.

    Uses the schema-enforced sleep_state values ('asleep' / 'drowsy' / 'awake') via
    infer_sleep_state(hour, activity, detail_note), ensuring daytime deep sleep / catch-up naps
    never drain energy as awake, and returns a structured diff so callers can accurately broadcast
    character.moved / character.woke_up.

    When ``defer_room_move=True`` and an existing ``old_room_id`` differs from a non-empty ``new_room_id``,
    keeps ``character_states.room_id`` at ``old_room_id`` (avoiding premature teleportation) while
    immediately syncing ``sleep_state`` and ``updated_at``, and marks ``deferred_walk=True`` so callers
    can launch a smooth walking transit via ``CharacterTransitService.start_walk``.

    When ``preserve_awake_from_asleep=True`` and the slot infers ``'asleep'`` while the character
    is currently ``'awake'`` or ``'drowsy'``, softens the transition to ``'drowsy'`` (or preserves
    ``'awake'`` when ``old_sleep_state == 'awake'`` and ``target_preserved_sleep == 'awake'``) so
    active in-person chats or explicit user wake-ups are never abruptly locked asleep.
    """
    hour = int(_row_get(slot, "hour", 0))
    raw_room_id = _row_get(slot, "room_id", None)
    new_room_id = str(raw_room_id).strip() if raw_room_id else None
    new_activity = str(_row_get(slot, "activity", "") or "")
    new_detail_note = str(_row_get(slot, "detail_note", "") or "")
    receipt = str(_row_get(slot, "execution_receipt", "") or "").strip()
    new_sleep_state = infer_sleep_state(hour, new_activity, new_detail_note)

    if activity_basis in _VALID_ACTIVITY_BASIS:
        resolved_basis = str(activity_basis)
    else:
        resolved_basis = "confirmed" if receipt else "planned"

    ts = now_iso or utc_now_iso()

    state_row = await _conn_fetchone(
        conn,
        "SELECT room_id, activity_text, sleep_state, activity_basis FROM character_states WHERE character_id = ?",
        (character_id,),
    )
    old_room_id = str(state_row["room_id"]) if (state_row is not None and state_row["room_id"]) else None
    old_activity = str(state_row["activity_text"] or "") if state_row is not None else ""
    old_sleep_state = str(state_row["sleep_state"] or "awake") if state_row is not None else "awake"
    old_basis = str(state_row["activity_basis"] or "planned") if state_row is not None else "planned"

    sleep_preserved = False
    if (
        preserve_awake_from_asleep
        and new_sleep_state == "asleep"
        and state_row is not None
        and old_sleep_state in ("awake", "drowsy")
    ):
        desired_preserved = str(target_preserved_sleep or "drowsy").strip().lower()
        if old_sleep_state == "awake" and desired_preserved == "awake":
            new_sleep_state = "awake"
        else:
            new_sleep_state = "drowsy"
        sleep_preserved = True
        logger.info(
            "Preserved sleep_state=%s instead of slot 'asleep' during state sync: "
            "character_id=%s old_sleep_state=%s target=%s reason=%s hour=%d activity=%r",
            new_sleep_state,
            character_id,
            old_sleep_state,
            desired_preserved,
            preserve_reason or "preserve_awake_from_asleep",
            hour,
            new_activity,
        )

    room_changed = old_room_id != new_room_id
    sleep_changed = old_sleep_state != new_sleep_state
    activity_changed = old_activity != new_activity
    basis_changed = old_basis != resolved_basis
    changed = (state_row is None) or room_changed or sleep_changed or activity_changed or basis_changed
    deferred_walk = bool(
        defer_room_move
        and state_row is not None
        and old_room_id is not None
        and new_room_id is not None
        and old_room_id != new_room_id
    )

    if state_row is None:
        await conn.execute(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              sleep_state, mood_updated_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (character_id, new_room_id, new_activity, resolved_basis, new_sleep_state, ts, ts),
        )
    elif deferred_walk:
        await conn.execute(
            """
            UPDATE character_states
            SET sleep_state = ?, updated_at = ?
            WHERE character_id = ?
            """,
            (new_sleep_state, ts, character_id),
        )
    elif changed:
        await conn.execute(
            """
            UPDATE character_states
            SET room_id = ?, activity_text = ?, activity_basis = ?,
                sleep_state = ?, updated_at = ?
            WHERE character_id = ?
            """,
            (new_room_id, new_activity, resolved_basis, new_sleep_state, ts, character_id),
        )

    return {
        "character_id": character_id,
        "changed": changed,
        "room_changed": room_changed,
        "deferred_walk": deferred_walk,
        "old_room_id": old_room_id,
        "new_room_id": new_room_id,
        "sleep_changed": sleep_changed,
        "old_sleep_state": old_sleep_state,
        "new_sleep_state": new_sleep_state,
        "sleep_preserved": sleep_preserved,
        "woke_up": old_sleep_state == "asleep" and new_sleep_state in ("drowsy", "awake"),
        "activity_changed": activity_changed,
        "old_activity_text": old_activity,
        "new_activity_text": new_activity,
        "activity_basis": resolved_basis,
    }


def _assert_valid_hour_partition(segments: list[dict[str, Any]]) -> None:
    """Enforce the strict [0, 60) seamless non-overlapping 15-minute partition invariant."""
    if not segments:
        raise ValueError("Hour segment partition cannot be empty")
    cursor = 0
    for seg in segments:
        sm = int(seg["start_minute"])
        dm = int(seg["duration_minutes"])
        if sm not in VALID_START_MINUTES or dm not in VALID_DURATION_MINUTES:
            raise ValueError(f"Invalid segment grid: start_minute={sm}, duration_minutes={dm}")
        if sm != cursor:
            raise ValueError(f"Non-contiguous hour partition: expected start_minute={cursor}, got {sm}")
        if sm + dm > 60:
            raise ValueError(f"Segment exceeds hour boundary: start_minute={sm}, duration_minutes={dm}")
        cursor = sm + dm
    if cursor != 60:
        raise ValueError(f"Incomplete hour partition: ended at {cursor}, expected 60")


def _build_schedule_update_summary(
    changed_slots: list[dict[str, Any]],
    *,
    daily_outfit: str | None = None,
    home_place_id: str | None = None,
    home_place_name: str | None = None,
) -> str:
    """Build a concise human-readable summary string for schedule.updated WS payloads."""
    if changed_slots:
        first = changed_slots[0]
        label = str(first.get("time_label") or format_slot_time_label(
            int(first.get("hour", 0)),
            int(first.get("start_minute", 0)),
            int(first.get("duration_minutes", 60)),
        ))
        place_id = str(first.get("place_id") or "").strip()
        place_name = str(first.get("place_name") or "").strip()
        room_name = str(first.get("room_name") or "").strip()
        is_home = bool(
            (home_place_id and place_id == home_place_id)
            or (home_place_name and place_name == home_place_name)
            or (not home_place_id and not home_place_name and place_name == "主角的家")
        )
        if place_name and room_name and not is_home:
            loc = f"{place_name}·{room_name}"
        else:
            loc = room_name or place_name or str(first.get("room_id") or "")
        act = _truncate_clean(str(first.get("activity") or ""), 20)
        head = f"{label} · {loc}" if loc else label
        if len(changed_slots) == 1:
            return f"{head}（{act}）" if act else head
        return f"{head} 等 {len(changed_slots)} 个时段"
    if daily_outfit:
        return f"今日穿搭：{_truncate_clean(daily_outfit, 24)}"
    return ""


def should_include_self_timeline(text: str) -> bool:
    """0ms detector for whether the user is asking about the character's earlier-today timeline."""
    if not text or not text.strip():
        return False
    if any(phrase in text for phrase in _SELF_TIMELINE_DIRECT_PHRASES):
        return True
    return bool(_SELF_TIMELINE_COMBO_RE.search(text))


def _classify_sleep_text(raw_text: str, *, is_night_hour: bool) -> tuple[str | None, str]:
    """Classify a single schedule text field into ``(sleep_state | None, strength)``."""
    text = (raw_text or "").strip()
    if not text:
        return None, "neutral"

    awake_scan = _NEGATED_WAKEUP_RE.sub(" ", text)
    awake_scan = _SLEEP_TO_NATURAL_WAKE_RE.sub(" ", awake_scan)
    awake_scan = _NEGATED_AWAKE_ACTIVITY_RE.sub(" ", awake_scan)
    if any(kw in awake_scan for kw in _WAKEUP_KEYWORDS):
        return "awake", "wakeup"
    if any(kw in awake_scan for kw in _AWAKE_ACTIVITY_KEYWORDS):
        return "awake", "activity"

    has_groggy_unwoken = "没睡醒" in text
    has_explicit_not_asleep = bool(_EXPLICIT_NOT_ASLEEP_RE.search(text))
    sleep_scan = _SLEEP_FALSE_POSITIVE_RE.sub(" ", text)
    has_pre_sleep = bool(_PRE_SLEEP_RE.search(sleep_scan))
    asleep_scan = _PRE_SLEEP_RE.sub(" ", sleep_scan) if has_pre_sleep else sleep_scan

    if any(kw in asleep_scan for kw in _ASLEEP_STRONG_KEYWORDS):
        return "asleep", "strong"
    if any(kw in asleep_scan for kw in _ASLEEP_NAP_KEYWORDS):
        return "asleep", "nap"

    if has_groggy_unwoken or has_pre_sleep or any(kw in sleep_scan for kw in _DROWSY_KEYWORDS):
        return "drowsy", "drowsy"

    if any(kw in awake_scan for kw in _COMPANION_INTERACTION_KEYWORDS):
        return "awake", "companion"

    if (
        is_night_hour
        and not has_explicit_not_asleep
        and any(kw in asleep_scan for kw in _ASLEEP_NIGHT_FALLBACK_KEYWORDS)
    ):
        return "asleep", "night_fallback"

    if (
        is_night_hour
        and not has_explicit_not_asleep
        and any(kw in sleep_scan for kw in _DROWSY_NIGHT_REST_KEYWORDS)
    ):
        return "drowsy", "night_rest"

    return None, "neutral"


def infer_sleep_state(hour: int, activity: str, detail_note: str = "") -> str:
    """Infer normalized sleep_state ('asleep' | 'drowsy' | 'awake') across all 0..23 hours.

    - Recognizes explicit sleep/nap/catch-up terms at any hour (0..23) so daytime deep sleep,
      naps, and night-owl morning sleep are never misclassified as 'awake'.
    - Excludes non-sleep compounds (睡衣/睡醒/睡眠面膜/失眠/休息区) and explicit awake activities
      (起床/洗漱/换衣服/刷手机/看书/吃饭/洗澡) before evaluating sleep/drowsy cues.
    - Recognizes pre-sleep/drowsy states (睡前/准备睡/犯困/困倦/打哈欠/赖床) as 'drowsy'.
    - Preserves late-night (hour <= 7 or hour >= 22) soft rest fallback without misclassifying
      explicit night-owl awake slots.
    """
    try:
        h = int(hour) % 24
    except (TypeError, ValueError):
        h = 12
    is_night_hour = h <= 7 or h >= 22

    act_state, act_strength = _classify_sleep_text(activity, is_night_hour=is_night_hour)
    note_state, note_strength = _classify_sleep_text(detail_note, is_night_hour=is_night_hour)

    if act_state == "awake":
        return "awake"

    if act_state == "asleep":
        if act_strength == "nap" and note_state == "awake":
            return "awake"
        if act_strength == "night_fallback" and note_state in ("awake", "drowsy"):
            return note_state
        return "asleep"

    if act_state == "drowsy":
        if note_state == "awake":
            return "awake"
        if note_state == "asleep" and note_strength in ("strong", "nap"):
            return "asleep"
        return "drowsy"

    if note_state in _VALID_SLEEP_STATES:
        return note_state
    return "awake"


def is_sleep_slot(hour: int, activity: str, detail_note: str = "") -> bool:
    """Determine whether a schedule slot represents an actively asleep state."""
    return infer_sleep_state(hour, activity, detail_note) == "asleep"


async def extract_recent_repeat_motifs(
    db: Database,
    character_id: str,
    local_date: str,
    days: int = 3,
) -> list[str]:
    """Scan recent N days of schedule_slots for repeated food/activity motifs (count >= 2)."""
    if days <= 0:
        return []
    try:
        anchor = date.fromisoformat(local_date)
    except ValueError:
        return []

    start_date = (anchor - timedelta(days=days)).isoformat()
    rows = await db.fetchall(
        """
        SELECT local_date, hour, start_minute, activity, detail_note
        FROM schedule_slots
        WHERE character_id = ? AND local_date >= ? AND local_date < ?
        ORDER BY local_date DESC, hour ASC, start_minute ASC
        """,
        (character_id, start_date, local_date),
    )
    if not rows:
        return []

    # Deduplicate tokens per (local_date, hour) so split 15-min sub-slots don't inflate repeat counts
    tokens_by_day_hour: dict[tuple[str, int], set[str]] = {}
    for row in rows:
        combined = f"{row['activity'] or ''} {row['detail_note'] or ''}".strip()
        if not combined:
            continue
        day_hour_key = (str(row["local_date"]), int(row["hour"]))
        slot_tokens = tokens_by_day_hour.setdefault(day_hour_key, set())
        for m in _MOTIF_VERB_PHRASE_RE.finditer(combined):
            phrase = m.group(1).strip()
            if len(phrase) >= 2 and phrase not in _MOTIF_STOPWORDS:
                slot_tokens.add(phrase)
        if _HAS_JIEBA:
            for tok in jieba.lcut(combined):
                cleaned = tok.strip()
                if len(cleaned) >= 2 and _MOTIF_CN_TOKEN_RE.fullmatch(cleaned) and cleaned not in _MOTIF_STOPWORDS:
                    slot_tokens.add(cleaned)
        else:
            for tok in _MOTIF_CN_TOKEN_RE.findall(combined):
                if tok not in _MOTIF_STOPWORDS:
                    slot_tokens.add(tok)

    counts: Counter[str] = Counter()
    for slot_tokens in tokens_by_day_hour.values():
        for tok in slot_tokens:
            counts[tok] += 1

    # Deduplicate substrings covered by a longer motif with the same or higher count
    candidates = [(tok, cnt) for tok, cnt in counts.most_common() if cnt >= 2]
    repeated: list[str] = []
    for tok, cnt in candidates:
        if any(tok != other and tok in other and other_cnt >= cnt for other, other_cnt in candidates):
            continue
        repeated.append(tok)
    return repeated[:15]


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {}
    except Exception:
        return {}


def _parse_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if not raw or not isinstance(raw, str):
        return []
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except Exception:
        return []


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Tolerantly extract a JSON object from LLM text (strips markdown fences/prose)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response")

    # Strip ```json ... ``` or ``` ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: scan for outermost balanced {...}
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in LLM response")
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : idx + 1]
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                    break

    raise ValueError("Failed to parse valid JSON object from LLM response")


def _truncate_clean(text: str, max_len: int) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len].rstrip()


_CREDENTIAL_PREVIEW_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._\-+/=]{8,}|sk-[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{12,})",
    re.IGNORECASE,
)

_MODERATION_REFUSAL_RE = re.compile(
    r"(?:"
    r"敏感内容|无法响应|"
    r"无法(?:满足|处理|回答|生成|提供|协助)[^。！？\n]{0,16}(?:请求|内容|需求)|"
    r"(?:违反|不符合|触及|涉及)(?:安全|内容|使用|社区|合规)(?:政策|规范|准则|规定|策略)|"
    r"内容(?:审核|风控|安全)(?:未通过|拦截|限制|拒绝)|"
    r"输入(?:的)?信息存在(?:敏感|违规|不当)|"
    r"包含(?:敏感|违规|色情|低俗|不当)内容|"
    r"请(?:检查|修改)后重新输入|"
    r"content\s+policy|content_filter|prohibited_content|moderation_blocked|safety_block|"
    r"safety\s+(?:policy|guidelines|filter)|"
    r"i\s+(?:cannot|can't|am\s+unable\s+to)\s+(?:assist|comply|fulfill|respond|generate)"
    r")",
    re.IGNORECASE,
)

DEFAULT_TRANSIENT_RETRY_BACKOFF_SECONDS: float = 2.0

_TRANSIENT_ERROR_CODES = frozenset(
    {
        "ERR_UPSTREAM_TIMEOUT",
        "ERR_UPSTREAM_NETWORK",
        "ERR_PSEUDO_SUCCESS_ERROR",
        "ERR_UPSTREAM_STREAM_ERROR",
        "ERR_LLM_STREAM_ERROR",
    }
)
_NON_RETRYABLE_ERROR_CODES = frozenset(
    {
        "ERR_UPSTREAM_RATE_LIMITED",
        "ERR_MODEL_ROUTE_UNCONFIGURED",
        "ERR_PROVIDER_SECRET_CORRUPTED",
    }
)
_TRANSIENT_ERROR_MSG_RE = re.compile(
    r"(?:readtimeout|connecttimeout|timeout|timed\s*out|response\.failed|"
    r"\b(?:500|502|503|504|520|521|522|524|408)\b|"
    r"bad\s+gateway|service\s+unavailable|gateway\s+timeout|internal\s+server\s+error|"
    r"connection\s+reset|remoteprotocolerror|overloaded|high\s+load|高负载|上游错误事件)",
    re.IGNORECASE,
)
_RATE_LIMIT_MSG_RE = re.compile(r"(?:\b429\b|rate\s*limit|too\s+many\s+requests)", re.IGNORECASE)


def _is_transient_planner_error(exc: Exception) -> bool:
    """Detect retryable transient timeout / upstream 5xx / response.failed errors (strictly 0-retry on 429)."""
    if isinstance(exc, AppError):
        if exc.code in _NON_RETRYABLE_ERROR_CODES or exc.status_code == 429:
            return False
        if exc.code in _TRANSIENT_ERROR_CODES:
            return True
        if exc.code == "ERR_UPSTREAM_HTTP":
            detail = exc.detail if isinstance(exc.detail, dict) else {}
            raw_status = detail.get("upstream_status")
            try:
                up_status = int(raw_status) if raw_status is not None else 0
            except (TypeError, ValueError):
                up_status = 0
            return up_status == 408 or up_status >= 500
        return False

    if isinstance(
        exc,
        (
            asyncio.TimeoutError,
            TimeoutError,
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
        ),
    ):
        return True

    msg = str(exc or "")
    if not msg or _RATE_LIMIT_MSG_RE.search(msg) or _is_moderation_refusal(msg):
        return False
    return bool(_TRANSIENT_ERROR_MSG_RE.search(msg))

_SFW_EXTRA_KEYWORDS_ENV = "RP_TOWN_EXTRA_SFW_KEYWORDS"
_SFW_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s+.+|【[^】]{1,40}】\s*)$")
_SFW_UNSAFE_HEADING_RE = re.compile(
    r"(?:r-?18g?|18\+|nsfw|成人(?!礼|教育|高考|大学|票|之美|版)|限级|限制级|情色|色情|露骨|擦边|"
    r"不可描述|私密亲密|亲密互动|亲密偏好|越界调教|挑逗诱惑|敏感偏好|隐私偏好)",
    re.IGNORECASE,
)
_SFW_INLINE_CREATOR_PREFIX_RE = re.compile(
    r"(?>(?:(?:r-?18g?|18\+|nsfw|成人向?|限级|限制级|情色|色情)\s{0,4}){1,4})(?=(?:画师|插画师|漫画家|画手|创作者|作者|作家|插画|漫画|作品|内容))",
    re.IGNORECASE,
)
_SFW_UNSAFE_SEGMENT_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9])r-?18g?(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])18\+(?![A-Za-z0-9])|"
    r"(?<![A-Za-z])nsfw(?![A-Za-z])|"
    r"(?<![A-Za-z])(?:explicit|erotic|adult[- ]only|mature[- ]only)(?![A-Za-z])|"
    r"成人(?!礼|教育|高考|大学|票|之美|版)|情色|色情|露骨|擦边|限级|限制级|"
    r"不可描述|私密亲密|亲密互动|亲密接触|私密描写|亲密描写|越界调教|挑逗诱惑|香艳|大尺度"
    r")",
    re.IGNORECASE,
)
_SFW_PAREN_RE = re.compile(r"（[^（）]{1,120}）|\([^()]{1,120}\)")
_SFW_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])")
_SFW_CLAUSE_SPLIT_RE = re.compile(r"[，,；;、]+")
_SFW_LABEL_PREFIX_RE = re.compile(r"^(\s*(?:[-*•]\s*)?[^：:\n]{1,18}[：:]\s*)(.*)$")


@functools.lru_cache(maxsize=16)
def _compile_extra_sfw_regex(raw_keywords: str) -> re.Pattern[str] | None:
    parts = [item.strip() for item in re.split(r"[,，;；]+", raw_keywords) if item.strip()]
    if not parts:
        return None
    deduped = sorted(set(parts), key=len, reverse=True)
    return re.compile("(?:" + "|".join(re.escape(kw) for kw in deduped) + ")", re.IGNORECASE)


def _get_extra_sfw_regex() -> re.Pattern[str] | None:
    raw = (os.environ.get(_SFW_EXTRA_KEYWORDS_ENV) or "").strip()
    if not raw:
        return None
    return _compile_extra_sfw_regex(raw)


def _matches_sfw_unsafe(
    text: str,
    *,
    extra_re: re.Pattern[str] | None = None,
    include_heading: bool = False,
) -> bool:
    if include_heading and _SFW_UNSAFE_HEADING_RE.search(text):
        return True
    if _SFW_UNSAFE_SEGMENT_RE.search(text):
        return True
    if extra_re is not None and extra_re.search(text):
        return True
    return False


def _preview_llm_text(text: str, limit: int = 160) -> str:
    """Flatten whitespace and truncate LLM output for safe diagnostic logs (redacting credentials)."""
    if not text or not isinstance(text, str):
        return ""
    cap = max(0, int(limit))
    if cap == 0:
        return ""
    cleaned = re.sub(r"\s+", " ", text.strip())
    cleaned = _CREDENTIAL_PREVIEW_RE.sub("[REDACTED]", cleaned)
    if len(cleaned) <= cap:
        return cleaned
    if cap == 1:
        return cleaned[:1]
    return cleaned[: cap - 1].rstrip() + "…"


_MODERATION_ERROR_CODE_RE = re.compile(
    r"(?:MODERATION|CONTENT_FILTER|SAFETY_BLOCK|PROHIBITED_CONTENT|CONTENT_POLICY)",
    re.IGNORECASE,
)


def _is_moderation_refusal(text: str) -> bool:
    """Detect common Chinese/English content-moderation or safety-gateway refusal messages."""
    if not text or not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped:
        return False
    if "{" in stripped and "}" in stripped and '"slots"' in stripped:
        return False
    return bool(_MODERATION_REFUSAL_RE.search(stripped))


def _is_moderation_refusal_error(exc: BaseException | None, raw_content: str = "") -> bool:
    """Detect non-retryable content-moderation refusals in either response text or raised exceptions."""
    if _is_moderation_refusal(raw_content):
        return True
    cur: BaseException | None = exc
    for _ in range(4):
        if cur is None:
            break
        if _is_moderation_refusal(str(cur)):
            return True
        if isinstance(cur, AppError):
            if _MODERATION_ERROR_CODE_RE.search(str(cur.code or "")):
                return True
            if _is_moderation_refusal(str(cur.message or "")):
                return True
            if cur.detail is not None:
                detail_str = (
                    json.dumps(cur.detail, ensure_ascii=False)
                    if isinstance(cur.detail, (dict, list))
                    else str(cur.detail)
                )
                if _is_moderation_refusal(detail_str):
                    return True
        cur = cur.__cause__
    return False


def _sanitize_sfw_text_segment(text: str, *, extra_re: re.Pattern[str] | None = None) -> str:
    """Clean one non-heading line body by stripping only mature/moderation-triggering clauses."""
    resolved_extra = extra_re if extra_re is not None else _get_extra_sfw_regex()
    working = _SFW_INLINE_CREATOR_PREFIX_RE.sub("", text)

    def _strip_unsafe_paren(match: re.Match[str]) -> str:
        seg = match.group(0)
        return "" if _matches_sfw_unsafe(seg, extra_re=resolved_extra) else seg

    working = _SFW_PAREN_RE.sub(_strip_unsafe_paren, working)

    kept_sentences: list[str] = []
    for raw_sentence in _SFW_SENTENCE_SPLIT_RE.split(working):
        sent = raw_sentence.strip()
        if not sent:
            continue
        if not _matches_sfw_unsafe(sent, extra_re=resolved_extra):
            kept_sentences.append(sent)
            continue

        trailing_punct = sent[-1] if sent[-1] in "。！？!?" else ""
        body_no_punct = sent[:-1] if trailing_punct else sent
        clauses = [c.strip() for c in _SFW_CLAUSE_SPLIT_RE.split(body_no_punct) if c.strip()]
        safe_clauses = [c for c in clauses if not _matches_sfw_unsafe(c, extra_re=resolved_extra)]
        if safe_clauses:
            kept_sentences.append("，".join(safe_clauses) + trailing_punct)

    result = "".join(kept_sentences).strip(" ，,；;、")
    result = re.sub(r"[，,]{2,}", "，", result)
    return result


def _sanitize_persona_for_sfw_retry(persona_profile: str, max_chars: int = 1600) -> str:
    """Produce a minimally-redacted SFW daily-life profile for moderation-refusal retry.

    Preserves race, profession, hair/outfit style, sleep cycle, indoor/outdoor habits, food,
    and personality cues while dropping mature/NSFW/moderation-triggering segments (plus any
    custom keywords configured via ``RP_TOWN_EXTRA_SFW_KEYWORDS``).
    Returns '' if too little meaningful text (< 40 chars) survives.
    """
    if not persona_profile or not isinstance(persona_profile, str):
        return ""
    limit = max(0, int(max_chars))
    if limit == 0:
        return ""

    extra_re = _get_extra_sfw_regex()
    kept_lines: list[tuple[bool, str]] = []  # (is_heading, text)
    skip_unsafe_section = False

    for raw_line in persona_profile.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if _SFW_HEADING_RE.match(line):
            if _matches_sfw_unsafe(line, extra_re=extra_re, include_heading=True):
                skip_unsafe_section = True
            else:
                skip_unsafe_section = False
                kept_lines.append((True, line))
            continue

        if skip_unsafe_section:
            continue

        label_match = _SFW_LABEL_PREFIX_RE.match(line)
        if label_match:
            prefix, body = label_match.group(1), label_match.group(2)
            if _matches_sfw_unsafe(prefix, extra_re=extra_re, include_heading=True):
                continue
            safe_body = _sanitize_sfw_text_segment(body, extra_re=extra_re)
            if safe_body:
                kept_lines.append((False, f"{prefix}{safe_body}"))
            continue

        safe_line = _sanitize_sfw_text_segment(line, extra_re=extra_re)
        if safe_line:
            kept_lines.append((False, safe_line))

    # Prune orphan headings that no longer have any body lines beneath them
    pruned: list[str] = []
    for idx, (is_heading, content) in enumerate(kept_lines):
        if is_heading:
            has_body = idx + 1 < len(kept_lines) and not kept_lines[idx + 1][0]
            if not has_body:
                continue
        pruned.append(content)

    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(pruned)).strip()
    if len(cleaned) < 40:
        return ""
    if len(cleaned) > limit:
        return cleaned[:limit].rstrip()
    return cleaned


_PERSONA_RULE_TAG_RE = re.compile(
    r"<(system|rules|format)\b[^>]*>[\s\S]*?</\1\s*>", re.IGNORECASE
)
_PERSONA_PROFILE_HEADING_RE = re.compile(
    r"角色设定|人物设定|人物简介|基本信息|角色信息|性格|外貌|背景故事|人物档案|"
    r"\b(?:character|profile|personality)\b", re.IGNORECASE
)
_PERSONA_RULE_HEADING_RE = re.compile(
    r"运行说明|系统规则|输出规则|输出格式|格式要求|交互规则|禁令|"
    r"\b(?:system|rules|format)\b", re.IGNORECASE
)


def _extract_persona_profile(persona_text: str, max_chars: int = 3600) -> str:
    """Extract character-focused text, preferring explicit profile tags and headings."""
    if not persona_text or not isinstance(persona_text, str):
        return ""
    limit = max(0, int(max_chars))
    if not limit:
        return ""

    role_match = _ROLE_PROFILE_RE.search(persona_text)
    if role_match and role_match.group(1).strip():
        return role_match.group(1).strip()[:limit].rstrip()

    cleaned = _OUTPUT_CONTRACT_RE.sub("", persona_text)
    cleaned = _OUTPUT_CONSTRAINTS_RE.sub("", cleaned)
    cleaned = _PERSONA_RULE_TAG_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) <= limit:
        return cleaned

    # Split Markdown documents at headings; omit rule-only sections and gather
    # profile sections even when they occur well beyond the front of an import.
    heading_re = re.compile(r"(?m)^\s{0,3}#{1,6}\s+[^\n]+")
    matches = list(heading_re.finditer(cleaned))
    sections: list[tuple[str, bool]] = []
    if matches:
        if matches[0].start() > 0:
            sections.append((cleaned[:matches[0].start()].strip(), False))
        for index, match in enumerate(matches):
            stop = matches[index + 1].start() if index + 1 < len(matches) else len(cleaned)
            block = cleaned[match.start():stop].strip()
            title = match.group(0)
            has_profile = bool(_PERSONA_PROFILE_HEADING_RE.search(title))
            is_rule = bool(_PERSONA_RULE_HEADING_RE.search(title)) and not has_profile
            if block and not is_rule:
                sections.append((block, has_profile))
    else:
        sections = [(cleaned, False)]

    profile_sections = [text for text, is_profile in sections if is_profile]
    if profile_sections:
        result = "\n\n".join(profile_sections)
        return result[:limit].rstrip()

    # No semantic headings: remove leading rule-tag blocks and rule-only
    # markdown sections above, then preserve ordinary-card behavior.
    fallback = "\n\n".join(text for text, _ in sections).strip() or cleaned
    return fallback[:limit].rstrip()


async def load_character_core_card_brief(db: Any, character_id: str, max_chars: int = 800) -> str:
    """Load enabled core-card facts in priority order; tolerate older/missing schemas."""
    limit = max(0, int(max_chars))
    if not limit:
        return ""
    try:
        rows = await db.fetchall(
            """SELECT label, kind, content FROM character_core_cards
               WHERE character_id = ? AND enabled = 1
               ORDER BY priority DESC, id ASC""",
            (character_id,),
        )
    except Exception:
        return ""

    parts: list[str] = []
    remaining = limit
    for row in rows or []:
        label = str(row["label"] or row["kind"] or "core").strip()
        content = re.sub(r"\s+", " ", str(row["content"] or "")).strip()
        if not content or remaining <= 0:
            continue
        item = f"[{label}] {content}"
        if parts:
            item = "\n" + item
        if len(item) > remaining:
            item = item[:remaining].rstrip()
        if item:
            parts.append(item)
            remaining -= len(item)
    return "".join(parts).strip()


def _season_for_month(month: int) -> str:
    if month in (3, 4, 5):
        return "春季"
    if month in (6, 7, 8):
        return "夏季"
    if month in (9, 10, 11):
        return "秋季"
    return "冬季"


def _default_seasonal_weather(dt: datetime) -> str:
    season = _season_for_month(dt.month)
    return {
        "春季": "暖阳微风",
        "夏季": "晴朗微热",
        "秋季": "秋高气爽",
        "冬季": "晴冷微风",
    }[season]


_SEASONAL_FALLBACK_OUTFITS: dict[str, tuple[str, ...]] = {
    "春季": (
        "浅米色针织开衫配棉质长裙与帆布鞋",
        "灰蓝薄卫衣配直筒牛仔裤与轻便运动鞋",
        "淡杏色衬衫叠穿针织背心配休闲长裤",
    ),
    "夏季": (
        "清爽浅色棉麻短袖配百褶裙",
        "雾霾蓝宽松T恤配浅卡其短裤与凉鞋",
        "素白亚麻无袖上衣配阔腿长裤",
    ),
    "秋季": (
        "杏色薄毛衣配格纹半身裙",
        "炭灰连帽卫衣配灯芯绒长裤与乐福鞋",
        "燕麦色针织衫配深棕直筒裤",
    ),
    "冬季": (
        "米白厚针织毛衣配暖色长裤与毛绒袜",
        "深海蓝羊绒衫配黑色百褶裙与短靴",
        "暖灰高领打底叠穿羊毛开衫配长裤",
    ),
}


_OUTFIT_MAX_CHARS = 80
_OUTFIT_NAME_MAX_CHARS = 16
_OUTFIT_NAME_EDGE_STRIP = " \t\r\n，。、；：！？,.;:!?·—–-~～\"'“”‘’「」『』【】[]()（）《》"
_OUTFIT_OUTER_PAIR_WRAPPERS: tuple[tuple[str, str], ...] = (
    ("「", "」"),
    ("『", "』"),
    ("【", "】"),
    ("《", "》"),
    ("“", "”"),
    ("‘", "’"),
    ('"', '"'),
    ("'", "'"),
    ("[", "]"),
    ("(", ")"),
    ("（", "）"),
)
_OUTFIT_GENERIC_PREFIX_LABELS: frozenset[str] = frozenset(
    {
        "今日穿搭",
        "今天穿搭",
        "当日穿搭",
        "日常穿搭",
        "今日装扮",
        "今天装扮",
        "今日着装",
        "今日服装",
        "穿搭",
        "着装",
        "服装",
        "衣着",
        "造型",
        "装扮",
    }
)
_OUTFIT_LEAD_FILLER_RE = re.compile(
    r"^(?:今天穿着?|今日穿着?|目前穿着?|现在穿着?|身上穿着?|换上了?|换成了?|改穿了?|穿上了?|穿着|身穿|身着|上身(?:穿|穿着|是)?|一身|一套|一件|一条)+"
)
_OUTFIT_CLAUSE_SPLIT_RE = re.compile(r"[。！？；;，,\n—–]+")
_OUTFIT_PRIMARY_CONNECTOR_RE = re.compile(
    r"(?:搭配|配着|配上|配以|外搭|内搭|叠穿|罩着|披着|脚踩|踩着|穿着|背着|拎着|戴着|系着|围着|配)"
)
_OUTFIT_SECONDARY_CONNECTOR_RE = re.compile(r"(?:以及|加上|加|与|和|、|/|\+|·)")
_OUTFIT_TRAILING_PARTICLE_STRIP = " \t的得地配和与及加、，；：,.!?;:·—–-~～([（【「『\"'“‘"

_FORMAL_ATTIRE_HINT_RE = re.compile(
    r"(?:婚纱|晚礼服|礼服|礼裙|宴会裙|舞会裙|燕尾服|新娘装|秀禾服|龙凤褂)"
)
_WARDROBE_BRIEF_ITEM_ID_RE = re.compile(r"^\s*-\s*id=([^\s|]+)")
_FORMAL_ITEM_INLINE_NOTE = (
    " [正式盛装：仅限明确匹配的重要纪念日/正式晚宴/庆典，勿用于常规居家下厨或户外散步踏雪]"
)


def _strip_outer_outfit_wrappers(text: str) -> str:
    """Peel matched surrounding quotes/brackets without touching unbalanced inner delimiters."""
    s = text.strip()
    changed = True
    while changed and len(s) >= 2:
        changed = False
        for left, right in _OUTFIT_OUTER_PAIR_WRAPPERS:
            if s.startswith(left) and s.endswith(right):
                inner = s[len(left) : len(s) - len(right)].strip()
                if inner:
                    s = inner
                    changed = True
                    break
    return s


def _trim_outfit_name_fragment(text: str, max_chars: int) -> str:
    """Trim a non-empty outfit phrase cleanly to <= max_chars without adding trailing ellipsis."""
    s = text.strip(_OUTFIT_NAME_EDGE_STRIP)
    if not s or max_chars <= 0:
        return ""
    if len(s) <= max_chars:
        return s

    for open_p in ("（", "("):
        p_idx = s.find(open_p)
        if p_idx >= 2:
            left = s[:p_idx].rstrip(_OUTFIT_TRAILING_PARTICLE_STRIP)
            if 2 <= len(left) <= max_chars:
                return left

    m_pri = _OUTFIT_PRIMARY_CONNECTOR_RE.search(s)
    if m_pri is not None and m_pri.start() >= 2:
        left = s[: m_pri.start()].rstrip(_OUTFIT_TRAILING_PARTICLE_STRIP)
        if 2 <= len(left) <= max_chars:
            return left
        if len(left) > max_chars:
            s = left

    m_sec = _OUTFIT_SECONDARY_CONNECTOR_RE.search(s)
    if m_sec is not None and m_sec.start() >= 2:
        left = s[: m_sec.start()].rstrip(_OUTFIT_TRAILING_PARTICLE_STRIP)
        if 2 <= len(left) <= max_chars:
            return left
        if len(left) > max_chars:
            s = left

    clipped = s[:max_chars]
    if (
        len(s) > max_chars
        and s[max_chars - 1].isascii()
        and s[max_chars - 1].isalnum()
        and s[max_chars].isascii()
        and s[max_chars].isalnum()
    ):
        last_sp = clipped.rfind(" ")
        if last_sp >= 3:
            clipped = clipped[:last_sp]
    cleaned = clipped.rstrip(_OUTFIT_TRAILING_PARTICLE_STRIP)
    return cleaned or s[:max_chars].strip()


def _derive_outfit_name_from_text(
    daily_outfit: str,
    *,
    max_chars: int = _OUTFIT_NAME_MAX_CHARS,
) -> str:
    """Deterministically derive a concise readable outfit name (<= max_chars) from description text."""
    if not isinstance(daily_outfit, str) or max_chars <= 0:
        return ""
    text = re.sub(r"\s+", " ", daily_outfit).strip()
    if not text:
        return ""

    # 1. Colon-prefixed title segment (e.g. "暖冬毛呢套装：驼色大衣配高领毛衣")
    colon_positions = [pos for sep in ("：", ":") if (pos := text.find(sep)) >= 0]
    if colon_positions:
        first_colon = min(colon_positions)
        raw_head = text[:first_colon].strip()
        raw_tail = text[first_colon + 1 :].strip()
        unwrapped_head = _strip_outer_outfit_wrappers(raw_head)
        has_nested_or_clause = bool(re.search(r"[，,。；;！？、(\（\[\【]", unwrapped_head))
        cleaned_head = unwrapped_head.strip(_OUTFIT_NAME_EDGE_STRIP)
        if not has_nested_or_clause and cleaned_head:
            if cleaned_head in _OUTFIT_GENERIC_PREFIX_LABELS:
                if raw_tail:
                    text = raw_tail
                else:
                    return _trim_outfit_name_fragment(cleaned_head, max_chars)
            elif len(cleaned_head) >= 2:
                stripped_head = _OUTFIT_LEAD_FILLER_RE.sub("", cleaned_head).strip(
                    _OUTFIT_NAME_EDGE_STRIP
                )
                head_candidate = stripped_head if len(stripped_head) >= 2 else cleaned_head
                return _trim_outfit_name_fragment(head_candidate, max_chars)

    # 2. First sentence/clause segment
    clauses = [c.strip(_OUTFIT_NAME_EDGE_STRIP) for c in _OUTFIT_CLAUSE_SPLIT_RE.split(text)]
    first_clause = next((c for c in clauses if c), text.strip(_OUTFIT_NAME_EDGE_STRIP))
    if not first_clause:
        return ""

    stripped_clause = _OUTFIT_LEAD_FILLER_RE.sub("", first_clause).strip(_OUTFIT_NAME_EDGE_STRIP)
    candidate = stripped_clause if len(stripped_clause) >= 2 else first_clause

    # For longer single-clause descriptions (>12 chars), extract the primary garment core
    # before pairing verbs so the derived name reads like a crisp title and stays a substring of desc.
    if 12 < len(candidate) <= max_chars:
        m_pri = _OUTFIT_PRIMARY_CONNECTOR_RE.search(candidate)
        if m_pri is not None and m_pri.start() >= 4:
            left = candidate[: m_pri.start()].rstrip(_OUTFIT_TRAILING_PARTICLE_STRIP)
            if 4 <= len(left) <= max_chars:
                return left

    return _trim_outfit_name_fragment(candidate, max_chars)


def _clean_outfit_name(
    raw_name: Any,
    *,
    max_chars: int = _OUTFIT_NAME_MAX_CHARS,
) -> str:
    """Validate and normalize an explicit optional daily_outfit_name field from planner JSON."""
    if not isinstance(raw_name, str) or max_chars <= 0:
        return ""
    compact = re.sub(r"\s+", " ", raw_name).strip()
    if not compact:
        return ""
    unwrapped = _strip_outer_outfit_wrappers(compact).strip(_OUTFIT_NAME_EDGE_STRIP)
    if not unwrapped or unwrapped.lower() in ("null", "none", "n/a"):
        return ""
    if len(unwrapped) <= max_chars:
        return unwrapped
    return _derive_outfit_name_from_text(unwrapped, max_chars=max_chars)


def _is_formal_wardrobe_item(item: dict[str, Any]) -> bool:
    """Return True if a wardrobe item represents formal/ceremonial attire (e.g. gown/wedding dress)."""
    if not isinstance(item, dict):
        return False
    category = str(item.get("category") or "").strip().lower()
    if category == "accessory":
        return False
    if category == "formal":
        return True
    name = str(item.get("name") or "")
    raw_tags = item.get("weather_tags")
    tags_text = " ".join(str(t) for t in raw_tags) if isinstance(raw_tags, (list, tuple)) else ""
    return _FORMAL_ATTIRE_HINT_RE.search(f"{name} {tags_text}") is not None


def _format_wardrobe_for_planner(
    wardrobe_brief_text: str,
    wardrobe_brief_items: list[dict[str, Any]] | None = None,
    *,
    outfit_locked: bool = False,
    locked_outfit_line: str = "",
    calendar_ctx: dict[str, Any] | None = None,
    is_warm_mood: bool = False,
) -> tuple[str, bool, bool]:
    """Build the schedule_planner wardrobe prompt block with formal-attire usage boundaries.

    Returns ``(wardrobe_block, has_gift_hint, has_formal_items)``.
    """
    if outfit_locked and locked_outfit_line:
        return f"今日穿搭（用户已锁定，请保持一致勿改动）：{locked_outfit_line}\n", False, False

    raw_brief = str(wardrobe_brief_text or "").strip()
    if not raw_brief:
        return (
            "角色衣橱清单：（当前衣橱为空，请结合人设、天气与季节自由搭配，outfit_item_id 填 null）\n",
            False,
            False,
        )

    items_list = [it for it in (wardrobe_brief_items or []) if isinstance(it, dict)]
    items_by_id: dict[str, dict[str, Any]] = {
        str(it["id"]): it for it in items_list if it.get("id")
    }
    formal_item_ids: set[str] = {
        iid for iid, it in items_by_id.items() if _is_formal_wardrobe_item(it)
    }

    has_formal_items = bool(formal_item_ids)
    annotated_lines: list[str] = []
    in_accessory_section = False
    for line in raw_brief.splitlines():
        if line.strip().startswith("可选搭配配饰"):
            in_accessory_section = True
            annotated_lines.append(line)
            continue
        if in_accessory_section:
            annotated_lines.append(line)
            continue

        is_formal_line = False
        m_id = _WARDROBE_BRIEF_ITEM_ID_RE.match(line)
        if m_id is not None and m_id.group(1) in items_by_id:
            is_formal_line = m_id.group(1) in formal_item_ids
        else:
            is_formal_line = ("（礼服" in line) or (_FORMAL_ATTIRE_HINT_RE.search(line) is not None)

        if is_formal_line:
            has_formal_items = True
            if _FORMAL_ITEM_INLINE_NOTE.strip() not in line:
                line = f"{line}{_FORMAL_ITEM_INLINE_NOTE}"
        annotated_lines.append(line)
    annotated_brief = "\n".join(annotated_lines)

    cal = calendar_ctx if isinstance(calendar_ctx, dict) else {}
    has_important_event = bool(
        cal.get("important_events") or cal.get("important_event_details")
    )
    has_special_day = bool(cal.get("festival")) or has_important_event

    gift_outfit_hint = ""
    if has_special_day or is_warm_mood:
        warm_reasons: list[str] = []
        if has_special_day:
            warm_reasons.append("今天恰逢节日或特别纪念日")
        if is_warm_mood:
            warm_reasons.append("此刻心境偏暖")
        if has_formal_items:
            gift_outfit_hint = (
                f"穿搭倾向（温和参考，勿违背季节天气）：{'且'.join(warm_reasons)}，"
                "若衣橱里有合适今日季节与行程场合的 [你送的礼物] 或心头好，可以优先挑选换上"
                "（但仍须遵循下方正式盛装边界，勿为呼应礼物而在常规日常强穿婚纱或正式晚礼服）。\n"
            )
        else:
            gift_outfit_hint = (
                f"穿搭倾向（温和参考，勿违背季节天气）：{'且'.join(warm_reasons)}，"
                "若衣橱里有合适今日季节的 [你送的礼物] 或心头好，可以优先挑选换上。\n"
            )

    formal_outfit_guidance = ""
    if has_formal_items:
        if has_important_event:
            occasion_note = (
                "今日历法虽有重要纪念日/特别事件记录，也请先核对白天主行程是否确实包含对应庆典或正式晚宴；"
                "若白天仍以居家做饭、散步踏雪、书店/咖啡馆等常规日常为主，仍优先选择外出(outdoor)或居家(homewear)等常规应季穿搭。\n"
            )
        else:
            occasion_note = (
                "今日无明确匹配的重要纪念日、正式晚宴或庆典活动；即使恰逢普通节气或一般节日，"
                "只要白天主行程仍是居家做饭、散步踏雪、书店/咖啡馆等常规日常，就应优先选择外出(outdoor)或居家(homewear)等常规应季穿搭。\n"
            )
        formal_outfit_guidance = (
            "正式盛装穿着边界（硬约束）：衣橱中 category='formal'（礼服）或婚纱、晚礼服等正式盛装，"
            "仅适用于有明确匹配的重要纪念日、正式晚宴或庆典活动；"
            "避免全天穿着婚纱或正式晚礼服下厨做饭、出门踏雪或进行常规日常活动。"
            f"{occasion_note}"
        )

    wardrobe_block = (
        "角色衣橱清单（按今日天气/季节、行程场合与近3天不重样优先挑选，选中请把精确 id 填入 outfit_item_id）：\n"
        f"{annotated_brief}\n"
        f"{gift_outfit_hint}"
        f"{formal_outfit_guidance}"
    )
    return wardrobe_block, bool(gift_outfit_hint), has_formal_items


@dataclass(frozen=True)
class _ParsedPlannerPayload:
    slots: dict[int, list[dict[str, Any]]]
    missing_hours: list[int]
    town_weather: str
    daily_outfit: str
    outfit_item_id: str | None
    daily_outfit_name: str
    daily_layers: dict[str, Any] | None = None


async def _resolve_daily_layers(db: Database, character_id: str, payload: dict[str, Any]) -> free_dressing.Layers | None:
    # Build a new outfit, never inherit yesterday's removed pieces.
    ids = payload.get("equip_piece_ids", [])
    pieces = payload.get("equip_pieces", payload.get("pieces", []))
    if not isinstance(ids, list) or not isinstance(pieces, list) or len(ids) + len(pieces) > 9:
        return None
    layers = await free_dressing.resolve_ai_layers(
        db, character_id, None, equip_piece_ids=ids, equip_pieces=pieces,
    )
    if layers and free_layers_readiness({"free_layers": layers.model_dump()}) == "complete":
        return layers
    return None


def _default_outfit(default_routine: dict[str, Any], dt: datetime, char_idx: int = 0) -> str:
    custom = default_routine.get("default_outfit")
    if isinstance(custom, str) and custom.strip():
        return _truncate_clean(custom, _OUTFIT_MAX_CHARS)
    season = _season_for_month(dt.month)
    variants = _SEASONAL_FALLBACK_OUTFITS[season]
    return variants[max(0, int(char_idx)) % len(variants)]


def _resolve_local_dt(tz: ZoneInfo, now: datetime | None = None) -> datetime:
    if now is None:
        tz_name = getattr(tz, "key", None) or "Asia/Shanghai"
        resolved = get_local_now(tz_name)
        if resolved.tzinfo is None:
            return resolved.replace(tzinfo=tz)
        return resolved.astimezone(tz)
    if now.tzinfo is None:
        return now.replace(tzinfo=tz)
    return now.astimezone(tz)


def _parse_iso_utc(raw: str | datetime | None) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.astimezone(timezone.utc) if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
        return parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _format_slot_status_tag(status: str, execution_receipt: str | None) -> str:
    receipt = (execution_receipt or "").strip()
    if receipt:
        return f"[已确认执行: {receipt}]"
    if status == "completed":
        return "[已过原计划/未确认执行]"
    if status == "skipped":
        return "[已跳过]"
    return "[计划中/未确认执行]"


_BASEMENT_FLOOR_ID_RE = re.compile(r"^b\d+")
_AUTO_SCHEDULE_EXCLUDED_ROOM_ID_TOKENS: tuple[str, ...] = ("secret_basement", "basement")
_AUTO_SCHEDULE_EXCLUDED_ROOM_NAME_TOKENS: tuple[str, ...] = ("地下室", "密室")


async def load_active_world_meta(conn: Any) -> dict[str, Any]:
    """Load active world metadata row with resilient fallback to built-in Tide Town defaults."""
    fallback: dict[str, Any] = {
        "id": BUILTIN_TIDE_TOWN_WORLD_ID,
        "name": str(BUILTIN_TIDE_TOWN_META.get("name") or "潮汐小镇"),
        "badge_char": str(BUILTIN_TIDE_TOWN_META.get("badge_char") or "潮"),
        "subtitle": str(BUILTIN_TIDE_TOWN_META.get("subtitle") or ""),
        "genre_style": str(BUILTIN_TIDE_TOWN_META.get("genre_style") or "slice_of_life"),
        "theme_key": str(BUILTIN_TIDE_TOWN_META.get("theme_key") or "warm_paper"),
        "world_prompt": "",
        "visual_style_prompt": "",
        "map_negative_prompt": "",
        "default_spawn_room_id": BUILTIN_TIDE_TOWN_META.get("default_spawn_room_id"),
        "user_bedroom_room_id": BUILTIN_TIDE_TOWN_META.get("user_bedroom_room_id"),
        "home_place_id": BUILTIN_TIDE_TOWN_META.get("home_place_id"),
        "is_builtin": True,
    }
    if conn is None:
        return fallback
    try:
        active_wid = await get_active_world_id(conn)
        sql = """
            SELECT id, name, badge_char, subtitle, genre_style, theme_key,
                   world_prompt, visual_style_prompt, map_negative_prompt,
                   default_spawn_room_id, user_bedroom_room_id, home_place_id, is_builtin
            FROM worlds
            WHERE id = ?
        """
        row = await _conn_fetchone(conn, sql, (active_wid,))
        if row is None and active_wid != BUILTIN_TIDE_TOWN_WORLD_ID:
            row = await _conn_fetchone(conn, sql, (BUILTIN_TIDE_TOWN_WORLD_ID,))
        if row is not None:
            return {
                "id": str(row["id"]),
                "name": str(row["name"] or fallback["name"]).strip() or fallback["name"],
                "badge_char": str(row["badge_char"] or fallback["badge_char"]),
                "subtitle": str(row["subtitle"] or ""),
                "genre_style": str(row["genre_style"] or "slice_of_life"),
                "theme_key": str(row["theme_key"] or "warm_paper"),
                "world_prompt": str(row["world_prompt"] or ""),
                "visual_style_prompt": str(row["visual_style_prompt"] or ""),
                "map_negative_prompt": str(row["map_negative_prompt"] or ""),
                "default_spawn_room_id": row["default_spawn_room_id"],
                "user_bedroom_room_id": row["user_bedroom_room_id"],
                "home_place_id": row["home_place_id"],
                "is_builtin": bool(row["is_builtin"]),
            }
    except Exception:  # noqa: BLE001
        return fallback
    return fallback


def is_auto_schedule_excluded_room(
    room: Any = None,
    floor_id: str | None = None,
    room_name: str | None = None,
    *,
    room_id: str | None = None,
    room_role: str | None = None,
    auto_schedule_excluded: bool | int | None = None,
) -> bool:
    """Single-source predicate for private/excluded rooms blocked from daily auto-scheduling.

    Priority:
    1. Explicit ``auto_schedule_excluded == 1`` or ``room_role == 'private_excluded'`` -> True.
    2. Explicitly non-general ``room_role`` (living/kitchen/bath/user_bedroom/char_bedroom/public)
       with ``auto_schedule_excluded`` unset/False -> False.
    3. Compatibility fallback (when ``room_role`` is absent or ``'general'``):
       - room_id equals 'home_secret_basement' or contains 'secret_basement' / 'basement';
       - normalized floor_id equals 'b1' or starts with 'b' + digits (e.g. 'b1', 'b2', 'b1f');
       - room_name contains '地下室' or '密室'.
    """
    rid = room_id
    fid = floor_id
    rname = room_name
    rrole = room_role
    excluded_flag = auto_schedule_excluded
    if room is not None:
        if isinstance(room, str):
            if rid is None:
                rid = room
        else:
            if rid is None:
                rid = _row_get(room, "id", None) or _row_get(room, "room_id", None)
            if fid is None:
                fid = _row_get(room, "floor_id", None)
            if rname is None:
                rname = _row_get(room, "room_name", None) or _row_get(room, "name", None)
            if rrole is None:
                rrole = _row_get(room, "room_role", None)
            if excluded_flag is None:
                excluded_flag = _row_get(room, "auto_schedule_excluded", None)

    if excluded_flag is not None and bool(excluded_flag):
        return True

    norm_role = str(rrole or "").strip().lower()
    if norm_role == "private_excluded":
        return True
    if norm_role and norm_role != "general":
        return False

    norm_rid = str(rid or "").strip().lower()
    if norm_rid == "home_secret_basement" or any(
        tok in norm_rid for tok in _AUTO_SCHEDULE_EXCLUDED_ROOM_ID_TOKENS
    ):
        return True

    norm_fid = str(fid or "").strip().lower()
    if norm_fid == "b1" or (bool(norm_fid) and _BASEMENT_FLOOR_ID_RE.match(norm_fid) is not None):
        return True

    norm_name = str(rname or "").strip()
    if norm_name and any(tok in norm_name for tok in _AUTO_SCHEDULE_EXCLUDED_ROOM_NAME_TOKENS):
        return True

    return False


def _resolve_user_bedroom_room_id(
    valid_rooms: dict[str, dict[str, Any]],
    world_meta: dict[str, Any] | None = None,
) -> str | None:
    """Resolve the active world's user bedroom room_id via world metadata -> room_role -> legacy fallback."""
    if not valid_rooms:
        return None
    if isinstance(world_meta, dict):
        meta_bed = world_meta.get("user_bedroom_room_id")
        if isinstance(meta_bed, str) and meta_bed.strip() in valid_rooms:
            return meta_bed.strip()
    for rid, info in valid_rooms.items():
        if str(info.get("room_role") or "").strip().lower() == "user_bedroom":
            return rid
    if "home_my_bedroom" in valid_rooms:
        return "home_my_bedroom"
    return None


def _resolve_home_place_id(
    valid_rooms: dict[str, dict[str, Any]],
    world_meta: dict[str, Any] | None = None,
    *,
    fallback_room_id: str | None = None,
) -> str | None:
    """Resolve the active world's home/residential hub place_id dynamically."""
    if isinstance(world_meta, dict):
        hp = world_meta.get("home_place_id")
        if isinstance(hp, str) and hp.strip():
            return hp.strip()
    for info in valid_rooms.values():
        role = str(info.get("room_role") or "").strip().lower()
        if role in ("living", "user_bedroom", "char_bedroom"):
            pid = str(info.get("place_id") or "").strip()
            if pid:
                return pid
    if fallback_room_id and fallback_room_id in valid_rooms:
        pid = str(valid_rooms[fallback_room_id].get("place_id") or "").strip()
        if pid:
            return pid
    for info in valid_rooms.values():
        if str(info.get("place_id") or "").strip() == "home":
            return "home"
    return None


def _resolve_role_room(
    valid_rooms: dict[str, dict[str, Any]],
    target_role: str,
    *,
    home_place_id: str | None = None,
    legacy_id: str | None = None,
    fallback: str = "",
) -> str:
    """Pick the best non-excluded room matching ``target_role`` (preferring ``home_place_id``)."""
    first_any = ""
    for rid, info in valid_rooms.items():
        if is_auto_schedule_excluded_room(info):
            continue
        if str(info.get("room_role") or "").strip().lower() == target_role:
            if home_place_id and str(info.get("place_id") or "") == home_place_id:
                return rid
            if not first_any:
                first_any = rid
    if first_any:
        return first_any
    if legacy_id and legacy_id in valid_rooms and not is_auto_schedule_excluded_room(valid_rooms[legacy_id]):
        return legacy_id
    return fallback


def _resolve_safe_auto_fallback_room(
    valid_rooms: dict[str, dict[str, Any]],
    default_room_id: str | None = None,
    *,
    world_meta: dict[str, Any] | None = None,
) -> str:
    """Return active world's default spawn / living room (non-excluded), else first non-excluded room."""
    if isinstance(world_meta, dict):
        spawn = world_meta.get("default_spawn_room_id")
        if (
            isinstance(spawn, str)
            and spawn.strip() in valid_rooms
            and not is_auto_schedule_excluded_room(valid_rooms[spawn.strip()])
        ):
            return spawn.strip()

    home_place_id = _resolve_home_place_id(valid_rooms, world_meta)
    living = _resolve_role_room(
        valid_rooms,
        "living",
        home_place_id=home_place_id,
        legacy_id="home_living",
        fallback="",
    )
    if living:
        return living

    if (
        default_room_id
        and default_room_id in valid_rooms
        and not is_auto_schedule_excluded_room(valid_rooms[default_room_id])
    ):
        return default_room_id

    user_bed_id = _resolve_user_bedroom_room_id(valid_rooms, world_meta)
    for rid, info in valid_rooms.items():
        if rid != user_bed_id and not is_auto_schedule_excluded_room(info):
            return rid
    for rid, info in valid_rooms.items():
        if not is_auto_schedule_excluded_room(info):
            return rid
    if default_room_id and default_room_id in valid_rooms:
        return default_room_id
    return next(iter(valid_rooms.keys()), "home_living")


def _is_private_bedroom(room: dict[str, Any]) -> bool:
    role = str(room.get("room_role") or "").strip().lower()
    if role in ("user_bedroom", "char_bedroom"):
        return True
    if role and role != "general":
        return False
    rid = str(room.get("id") or "")
    rname = str(room.get("room_name") or room.get("name") or "")
    return "bedroom" in rid or "卧室" in rname


def _parse_optional_hour(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        hour = int(value)
    except (TypeError, ValueError):
        return None
    return max(0, min(23, hour))


def _is_hour_in_sleep_window(hour: int, wake_hour: int, sleep_hour: int) -> bool:
    """Return True if hour is inside the [sleep_hour, wake_hour) sleep window modulo 24.

    Handles both daytime schedules (sleep_hour > wake_hour, e.g. 23..7) and cross-midnight
    night-owl schedules (sleep_hour < wake_hour, e.g. 2..11).
    """
    if sleep_hour == wake_hour:
        sleep_hour = (wake_hour + 16) % 24
    if sleep_hour > wake_hour:
        return hour < wake_hour or hour >= sleep_hour
    return sleep_hour <= hour < wake_hour


async def _fetch_ordered_character_ids(conn: Any) -> list[str]:
    sql = "SELECT id FROM characters ORDER BY sort_order ASC, created_at ASC, id ASC"
    if hasattr(conn, "fetchall"):
        rows = await conn.fetchall(sql)
    else:
        async with conn.execute(sql) as cur:
            rows = await cur.fetchall()
    return [str(r["id"]) for r in rows]


async def _get_character_stable_index(conn: Any, char_id: str) -> int:
    """Return stable 0-based roster index of char_id across all characters."""
    try:
        ordered_ids = await _fetch_ordered_character_ids(conn)
        return ordered_ids.index(str(char_id))
    except (ValueError, Exception):
        return 0


async def _resolve_character_bedroom(
    conn: Any,
    char_id: str,
    routine: dict[str, Any],
    valid_rooms: dict[str, dict[str, Any]],
    *,
    world_meta: dict[str, Any] | None = None,
) -> str:
    """Resolve a character's stable dedicated bedroom strictly within valid_rooms.

    1. Prefer explicit routine['bedroom_room_id'] when it exists in valid_rooms.
    2. Otherwise assign deterministically from non-user char bedrooms using stable roster index.
    """
    if not valid_rooms:
        return ""
    if isinstance(routine, dict):
        preferred = routine.get("bedroom_room_id")
        if isinstance(preferred, str) and preferred.strip() in valid_rooms:
            pref_id = preferred.strip()
            if not is_auto_schedule_excluded_room(valid_rooms[pref_id]):
                return pref_id
            logger.info(
                "Ignored excluded private/basement bedroom_room_id=%r for char=%s in auto-schedule bedroom resolution",
                pref_id,
                char_id,
            )

    user_bedroom_id = _resolve_user_bedroom_room_id(valid_rooms, world_meta)
    idx = await _get_character_stable_index(conn, char_id)
    char_role_bedrooms = [
        rid
        for rid, info in valid_rooms.items()
        if rid != user_bedroom_id
        and str(info.get("room_role") or "").strip().lower() == "char_bedroom"
        and not is_auto_schedule_excluded_room(info)
    ]
    if char_role_bedrooms:
        return char_role_bedrooms[idx % len(char_role_bedrooms)]

    bedrooms = [
        rid
        for rid, info in valid_rooms.items()
        if rid != user_bedroom_id
        and str(info.get("room_role") or "").strip().lower() != "user_bedroom"
        and _is_private_bedroom(info)
        and not is_auto_schedule_excluded_room(info)
    ]
    if bedrooms:
        return bedrooms[idx % len(bedrooms)]

    safe_living = _resolve_safe_auto_fallback_room(valid_rooms, world_meta=world_meta)
    if safe_living and safe_living in valid_rooms and safe_living != user_bedroom_id:
        return safe_living
    for rid, info in valid_rooms.items():
        if rid != user_bedroom_id and not is_auto_schedule_excluded_room(info):
            return rid
    return next(iter(valid_rooms.keys()))


def _sample_peer_public_anchors(
    peer_public_refs: list[dict[str, Any]],
    target_date: str,
    character_id: str,
    max_anchors: int = 3,
) -> list[dict[str, Any]]:
    """Deterministically sample 2~3 spread-out public peer anchors for (target_date, character_id)."""
    if not peer_public_refs or max_anchors <= 0:
        return []
    if len(peer_public_refs) <= min(2, max_anchors):
        return sorted(
            peer_public_refs,
            key=lambda p: (int(p["hour"]), int(p.get("start_minute") or 0), str(p.get("character_name") or "")),
        )

    seed_bytes = hashlib.sha256(f"{target_date}:{character_id}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))

    upper = min(len(peer_public_refs), max_anchors)
    target_count = 3 if (upper >= 3 and rng.random() < 0.6) else min(2, upper)

    buckets: list[list[dict[str, Any]]] = [
        [p for p in peer_public_refs if 12 <= int(p["hour"]) <= 17],  # afternoon
        [p for p in peer_public_refs if 18 <= int(p["hour"]) <= 23],  # evening
        [p for p in peer_public_refs if 6 <= int(p["hour"]) <= 11],   # morning
        [p for p in peer_public_refs if 0 <= int(p["hour"]) <= 5],    # late night
    ]

    picked: list[dict[str, Any]] = []
    picked_keys: set[tuple[str, int, int, str]] = set()
    for bucket in buckets:
        if len(picked) >= target_count:
            break
        if bucket:
            choice = rng.choice(bucket)
            key = (
                str(choice.get("character_name") or ""),
                int(choice["hour"]),
                int(choice.get("start_minute") or 0),
                str(choice["room_id"]),
            )
            if key not in picked_keys:
                picked.append(choice)
                picked_keys.add(key)

    if len(picked) < target_count:
        remaining = [
            p
            for p in peer_public_refs
            if (
                str(p.get("character_name") or ""),
                int(p["hour"]),
                int(p.get("start_minute") or 0),
                str(p["room_id"]),
            )
            not in picked_keys
        ]
        if remaining:
            need = min(target_count - len(picked), len(remaining))
            picked.extend(rng.sample(remaining, need))

    picked.sort(
        key=lambda p: (int(p["hour"]), int(p.get("start_minute") or 0), str(p.get("character_name") or ""))
    )
    return picked[:max_anchors]


_HHMM_MINUTE_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
_PLAIN_MINUTE_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes|分|分钟)?$", re.IGNORECASE)


def _parse_optional_minute(
    value: Any,
    *,
    hour: int | None = None,
    is_end: bool = False,
) -> int | None:
    """Tolerantly parse a minute offset/duration from LLM JSON (int, float, '15', '15分钟', '08:15')."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(round(value)) if math.isfinite(value) else None
    text = str(value).strip()
    if not text:
        return None
    hm_match = _HHMM_MINUTE_RE.fullmatch(text)
    if hm_match:
        hh = int(hm_match.group(1))
        mm = int(hm_match.group(2))
        if is_end and hour is not None and mm == 0 and (hh == hour + 1 or hh == (hour + 1) % 24):
            return 60
        if 0 <= mm <= 60:
            return mm
        return None
    num_match = _PLAIN_MINUTE_RE.fullmatch(text)
    if num_match:
        try:
            num = float(num_match.group(1))
        except ValueError:
            return None
        return int(round(num)) if math.isfinite(num) else None
    return None


def _iter_hour_slot_segments(hour_entry: Any) -> list[dict[str, Any]]:
    """Unify list[dict], dict with 'segments', or single slot dict into a list of segment dicts."""
    if isinstance(hour_entry, (list, tuple)):
        return [seg for seg in hour_entry if isinstance(seg, dict)]
    if isinstance(hour_entry, dict):
        raw_segs = hour_entry.get("segments")
        if isinstance(raw_segs, (list, tuple)):
            return [seg for seg in raw_segs if isinstance(seg, dict)]
        return [hour_entry]
    return []


def _sanitize_planner_segment_fields(
    hour: int,
    item: dict[str, Any],
    *,
    valid_rooms: dict[str, dict[str, Any]],
    default_slot: dict[str, Any],
    character_id: str,
    target_date: str,
    world_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and clean room_id, activity, detail_note, and companion_with for one planner segment."""
    rid = str(item.get("room_id") or "").strip()
    room_info = valid_rooms.get(rid)
    if room_info is not None and is_auto_schedule_excluded_room(room_info):
        corrected_rid = _resolve_safe_auto_fallback_room(
            valid_rooms, default_slot["room_id"], world_meta=world_meta
        )
        logger.info(
            "schedule_planner intercepted excluded private/basement room_id=%r (floor=%s, name=%s) "
            "for char=%s date=%s hour=%d; normalizing to %s",
            rid,
            room_info.get("floor_id"),
            room_info.get("room_name"),
            character_id,
            target_date,
            hour,
            corrected_rid,
        )
        rid = corrected_rid
    elif room_info is None:
        if rid and is_auto_schedule_excluded_room(rid):
            corrected_rid = _resolve_safe_auto_fallback_room(
                valid_rooms, default_slot["room_id"], world_meta=world_meta
            )
            logger.info(
                "schedule_planner intercepted excluded private/basement room_id=%r "
                "for char=%s date=%s hour=%d; normalizing to %s",
                rid,
                character_id,
                target_date,
                hour,
                corrected_rid,
            )
            rid = corrected_rid
        else:
            fallback_rid = default_slot["room_id"]
            logger.warning(
                "schedule_planner invalid room_id=%r for char=%s date=%s hour=%d; falling back to %s",
                rid,
                character_id,
                target_date,
                hour,
                fallback_rid,
            )
            rid = fallback_rid

    activity = str(item.get("activity") or "").strip() or str(default_slot.get("activity") or "").strip()
    detail_note = str(item.get("detail_note") or "").strip()
    comp_raw = item.get("companion_with")
    companions = [str(x) for x in comp_raw] if isinstance(comp_raw, list) else []
    return {
        "hour": hour,
        "room_id": rid,
        "activity": activity,
        "detail_note": detail_note,
        "companion_with": companions,
    }


def _normalize_planner_hour_segments(
    hour: int,
    raw_segments: list[dict[str, Any]],
    *,
    valid_rooms: dict[str, dict[str, Any]],
    default_slot: dict[str, Any],
    character_id: str,
    target_date: str,
    world_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Snap and validate 1..4 planner segments into a seamless [0, 60) 15-minute hour partition.

    Never raises on malformed LLM minute arithmetic; guarantees ``_assert_valid_hour_partition``.
    """
    dict_items = [item for item in (raw_segments or []) if isinstance(item, dict)]
    if not dict_items:
        fallback_seg = dict(default_slot)
        fallback_seg["hour"] = hour
        fallback_seg["start_minute"] = 0
        fallback_seg["duration_minutes"] = 60
        fallback_seg["companion_with"] = list(default_slot.get("companion_with") or [])
        _assert_valid_hour_partition([fallback_seg])
        return [fallback_seg]

    if len(dict_items) > 4:
        logger.info(
            "schedule_planner truncated %d segments to 4 for char=%s date=%s hour=%d",
            len(dict_items),
            character_id,
            target_date,
            hour,
        )
        dict_items = dict_items[:4]

    if len(dict_items) == 1:
        cleaned_single = _sanitize_planner_segment_fields(
            hour,
            dict_items[0],
            valid_rooms=valid_rooms,
            default_slot=default_slot,
            character_id=character_id,
            target_date=target_date,
            world_meta=world_meta,
        )
        cleaned_single["start_minute"] = 0
        cleaned_single["duration_minutes"] = 60
        _assert_valid_hour_partition([cleaned_single])
        return [cleaned_single]

    # >= 2 segments (2..4): sanitize, stably order by explicit start_minute when present,
    # allocate 4 fifteen-minute quarters seamlessly, and coalesce adjacent identical fingerprints.
    entries: list[dict[str, Any]] = []
    for orig_idx, raw_item in enumerate(dict_items):
        cleaned = _sanitize_planner_segment_fields(
            hour,
            raw_item,
            valid_rooms=valid_rooms,
            default_slot=default_slot,
            character_id=character_id,
            target_date=target_date,
            world_meta=world_meta,
        )
        raw_start = _parse_optional_minute(raw_item.get("start_minute"), hour=hour, is_end=False)
        if raw_start is not None:
            raw_start = max(0, min(60, raw_start))
        raw_dur = _parse_optional_minute(raw_item.get("duration_minutes"), hour=hour, is_end=False)
        if raw_dur is not None and raw_dur <= 0:
            raw_dur = None
        raw_end = _parse_optional_minute(raw_item.get("end_minute"), hour=hour, is_end=True)
        if raw_end is not None and raw_end <= 0:
            raw_end = None
        if raw_dur is None and raw_start is not None and raw_end is not None and raw_end > raw_start:
            raw_dur = raw_end - raw_start
        if raw_start is None and raw_end is not None and raw_dur is not None and raw_end >= raw_dur:
            raw_start = max(0, min(60, raw_end - raw_dur))
        entries.append(
            {
                "orig_idx": orig_idx,
                "seg": cleaned,
                "raw_start": raw_start,
                "raw_dur": raw_dur,
                "raw_end": raw_end,
            }
        )

    if all(e["raw_start"] is not None for e in entries):
        entries.sort(key=lambda e: (int(e["raw_start"]), int(e["orig_idx"])))

    n = len(entries)
    desired_mins: list[float | None] = []
    for idx, entry in enumerate(entries):
        dur = entry["raw_dur"]
        if dur is None and entry["raw_start"] is not None:
            rs = int(entry["raw_start"])
            if idx + 1 < n and entries[idx + 1]["raw_start"] is not None:
                next_rs = int(entries[idx + 1]["raw_start"])
                if next_rs > rs:
                    dur = next_rs - rs
            elif idx == n - 1 and 60 > rs:
                dur = 60 - rs
        desired_mins.append(float(dur) if (dur is not None and dur > 0) else None)

    known_sum = sum(v for v in desired_mins if v is not None)
    missing_count = sum(1 for v in desired_mins if v is None)
    if missing_count == n:
        resolved_desired = [15.0] * n
    elif missing_count > 0:
        fallback_each = max(15.0, (60.0 - known_sum) / missing_count) if known_sum < 60.0 else 15.0
        resolved_desired = [v if v is not None else fallback_each for v in desired_mins]
    else:
        resolved_desired = [float(v) for v in desired_mins if v is not None]

    quarters = [1] * n
    remaining_quarters = 4 - n
    for _ in range(remaining_quarters):
        best_idx = max(
            range(n),
            key=lambda i: (round(resolved_desired[i] - quarters[i] * 15.0, 6), resolved_desired[i], i),
        )
        quarters[best_idx] += 1

    packed: list[dict[str, Any]] = []
    cursor = 0
    for entry, q_count in zip(entries, quarters):
        dur_min = q_count * 15
        seg = dict(entry["seg"])
        seg["start_minute"] = cursor
        seg["duration_minutes"] = dur_min
        packed.append(seg)
        cursor += dur_min

    # Coalesce adjacent segments with identical semantic fingerprints to avoid meaningless fragmentation.
    merged: list[dict[str, Any]] = []
    prev_fp: tuple[str, str, str, tuple[str, ...]] | None = None
    for seg in packed:
        fp = (
            str(seg["room_id"]),
            str(seg["activity"]),
            str(seg["detail_note"]),
            tuple(seg["companion_with"]),
        )
        if merged and fp == prev_fp:
            merged[-1]["duration_minutes"] = int(merged[-1]["duration_minutes"]) + int(seg["duration_minutes"])
        else:
            merged.append(seg)
            prev_fp = fp

    _assert_valid_hour_partition(merged)
    return merged


def _evaluate_schedule_guard(
    slots_by_hour: dict[int, dict[str, Any] | list[dict[str, Any]]],
    peer_rooms_by_hour: dict[int, set[str]],
    own_bedroom: str,
    locked_hours: set[int],
    *,
    user_bedroom_id: str | None = "home_my_bedroom",
    peer_segments_by_hour: dict[int, list[tuple[int, int, str]]] | None = None,
) -> tuple[list[int], list[int]]:
    """Return (same_room_hours, wrong_my_bedroom_hours) for unlocked slots.

    - Supports both legacy ``dict[int, dict]`` and sub-slot ``dict[int, list[dict]]``.
    - Same-room overlap is computed over 15-minute quarter slices (union across all peers) and
      counts an hour only when cumulative overlap is ``>= 30`` minutes, avoiding false positives
      from brief 15-minute bathroom/living-room crossings.
    - Wrong user bedroom occupancy triggers if ANY segment (even 15m) lands in ``user_bedroom_id``.
    """
    same_room_hours: list[int] = []
    wrong_my_bedroom_hours: list[int] = []
    for h in range(24):
        if h in locked_hours or h not in slots_by_hour:
            continue
        segs = _iter_hour_slot_segments(slots_by_hour[h])
        if not segs:
            continue

        my_intervals: list[tuple[int, int, str]] = []
        has_wrong_bedroom = False
        for seg in segs:
            rid = str(seg.get("room_id") or "").strip()
            if not rid:
                continue
            if user_bedroom_id and own_bedroom != user_bedroom_id and rid == user_bedroom_id:
                has_wrong_bedroom = True
            raw_sm = seg.get("start_minute")
            raw_dm = seg.get("duration_minutes")
            sm = int(raw_sm) if raw_sm is not None else 0
            dm = int(raw_dm) if raw_dm is not None else 60
            end_min = min(60, sm + max(0, dm))
            if end_min > sm:
                my_intervals.append((sm, end_min, rid))

        if has_wrong_bedroom:
            wrong_my_bedroom_hours.append(h)

        overlap_quarters: set[int] = set()
        if my_intervals:
            if peer_segments_by_hour is not None:
                peer_segs = peer_segments_by_hour.get(h) or ()
                if peer_segs:
                    for q in range(4):
                        q_start = q * 15
                        q_end = q_start + 15
                        my_rooms_in_q = {
                            rid
                            for seg_sm, seg_end, rid in my_intervals
                            if max(seg_sm, q_start) < min(seg_end, q_end)
                        }
                        if not my_rooms_in_q:
                            continue
                        for p_sm, p_end, p_rid in peer_segs:
                            if p_rid in my_rooms_in_q and max(p_sm, q_start) < min(p_end, q_end):
                                overlap_quarters.add(q)
                                break
            else:
                peer_rooms = peer_rooms_by_hour.get(h) or set()
                if peer_rooms:
                    for q in range(4):
                        q_start = q * 15
                        q_end = q_start + 15
                        for seg_sm, seg_end, rid in my_intervals:
                            if rid in peer_rooms and max(seg_sm, q_start) < min(seg_end, q_end):
                                overlap_quarters.add(q)
                                break

        if len(overlap_quarters) * 15 >= 30:
            same_room_hours.append(h)

    return same_room_hours, wrong_my_bedroom_hours


def _guard_violation_rank(
    same_room_hours: list[int],
    wrong_my_bedroom_hours: list[int],
    duplicate_meal_conflicts: list[dict[str, Any]] | None = None,
) -> tuple[int, int, int, int]:
    """Lower tuple means fewer guard violations (prefers drafts passing all thresholds)."""
    dup_count = len(duplicate_meal_conflicts) if duplicate_meal_conflicts else 0
    breaches = (
        int(len(same_room_hours) > 8)
        + int(len(wrong_my_bedroom_hours) >= 4)
        + int(dup_count > 0)
    )
    return (
        breaches,
        len(same_room_hours) + len(wrong_my_bedroom_hours) + dup_count * 2,
        dup_count,
        len(wrong_my_bedroom_hours),
    )


def _format_routine_hint(
    default_routine: dict[str, Any],
    valid_rooms: dict[str, dict[str, Any]],
) -> str:
    """Build a concise human-readable Chinese routine summary from default_routine_json."""
    if not isinstance(default_routine, dict) or not default_routine:
        return ""
    parts: list[str] = []
    wake_h = _parse_optional_hour(default_routine.get("wake_hour"))
    sleep_h = _parse_optional_hour(default_routine.get("sleep_hour"))
    if wake_h is not None and sleep_h is not None:
        night_owl = (sleep_h < wake_h) or (wake_h >= 11) or (0 <= sleep_h <= 4)
        tag = "（夜猫子/晚睡晚起）" if night_owl else ""
        parts.append(f"约{wake_h:02d}:00起床、{sleep_h:02d}:00入睡{tag}")
    elif wake_h is not None:
        tag = "（晚起）" if wake_h >= 11 else ""
        parts.append(f"约{wake_h:02d}:00起床{tag}")
    elif sleep_h is not None:
        tag = "（熬夜）" if 0 <= sleep_h <= 4 else ""
        parts.append(f"约{sleep_h:02d}:00入睡{tag}")

    raw_favs = default_routine.get("favorite_rooms")
    if isinstance(raw_favs, list) and raw_favs:
        fav_labels: list[str] = []
        for rid in raw_favs:
            if not isinstance(rid, str):
                continue
            info = valid_rooms.get(rid)
            if info is None or is_auto_schedule_excluded_room(info):
                continue
            rname = str(info.get("room_name") or rid).strip()
            if rname and rname not in fav_labels:
                fav_labels.append(rname)
            if len(fav_labels) >= 3:
                break
        if fav_labels:
            parts.append(f"偏好地点：{'、'.join(fav_labels)}")

    return _truncate_clean("；".join(parts), 100)


_DEFAULT_OUTING_POOL: tuple[str, ...] = (
    "cafe_window",
    "bookstore_reading",
    "park_lake",
    "cafe_bar",
    "bookstore_terrace",
    "park_path",
)

_DEFAULT_WAKE_SLEEP_BY_IDX: tuple[tuple[int, int], ...] = (
    (7, 23),
    (9, 0),
    (8, 22),
    (10, 1),
)


def _choose_character_rooms(
    char_row: dict[str, Any],
    valid_rooms: dict[str, dict[str, Any]],
    default_routine: dict[str, Any],
    *,
    char_idx: int = 0,
    bedroom_id_override: str | None = None,
    world_meta: dict[str, Any] | None = None,
) -> tuple[str, str, str, list[str]]:
    """Return (bedroom_id, living_id, kitchen_id, outing_room_ids) strictly inside valid_rooms."""
    fallback_first = _resolve_safe_auto_fallback_room(valid_rooms, world_meta=world_meta)
    safe_idx = max(0, int(char_idx))
    user_bedroom_id = _resolve_user_bedroom_room_id(valid_rooms, world_meta)
    home_place_id = _resolve_home_place_id(valid_rooms, world_meta, fallback_room_id=fallback_first)

    # 1. Bedroom preference
    bedroom_id = ""
    if (
        isinstance(bedroom_id_override, str)
        and bedroom_id_override in valid_rooms
        and not is_auto_schedule_excluded_room(valid_rooms[bedroom_id_override])
    ):
        bedroom_id = bedroom_id_override
    else:
        preferred_bed = default_routine.get("bedroom_room_id")
        if isinstance(preferred_bed, str) and preferred_bed.strip() in valid_rooms:
            pref_id = preferred_bed.strip()
            if not is_auto_schedule_excluded_room(valid_rooms[pref_id]):
                bedroom_id = pref_id

    if not bedroom_id:
        char_id = str(char_row.get("id") or "")
        char_name = str(char_row.get("name") or "")
        sort_order = int(char_row.get("sort_order") or 0)
        for rid, info in valid_rooms.items():
            if (
                rid != user_bedroom_id
                and str(info.get("room_role") or "").strip().lower() != "user_bedroom"
                and not is_auto_schedule_excluded_room(info)
                and char_name
                and char_name in info["room_name"]
                and (_is_private_bedroom(info) or "卧室" in info["room_name"] or "寝室" in info["room_name"])
            ):
                bedroom_id = rid
                break
        if not bedroom_id:
            bedrooms = [
                rid
                for rid, info in valid_rooms.items()
                if rid != user_bedroom_id
                and str(info.get("room_role") or "").strip().lower() == "char_bedroom"
                and not is_auto_schedule_excluded_room(info)
            ]
            if not bedrooms:
                bedrooms = [
                    rid
                    for rid, info in valid_rooms.items()
                    if rid != user_bedroom_id
                    and str(info.get("room_role") or "").strip().lower() != "user_bedroom"
                    and _is_private_bedroom(info)
                    and not is_auto_schedule_excluded_room(info)
                ]
            if bedrooms:
                if safe_idx > 0:
                    bedroom_id = bedrooms[safe_idx % len(bedrooms)]
                elif "char_b" in char_id and "home_char_b_bedroom" in valid_rooms:
                    bedroom_id = "home_char_b_bedroom"
                elif "char_a" in char_id and "home_char_a_bedroom" in valid_rooms:
                    bedroom_id = "home_char_a_bedroom"
                else:
                    bedroom_id = bedrooms[max(0, sort_order) % len(bedrooms)]
        if not bedroom_id:
            bedroom_id = _resolve_safe_auto_fallback_room(valid_rooms, fallback_first, world_meta=world_meta)

    living_id = _resolve_safe_auto_fallback_room(valid_rooms, fallback_first, world_meta=world_meta)
    kitchen_id = _resolve_role_room(
        valid_rooms,
        "kitchen",
        home_place_id=home_place_id,
        legacy_id="home_kitchen",
        fallback=living_id,
    )
    bath_id = _resolve_role_room(
        valid_rooms,
        "bath",
        home_place_id=home_place_id,
        legacy_id="home_bath",
        fallback="",
    )
    domestic_ids = {x for x in (living_id, kitchen_id, bath_id, user_bedroom_id) if x}

    outing_ids: list[str] = []
    favs = default_routine.get("favorite_rooms")
    if isinstance(favs, list):
        for rid in favs:
            if not isinstance(rid, str) or rid not in valid_rooms:
                continue
            info = valid_rooms[rid]
            if is_auto_schedule_excluded_room(info):
                logger.info(
                    "Excluded private/basement room from favorite_rooms auto-schedule pool: char=%s room_id=%s",
                    char_row.get("id") or "",
                    rid,
                )
                continue
            if not _is_private_bedroom(info) and rid not in outing_ids:
                outing_ids.append(rid)

    # Preserve legacy deterministic ordering if Tide Town outing rooms exist, then dynamically add all public / non-home rooms
    available_pool: list[str] = [
        rid
        for rid in _DEFAULT_OUTING_POOL
        if rid in valid_rooms
        and rid not in outing_ids
        and not is_auto_schedule_excluded_room(valid_rooms[rid])
    ]
    for rid, info in valid_rooms.items():
        if (
            rid not in outing_ids
            and rid not in available_pool
            and not _is_private_bedroom(info)
            and not is_auto_schedule_excluded_room(info)
            and rid not in domestic_ids
            and (
                str(info.get("room_role") or "").strip().lower() == "public"
                or (home_place_id is not None and str(info.get("place_id") or "") != home_place_id)
            )
        ):
            available_pool.append(rid)
    for rid, info in valid_rooms.items():
        if (
            rid not in outing_ids
            and rid not in available_pool
            and not _is_private_bedroom(info)
            and not is_auto_schedule_excluded_room(info)
            and rid not in domestic_ids
        ):
            available_pool.append(rid)

    if available_pool:
        shift = (safe_idx * 3) % len(available_pool) if len(available_pool) >= 4 else (safe_idx % len(available_pool))
        outing_ids.extend(available_pool[shift:] + available_pool[:shift])

    if not outing_ids:
        outing_ids = [living_id]

    return bedroom_id, living_id, kitchen_id, outing_ids


def _build_default_24h_slots(
    char_row: dict[str, Any],
    valid_rooms: dict[str, dict[str, Any]],
    default_routine: dict[str, Any],
    *,
    char_idx: int = 0,
    bedroom_id_override: str | None = None,
    world_meta: dict[str, Any] | None = None,
) -> dict[int, dict[str, Any]]:
    """Build a complete, valid 0..23 default schedule supporting 0..23 night-owl hours & multi-char diversity."""
    safe_idx = max(0, int(char_idx))
    bedroom_id, living_id, kitchen_id, outing_ids = _choose_character_rooms(
        char_row,
        valid_rooms,
        default_routine,
        char_idx=safe_idx,
        bedroom_id_override=bedroom_id_override,
        world_meta=world_meta,
    )
    home_place_id = _resolve_home_place_id(valid_rooms, world_meta, fallback_room_id=bedroom_id)
    effective_home_place_id = home_place_id or str(valid_rooms.get(bedroom_id, {}).get("place_id") or "")
    bath_id = _resolve_role_room(
        valid_rooms,
        "bath",
        home_place_id=home_place_id,
        legacy_id="home_bath",
        fallback=bedroom_id,
    )
    out_0 = outing_ids[0]
    out_1 = outing_ids[1 % len(outing_ids)]
    out_2 = outing_ids[2 % len(outing_ids)]

    parsed_wake = _parse_optional_hour(default_routine.get("wake_hour"))
    parsed_sleep = _parse_optional_hour(default_routine.get("sleep_hour"))
    default_wake, default_sleep = _DEFAULT_WAKE_SLEEP_BY_IDX[safe_idx % len(_DEFAULT_WAKE_SLEEP_BY_IDX)]

    if parsed_wake is not None and parsed_sleep is not None:
        wake_hour, sleep_hour = parsed_wake, parsed_sleep
    elif parsed_wake is not None:
        wake_hour = parsed_wake
        sleep_hour = (wake_hour + 15) % 24
    elif parsed_sleep is not None:
        sleep_hour = parsed_sleep
        wake_hour = (sleep_hour + 9) % 24
    else:
        wake_hour, sleep_hour = default_wake, default_sleep

    if wake_hour == sleep_hour:
        sleep_hour = (wake_hour + 16) % 24

    awake_hours = [
        (wake_hour + offset) % 24
        for offset in range(24)
        if not _is_hour_in_sleep_window((wake_hour + offset) % 24, wake_hour, sleep_hour)
    ]
    awake_pos = {h: idx for idx, h in enumerate(awake_hours)}
    n_awake = len(awake_hours)
    stagger = safe_idx % 2

    middle_0: list[tuple[str, str]] = [
        (living_id, "在客厅整理桌面与规划今日安排"),
        (out_0, "出门在常去的小角落喝点热饮发会儿呆"),
        (out_0, "继续在窗边翻书或记录灵感"),
        (kitchen_id, "回到厨房做顿简单合口的餐食"),
        (bedroom_id, "回自己房间听轻音乐小坐片刻"),
        (out_1, "去安静的地方逛逛挑本喜欢的书"),
        (out_1, "慢慢翻阅手边的读物消磨午后"),
        (out_2, "到户外散步吹吹风透气放松"),
        (living_id, "回到客厅整理随身物品歇歇脚"),
        (kitchen_id, "在厨房准备晚饭与热汤"),
        (living_id, "在客厅看片、闲聊或做点小手工"),
        (bedroom_id, "回自己房间整理小物与写点随笔"),
    ]
    middle_1: list[tuple[str, str]] = [
        (out_0, "出门到喜欢的角落点杯饮品看街景"),
        (out_0, "在轻松氛围里画草图或刷刷资讯"),
        (out_1, "换个地方逛逛感受日常的慢节奏"),
        (kitchen_id, "在厨房慢悠悠做顿合胃口的饭"),
        (living_id, "在客厅窝着听歌放松一会儿"),
        (out_1, "出门采风散心寻找新鲜灵感"),
        (out_2, "在林荫或露台慢步吹风放空"),
        (out_2, "顺路多走一会儿欣赏沿途风景"),
        (living_id, "回到客厅喝水歇脚翻翻杂志"),
        (kitchen_id, "在厨房煮点热食或温饮"),
        (living_id, "在客厅追剧或玩会儿轻松小游戏"),
    ]

    base: dict[int, dict[str, Any]] = {}
    for h in range(24):
        if _is_hour_in_sleep_window(h, wake_hour, sleep_hour):
            room_id, activity = bedroom_id, "在卧室安静睡觉"
        else:
            pos = awake_pos[h]
            if pos == n_awake - 1:
                room_id, activity = bedroom_id, "在卧室看一会儿书听轻音乐放松"
            elif stagger == 0:
                if pos == 0:
                    room_id, activity = bath_id, "起床洗漱整理仪容"
                elif pos == 1:
                    meal_label = "准备并享用早午餐" if wake_hour >= 10 else "准备并享用简单早餐"
                    room_id, activity = kitchen_id, meal_label
                elif n_awake >= 4 and pos == n_awake - 2:
                    room_id, activity = bath_id, "洗个热水澡舒缓身心"
                else:
                    room_id, activity = middle_0[(pos - 2) % len(middle_0)]
            else:
                if pos == 0:
                    room_id, activity = bedroom_id, "醒来伸个懒腰整理床铺与房间"
                elif pos == 1:
                    room_id, activity = bath_id, "洗漱换衣整理仪容"
                elif pos == 2:
                    meal_label = "煮茶准备一顿舒服的早午餐" if wake_hour >= 10 else "煮茶准备一顿舒服的早餐"
                    room_id, activity = kitchen_id, meal_label
                elif n_awake >= 5 and pos == n_awake - 3:
                    room_id, activity = bedroom_id, "回自己房间听音乐整理随身小物"
                elif n_awake >= 4 and pos == n_awake - 2:
                    room_id, activity = bath_id, "洗个热水澡卸下疲惫"
                else:
                    room_id, activity = middle_1[(pos - 3) % len(middle_1)]

            # Keep awake late-night hours (00:00..05:00) indoors instead of closed outdoor/commercial venues
            if (
                0 <= h <= 5
                and effective_home_place_id
                and valid_rooms.get(room_id, {}).get("place_id") != effective_home_place_id
            ):
                if stagger == 0:
                    room_id, activity = bedroom_id, "深夜在自己房间听歌看剧或画草图"
                else:
                    room_id, activity = living_id, "深夜在客厅安静看片刷手机放空"

        base[h] = {
            "hour": h,
            "start_minute": 0,
            "duration_minutes": 60,
            "room_id": room_id,
            "activity": activity,
            "detail_note": "",
            "companion_with": [],
        }

    # Merge explicit slot definitions from default_routine_json if provided (strictly blocking private/basement rooms)
    def _resolve_custom_slot_room(raw_rid: str, hour_val: int) -> str:
        if raw_rid in valid_rooms:
            if is_auto_schedule_excluded_room(valid_rooms[raw_rid]):
                logger.info(
                    "default_routine_json auto-schedule blocked private/basement room_id=%r "
                    "for char=%s hour=%d; normalizing to %s",
                    raw_rid,
                    char_row.get("id") or "",
                    hour_val,
                    living_id,
                )
                return living_id
            return raw_rid
        if raw_rid and is_auto_schedule_excluded_room(raw_rid):
            logger.info(
                "default_routine_json auto-schedule blocked private/basement room_id=%r "
                "for char=%s hour=%d; normalizing to %s",
                raw_rid,
                char_row.get("id") or "",
                hour_val,
                living_id,
            )
            return living_id
        return base[hour_val]["room_id"]

    custom_slots = default_routine.get("slots") or default_routine.get("hours")
    if isinstance(custom_slots, dict):
        for k, val in custom_slots.items():
            try:
                h = int(k)
            except (TypeError, ValueError):
                continue
            if 0 <= h <= 23 and isinstance(val, dict):
                rid = str(val.get("room_id") or "").strip()
                act = str(val.get("activity") or "").strip()
                base[h] = {
                    "hour": h,
                    "start_minute": 0,
                    "duration_minutes": 60,
                    "room_id": _resolve_custom_slot_room(rid, h),
                    "activity": act or base[h]["activity"],
                    "detail_note": str(val.get("detail_note") or ""),
                    "companion_with": [str(x) for x in _parse_json_list(val.get("companion_with"))],
                }
    elif isinstance(custom_slots, list):
        for val in custom_slots:
            if not isinstance(val, dict) or "hour" not in val:
                continue
            try:
                h = int(val["hour"])
            except (TypeError, ValueError):
                continue
            if 0 <= h <= 23:
                rid = str(val.get("room_id") or "").strip()
                act = str(val.get("activity") or "").strip()
                base[h] = {
                    "hour": h,
                    "start_minute": 0,
                    "duration_minutes": 60,
                    "room_id": _resolve_custom_slot_room(rid, h),
                    "activity": act or base[h]["activity"],
                    "detail_note": str(val.get("detail_note") or ""),
                    "companion_with": [str(x) for x in _parse_json_list(val.get("companion_with"))],
                }

    return base


# ---------------------------------------------------------------------------
# ScheduleService
# ---------------------------------------------------------------------------


class ScheduleService:
    """24-hour + on-demand 15-minute dynamic schedule planner, interactive revisor, and prompt context builder."""

    get_active_slot_for_time = staticmethod(get_active_slot_for_time)
    sync_character_state_from_slot = staticmethod(sync_character_state_from_slot)
    infer_sleep_state = staticmethod(infer_sleep_state)
    is_sleep_slot = staticmethod(is_sleep_slot)
    is_auto_schedule_excluded_room = staticmethod(is_auto_schedule_excluded_room)
    serialize_slot_row = staticmethod(serialize_slot_row)

    def __init__(
        self,
        db: Database,
        settings: Settings,
        llm_client: Any,
        ws_hub: Any = None,
        calendar_fn: Any = None,
        state_service: Any = None,
        wardrobe_service: Any = None,
        transient_retry_backoff_seconds: float = DEFAULT_TRANSIENT_RETRY_BACKOFF_SECONDS,
        transit_service: Any = None,
        rest_gate: Any = None,
        on_character_woke_up: Any = None,
        decision_client: Any = None,
        map_service: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.llm_client = llm_client
        self.ws_hub = ws_hub
        self.calendar_fn = calendar_fn
        self.state_service = state_service
        self.wardrobe_service = wardrobe_service
        self.transient_retry_backoff_seconds = max(0.0, float(transient_retry_backoff_seconds))
        self.transit_service = transit_service
        self.rest_gate = rest_gate
        self.on_character_woke_up = on_character_woke_up
        self.decision_client = decision_client
        self.map_service = map_service
        self._peer_rewrite_tasks: set[asyncio.Task[Any]] = set()
        self.peer_rewrite_timeout_seconds: float = DEFAULT_PEER_REWRITE_TIMEOUT_SECONDS

    def set_map_service(self, map_service: Any) -> None:
        """Inject MapService for atomic joint room moves (`together=True` / `move_with_user=True`)."""
        self.map_service = map_service

    async def wait_peer_rewrite_tasks(self, timeout: float | None = 30.0) -> None:
        """Await all currently scheduled Step 2 peer-rewrite background tasks (graceful shutdown / tests)."""
        deadline = (asyncio.get_running_loop().time() + float(timeout)) if timeout is not None else None
        while self._peer_rewrite_tasks:
            pending_batch = list(self._peer_rewrite_tasks)
            if deadline is None:
                await asyncio.gather(*pending_batch, return_exceptions=True)
            else:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    logger.warning(
                        "wait_peer_rewrite_tasks timed out with %d task(s) still pending",
                        len(pending_batch),
                    )
                    break
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*pending_batch, return_exceptions=True),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "wait_peer_rewrite_tasks timed out with %d task(s) still pending",
                        len(self._peer_rewrite_tasks),
                    )
                    break

    def set_wakeup_callback(self, callback: Any) -> None:
        """Register an async/sync wakeup handler (typically BackgroundLifeScheduler.handle_external_wakeup)."""
        self.on_character_woke_up = callback

    async def _collect_real_wakeup_payload(
        self,
        *,
        character_id: str,
        character_name: str,
        sleep_state: str,
    ) -> dict[str, Any]:
        """Build a real character.woke_up WS payload from rest_gate (without hardcoding unread_count=0)."""
        unread_items: list[dict[str, Any]] = []
        unread_rooms: list[str] = []
        unread_count = 0

        if self.rest_gate is not None:
            collect_by_room = getattr(self.rest_gate, "collect_wakeup_unread_by_room", None)
            collect_legacy = getattr(self.rest_gate, "collect_wakeup_unread", None)
            if callable(collect_by_room):
                try:
                    by_room = collect_by_room(character_id)
                    if inspect.isawaitable(by_room):
                        by_room = await by_room
                    if isinstance(by_room, dict):
                        unread_rooms = [rk for rk, msgs in by_room.items() if msgs]
                        unread_items = [
                            m
                            for rk in unread_rooms
                            for m in (by_room.get(rk) or [])
                        ]
                        unread_items.sort(key=lambda m: int(m.get("seq", 0)) if isinstance(m, dict) else 0)
                        unread_count = len(unread_items)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "schedule_service rest_gate.collect_wakeup_unread_by_room(%s) failed: %s",
                        character_id,
                        exc,
                    )
            elif callable(collect_legacy):
                try:
                    unread = collect_legacy(character_id)
                    if inspect.isawaitable(unread):
                        unread = await unread
                    if isinstance(unread, list):
                        unread_items = unread
                        unread_count = len(unread)
                    elif isinstance(unread, dict):
                        unread_items = list(unread.get("messages") or [])
                        unread_count = int(unread.get("unread_count", len(unread_items)))
                    seen_rooms: list[str] = []
                    for item in unread_items:
                        if isinstance(item, dict):
                            rk = str(item.get("room_key") or "")
                            if rk.startswith("phone:") and rk not in seen_rooms:
                                seen_rooms.append(rk)
                    unread_rooms = seen_rooms
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "schedule_service rest_gate.collect_wakeup_unread(%s) failed: %s",
                        character_id,
                        exc,
                    )

        return {
            "character_id": character_id,
            "character_name": character_name,
            "sleep_state": sleep_state,
            "unread_count": unread_count,
            "unread_rooms": unread_rooms,
            "unread_messages": unread_items,
            "catching_up": False,
        }

    async def _emit_character_woke_up(
        self,
        *,
        character_id: str,
        character_name: str,
        sync_diff: dict[str, Any] | None = None,
        source: str = "schedule",
    ) -> dict[str, Any]:
        """Delegate wakeup broadcast & catchup to BackgroundLifeScheduler when wired, else broadcast with real unread."""
        sleep_state = str((sync_diff or {}).get("new_sleep_state") or "awake")
        if callable(self.on_character_woke_up):
            try:
                res = self.on_character_woke_up(
                    character_id=character_id,
                    character_name=character_name,
                    sleep_state=sleep_state,
                    source=source,
                )
                if inspect.isawaitable(res):
                    res = await res
                if isinstance(res, dict):
                    return res
                return {
                    "character_id": character_id,
                    "character_name": character_name,
                    "sleep_state": sleep_state,
                }
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "schedule_service on_character_woke_up(%s, source=%s) failed; falling back to direct WS broadcast: %s",
                    character_id,
                    source,
                    exc,
                )

        payload = await self._collect_real_wakeup_payload(
            character_id=character_id,
            character_name=character_name,
            sleep_state=sleep_state,
        )
        await self._broadcast("character.woke_up", payload)
        return payload

    def _is_walk_enabled(self, transit_service_override: Any = None) -> bool:
        svc = transit_service_override if transit_service_override is not None else self.transit_service
        return bool(svc is not None and svc.is_enabled())

    async def _broadcast_via(self, ws_hub: Any, event_type: str, payload: dict[str, Any]) -> None:
        if ws_hub is None:
            return
        broadcast_fn = getattr(ws_hub, "broadcast", None)
        if not callable(broadcast_fn):
            return
        try:
            res = broadcast_fn(event_type, payload)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:  # noqa: BLE001
            logger.warning("ws_hub.broadcast(%s) failed: %s", event_type, exc)

    async def _dispatch_sync_move_or_walk(
        self,
        character_id: str,
        sync_diff: dict[str, Any] | None,
        *,
        source: str,
        on_arrived: Any = None,
        moved_event: dict[str, Any] | None = None,
        transit_service_override: Any = None,
        ws_hub_override: Any = None,
        arrived_at: float | None = None,
    ) -> dict[str, Any] | None:
        """Start a smooth walking transit for deferred room moves, or broadcast immediate character.moved."""
        if not sync_diff:
            return None

        effective_transit = (
            transit_service_override if transit_service_override is not None else self.transit_service
        )
        effective_ws_hub = ws_hub_override if ws_hub_override is not None else self.ws_hub
        old_room_id = sync_diff.get("old_room_id")
        new_room_id = sync_diff.get("new_room_id")
        target_activity = str(sync_diff.get("new_activity_text") or "")
        target_sleep_state = str(sync_diff.get("new_sleep_state") or "awake")
        target_activity_basis = str(sync_diff.get("activity_basis") or "planned")
        walk_enabled = self._is_walk_enabled(effective_transit)
        direct_arrived_at: float | None = arrived_at

        if sync_diff.get("deferred_walk") and walk_enabled and old_room_id and new_room_id:
            active_transit = effective_transit.get_transit(character_id)
            if active_transit is not None and active_transit.get("to_room_id") == new_room_id:
                clean_src = str(source or "schedule").strip() or "schedule"
                if clean_src in FAST_SUMMON_WALK_SOURCES:
                    logger.info(
                        "schedule_service promoting/reusing same-destination active walk: "
                        "char=%s to=%s walk_id=%s prev_source=%s new_source=%s",
                        character_id,
                        new_room_id,
                        active_transit.get("walk_id"),
                        active_transit.get("source"),
                        clean_src,
                    )
                else:
                    logger.info(
                        "schedule_service reusing active walk (anti-reentry): char=%s to=%s walk_id=%s source=%s",
                        character_id,
                        new_room_id,
                        active_transit.get("walk_id"),
                        source,
                    )
            transit_payload = await effective_transit.start_walk(
                character_id,
                str(old_room_id),
                str(new_room_id),
                target_activity=target_activity,
                target_sleep_state=target_sleep_state,
                target_activity_basis=target_activity_basis,
                source=source,
                on_arrived=on_arrived,
            )
            if is_superseded_transit_payload(transit_payload):
                sync_diff["walk_superseded"] = True
                logger.info(
                    "schedule_service start_walk superseded/skipped (no immediate fallback): "
                    "char=%s %s->%s source=%s reason=%s",
                    character_id,
                    old_room_id,
                    new_room_id,
                    source,
                    transit_payload.get("reason"),
                )
                return None
            if transit_payload is not None:
                return transit_payload

            # Safety fallback: if start_walk declined (e.g. invalid room geo or disabled mid-flight),
            # commit the deferred room update synchronously so character_states is never left stale.
            logger.warning(
                "schedule_service start_walk returned None for deferred walk; falling back to immediate move: "
                "char=%s %s->%s source=%s",
                character_id,
                old_room_id,
                new_room_id,
                source,
            )
            fallback_ts = utc_now_iso()
            async with self.db.write_transaction() as conn:
                await conn.execute(
                    """
                    UPDATE character_states
                    SET room_id = ?, activity_text = ?, activity_basis = ?, sleep_state = ?, updated_at = ?
                    WHERE character_id = ?
                    """,
                    (new_room_id, target_activity, target_activity_basis, target_sleep_state, fallback_ts, character_id),
                )
            direct_arrived_at = time.time()
        elif effective_transit is not None:
            active_transit = effective_transit.get_transit(character_id)
            if active_transit is not None:
                active_walk_id = str(active_transit.get("walk_id") or "").strip() or None
                if (
                    source != "daily_regen"
                    and walk_enabled
                    and not sync_diff.get("room_changed")
                    and new_room_id
                    and active_transit.get("to_room_id") != new_room_id
                ):
                    reroute_action, reroute_origin = resolve_reroute_origin_for_active_transit(
                        active_transit,
                        str(new_room_id),
                        fallback_origin_room_id=str(old_room_id) if old_room_id else None,
                    )
                    if reroute_action == "cancel_origin":
                        logger.info(
                            "schedule_service cancelling dressing walk returned to origin room: "
                            "char=%s origin=%s prev_to=%s walk_id=%s source=%s",
                            character_id,
                            active_transit.get("from_room_id"),
                            active_transit.get("to_room_id"),
                            active_walk_id,
                            source,
                        )
                        await cancel_walk_safe(
                            effective_transit,
                            character_id,
                            reason="returned_to_origin_while_dressing",
                            expected_walk_id=active_walk_id,
                        )
                        invalidate_pending_walks_safe(
                            effective_transit,
                            character_id,
                            reason="returned_to_origin_while_dressing",
                        )
                        return None
                    logger.info(
                        "schedule_service rerouting active walk: char=%s from=%s prev_to=%s new_to=%s phase=%s source=%s",
                        character_id,
                        reroute_origin,
                        active_transit.get("to_room_id"),
                        new_room_id,
                        active_transit.get("phase") or "walking",
                        source,
                    )
                    rerouted = await effective_transit.start_walk(
                        character_id,
                        str(reroute_origin or ""),
                        str(new_room_id),
                        target_activity=target_activity,
                        target_sleep_state=target_sleep_state,
                        target_activity_basis=target_activity_basis,
                        source=source,
                        on_arrived=on_arrived,
                    )
                    if is_superseded_transit_payload(rerouted):
                        sync_diff["walk_superseded"] = True
                        logger.info(
                            "schedule_service reroute start_walk superseded/skipped: "
                            "char=%s %s->%s source=%s reason=%s",
                            character_id,
                            reroute_origin,
                            new_room_id,
                            source,
                            rerouted.get("reason"),
                        )
                        return None
                    if rerouted is not None:
                        return rerouted
                logger.info(
                    "schedule_service cancelling stale active walk before immediate state placement: "
                    "char=%s prev_to=%s new_to=%s source=%s",
                    character_id,
                    active_transit.get("to_room_id"),
                    new_room_id,
                    source,
                )
                await cancel_walk_safe(
                    effective_transit,
                    character_id,
                    expected_walk_id=active_walk_id,
                )
                invalidate_pending_walks_safe(
                    effective_transit,
                    character_id,
                    reason="stay_in_room" if not sync_diff.get("room_changed") else "immediate_state_sync",
                )
            else:
                # T37: Invalidate any unregistered lock-free departure evaluation even when
                # `_active` currently holds no walk for this character.
                invalidate_pending_walks_safe(
                    effective_transit,
                    character_id,
                    reason="stay_in_room" if not sync_diff.get("room_changed") else "immediate_state_sync",
                )

        if sync_diff.get("room_changed") and new_room_id:
            # Capture arrival timestamp strictly before any awaited WS broadcast or on_arrived callback.
            if direct_arrived_at is None:
                direct_arrived_at = time.time()
            evt = moved_event
            if evt is None:
                valid_rooms = await self._load_valid_rooms()
                char_row = await self.db.fetchone("SELECT name FROM characters WHERE id = ?", (character_id,))
                char_name = str(char_row["name"]) if char_row is not None else character_id
                evt = self._build_moved_event(
                    character_id=character_id,
                    character_name=char_name,
                    diff=sync_diff,
                    valid_rooms=valid_rooms,
                    activity_text=target_activity,
                    reason=source,
                )
            if evt is not None:
                await self._broadcast_via(effective_ws_hub, "character.moved", evt)
                if on_arrived is not None:
                    res = on_arrived(evt)
                    if inspect.isawaitable(res):
                        await res
            if (
                effective_transit is not None
                and callable(getattr(effective_transit, "emit_direct_arrival", None))
                and str(old_room_id or "") != str(new_room_id)
            ):
                await effective_transit.emit_direct_arrival(
                    RoomArrivalEvent(
                        character_id=character_id,
                        from_room_id=str(old_room_id) if old_room_id else None,
                        to_room_id=str(new_room_id),
                        source=str(source or "schedule"),
                        walk_id=None,
                        early_arrival=False,
                        arrived_at=direct_arrived_at,
                    )
                )
        return None

    # ---- Shared helpers ----

    async def _get_timezone(self) -> ZoneInfo:
        tz_name = await self.db.get_config("system_timezone", self.settings.system_timezone)
        if not isinstance(tz_name, str) or not tz_name.strip():
            tz_name = self.settings.system_timezone or "Asia/Shanghai"
        try:
            return ZoneInfo(tz_name)
        except ZoneInfoNotFoundError:
            logger.warning("Invalid system_timezone %r, falling back to Asia/Shanghai", tz_name)
            return ZoneInfo("Asia/Shanghai")

    async def _load_valid_rooms(self) -> dict[str, dict[str, Any]]:
        active_wid = await get_active_world_id(self.db)
        rows = await self.db.fetchall(
            """
            SELECT r.id, r.place_id, r.floor_id, r.name AS room_name, r.description AS room_desc,
                   r.room_role, r.auto_schedule_excluded,
                   p.name AS place_name, p.category, p.world_id
            FROM rooms r
            JOIN town_places p ON p.id = r.place_id
            WHERE r.enabled = 1 AND p.enabled = 1 AND p.world_id = ?
            ORDER BY p.sort_order ASC, r.sort_order ASC, r.id ASC
            """,
            (active_wid,),
        )
        return {
            str(r["id"]): {
                "id": str(r["id"]),
                "place_id": str(r["place_id"]),
                "floor_id": str(r["floor_id"] or "1f").strip().lower(),
                "room_name": str(r["room_name"]),
                "room_desc": str(r["room_desc"] or ""),
                "room_role": str(r["room_role"] or "general").strip().lower(),
                "auto_schedule_excluded": bool(r["auto_schedule_excluded"]),
                "place_name": str(r["place_name"]),
                "category": str(r["category"] or ""),
                "world_id": str(r["world_id"] or active_wid),
            }
            for r in rows
        }

    async def _resolve_all_household_groups(
        self,
        valid_rooms: dict[str, dict[str, Any]],
        *,
        world_meta: dict[str, Any] | None = None,
    ) -> tuple[dict[str, HouseholdGroup], dict[str, dict[str, Any]], dict[str, str]]:
        """Resolve all cohabiting household groups (>=2 members sharing a kitchen) among enabled characters."""
        rows = await self.db.fetchall(
            """
            SELECT * FROM characters
            WHERE enabled = 1
            ORDER BY sort_order ASC, created_at ASC, id ASC
            """
        )
        enabled_chars_by_id: dict[str, dict[str, Any]] = {}
        bedroom_by_char: dict[str, str] = {}
        for row in rows:
            char_dict = dict(row)
            cid = str(char_dict["id"])
            enabled_chars_by_id[cid] = char_dict
            routine = _parse_json_dict(char_dict.get("default_routine_json"))
            bed_id = await _resolve_character_bedroom(
                self.db,
                cid,
                routine,
                valid_rooms,
                world_meta=world_meta,
            )
            if bed_id:
                bedroom_by_char[cid] = bed_id
        groups_by_place = resolve_household_groups(bedroom_by_char, valid_rooms)
        return groups_by_place, enabled_chars_by_id, bedroom_by_char

    async def _get_character(self, character_id: str) -> dict[str, Any]:
        row = await self.db.fetchone("SELECT * FROM characters WHERE id = ?", (character_id,))
        if row is None:
            raise AppError(
                "ERR_CHARACTER_NOT_FOUND",
                f"角色 '{character_id}' 不存在",
                status_code=404,
                detail={"character_id": character_id},
            )
        return dict(row)

    async def _broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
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
            logger.warning("ws_hub.broadcast(%s) failed: %s", event_type, exc)

    async def _resolve_calendar_context(self, target_dt: datetime) -> dict[str, Any]:
        """Resolve authoritative calendar context from calendar_fn (or DB-backed local calendar) without letting fallback shadow real fields."""
        fallback_date = target_dt.strftime("%Y-%m-%d")
        fallback_weekday = _WEEKDAY_CN[target_dt.weekday()]
        fallback_season = _season_for_month(target_dt.month)
        fallback_is_weekend = target_dt.weekday() >= 5
        fallback = {
            "date": fallback_date,
            "local_date": fallback_date,
            "weekday": fallback_weekday,
            "weekday_cn": fallback_weekday,
            "is_weekend": fallback_is_weekend,
            "day_type": "weekend" if fallback_is_weekend else "workday",
            "season": fallback_season,
            "summary": f"{fallback_date} {fallback_weekday} "
            f"{'周末' if fallback_is_weekend else '工作日'} · {fallback_season}",
        }

        async def _load_db_calendar_configs() -> tuple[list[dict[str, Any]], dict[str, Any]]:
            if self.db is None:
                return [], {}
            try:
                imp = await self.db.get_config("important_dates", [])
                hov = await self.db.get_config("holiday_overrides", {})
                return (
                    imp if isinstance(imp, list) else [],
                    hov if isinstance(hov, dict) else {},
                )
            except Exception as cfg_exc:
                logger.warning("Failed reading calendar configs from DB: %s", cfg_exc)
                return [], {}

        res: Any = None
        if self.calendar_fn is None:
            try:
                imp_dates, hol_overrides = await _load_db_calendar_configs()
                res = get_calendar_context(
                    target_dt,
                    important_dates=imp_dates,
                    holiday_overrides=hol_overrides,
                )
            except Exception as exc:
                logger.warning("Local calendar_context failed, using lightweight fallback: %s", exc)
                return fallback
        else:
            try:
                fn = self.calendar_fn
                if not callable(fn):
                    for attr in (
                        "get_today_context",
                        "get_context",
                        "build_context",
                        "get_calendar_context",
                        "build_calendar_context",
                    ):
                        cand = getattr(fn, attr, None)
                        if callable(cand):
                            fn = cand
                            break
                if not callable(fn):
                    logger.warning("calendar_fn=%r is not callable; using lightweight fallback", self.calendar_fn)
                    return fallback

                if fn is get_calendar_context:
                    imp_dates, hol_overrides = await _load_db_calendar_configs()
                    res = get_calendar_context(
                        target_dt,
                        important_dates=imp_dates,
                        holiday_overrides=hol_overrides,
                    )
                else:
                    try:
                        res = fn(target_dt)
                    except TypeError:
                        res = fn(target_dt.date())
                    if inspect.isawaitable(res):
                        res = await res
            except Exception as exc:
                logger.warning("calendar_fn failed, using local fallback: %s", exc)
                return fallback

        if isinstance(res, dict):
            # Populate structural base fields ONLY when absent from real result; never let fallback['summary'] shadow res.
            base_defaults = {
                "date": fallback_date,
                "local_date": fallback_date,
                "weekday": fallback_weekday,
                "weekday_cn": fallback_weekday,
                "season": fallback_season,
            }
            merged: dict[str, Any] = dict(base_defaults)
            merged.update(res)
            if "date" not in res and res.get("local_date"):
                merged["date"] = str(res["local_date"])
            if "local_date" not in res and res.get("date"):
                merged["local_date"] = str(res["date"])
            if "weekday" not in res and res.get("weekday_cn"):
                merged["weekday"] = str(res["weekday_cn"])
            if "weekday_cn" not in res and res.get("weekday"):
                merged["weekday_cn"] = str(res["weekday"])
            if "day_type" not in merged or not merged.get("day_type"):
                merged["day_type"] = fallback["day_type"]
            dt_val = str(merged.get("day_type") or "").strip().lower()
            merged["is_weekend"] = (
                dt_val in ("weekend", "周末")
                if "day_type" in res
                else bool(res.get("is_weekend", fallback_is_weekend))
            )

            explicit_summary = str(res.get("summary") or "").strip()
            if explicit_summary:
                merged["summary"] = explicit_summary
            else:
                rebuilt = build_calendar_summary(merged)
                merged["summary"] = rebuilt or fallback["summary"]
            return merged

        if isinstance(res, str) and res.strip():
            fallback["summary"] = res.strip()
            return fallback

        logger.warning("calendar_fn returned unexpected value %r; using lightweight fallback", type(res).__name__)
        return fallback

    async def _load_planner_continuity_context(
        self,
        character_id: str,
        target_date: str,
        now_utc: datetime,
    ) -> dict[str, Any]:
        """Load lightweight continuity context for schedule_planner: yesterday's diary, active planned items, qualitative mood."""
        result: dict[str, Any] = {
            "yesterday_diary": "",
            "active_plans": [],
            "mood_whisper": "",
            "is_warm_mood": False,
        }
        try:
            yesterday_str = (date.fromisoformat(target_date) - timedelta(days=1)).isoformat()
            diary_row = await self.db.fetchone(
                """
                SELECT content
                FROM memories
                WHERE character_id = ?
                  AND tier = 'diary'
                  AND status = 'active'
                  AND diary_date = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (character_id, yesterday_str),
            )
            if diary_row is not None and str(diary_row["content"] or "").strip():
                result["yesterday_diary"] = _truncate_clean(str(diary_row["content"]), 80)
        except Exception as exc:
            logger.warning("Failed loading yesterday diary for planner (char=%s): %s", character_id, exc)

        try:
            local_tz = await self._get_timezone()
            plan_rows = await self.db.fetchall(
                """
                SELECT id, content, event_time, created_at, valid_from, valid_to
                FROM memories
                WHERE character_id = ?
                  AND status = 'active'
                  AND atom_type = 'planned'
                ORDER BY importance DESC, created_at DESC, id DESC
                """,
                (character_id,),
            )
            active_plans: list[str] = []
            skipped_expired = 0
            skipped_not_yet_valid = 0
            for row in plan_rows:
                raw_vf = str(row["valid_from"] or "").strip()
                if raw_vf:
                    if _DATE_RE.fullmatch(raw_vf):
                        if raw_vf > target_date:
                            skipped_not_yet_valid += 1
                            logger.debug(
                                "Skipped not-yet-valid planned memory id=%s (valid_from=%s > %s) for char=%s",
                                row["id"],
                                raw_vf,
                                target_date,
                                character_id,
                            )
                            continue
                    else:
                        vf_dt = _parse_iso_utc(raw_vf)
                        if vf_dt is not None and vf_dt > now_utc:
                            skipped_not_yet_valid += 1
                            logger.debug(
                                "Skipped not-yet-valid planned memory id=%s (valid_from=%s) for char=%s",
                                row["id"],
                                raw_vf,
                                character_id,
                            )
                            continue
                raw_vt = str(row["valid_to"] or "").strip()
                if raw_vt:
                    if _DATE_RE.fullmatch(raw_vt):
                        if raw_vt < target_date:
                            skipped_expired += 1
                            logger.debug(
                                "Skipped expired planned memory id=%s (valid_to=%s < %s) for char=%s",
                                row["id"],
                                raw_vt,
                                target_date,
                                character_id,
                            )
                            continue
                    else:
                        vt_dt = _parse_iso_utc(raw_vt)
                        if vt_dt is not None and vt_dt <= now_utc:
                            skipped_expired += 1
                            logger.debug(
                                "Skipped expired planned memory id=%s (valid_to=%s) for char=%s",
                                row["id"],
                                raw_vt,
                                character_id,
                            )
                            continue

                plan_date = extract_planned_target_date(row, local_tz=local_tz)
                if not raw_vt and plan_date and plan_date < target_date:
                    skipped_expired += 1
                    logger.debug(
                        "Skipped past-dated planned memory id=%s (plan_date=%s < %s) for char=%s",
                        row["id"],
                        plan_date,
                        target_date,
                        character_id,
                    )
                    continue
                if not raw_vf and plan_date and plan_date > target_date:
                    skipped_not_yet_valid += 1
                    logger.debug(
                        "Skipped future-dated planned memory id=%s (plan_date=%s > %s) for char=%s",
                        row["id"],
                        plan_date,
                        target_date,
                        character_id,
                    )
                    continue

                display_date = extract_memory_date_tag(row, local_tz=local_tz)
                text = _truncate_clean(str(row["content"] or ""), 60)
                if text:
                    tagged = f"（{display_date}）{text}" if display_date else text
                    if tagged not in active_plans:
                        active_plans.append(tagged)
                if len(active_plans) >= 2:
                    break
            if skipped_expired > 0 or skipped_not_yet_valid > 0:
                logger.info(
                    "Filtered planned memories for schedule planner (char=%s date=%s): "
                    "selected=%d skipped_expired=%d skipped_not_yet_valid=%d",
                    character_id,
                    target_date,
                    len(active_plans),
                    skipped_expired,
                    skipped_not_yet_valid,
                )
            result["active_plans"] = active_plans
        except Exception as exc:
            logger.warning("Failed loading planned memories for planner (char=%s): %s", character_id, exc)

        try:
            st_row = await self.db.fetchone(
                """
                SELECT mood_joy, mood_anger, mood_sorrow, mood_fear, conditions_json
                FROM character_states
                WHERE character_id = ?
                """,
                (character_id,),
            )
            if st_row is not None:
                whisper = format_mood_whisper(st_row, now=now_utc)
                if whisper:
                    result["mood_whisper"] = whisper

                joy = float(st_row["mood_joy"] if st_row["mood_joy"] is not None else 6.0)
                anger = float(st_row["mood_anger"] if st_row["mood_anger"] is not None else 6.0)
                sorrow = float(st_row["mood_sorrow"] if st_row["mood_sorrow"] is not None else 6.0)
                fear = float(st_row["mood_fear"] if st_row["mood_fear"] is not None else 6.0)

                has_warm_cond = False
                for cond in _parse_json_list(st_row["conditions_json"]):
                    if not isinstance(cond, dict):
                        continue
                    label = str(cond.get("label") or "").strip()
                    if not label:
                        continue
                    exp_dt = _parse_iso_utc(cond.get("expires_at"))
                    if exp_dt is not None and exp_dt <= now_utc:
                        continue
                    if label == CARE_WARMTH_LABEL or any(k in label for k in ("回暖", "暖", "照顾")):
                        has_warm_cond = True
                        break

                if has_warm_cond or (joy >= 7.0 and max(anger, sorrow, fear) < 7.5):
                    result["is_warm_mood"] = True
        except Exception as exc:
            logger.warning("Failed loading mood state for planner (char=%s): %s", character_id, exc)

        return result

    async def _load_active_fridge_notes(self, now_utc: datetime) -> list[str]:
        """Read up to 3 non-expired living-room fridge notes from system_config.fridge_notes_json."""
        try:
            raw = await self.db.get_config("fridge_notes_json", [])
        except Exception as exc:
            logger.warning("Failed reading fridge_notes_json from system_config: %s", exc)
            return []

        items = _parse_json_list(raw)
        active: list[str] = []
        for entry in items:
            if not isinstance(entry, dict):
                logger.debug("Skipped non-dict fridge_notes_json entry: %r", entry)
                continue
            text = _truncate_clean(str(entry.get("text") or ""), 120)
            if not text:
                logger.debug("Skipped empty fridge_notes_json entry: %r", entry)
                continue
            exp_dt = _parse_iso_utc(entry.get("expires_at"))
            if exp_dt is None:
                logger.debug("Skipped fridge note without valid expires_at: id=%r", entry.get("id"))
                continue
            if exp_dt <= now_utc:
                logger.debug(
                    "Filtered expired fridge note id=%r (expires_at=%s <= now=%s)",
                    entry.get("id"),
                    entry.get("expires_at"),
                    now_utc.isoformat(),
                )
                continue
            active.append(text)
            if len(active) >= 3:
                break
        return active

    async def _read_config_dict_in_conn(self, conn: Any, key: str) -> dict[str, Any]:
        async with conn.execute("SELECT value_json FROM system_config WHERE key = ?", (key,)) as cur:
            row = await cur.fetchone()
        if row is None:
            return {}
        return _parse_json_dict(row["value_json"])

    async def _read_config_str_in_conn(self, conn: Any, key: str) -> str:
        row = await _conn_fetchone(
            conn,
            "SELECT value_json FROM system_config WHERE key = ?",
            (key,),
        )
        if row is None or not row["value_json"]:
            return ""
        try:
            val = json.loads(row["value_json"])
        except Exception:  # noqa: BLE001
            val = row["value_json"]
        return str(val).strip() if isinstance(val, str) and val.strip() else ""

    async def _write_config_dict_in_conn(
        self, conn: Any, key: str, value: dict[str, Any], now_iso: str, max_entries: int = 60
    ) -> None:
        trimmed = dict(list(value.items())[-max_entries:]) if len(value) > max_entries else value
        await conn.execute(
            """
            INSERT INTO system_config (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (key, json.dumps(trimmed, ensure_ascii=False), now_iso),
        )

    @staticmethod
    def _build_moved_event(
        *,
        character_id: str,
        character_name: str,
        diff: dict[str, Any],
        valid_rooms: dict[str, dict[str, Any]],
        activity_text: str,
        reason: str,
        source: str | None = None,
    ) -> dict[str, Any] | None:
        new_room_id = diff.get("new_room_id")
        if not diff.get("room_changed") or not new_room_id or new_room_id not in valid_rooms:
            return None
        room_info = valid_rooms[new_room_id]
        evt: dict[str, Any] = {
            "character_id": character_id,
            "character_name": character_name,
            "from_room_id": diff.get("old_room_id"),
            "to_room_id": new_room_id,
            "to_place_id": room_info["place_id"],
            "to_place_name": room_info["place_name"],
            "to_room_name": room_info["room_name"],
            "activity_text": activity_text,
            "reason": reason,
        }
        if isinstance(source, str) and source.strip():
            evt["source"] = source.strip()
        return evt

    @staticmethod
    def _build_changed_slot_item(
        slot: dict[str, Any],
        valid_rooms: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        h = int(slot["hour"])
        sm = int(slot.get("start_minute") or 0)
        dm = int(slot.get("duration_minutes") or 60)
        rid = slot.get("room_id")
        room_meta = (valid_rooms or {}).get(str(rid or "")) or {}
        room_name = str(slot.get("room_name") or room_meta.get("room_name") or "")
        place_name = str(slot.get("place_name") or room_meta.get("place_name") or "")
        act_val = str(slot.get("activity") or "")
        note_val = str(slot.get("detail_note") or "")
        slot_sleep_state = str(slot.get("sleep_state") or "").strip().lower()
        if slot_sleep_state not in _VALID_SLEEP_STATES:
            slot_sleep_state = infer_sleep_state(h, act_val, note_val)
        return {
            "slot_id": int(slot["id"]) if slot.get("id") is not None else None,
            "hour": h,
            "start_minute": sm,
            "duration_minutes": dm,
            "time_label": str(slot.get("time_label") or format_slot_time_label(h, sm, dm)),
            "room_id": rid,
            "room_name": room_name,
            "place_name": place_name,
            "activity": act_val,
            "sleep_state": slot_sleep_state,
            "is_sleep": slot_sleep_state == "asleep",
        }

    @staticmethod
    def _segment_snapshot(seg: dict[str, Any]) -> dict[str, Any]:
        sm = int(seg.get("start_minute") or 0)
        dm = int(seg.get("duration_minutes") or 60)
        raw_comp = seg.get("companion_with_json")
        if raw_comp is None:
            raw_comp = seg.get("companion_with", [])
        return {
            "start_minute": sm,
            "duration_minutes": dm,
            "room_id": seg.get("room_id"),
            "activity": str(seg.get("activity") or ""),
            "detail_note": str(seg.get("detail_note") or ""),
            "companion_with": [str(x) for x in _parse_json_list(raw_comp)],
            "status": str(seg.get("status") or "planned"),
            "execution_receipt": seg.get("execution_receipt"),
            "source": str(seg.get("source") or "daily_gen"),
            "locked_by_user": bool(seg.get("locked_by_user", False)),
        }

    async def _persist_hour_segments(
        self,
        conn: Any,
        character_id: str,
        local_date: str,
        hour: int,
        segments: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Validate [0, 60) partition invariant and atomically persist an hour's segments inside conn."""
        _assert_valid_hour_partition(segments)
        kept_ids = [int(seg["id"]) for seg in segments if seg.get("id") is not None]
        if kept_ids:
            placeholders = ",".join("?" for _ in kept_ids)
            await conn.execute(
                f"""
                DELETE FROM schedule_slots
                WHERE character_id = ? AND local_date = ? AND hour = ?
                  AND id NOT IN ({placeholders})
                """,
                (character_id, local_date, int(hour), *kept_ids),
            )
        else:
            await conn.execute(
                "DELETE FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = ?",
                (character_id, local_date, int(hour)),
            )

        # Update kept rows first (each stays within its original disjoint interval so start_minute cannot collide)
        for seg in segments:
            if seg.get("id") is not None:
                await conn.execute(
                    """
                    UPDATE schedule_slots
                    SET start_minute = ?, duration_minutes = ?, room_id = ?, activity = ?,
                        detail_note = ?, companion_with_json = ?, status = ?, execution_receipt = ?,
                        source = ?, locked_by_user = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        int(seg["start_minute"]),
                        int(seg["duration_minutes"]),
                        seg["room_id"],
                        seg["activity"],
                        seg["detail_note"],
                        seg["companion_with_json"],
                        seg["status"],
                        seg["execution_receipt"],
                        seg["source"],
                        int(seg["locked_by_user"]),
                        seg["updated_at"],
                        int(seg["id"]),
                    ),
                )

        # Insert newly created segments
        for seg in segments:
            if seg.get("id") is None:
                cur = await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        character_id,
                        local_date,
                        int(hour),
                        int(seg["start_minute"]),
                        int(seg["duration_minutes"]),
                        seg["room_id"],
                        seg["activity"],
                        seg["detail_note"],
                        seg["companion_with_json"],
                        seg["status"],
                        seg["execution_receipt"],
                        seg["source"],
                        int(seg["locked_by_user"]),
                        seg["updated_at"],
                    ),
                )
                seg["id"] = int(cur.lastrowid or 0)

        return segments

    async def upsert_hour_segment(
        self,
        conn: Any,
        character_id: str,
        local_date: str,
        hour: int,
        start_minute: int,
        duration_minutes: int,
        fields: dict[str, Any],
        *,
        respect_locked: bool = True,
        now_iso: str | None = None,
        fallback_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically write [start_minute, start_minute + duration_minutes) inside an hour while
        strictly maintaining the [0, 60) seamless non-overlapping partition invariant and user lock guards.
        """
        h = int(hour)
        if not (0 <= h <= 23):
            raise AppError("ERR_INVALID_HOUR", f"非法小时: {h}（需 0..23）", status_code=400)
        sm = int(start_minute)
        dm = int(duration_minutes)
        if sm not in VALID_START_MINUTES:
            raise AppError("ERR_INVALID_SLOT_MINUTE", f"非法起始分钟: {sm}（仅允许 0/15/30/45）", status_code=400)
        if dm not in VALID_DURATION_MINUTES or (sm + dm) > 60:
            raise AppError(
                "ERR_INVALID_SLOT_DURATION",
                f"非法时段长度: start_minute={sm}, duration_minutes={dm}（总和不可超过 60）",
                status_code=400,
            )

        ts = now_iso or utc_now_iso()
        target_q_start = sm // 15
        target_q_end = (sm + dm) // 15
        target_quarters = list(range(target_q_start, target_q_end))

        def _normalize_fields(src: dict[str, Any], default_status: str = "planned", default_source: str = "daily_gen") -> dict[str, Any]:
            if "companion_with_json" in src and src["companion_with_json"] is not None:
                comp_json = (
                    src["companion_with_json"]
                    if isinstance(src["companion_with_json"], str)
                    else json.dumps([str(x) for x in _parse_json_list(src["companion_with_json"])], ensure_ascii=False)
                )
            elif "companion_with" in src and src["companion_with"] is not None:
                comp_json = json.dumps([str(x) for x in _parse_json_list(src["companion_with"])], ensure_ascii=False)
            else:
                comp_json = "[]"
            return {
                "room_id": src.get("room_id"),
                "activity": str(src.get("activity") or ""),
                "detail_note": str(src.get("detail_note") or ""),
                "companion_with_json": comp_json,
                "status": str(src.get("status") or default_status),
                "execution_receipt": src.get("execution_receipt"),
                "source": str(src.get("source") or default_source),
                "locked_by_user": 1 if bool(src.get("locked_by_user", False)) else 0,
                "updated_at": str(src.get("updated_at") or ts),
            }

        new_payload = _normalize_fields(fields)

        existing_rows = await _conn_fetchall(
            conn,
            """
            SELECT * FROM schedule_slots
            WHERE character_id = ? AND local_date = ? AND hour = ?
            ORDER BY start_minute ASC, id ASC
            """,
            (character_id, local_date, h),
        )
        existing_segs: list[dict[str, Any]] = []
        for r in existing_rows:
            existing_segs.append(
                {
                    "id": int(r["id"]),
                    "character_id": str(r["character_id"]),
                    "local_date": str(r["local_date"]),
                    "hour": int(r["hour"]),
                    "start_minute": int(r["start_minute"] or 0),
                    "duration_minutes": int(r["duration_minutes"] or 60),
                    "room_id": r["room_id"],
                    "activity": str(r["activity"]),
                    "detail_note": str(r["detail_note"] or ""),
                    "companion_with_json": str(r["companion_with_json"] or "[]"),
                    "status": str(r["status"] or "planned"),
                    "execution_receipt": r["execution_receipt"],
                    "source": str(r["source"] or "daily_gen"),
                    "locked_by_user": int(r["locked_by_user"] or 0),
                    "updated_at": str(r["updated_at"] or ts),
                }
            )

        # Map the 4 quarter-hour slots [0,15), [15,30), [30,45), [45,60)
        quarter_tags: list[tuple[str, int]] = []
        locked_quarters: list[int] = []
        writable_quarters: list[int] = []
        before_indices: set[int] = set()
        filler_payload: dict[str, Any] | None = None

        if not existing_segs:
            if fallback_fields is not None:
                filler_payload = _normalize_fields(fallback_fields, default_status="planned", default_source="daily_gen")
            else:
                filler_payload = {
                    **new_payload,
                    "status": "planned",
                    "execution_receipt": None,
                    "locked_by_user": 0,
                }
            if sm > 0 or (sm + dm) < 60:
                logger.info(
                    "upsert_hour_segment filling empty hour around partial sub-slot: char=%s date=%s hour=%d target=%02d..%02d",
                    character_id,
                    local_date,
                    h,
                    sm,
                    sm + dm,
                )
            for q in range(4):
                if q in target_quarters:
                    quarter_tags.append(("NEW", 0))
                    writable_quarters.append(q)
                else:
                    quarter_tags.append(("FILL", 0))
        else:
            existing_owner: list[int | None] = [None, None, None, None]
            for idx, seg in enumerate(existing_segs):
                qs = max(0, min(3, int(seg["start_minute"]) // 15))
                qe = max(qs + 1, min(4, (int(seg["start_minute"]) + int(seg["duration_minutes"])) // 15))
                for q in range(qs, qe):
                    existing_owner[q] = idx

            if any(o is None for o in existing_owner):
                logger.warning(
                    "upsert_hour_segment repairing incomplete hour partition: char=%s date=%s hour=%d owners=%s",
                    character_id,
                    local_date,
                    h,
                    existing_owner,
                )
                for q in range(4):
                    if existing_owner[q] is None:
                        existing_owner[q] = 0

            for q in range(4):
                owner_idx = int(existing_owner[q])  # type: ignore[arg-type]
                if q in target_quarters:
                    if respect_locked and int(existing_segs[owner_idx]["locked_by_user"]) == 1:
                        quarter_tags.append(("OLD", owner_idx))
                        locked_quarters.append(q)
                    else:
                        quarter_tags.append(("NEW", 0))
                        writable_quarters.append(q)
                        before_indices.add(owner_idx)
                else:
                    quarter_tags.append(("OLD", owner_idx))

            if not writable_quarters:
                logger.info(
                    "upsert_hour_segment skipped (fully locked): char=%s date=%s hour=%d target=%02d..%02d",
                    character_id,
                    local_date,
                    h,
                    sm,
                    sm + dm,
                )
                return {
                    "written": False,
                    "skipped_reason": "locked_by_user",
                    "clipped_by_lock": False,
                    "written_segments": [],
                    "segments": existing_segs,
                    "before_segments": [existing_segs[i] for i in sorted(before_indices)],
                }

            if locked_quarters:
                logger.info(
                    "upsert_hour_segment clipped around locked quarters: char=%s date=%s hour=%d target=%02d..%02d locked=%s writable=%s",
                    character_id,
                    local_date,
                    h,
                    sm,
                    sm + dm,
                    [q * 15 for q in locked_quarters],
                    [q * 15 for q in writable_quarters],
                )

        # Coalesce consecutive quarters with identical owner tag into contiguous segments
        runs: list[tuple[str, int, int, int]] = []  # (kind, idx, start_min, dur_min)
        q = 0
        while q < 4:
            kind, idx = quarter_tags[q]
            end_q = q + 1
            while end_q < 4 and quarter_tags[end_q] == (kind, idx):
                end_q += 1
            runs.append((kind, idx, q * 15, (end_q - q) * 15))
            q = end_q

        # Assign preserved IDs cleanly:
        # 1) Each surviving OLD segment claims its original id once (on its first surviving run).
        # 2) Any NEW run starting at an unclaimed existing row's original start_minute reuses that id.
        claimed_ids: set[int] = set()
        old_id_by_start: dict[int, int] = {
            int(seg["start_minute"]): int(seg["id"]) for seg in existing_segs
        }
        result_segments: list[dict[str, Any]] = []
        written_flags: list[bool] = []

        # First pass: determine which OLD ids are claimed by surviving OLD runs
        for kind, idx, _rsm, _rdm in runs:
            if kind == "OLD":
                claimed_ids.add(int(existing_segs[idx]["id"]))

        used_ids: set[int] = set()
        for kind, idx, rsm, rdm in runs:
            if kind == "OLD":
                orig = existing_segs[idx]
                orig_id = int(orig["id"])
                seg_id: int | None = orig_id if orig_id not in used_ids else None
                if seg_id is not None:
                    used_ids.add(seg_id)
                result_segments.append(
                    {
                        "id": seg_id,
                        "character_id": character_id,
                        "local_date": local_date,
                        "hour": h,
                        "start_minute": rsm,
                        "duration_minutes": rdm,
                        "room_id": orig["room_id"],
                        "activity": orig["activity"],
                        "detail_note": orig["detail_note"],
                        "companion_with_json": orig["companion_with_json"],
                        "status": orig["status"],
                        "execution_receipt": orig["execution_receipt"],
                        "source": orig["source"],
                        "locked_by_user": orig["locked_by_user"],
                        "updated_at": ts if (rsm != orig["start_minute"] or rdm != orig["duration_minutes"]) else orig["updated_at"],
                    }
                )
                written_flags.append(False)
            elif kind == "NEW":
                reuse_id = old_id_by_start.get(rsm)
                if reuse_id is not None and reuse_id not in claimed_ids and reuse_id not in used_ids:
                    seg_id = reuse_id
                    used_ids.add(reuse_id)
                else:
                    seg_id = None
                result_segments.append(
                    {
                        "id": seg_id,
                        "character_id": character_id,
                        "local_date": local_date,
                        "hour": h,
                        "start_minute": rsm,
                        "duration_minutes": rdm,
                        **new_payload,
                        "updated_at": ts,
                    }
                )
                written_flags.append(True)
            else:  # FILL
                assert filler_payload is not None
                result_segments.append(
                    {
                        "id": None,
                        "character_id": character_id,
                        "local_date": local_date,
                        "hour": h,
                        "start_minute": rsm,
                        "duration_minutes": rdm,
                        **filler_payload,
                        "updated_at": ts,
                    }
                )
                written_flags.append(False)

        await self._persist_hour_segments(conn, character_id, local_date, h, result_segments)

        written_segments = [seg for seg, is_w in zip(result_segments, written_flags) if is_w]
        before_segments = [existing_segs[i] for i in sorted(before_indices)]
        return {
            "written": True,
            "skipped_reason": None,
            "clipped_by_lock": bool(locked_quarters),
            "written_segments": written_segments,
            "segments": result_segments,
            "before_segments": before_segments,
        }

    # ---- 1. Daily 24h Schedule Generation ----

    @staticmethod
    def _is_subhour_flat_slot(item: dict[str, Any], hour: int) -> bool:
        """Return True iff a flat slot dict carries sub-hour minute metadata (not full [0, 60))."""
        sm = _parse_optional_minute(item.get("start_minute"), hour=hour, is_end=False)
        dm = _parse_optional_minute(item.get("duration_minutes"), hour=hour, is_end=False)
        em = _parse_optional_minute(item.get("end_minute"), hour=hour, is_end=True)
        if sm is None and dm is None and em is None:
            return False
        if sm in (None, 0) and dm in (None, 60) and em in (None, 60):
            return False
        return True

    def _parse_planner_payload_full(
        self,
        raw_content: str,
        *,
        valid_rooms: dict[str, dict[str, Any]],
        default_slots: dict[int, dict[str, Any]],
        character_id: str,
        target_date: str,
        existing_weather: str,
        world_meta: dict[str, Any] | None = None,
    ) -> _ParsedPlannerPayload:
        """Parse and validate schedule_planner JSON response into complete 0..23 segmented slots."""
        payload = _extract_json_object(raw_content)

        town_weather = existing_weather
        raw_weather = payload.get("town_weather")
        if isinstance(raw_weather, str) and raw_weather.strip():
            town_weather = _truncate_clean(raw_weather, 10)

        daily_outfit = ""
        raw_outfit = payload.get("daily_outfit")
        if isinstance(raw_outfit, str) and raw_outfit.strip():
            daily_outfit = _truncate_clean(raw_outfit, _OUTFIT_MAX_CHARS)

        daily_outfit_name = _clean_outfit_name(payload.get("daily_outfit_name"))

        raw_item_id = payload.get("outfit_item_id")
        if raw_item_id is None:
            raw_item_id = payload.get("wardrobe_item_id")
        outfit_item_id: str | None = None
        if isinstance(raw_item_id, str):
            cand_id = raw_item_id.strip()
            if cand_id and cand_id.lower() not in ("null", "none", "n/a"):
                outfit_item_id = cand_id

        raw_slots = payload.get("slots")
        if not isinstance(raw_slots, list):
            raise ValueError("LLM schedule_planner JSON missing 'slots' list")

        raw_by_hour: dict[int, list[dict[str, Any]]] = {}
        mode_by_hour: dict[int, str] = {}
        for item in raw_slots:
            if not isinstance(item, dict) or "hour" not in item:
                continue
            try:
                h = int(item["hour"])
            except (TypeError, ValueError):
                continue
            if not (0 <= h <= 23):
                continue

            if isinstance(item.get("segments"), list):
                seg_dicts = [seg for seg in item["segments"] if isinstance(seg, dict)]
                if not seg_dicts and (item.get("room_id") or item.get("activity")):
                    raw_by_hour[h] = [item]
                else:
                    raw_by_hour[h] = seg_dicts
                mode_by_hour[h] = "segments"
                continue

            is_sub = self._is_subhour_flat_slot(item, h)
            prev_mode = mode_by_hour.get(h)
            if prev_mode is None or prev_mode == "segments":
                raw_by_hour[h] = [item]
                mode_by_hour[h] = "flat_subhour" if is_sub else "flat_full"
            elif is_sub or prev_mode == "flat_subhour":
                raw_by_hour[h].append(item)
                mode_by_hour[h] = "flat_subhour"
            else:
                # Preserve legacy semantics: duplicate traditional full-hour items overwrite previous.
                raw_by_hour[h] = [item]
                mode_by_hour[h] = "flat_full"

        completed_slots: dict[int, list[dict[str, Any]]] = {}
        missing_hours: list[int] = []
        for h in range(24):
            if h in raw_by_hour:
                completed_slots[h] = _normalize_planner_hour_segments(
                    h,
                    raw_by_hour[h],
                    valid_rooms=valid_rooms,
                    default_slot=default_slots[h],
                    character_id=character_id,
                    target_date=target_date,
                    world_meta=world_meta,
                )
            else:
                fallback_seg = dict(default_slots[h])
                fallback_seg["hour"] = h
                fallback_seg["start_minute"] = 0
                fallback_seg["duration_minutes"] = 60
                fallback_seg["companion_with"] = list(default_slots[h].get("companion_with") or [])
                completed_slots[h] = [fallback_seg]
                missing_hours.append(h)

        daily_layers = payload.get("daily_layers")
        if daily_layers is not None and not isinstance(daily_layers, dict):
            logger.warning("Ignoring non-object daily_layers")
            daily_layers = None
        return _ParsedPlannerPayload(
            slots=completed_slots,
            missing_hours=missing_hours,
            town_weather=town_weather,
            daily_outfit=daily_outfit,
            outfit_item_id=outfit_item_id,
            daily_outfit_name=daily_outfit_name,
            daily_layers=daily_layers,
        )

    def _parse_planner_payload(
        self,
        raw_content: str,
        *,
        valid_rooms: dict[str, dict[str, Any]],
        default_slots: dict[int, dict[str, Any]],
        character_id: str,
        target_date: str,
        existing_weather: str,
        world_meta: dict[str, Any] | None = None,
    ) -> tuple[dict[int, list[dict[str, Any]]], list[int], str, str, str | None]:
        """Backwards-compatible 5-tuple wrapper over ``_parse_planner_payload_full``."""
        parsed = self._parse_planner_payload_full(
            raw_content,
            valid_rooms=valid_rooms,
            default_slots=default_slots,
            character_id=character_id,
            target_date=target_date,
            existing_weather=existing_weather,
            world_meta=world_meta,
        )
        return (
            parsed.slots,
            parsed.missing_hours,
            parsed.town_weather,
            parsed.daily_outfit,
            parsed.outfit_item_id,
        )

    async def _sync_planner_trace_manifest_metrics(
        self,
        trace_id: str | None,
        *,
        subslot_hours_count: int,
        total_segments_count: int,
        duplicate_meal_conflicts_initial: int | None = None,
    ) -> None:
        """Persist post-parse planner metrics back into llm_call_traces.manifest_json."""
        clean_tid = str(trace_id or "").strip()
        if not clean_tid or self.db is None:
            return
        try:
            async with self.db.write_transaction() as conn:
                if duplicate_meal_conflicts_initial is not None:
                    cur = await conn.execute(
                        """
                        UPDATE llm_call_traces
                        SET manifest_json = json_set(
                            CASE
                                WHEN json_valid(manifest_json) AND json_type(manifest_json) = 'object'
                                THEN manifest_json
                                ELSE '{}'
                            END,
                            '$.subslot_hours_count', ?,
                            '$.total_segments_count', ?,
                            '$.duplicate_meal_conflicts_initial', ?
                        )
                        WHERE id = ?
                        """,
                        (
                            int(subslot_hours_count),
                            int(total_segments_count),
                            int(duplicate_meal_conflicts_initial),
                            clean_tid,
                        ),
                    )
                else:
                    cur = await conn.execute(
                        """
                        UPDATE llm_call_traces
                        SET manifest_json = json_set(
                            CASE
                                WHEN json_valid(manifest_json) AND json_type(manifest_json) = 'object'
                                THEN manifest_json
                                ELSE '{}'
                            END,
                            '$.subslot_hours_count', ?,
                            '$.total_segments_count', ?
                        )
                        WHERE id = ?
                        """,
                        (
                            int(subslot_hours_count),
                            int(total_segments_count),
                            clean_tid,
                        ),
                    )
                if getattr(cur, "rowcount", None) == 0:
                    logger.debug(
                        "schedule_planner trace manifest metrics sync matched 0 rows for trace_id=%s",
                        clean_tid,
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "schedule_planner failed syncing manifest metrics to llm_call_traces for trace_id=%s: %s",
                clean_tid,
                exc,
            )

    async def generate_daily_schedule(
        self,
        character_id: str,
        local_date: str | None = None,
        force_unlocked: bool = False,
        now: datetime | None = None,
        *,
        household_meal_plan: dict[str, Any] | None = None,
        ignore_peer_char_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Generate or fill a complete 0..23 daily schedule for one character via schedule_planner."""
        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        today_str = local_dt.strftime("%Y-%m-%d")
        current_hour = local_dt.hour
        current_minute = local_dt.minute
        target_date = local_date or today_str
        if not _DATE_RE.match(target_date):
            raise AppError("ERR_INVALID_DATE", f"非法日期格式: {target_date}（需 YYYY-MM-DD）", status_code=400)
        is_today = target_date == today_str

        target_dt = datetime.combine(date.fromisoformat(target_date), local_dt.timetz())
        char_row = await self._get_character(character_id)
        if not bool(char_row.get("enabled", 1)):
            char_name = str(char_row.get("name") or character_id)
            logger.info(
                "generate_daily_schedule rejected disabled character: character_id=%s date=%s",
                character_id,
                target_date,
            )
            raise AppError(
                "ERR_CHARACTER_DISABLED",
                f"「{char_name}」当前已停用封存，请先在角色页重新启用后再生成日程",
                status_code=409,
                detail={"character_id": character_id},
            )
        world_meta = await load_active_world_meta(self.db)
        world_name = str(world_meta.get("name") or "潮汐小镇")
        valid_rooms = await self._load_valid_rooms()
        if not valid_rooms:
            raise AppError("ERR_NO_ROOMS", f"{world_name}暂无可用启用房间", status_code=400)
        user_bedroom_id = _resolve_user_bedroom_room_id(valid_rooms, world_meta)

        existing_rows = await self.db.fetchall(
            """
            SELECT * FROM schedule_slots
            WHERE character_id = ? AND local_date = ?
            ORDER BY hour ASC, start_minute ASC
            """,
            (character_id, target_date),
        )
        existing_by_hour: dict[int, list[dict[str, Any]]] = {}
        for r in existing_rows:
            existing_by_hour.setdefault(int(r["hour"]), []).append(dict(r))
        locked_hours: set[int] = {
            h
            for h, segs in existing_by_hour.items()
            if any(int(seg["locked_by_user"]) == 1 for seg in segs)
        }

        # Idempotent fast path: already complete 24 hours and not forcing regeneration
        if not force_unlocked and len(existing_by_hour) == 24:
            schedule = await self.get_schedule(character_id, local_date=target_date, now=local_dt)
            schedule["generated"] = False
            schedule["fallback_used"] = False
            schedule["guard_rewritten"] = False
            schedule["sfw_retry_used"] = False
            schedule["minimal_safe_retry_used"] = False
            schedule["transient_retry_used"] = False
            schedule["utility_fallback_used"] = False
            schedule["trace_id"] = None
            schedule["repeat_motifs"] = []
            schedule["skipped_locked_hours"] = sorted(locked_hours)
            schedule["skipped_past_hours"] = []
            return schedule

        default_routine = _parse_json_dict(char_row.get("default_routine_json"))
        char_idx = await _get_character_stable_index(self.db, character_id)
        groups_by_place, enabled_chars_by_id, bedroom_by_char = await self._resolve_all_household_groups(
            valid_rooms,
            world_meta=world_meta,
        )
        own_bedroom = bedroom_by_char.get(character_id) or await _resolve_character_bedroom(
            self.db, character_id, default_routine, valid_rooms, world_meta=world_meta
        )
        char_place_id = (
            str(valid_rooms[own_bedroom].get("place_id") or "").strip()
            if own_bedroom in valid_rooms
            else ""
        )
        candidate_group = groups_by_place.get(char_place_id) if char_place_id else None
        household_group = (
            candidate_group
            if (candidate_group is not None and character_id in candidate_group.member_ids)
            else None
        )
        char_name_map: dict[str, str] = {
            cid: str(c.get("name") or cid) for cid, c in enabled_chars_by_id.items()
        }
        char_name_map.setdefault(character_id, str(char_row.get("name") or character_id))

        # Read-only lookup of cached household meal plan (NEVER triggers a new LLM request here)
        active_meal_plan: dict[str, Any] | None = None
        if household_group is not None:
            if isinstance(household_meal_plan, dict):
                active_meal_plan = household_meal_plan
            else:
                active_meal_plan = await load_cached_household_meal_plan(
                    self.db,
                    target_date,
                    household_group.place_id,
                    household_group.member_ids,
                )

        default_slots = _build_default_24h_slots(
            char_row,
            valid_rooms,
            default_routine,
            char_idx=char_idx,
            bedroom_id_override=own_bedroom,
            world_meta=world_meta,
        )

        calendar_ctx = await self._resolve_calendar_context(target_dt)
        now_utc = local_dt.astimezone(timezone.utc)
        continuity_ctx = await self._load_planner_continuity_context(character_id, target_date, now_utc)
        fridge_notes = await self._load_active_fridge_notes(now_utc)
        repeat_motifs = await extract_recent_repeat_motifs(self.db, character_id, target_date, days=3)
        persona_profile = "\n".join(part for part in (
            str(char_row.get("short_bio") or "").strip(),
            await load_character_core_card_brief(self.db, character_id),
            _extract_persona_profile(str(char_row.get("persona_text") or "")),
        ) if part)

        # Peer slots: full room & segment map for A-4 overlap guard, full household kitchen/meal visibility,
        # and deterministically sampled 2~3 public anchors (preserving bathroom encounters untouched).
        peer_rows = await self.db.fetchall(
            """
            SELECT s.character_id, c.name AS char_name, s.hour, s.start_minute, s.duration_minutes,
                   s.room_id, s.activity, s.detail_note, s.locked_by_user
            FROM schedule_slots s
            JOIN characters c ON c.id = s.character_id
            WHERE s.character_id != ? AND s.local_date = ? AND c.enabled = 1
            ORDER BY s.hour ASC, s.start_minute ASC
            """,
            (character_id, target_date),
        )
        norm_ignore_peers: set[str] = {
            str(cid).strip() for cid in (ignore_peer_char_ids or set()) if str(cid or "").strip()
        }
        filtered_peer_rows: list[Any] = []
        skipped_pending_regen_peer_slots = 0
        for pr in peer_rows:
            peer_cid = str(pr["character_id"] or "")
            is_locked_peer = int(pr["locked_by_user"] or 0) == 1
            if norm_ignore_peers and peer_cid in norm_ignore_peers and not is_locked_peer:
                skipped_pending_regen_peer_slots += 1
                continue
            filtered_peer_rows.append(pr)
        if skipped_pending_regen_peer_slots > 0:
            logger.info(
                "schedule_planner ignored %d unlocked pending-regen peer slot(s) for char=%s date=%s ignore_peers=%s",
                skipped_pending_regen_peer_slots,
                character_id,
                target_date,
                sorted(norm_ignore_peers),
            )

        peer_rooms_by_hour: dict[int, set[str]] = {}
        peer_segments_by_hour: dict[int, list[tuple[int, int, str]]] = {}
        peer_household_kitchen_slots: list[dict[str, Any]] = []
        household_kitchen_idx_by_key: dict[tuple[str, int, int, str], int] = {}
        household_kitchen_ref_keys: set[tuple[str, int, int, str]] = set()
        household_member_set = set(household_group.member_ids) if household_group is not None else set()

        for pr in filtered_peer_rows:
            peer_cid = str(pr["character_id"] or "")
            peer_name = str(pr["char_name"] or peer_cid)
            rid = str(pr["room_id"] or "")
            hr = int(pr["hour"])
            sm = int(pr["start_minute"]) if pr["start_minute"] is not None else 0
            dm = int(pr["duration_minutes"]) if pr["duration_minutes"] is not None else 60
            end_min = min(60, sm + max(0, dm))
            act = str(pr["activity"] or "")
            note = str(pr["detail_note"] or "")
            is_locked_peer = int(pr["locked_by_user"] or 0) == 1
            if rid:
                peer_rooms_by_hour.setdefault(hr, set()).add(rid)
                if end_min > sm:
                    peer_segments_by_hour.setdefault(hr, []).append((sm, end_min, rid))
            if (
                household_group is not None
                and peer_cid in household_member_set
                and is_household_meal_reference_slot(
                    rid,
                    act,
                    note,
                    kitchen_room_ids=household_group.kitchen_room_ids,
                    living_room_ids=household_group.living_room_ids,
                )
            ):
                k_key = (peer_cid, hr, sm, rid)
                entry = {
                    "character_id": peer_cid,
                    "character_name": peer_name,
                    "hour": hr,
                    "start_minute": sm,
                    "duration_minutes": dm,
                    "room_id": rid,
                    "activity": act,
                    "detail_note": note,
                    "locked_by_user": is_locked_peer,
                }
                existing_idx = household_kitchen_idx_by_key.get(k_key)
                if existing_idx is None:
                    household_kitchen_idx_by_key[k_key] = len(peer_household_kitchen_slots)
                    peer_household_kitchen_slots.append(entry)
                    household_kitchen_ref_keys.add((peer_name, hr, sm, rid))
                else:
                    prev_entry = peer_household_kitchen_slots[existing_idx]
                    if is_independent_cooking_slot(
                        rid, act, note, kitchen_room_ids=household_group.kitchen_room_ids
                    ) and not is_independent_cooking_slot(
                        prev_entry["room_id"],
                        prev_entry["activity"],
                        prev_entry["detail_note"],
                        kitchen_room_ids=household_group.kitchen_room_ids,
                    ):
                        peer_household_kitchen_slots[existing_idx] = entry

        peer_public_refs: list[dict[str, Any]] = []
        seen_peer_ref_keys: set[tuple[str, int, int, str]] = set()
        for pr in filtered_peer_rows:
            rid = str(pr["room_id"] or "")
            hr = int(pr["hour"])
            sm = int(pr["start_minute"]) if pr["start_minute"] is not None else 0
            dm = int(pr["duration_minutes"]) if pr["duration_minutes"] is not None else 60
            peer_name = str(pr["char_name"] or pr["character_id"] or "")
            if (
                rid in valid_rooms
                and not _is_private_bedroom(valid_rooms[rid])
                and not is_auto_schedule_excluded_room(valid_rooms[rid])
            ):
                ref_key = (peer_name, hr, sm, rid)
                if ref_key in household_kitchen_ref_keys:
                    continue
                if ref_key not in seen_peer_ref_keys:
                    seen_peer_ref_keys.add(ref_key)
                    peer_public_refs.append(
                        {
                            "character_name": peer_name,
                            "hour": hr,
                            "start_minute": sm,
                            "duration_minutes": dm,
                            "room_id": rid,
                            "room_label": f"{valid_rooms[rid]['place_name']}·{valid_rooms[rid]['room_name']}",
                            "activity": pr["activity"],
                        }
                    )

        sampled_peer_refs = _sample_peer_public_anchors(peer_public_refs, target_date, character_id, max_anchors=3)

        effective = await weather_service.get_effective_weather_view(self.db, local_date=target_date)
        snapshot = effective.get("snapshot") if effective["mode"] in ("real", "override") else None
        weather_field = ""
        if snapshot:
            existing_weather = effective["text"]
            brief = weather_codes.format_schedule_weather_brief(snapshot)
            weather_prompt = f"当地天气（以此为准，不生成天气）：{existing_weather} {brief}\n"
        else:
            weather_map = await self.db.get_config("town_weather_by_date", {})
            existing_weather = weather_map.get(target_date, "") if isinstance(weather_map, dict) else ""
            weather_field = "town_weather（<=10字今日当地虚拟天气）、"
            weather_prompt = f"已有今日{world_name}天气（如非空可沿用或保持一致）：{existing_weather or '未定'}\n"

        # Check whether target_date outfit is already locked by user, and load planner wardrobe brief
        existing_outfit = await wardrobe_store.get_current_outfit(
            self.db,
            character_id,
            local_date=target_date,
        )
        # Snapshot captured BEFORE the planner LLM call: the later auto-wear is a
        # CAS write against it so a concurrent manual change, lock or world switch
        # during generation can never be clobbered by this stale plan.
        # `get_current_outfit_raw_for_cas` reads ONLY `character_states.current_outfit_json`
        # — the exact value wear_outfit_if_unchanged compares against — so the
        # fingerprint can never disagree with the writer (no legacy-config fallback,
        # no local_date filter that would abort every cross-day plan).
        raw_state_outfit = await wardrobe_store.get_current_outfit_raw_for_cas(self.db, character_id)
        outfit_expected_fp = wardrobe_store.compute_outfit_fingerprint(raw_state_outfit)
        outfit_expected_wid = await get_active_world_id(self.db)
        outfit_locked = bool(
            isinstance(existing_outfit, dict)
            and existing_outfit.get("locked_by_user")
            and str(existing_outfit.get("local_date") or target_date) == target_date
        )
        locked_outfit_line = (
            wardrobe_store.format_outfit_one_line(existing_outfit, max_chars=_OUTFIT_MAX_CHARS)
            if outfit_locked
            else ""
        )
        today_outfit_existing = (
            existing_outfit
            if is_today
            else await wardrobe_store.get_current_outfit(self.db, character_id, local_date=today_str)
        )
        has_today_current_outfit = bool(
            isinstance(today_outfit_existing, dict)
            and str(today_outfit_existing.get("local_date") or "") == today_str
            and wardrobe_store.format_outfit_one_line(today_outfit_existing, max_chars=_OUTFIT_MAX_CHARS)
        )

        layers_prompt = ""
        if snapshot and not outfit_locked:
            prefs = await free_dressing.preferences(self.db, character_id)
            if prefs["free_dressing"] and prefs["ai_dressing"]:
                saved = await free_dressing.collection(self.db, character_id)
                catalog = "；".join(f"{p['id']}[{p['slot']}]{p['name']}" for p in saved[:20])
                layers_prompt = (
                    '可选顶层字段 daily_layers={"equip_piece_ids":[],"equip_pieces":'
                    '[{"slot":"one_piece","name":"连衣裙","description":"简述","visual_tags":"dress"}]}。'
                    '优先按ID复用收藏单品，缺少时补充新单品；温差大时加可脱卸 outerwear，'
                    '脱后须有完整 top+bottom 或 one_piece。使用分层时 outfit_item_id 填 null。'
                    f"收藏：{catalog or '无'}\n"
                )

        wardrobe_brief_text = ""
        wardrobe_brief_items: list[dict[str, Any]] = []
        try:
            brief_res = await wardrobe_store.build_planner_wardrobe_brief(
                self.db,
                character_id,
                target_date,
            )
            if isinstance(brief_res, tuple) and len(brief_res) == 2:
                wardrobe_brief_text = str(brief_res[0] or "")
                wardrobe_brief_items = [it for it in (brief_res[1] or []) if isinstance(it, dict)]
            elif isinstance(brief_res, str):
                wardrobe_brief_text = brief_res
        except Exception as exc:
            logger.warning("build_planner_wardrobe_brief failed for char=%s: %s", character_id, exc)
        wardrobe_items_by_id: dict[str, dict[str, Any]] = {
            str(it["id"]): it for it in wardrobe_brief_items if it.get("id")
        }

        # Build planner room catalog excluding private/basement rooms, with bedroom boundary annotations
        excluded_auto_room_ids: list[str] = [
            rid for rid, info in valid_rooms.items() if is_auto_schedule_excluded_room(info)
        ]
        planner_rooms: dict[str, dict[str, Any]] = {
            rid: info for rid, info in valid_rooms.items() if not is_auto_schedule_excluded_room(info)
        }
        if not planner_rooms:
            logger.warning(
                "schedule_planner found no non-excluded rooms for char=%s date=%s; falling back to full valid_rooms",
                character_id,
                target_date,
            )
            planner_rooms = valid_rooms
        elif excluded_auto_room_ids:
            logger.info(
                "schedule_planner excluded private/basement rooms from daily auto-schedule catalog: "
                "char=%s date=%s excluded_rooms=%s",
                character_id,
                target_date,
                excluded_auto_room_ids,
            )

        planner_routine = dict(default_routine)
        raw_favs = planner_routine.get("favorite_rooms")
        if isinstance(raw_favs, list):
            safe_favs: list[Any] = []
            dropped_favs: list[str] = []
            for fav_rid in raw_favs:
                if isinstance(fav_rid, str):
                    fav_info = valid_rooms.get(fav_rid)
                    if (
                        is_auto_schedule_excluded_room(fav_info)
                        if fav_info is not None
                        else is_auto_schedule_excluded_room(fav_rid)
                    ):
                        dropped_favs.append(fav_rid)
                        continue
                safe_favs.append(fav_rid)
            if dropped_favs:
                planner_routine["favorite_rooms"] = safe_favs
                logger.info(
                    "schedule_planner stripped excluded private/basement rooms from favorite_rooms prompt hint: "
                    "char=%s date=%s dropped=%s",
                    character_id,
                    target_date,
                    dropped_favs,
                )

        room_lines: list[str] = []
        for rid, info in planner_rooms.items():
            tags: list[str] = [info["category"]] if info["category"] else []
            if rid == own_bedroom:
                tags.append("你的专属卧室")
            elif user_bedroom_id and rid == user_bedroom_id:
                tags.append("用户的卧室，非约定勿默认占用")
            elif _is_private_bedroom(info):
                tags.append("其他角色的私人卧室，非邀请勿随意进入")
            tag_text = f"（{'；'.join(tags)}）" if tags else ""
            room_lines.append(f"- {rid}: {info['place_name']} · {info['room_name']}{tag_text}")
        rooms_text = "\n".join(room_lines)

        own_bedroom_info = valid_rooms.get(own_bedroom)
        own_bedroom_label = (
            f"{own_bedroom}（{own_bedroom_info['place_name']}·{own_bedroom_info['room_name']}）"
            if own_bedroom_info
            else own_bedroom
        )
        repeat_text = "、".join(repeat_motifs) if repeat_motifs else "无"
        def _format_peer_ref_time(p: dict[str, Any]) -> str:
            h_val = int(p["hour"])
            sm_val = int(p.get("start_minute") or 0)
            dm_val = int(p.get("duration_minutes") or 60)
            if sm_val == 0 and dm_val == 60:
                return f"{h_val:02d}:00"
            end_val = sm_val + dm_val
            end_str = f"{h_val + 1:02d}:00" if end_val >= 60 else f"{h_val:02d}:{end_val:02d}"
            return f"{h_val:02d}:{sm_val:02d}-{end_str}"

        peer_text = (
            "\n".join(
                f"- {_format_peer_ref_time(p)} {p['character_name']} 预计在 {p['room_label']}({p['room_id']}): {p['activity']}"
                for p in sampled_peer_refs
            )
            if sampled_peer_refs
            else "暂无其他角色当日公共区域安排"
        )

        user_bed_rule = (
            f"不要默认占用「用户的卧室」（{user_bedroom_id}），"
            if user_bedroom_id
            else "不要默认占用「用户的卧室」，"
        )
        system_prompt = (
            f"你是{world_name}的每日日程规划器。请严格只输出一个合法 JSON 对象，不要附加任何解释或多余文字。\n"
            "输出格式要求：\n"
            f"1. 输出字段：{weather_field}daily_outfit（<=80字该角色今日穿搭）、"
            "daily_outfit_name（可选，<=16字简短中文穿搭名称；选中衣橱单品时可留空或填单品名，自由搭配时填简洁穿搭名）、"
            "outfit_item_id（可选字符串或null；若角色衣橱清单中有适合今日天气、季节与行程场合的主体服饰，按近3天不重样优先从中挑选并填写其精确id；严禁把配饰选为全天唯一主穿搭；正式礼服/婚纱仅限有明确匹配的重要纪念日、正式晚宴或庆典活动，常规日常请选日常外出或居家装；无合适条目或衣橱为空时填null）、"
            "slots（数组，必须精确包含 hour 0 到 23 共 24 条）。\n"
            "2. slots 中每个小时对象支持两种写法（room_id 均须严格取自下方合法房间列表，companion_with 通常为[]）：\n"
            "   - 长活动整小时写法（睡眠、午睡、画稿/工作/看书、逛街/咖啡馆/公园散步、主厨做大餐、围炉吃大餐等）："
            "直接写 {\"hour\": h, \"room_id\": ..., \"activity\": ..., \"detail_note\": ..., \"companion_with\": []}。\n"
            "   - 过渡/短活动 15 分钟分段写法：当某小时包含现实只需 15~30 分钟的短活动时，写 {\"hour\": h, \"segments\": [...]} 按 15 分钟刻度拆成 2~4 段，"
            "每段含 start_minute（0/15/30/45）、duration_minutes（15/30/45，各段无缝铺满 0~60 分钟）、room_id、activity、detail_note、companion_with：\n"
            "     * 起床过渡合并进同一小时（切忌把“赖床”和“晨间洗漱”各硬占一整个小时）：如 00-15 卧室赖床醒神 → 15-30 浴室刷牙洗漱换装 → 30-60 客厅喝水看消息或去厨房准备早饭；\n"
            "     * 临时/夜间短事（凌晨去厨房倒水/拿零食、热留好的饭、出门前准备/回家换鞋歇脚等）占 15~30 分钟，其余时间自然衔接下一活动；\n"
            "     * 睡前洗漱护肤占 15~30 分钟，随后回卧室躺下准备睡；\n"
            "     * 真正泡热水澡（非晨间快速洗漱）可保留 30~45 分钟（如前 45m 泡澡 + 后 15m 回卧室吹发护肤）或整 60 分钟；\n"
            "     * 克制分段：全天仅在约 3~6 个过渡/短事小时自然使用 segments，其余长活动保持整小时，避免整天碎成片。\n"
            "内容与边界硬约束：\n"
            "3. 严格依据「角色核心人设」与「作息偏好」安排生物钟（完整支持 0~23 点及夜猫子/昼伏夜出跨午夜作息）、"
            "宅/外出倾向、具体活动细节与当日穿搭，体现鲜明个性，避免千篇一律的早起晒太阳、喝咖啡与雷同风衣穿搭。\n"
            f"4. 睡眠、补觉与私密独处默认回标注为「你的专属卧室」的房间；{user_bed_rule}"
            "也不要随意占用其他角色的私人卧室（仅在后续聊天明确约定过夜时由动态改写调整）。\n"
            "5. 保持独立生活轨迹，严禁逐小时跟随或照抄同伴行程；全天与同伴同处一室的偶遇时长控制在 2~4 小时左右，其余时间各自安排。\n"
            "6. 所有日程仅为当日计划，请勿虚构已完成结果；请避开近3天高频复读饮食或活动意象。\n"
            "7. 常驻外貌特征与可换衣物分离：daily_outfit 只写衣物、鞋袜与可拆卸配饰，不要把发色、发型、猫耳发箍、创可贴或床头/房间物品混进穿搭里。\n"
            "8. 睡眠与清醒表述清晰无歧义：真正睡着、补眠或午睡的时段，请在 activity 中使用明确的睡眠词（如「睡觉/熟睡/深度睡眠/补眠/补觉/午睡/小憩」）；"
            "睡前准备、犯困或赖床未起请明确写出「睡前/准备睡/犯困/赖床」；起床洗漱、换睡衣或刷手机等清醒活动切勿写成睡眠。"
            "过渡小时内的不同子段可自然区分「赖床/犯困」与「起床洗漱」或「熟睡」。"
        )
        if household_group is not None:
            system_prompt += (
                "\n9. 同住共餐与厨房分工：你与同住室友共用家里厨房。"
                "若下方「今日同住家庭餐桌分工」或「同住室友已排定的今日厨房与用餐时段」显示已有室友在同一餐段（约 ±1~2 小时内）下厨做主餐并留饭，"
                "严禁另起炉灶重做一顿同类主餐——请自然安排一起吃、吃室友留好的热饭、同时间进厨房打下手/备菜摆碗筷，或错开外出吃/吃点心；"
                "若因夜猫子作息完全错开（相差 3 小时以上），或仅倒水/热饮/吃小零食，可自由安排。"
                "浴室、客厅等其他家里公共房间照常自然偶遇，不受限制。"
            )

        meal_plan_text = (
            format_household_meal_plan_for_character(
                active_meal_plan,
                character_id=character_id,
                char_name_map=char_name_map,
                valid_rooms=valid_rooms,
                group=household_group,
            )
            if (household_group is not None and active_meal_plan is not None)
            else ""
        )
        meal_plan_block = (
            f"今日同住家庭餐桌分工（请优先遵循，勿在他人已主厨的餐段另起炉灶）：\n{meal_plan_text}\n"
            if meal_plan_text
            else ""
        )
        peer_kitchen_text = (
            format_peer_household_kitchen_text(peer_household_kitchen_slots, valid_rooms)
            if (household_group is not None and peer_household_kitchen_slots)
            else ""
        )
        peer_kitchen_block = (
            f"同住室友已排定的今日厨房与用餐时段（全量参考，请勿在同一餐段重复开火做主餐）：\n{peer_kitchen_text}\n"
            if peer_kitchen_text
            else ""
        )

        is_warm_mood = bool(continuity_ctx.get("is_warm_mood"))
        wardrobe_block, has_gift_outfit_hint, has_formal_wardrobe_items = (
            _format_wardrobe_for_planner(
                wardrobe_brief_text,
                wardrobe_brief_items,
                outfit_locked=outfit_locked,
                locked_outfit_line=locked_outfit_line,
                calendar_ctx=calendar_ctx,
                is_warm_mood=is_warm_mood,
            )
        )

        continuity_lines: list[str] = []
        if continuity_ctx.get("yesterday_diary"):
            continuity_lines.append(f"- 昨日日记摘录：{continuity_ctx['yesterday_diary']}")
        if continuity_ctx.get("active_plans"):
            continuity_lines.append(f"- 记挂的未过期约定：{'；'.join(continuity_ctx['active_plans'])}")
        if continuity_ctx.get("mood_whisper"):
            continuity_lines.append(f"- 当前心境氛围：{continuity_ctx['mood_whisper']}")
        continuity_block = (
            "昨日余韵与心愿参考（仅作今日情绪延续与灵感参考，未落实约定请按计划排入，严禁提前虚构已完成结果）：\n"
            + "\n".join(continuity_lines)
            + "\n"
            if continuity_lines
            else ""
        )

        fridge_block = (
            "客厅冰箱上的便签（用户留下的近期小纸条，可自然融入今日安排参考）：\n"
            + "\n".join(f"- {note}" for note in fridge_notes)
            + "\n"
            if fridge_notes
            else ""
        )

        def _build_planner_user_prompt(
            persona_label: str | None,
            persona_body: str | None,
            *,
            bio_override: str | None = None,
            include_flavor_context: bool = True,
        ) -> str:
            bio_text = bio_override if bio_override is not None else (char_row.get("short_bio") or "无")
            persona_block = f"{persona_label}：\n{persona_body}\n" if (persona_label and persona_body) else ""
            flavor_continuity = continuity_block if include_flavor_context else ""
            flavor_fridge = fridge_block if include_flavor_context else ""
            return (
                f"角色：{char_row['name']}（id={character_id}）\n"
                f"专属卧室：{own_bedroom_label}\n"
                f"角色简介：{bio_text}\n"
                f"{persona_block}"
                f"作息偏好：{json.dumps(planner_routine, ensure_ascii=False)}\n"
                f"日期与历法：{calendar_ctx.get('summary') or target_date}\n"
                f"{weather_prompt}{layers_prompt}"
                f"{wardrobe_block}"
                f"{flavor_continuity}"
                f"{flavor_fridge}"
                f"近3天高频复读意象（今日请勿连续复刻）：{repeat_text}\n"
                f"{meal_plan_block}"
                f"{peer_kitchen_block}"
                f"同伴当日零星动向参考（仅作偶遇灵感，严禁逐小时跟随或照抄）：\n{peer_text}\n"
                f"合法房间列表（room_id 必须严格匹配）：\n{rooms_text}\n"
                "请输出严格 JSON。"
            )

        user_prompt = _build_planner_user_prompt(
            "角色核心人设",
            persona_profile or "（未提供详细人设）",
        )
        active_user_prompt = user_prompt

        manifest = {
            "purpose": "schedule_planner",
            "character_id": character_id,
            "local_date": target_date,
            "own_bedroom": own_bedroom,
            "calendar_context": calendar_ctx,
            "repeat_motifs": repeat_motifs,
            "valid_room_ids": list(planner_rooms.keys()),
            "excluded_auto_room_ids": excluded_auto_room_ids,
            "peer_reference_count": len(sampled_peer_refs),
            "peer_total_public_count": len(peer_public_refs),
            "persona_profile_chars": len(persona_profile),
            "wardrobe_item_count": len(wardrobe_brief_items),
            "outfit_locked": outfit_locked,
            "has_yesterday_diary": bool(continuity_ctx.get("yesterday_diary")),
            "active_plans_count": len(continuity_ctx.get("active_plans") or []),
            "fridge_notes_count": len(fridge_notes),
            "warm_or_special_day_gift_hint": has_gift_outfit_hint,
            "has_formal_wardrobe_items": has_formal_wardrobe_items,
            "household_place_id": household_group.place_id if household_group is not None else None,
            "household_meal_plan_used": bool(meal_plan_text),
            "peer_household_kitchen_count": len(peer_household_kitchen_slots),
            "duplicate_meal_conflicts_initial": 0,
            "subslot_hours_count": 0,
            "total_segments_count": 0,
            "slots": [
                {"slot_key": "planner_system", "rendered_text": system_prompt},
                {"slot_key": "planner_input", "rendered_text": user_prompt},
            ],
        }

        final_slots: dict[int, list[dict[str, Any]]] = {}
        missing_hours: list[int] = []
        town_weather = existing_weather
        daily_layers = None
        daily_outfit = ""
        daily_outfit_name = ""
        outfit_item_id: str | None = None
        fallback_used = False
        guard_rewritten = False
        sfw_retry_used = False
        minimal_safe_retry_used = False
        transient_retry_used = False
        utility_fallback_used = False
        trace_id: str | None = None

        initial_raw_content = ""
        initial_got_response = False
        initial_error: Exception | None = None
        initial_is_refusal = False

        try:
            if self.llm_client is None:
                raise RuntimeError("llm_client is not configured")
            llm_res = await self.llm_client.complete(
                purpose="schedule_planner",
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                manifest=manifest,
                character_id=character_id,
            )
            trace_id = getattr(llm_res, "trace_id", None)
            initial_raw_content = str(getattr(llm_res, "content", "") or "")
            initial_got_response = True
            if _is_moderation_refusal(initial_raw_content):
                initial_is_refusal = True
                raise ValueError("LLM moderation refusal detected in schedule_planner response")
            parsed_initial = self._parse_planner_payload_full(
                initial_raw_content,
                valid_rooms=valid_rooms,
                default_slots=default_slots,
                character_id=character_id,
                target_date=target_date,
                existing_weather=existing_weather,
                world_meta=world_meta,
            )
            final_slots = parsed_initial.slots
            missing_hours = parsed_initial.missing_hours
            town_weather = parsed_initial.town_weather
            daily_outfit = parsed_initial.daily_outfit
            daily_outfit_name = parsed_initial.daily_outfit_name
            outfit_item_id = parsed_initial.outfit_item_id
            daily_layers = parsed_initial.daily_layers
        except Exception as exc:
            initial_error = exc
            if not initial_is_refusal and _is_moderation_refusal(str(exc)):
                initial_is_refusal = True

        # Stage 1b: Transient timeout / upstream 5xx / response.failed self-healing
        # (1 short-backoff retry on schedule_planner -> 1 fallback attempt on utility_default fast model).
        # When LLMClient already resolved and executed a configured fallback route for schedule_planner,
        # skip Stage 1b so we never stack up to 6-9 redundant requests.
        transient_failure_notes: list[str] = []
        client_fallback_configured = False
        if initial_error is not None and self.llm_client is not None:
            if (
                isinstance(initial_error, AppError)
                and isinstance(initial_error.detail, dict)
                and bool(initial_error.detail.get("fallback_used"))
            ):
                client_fallback_configured = True
            else:
                resolve_route_fn = getattr(self.llm_client, "resolve_route", None)
                resolve_fallback_fn = getattr(self.llm_client, "resolve_fallback_route", None)
                if callable(resolve_route_fn) and callable(resolve_fallback_fn):
                    try:
                        primary_route = await resolve_route_fn("schedule_planner")
                        fb_route = await resolve_fallback_fn("schedule_planner", primary_route)
                        client_fallback_configured = fb_route is not None
                    except Exception:
                        client_fallback_configured = False

        if client_fallback_configured and initial_error is not None:
            transient_failure_notes.append(
                f"configured_fallback_exhausted={type(initial_error).__name__}: {initial_error}"
            )
            logger.info(
                "schedule_planner already executed configured model fallback for char=%s date=%s; "
                "skipping stacked Stage-1b retry and hardcoded utility_default fallback",
                character_id,
                target_date,
            )

        if (
            initial_error is not None
            and self.llm_client is not None
            and not client_fallback_configured
            and not initial_is_refusal
            and not initial_got_response
            and _is_transient_planner_error(initial_error)
        ):
            transient_failure_notes.append(f"primary={type(initial_error).__name__}: {initial_error}")
            backoff_s = self.transient_retry_backoff_seconds
            logger.warning(
                "schedule_planner hit transient error for char=%s date=%s trace_id=%s err=%s; "
                "retrying once after %.1fs backoff",
                character_id,
                target_date,
                trace_id,
                initial_error,
                backoff_s,
            )
            if backoff_s > 0:
                await asyncio.sleep(backoff_s)

            retry_manifest = {
                **manifest,
                "transient_retry": 1,
            }
            transient_retry_err: Exception | None = None
            try:
                tr_res = await self.llm_client.complete(
                    purpose="schedule_planner",
                    system_prompt=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                    manifest=retry_manifest,
                    character_id=character_id,
                )
                trace_id = getattr(tr_res, "trace_id", None) or trace_id
                tr_raw_content = str(getattr(tr_res, "content", "") or "")
                initial_raw_content = tr_raw_content
                initial_got_response = True
                if _is_moderation_refusal(tr_raw_content):
                    initial_is_refusal = True
                    raise ValueError("LLM moderation refusal detected in transient retry response")
                parsed_tr = self._parse_planner_payload_full(
                    tr_raw_content,
                    valid_rooms=valid_rooms,
                    default_slots=default_slots,
                    character_id=character_id,
                    target_date=target_date,
                    existing_weather=existing_weather,
                    world_meta=world_meta,
                )
                final_slots = parsed_tr.slots
                missing_hours = parsed_tr.missing_hours
                town_weather = parsed_tr.town_weather
                daily_outfit = parsed_tr.daily_outfit
                daily_outfit_name = parsed_tr.daily_outfit_name
                outfit_item_id = parsed_tr.outfit_item_id
                daily_layers = parsed_tr.daily_layers
                transient_retry_used = True
                initial_error = None
                logger.info(
                    "schedule_planner transient retry succeeded for char=%s date=%s trace_id=%s",
                    character_id,
                    target_date,
                    trace_id,
                )
            except Exception as tr_exc:
                transient_retry_err = tr_exc
                initial_error = tr_exc
                if not initial_is_refusal and _is_moderation_refusal(str(tr_exc)):
                    initial_is_refusal = True
                transient_failure_notes.append(f"retry1={type(tr_exc).__name__}: {tr_exc}")

            # If transient retry still failed (and was not a moderation refusal), fall back once to utility_default
            if transient_retry_err is not None and not initial_is_refusal:
                logger.warning(
                    "schedule_planner transient retry failed for char=%s date=%s trace_id=%s err=%s; "
                    "falling back once to utility_default fast model",
                    character_id,
                    target_date,
                    trace_id,
                    transient_retry_err,
                )
                utility_manifest = {
                    **manifest,
                    "purpose": "utility_default",
                    "fallback_from": "schedule_planner",
                    "utility_fallback": True,
                }
                initial_got_response = False
                try:
                    util_res = await self.llm_client.complete(
                        purpose="utility_default",
                        system_prompt=system_prompt,
                        messages=[{"role": "user", "content": user_prompt}],
                        manifest=utility_manifest,
                        character_id=character_id,
                    )
                    trace_id = getattr(util_res, "trace_id", None) or trace_id
                    util_raw_content = str(getattr(util_res, "content", "") or "")
                    initial_raw_content = util_raw_content
                    initial_got_response = True
                    if _is_moderation_refusal(util_raw_content):
                        initial_is_refusal = True
                        raise ValueError("LLM moderation refusal detected in utility_default fallback response")
                    parsed_util = self._parse_planner_payload_full(
                        util_raw_content,
                        valid_rooms=valid_rooms,
                        default_slots=default_slots,
                        character_id=character_id,
                        target_date=target_date,
                        existing_weather=existing_weather,
                        world_meta=world_meta,
                    )
                    final_slots = parsed_util.slots
                    missing_hours = parsed_util.missing_hours
                    town_weather = parsed_util.town_weather
                    daily_outfit = parsed_util.daily_outfit
                    daily_outfit_name = parsed_util.daily_outfit_name
                    outfit_item_id = parsed_util.outfit_item_id
                    daily_layers = parsed_util.daily_layers
                    utility_fallback_used = True
                    initial_error = None
                    logger.info(
                        "schedule_planner utility_default fast-model fallback succeeded for char=%s date=%s trace_id=%s",
                        character_id,
                        target_date,
                        trace_id,
                    )
                except Exception as util_exc:
                    initial_error = util_exc
                    if not initial_is_refusal and _is_moderation_refusal(str(util_exc)):
                        initial_is_refusal = True
                    transient_failure_notes.append(f"utility_default={type(util_exc).__name__}: {util_exc}")

        if initial_error is not None:
            initial_preview = _preview_llm_text(initial_raw_content)
            can_sfw_retry = (
                self.llm_client is not None
                and bool(persona_profile)
                and (initial_is_refusal or initial_got_response)
            )
            if can_sfw_retry:
                sfw_persona = _sanitize_persona_for_sfw_retry(persona_profile)
                sfw_body = (
                    sfw_persona
                    if sfw_persona
                    else "（已省略敏感设定，请严格依据上方角色简介与作息偏好规划日常行程）"
                )
                sfw_user_prompt = _build_planner_user_prompt("角色日常画像（安全摘要）", sfw_body)
                sfw_manifest = {
                    **manifest,
                    "sfw_retry": True,
                    "sfw_persona_chars": len(sfw_persona),
                    "initial_refusal": initial_is_refusal,
                    "slots": [
                        {"slot_key": "planner_system", "rendered_text": system_prompt},
                        {"slot_key": "planner_sfw_retry_input", "rendered_text": sfw_user_prompt},
                    ],
                }
                logger.warning(
                    "schedule_planner initial attempt failed (refusal=%s) for char=%s date=%s trace_id=%s "
                    "err=%s raw_preview=%r; retrying once with SFW persona summary (sfw_chars=%d)",
                    initial_is_refusal,
                    character_id,
                    target_date,
                    trace_id,
                    initial_error,
                    initial_preview,
                    len(sfw_persona),
                )
                retry_raw_content = ""
                retry_is_refusal = False
                retry_error: Exception | None = None
                try:
                    retry_res = await self.llm_client.complete(
                        purpose="schedule_planner",
                        system_prompt=system_prompt,
                        messages=[{"role": "user", "content": sfw_user_prompt}],
                        manifest=sfw_manifest,
                        character_id=character_id,
                    )
                    trace_id = getattr(retry_res, "trace_id", None) or trace_id
                    retry_raw_content = str(getattr(retry_res, "content", "") or "")
                    if _is_moderation_refusal(retry_raw_content):
                        retry_is_refusal = True
                        raise ValueError("LLM moderation refusal detected in SFW retry response")
                    parsed_sfw = self._parse_planner_payload_full(
                        retry_raw_content,
                        valid_rooms=valid_rooms,
                        default_slots=default_slots,
                        character_id=character_id,
                        target_date=target_date,
                        existing_weather=existing_weather,
                        world_meta=world_meta,
                    )
                    final_slots = parsed_sfw.slots
                    missing_hours = parsed_sfw.missing_hours
                    town_weather = parsed_sfw.town_weather
                    daily_outfit = parsed_sfw.daily_outfit
                    daily_outfit_name = parsed_sfw.daily_outfit_name
                    outfit_item_id = parsed_sfw.outfit_item_id
                    daily_layers = parsed_sfw.daily_layers
                    sfw_retry_used = True
                    active_user_prompt = sfw_user_prompt
                    logger.info(
                        "schedule_planner SFW retry succeeded for char=%s date=%s trace_id=%s",
                        character_id,
                        target_date,
                        trace_id,
                    )
                except Exception as retry_exc:
                    retry_error = retry_exc
                    if not retry_is_refusal and _is_moderation_refusal(str(retry_exc)):
                        retry_is_refusal = True

                if retry_error is not None:
                    retry_preview = _preview_llm_text(retry_raw_content)
                    # Stage 3: If SFW retry with persona summary STILL hit moderation refusal,
                    # run 1 final minimal_safe_retry omitting persona_text completely.
                    if retry_is_refusal and bool(sfw_persona):
                        raw_bio = str(char_row.get("short_bio") or "").strip()
                        extra_sfw_re = _get_extra_sfw_regex()
                        safe_bio = (
                            _sanitize_sfw_text_segment(raw_bio, extra_re=extra_sfw_re)
                            if (raw_bio and _matches_sfw_unsafe(raw_bio, extra_re=extra_sfw_re))
                            else (raw_bio or "无")
                        ) or "无"
                        minimal_user_prompt = _build_planner_user_prompt(
                            None,
                            None,
                            bio_override=safe_bio,
                            include_flavor_context=False,
                        )
                        minimal_manifest = {
                            **manifest,
                            "sfw_retry": True,
                            "minimal_safe_retry": True,
                            "sfw_persona_chars": 0,
                            "slots": [
                                {"slot_key": "planner_system", "rendered_text": system_prompt},
                                {"slot_key": "planner_minimal_safe_retry_input", "rendered_text": minimal_user_prompt},
                            ],
                        }
                        logger.warning(
                            "schedule_planner SFW retry still hit moderation refusal for char=%s date=%s trace_id=%s "
                            "raw_preview=%r; running minimal_safe_retry without persona_text",
                            character_id,
                            target_date,
                            trace_id,
                            retry_preview,
                        )
                        min_raw_content = ""
                        try:
                            min_res = await self.llm_client.complete(
                                purpose="schedule_planner",
                                system_prompt=system_prompt,
                                messages=[{"role": "user", "content": minimal_user_prompt}],
                                manifest=minimal_manifest,
                                character_id=character_id,
                            )
                            trace_id = getattr(min_res, "trace_id", None) or trace_id
                            min_raw_content = str(getattr(min_res, "content", "") or "")
                            if _is_moderation_refusal(min_raw_content):
                                raise ValueError("LLM moderation refusal detected in minimal_safe_retry response")
                            parsed_min = self._parse_planner_payload_full(
                                min_raw_content,
                                valid_rooms=valid_rooms,
                                default_slots=default_slots,
                                character_id=character_id,
                                target_date=target_date,
                                existing_weather=existing_weather,
                                world_meta=world_meta,
                            )
                            final_slots = parsed_min.slots
                            missing_hours = parsed_min.missing_hours
                            town_weather = parsed_min.town_weather
                            daily_outfit = parsed_min.daily_outfit
                            daily_outfit_name = parsed_min.daily_outfit_name
                            outfit_item_id = parsed_min.outfit_item_id
                            daily_layers = parsed_min.daily_layers
                            sfw_retry_used = True
                            minimal_safe_retry_used = True
                            active_user_prompt = minimal_user_prompt
                            logger.info(
                                "schedule_planner minimal_safe_retry succeeded for char=%s date=%s trace_id=%s",
                                character_id,
                                target_date,
                                trace_id,
                            )
                        except Exception as min_exc:
                            fallback_used = True
                            logger.warning(
                                "schedule_planner minimal_safe_retry failed for char=%s date=%s trace_id=%s "
                                "err=%s raw_preview=%r; degrading to default_routine_json",
                                character_id,
                                target_date,
                                trace_id,
                                min_exc,
                                _preview_llm_text(min_raw_content),
                            )
                            final_slots = {h: [dict(default_slots[h])] for h in range(24)}
                    else:
                        fallback_used = True
                        logger.warning(
                            "schedule_planner SFW retry failed for char=%s date=%s trace_id=%s err=%s "
                            "raw_preview=%r; degrading to default_routine_json",
                            character_id,
                            target_date,
                            trace_id,
                            retry_error,
                            retry_preview,
                        )
                        final_slots = {h: [dict(default_slots[h])] for h in range(24)}
            else:
                fallback_used = True
                logger.warning(
                    "schedule_planner failed for char=%s date=%s trace_id=%s err=%s attempts=[%s] raw_preview=%r; "
                    "degrading to default_routine_json with source='fallback'",
                    character_id,
                    target_date,
                    trace_id,
                    initial_error,
                    "; ".join(transient_failure_notes) if transient_failure_notes else "single_attempt",
                    initial_preview,
                )
                final_slots = {h: [dict(default_slots[h])] for h in range(24)}

        # A-4: Post-generation overlap, wrong-my-bedroom & duplicate home-kitchen cooking guard (at most 1 rewrite)
        pre_guard_trace_id: str | None = None
        pre_guard_subslot_hours: int = 0
        pre_guard_total_segments: int = 0
        if not fallback_used:
            pre_guard_trace_id = trace_id
            pre_guard_subslot_hours = sum(1 for segs in final_slots.values() if len(segs) > 1)
            pre_guard_total_segments = sum(len(segs) for segs in final_slots.values())
            manifest["subslot_hours_count"] = pre_guard_subslot_hours
            manifest["total_segments_count"] = pre_guard_total_segments
            same_hours, wrong_bed_hours = _evaluate_schedule_guard(
                final_slots,
                peer_rooms_by_hour,
                own_bedroom,
                locked_hours,
                user_bedroom_id=user_bedroom_id,
                peer_segments_by_hour=peer_segments_by_hour,
            )
            meal_guard_locked_hours = (
                locked_hours | {h for h in existing_by_hour if h < current_hour}
                if (force_unlocked and is_today)
                else locked_hours
            )
            duplicate_meal_conflicts = (
                find_duplicate_meal_cooking_conflicts(
                    final_slots,
                    peer_household_kitchen_slots,
                    kitchen_room_ids=household_group.kitchen_room_ids,
                    locked_hours=meal_guard_locked_hours,
                )
                if (household_group is not None and peer_household_kitchen_slots)
                else []
            )
            manifest["duplicate_meal_conflicts_initial"] = len(duplicate_meal_conflicts)
            if len(same_hours) > 8 or len(wrong_bed_hours) >= 4 or len(duplicate_meal_conflicts) > 0:
                logger.info(
                    "schedule_planner guard triggered rewrite: char=%s date=%s same_room_hours=%s (count=%d) "
                    "wrong_my_bedroom_hours=%s (count=%d) duplicate_meal_conflicts=%d own_bedroom=%s",
                    character_id,
                    target_date,
                    same_hours,
                    len(same_hours),
                    wrong_bed_hours,
                    len(wrong_bed_hours),
                    len(duplicate_meal_conflicts),
                    own_bedroom,
                )
                conflict_notes: list[str] = []
                if len(same_hours) > 8:
                    hrs_str = "、".join(f"{h:02d}:00" for h in same_hours)
                    conflict_notes.append(
                        f"- 上一版草稿在以下 {len(same_hours)} 个时段与同伴处在同一房间（{hrs_str}），重合过高！"
                        "请严格保持独立生活轨迹，把大部分时段分散到不同房间与独立活动，全天同室偶遇控制在 2~4 小时左右。"
                    )
                if len(wrong_bed_hours) >= 4 and user_bedroom_id:
                    hrs_str = "、".join(f"{h:02d}:00" for h in wrong_bed_hours)
                    conflict_notes.append(
                        f"- 上一版草稿在以下 {len(wrong_bed_hours)} 个时段错误占用了用户卧室 {user_bedroom_id}（{hrs_str}）！"
                        f"睡眠、补觉与私密独处必须回到你的专属卧室 {own_bedroom_label}，不要默认占用 {user_bedroom_id}。"
                    )
                for conflict in duplicate_meal_conflicts:
                    c_hour = int(conflict["hour"])
                    c_sm = int(conflict.get("start_minute") or 0)
                    c_time = f"{c_hour:02d}:{c_sm:02d}"
                    c_act = str(conflict.get("activity") or "独立做饭")
                    p_name = str(conflict.get("peer_name") or "同住室友")
                    p_hour = int(conflict["peer_hour"])
                    p_sm = int(conflict.get("peer_start_minute") or 0)
                    p_time = f"{p_hour:02d}:{p_sm:02d}"
                    p_act = str(conflict.get("peer_activity") or "下厨做饭")
                    conflict_notes.append(
                        f"- 上一版草稿在 {c_time} 安排了「{c_act}」，与同住室友 {p_name} 已排定的 "
                        f"{p_time}「{p_act}」处于同一餐段，属于共用厨房重复开火！"
                        f"请不要另起炉灶重做一顿主餐——请改为和 {p_name} 一起吃、吃 {p_name} 留好的热饭、"
                        f"在 {p_time} 进厨房帮 {p_name} 打下手备菜，或改为其他非做饭活动（浴室、客厅日常等其他房间不受限制）。"
                    )

                rewrite_user_prompt = (
                    active_user_prompt
                    + "\n\n【自检冲突修正要求（必须据此重新规划并输出完整 24 小时严格 JSON）】\n"
                    + "\n".join(conflict_notes)
                )
                rewrite_manifest = {
                    **manifest,
                    "guard_rewrite": True,
                    "sfw_retry": sfw_retry_used,
                    "initial_same_room_hours": same_hours,
                    "initial_wrong_my_bedroom_hours": wrong_bed_hours,
                    "duplicate_meal_conflicts_initial": len(duplicate_meal_conflicts),
                    "initial_duplicate_meal_conflicts": duplicate_meal_conflicts,
                    "slots": [
                        {"slot_key": "planner_system", "rendered_text": system_prompt},
                        {"slot_key": "planner_rewrite_input", "rendered_text": rewrite_user_prompt},
                    ],
                }
                rw_raw_content = ""
                rewrite_purpose = "utility_default" if utility_fallback_used else "schedule_planner"
                try:
                    rewrite_res = await self.llm_client.complete(
                        purpose=rewrite_purpose,
                        system_prompt=system_prompt,
                        messages=[{"role": "user", "content": rewrite_user_prompt}],
                        manifest=rewrite_manifest,
                        character_id=character_id,
                    )
                    rw_trace_id = getattr(rewrite_res, "trace_id", None)
                    rw_raw_content = str(getattr(rewrite_res, "content", "") or "")
                    if _is_moderation_refusal(rw_raw_content):
                        raise ValueError("LLM moderation refusal detected in guard rewrite response")
                    rw_parsed = self._parse_planner_payload_full(
                        rw_raw_content,
                        valid_rooms=valid_rooms,
                        default_slots=default_slots,
                        character_id=character_id,
                        target_date=target_date,
                        existing_weather=existing_weather,
                        world_meta=world_meta,
                    )
                    rw_slots = rw_parsed.slots
                    rw_missing = rw_parsed.missing_hours
                    rw_weather = rw_parsed.town_weather
                    rw_outfit = rw_parsed.daily_outfit
                    rw_outfit_name = rw_parsed.daily_outfit_name
                    rw_item_id = rw_parsed.outfit_item_id
                    rw_same, rw_wrong_bed = _evaluate_schedule_guard(
                        rw_slots,
                        peer_rooms_by_hour,
                        own_bedroom,
                        locked_hours,
                        user_bedroom_id=user_bedroom_id,
                        peer_segments_by_hour=peer_segments_by_hour,
                    )
                    rw_dup_meals = (
                        find_duplicate_meal_cooking_conflicts(
                            rw_slots,
                            peer_household_kitchen_slots,
                            kitchen_room_ids=household_group.kitchen_room_ids,
                            locked_hours=meal_guard_locked_hours,
                        )
                        if (household_group is not None and peer_household_kitchen_slots)
                        else []
                    )
                    init_rank = _guard_violation_rank(
                        same_hours, wrong_bed_hours, duplicate_meal_conflicts
                    )
                    rw_rank = _guard_violation_rank(rw_same, rw_wrong_bed, rw_dup_meals)
                    if rw_rank < init_rank:
                        final_slots = rw_slots
                        missing_hours = rw_missing
                        town_weather = rw_weather or town_weather
                        if rw_outfit or rw_item_id or rw_outfit_name or rw_parsed.daily_layers:
                            daily_layers = rw_parsed.daily_layers
                            daily_outfit = rw_outfit or daily_outfit
                            outfit_item_id = rw_item_id
                            daily_outfit_name = rw_outfit_name
                        trace_id = rw_trace_id or trace_id
                        guard_rewritten = True
                        logger.info(
                            "schedule_planner guard adopted rewrite: char=%s date=%s "
                            "same_room=%d->%d wrong_my_bedroom=%d->%d dup_meals=%d->%d",
                            character_id,
                            target_date,
                            len(same_hours),
                            len(rw_same),
                            len(wrong_bed_hours),
                            len(rw_wrong_bed),
                            len(duplicate_meal_conflicts),
                            len(rw_dup_meals),
                        )
                    else:
                        logger.info(
                            "schedule_planner guard kept initial draft: char=%s date=%s "
                            "initial=(same:%d,wrong_bed:%d,dup_meals:%d) rewrite=(same:%d,wrong_bed:%d,dup_meals:%d)",
                            character_id,
                            target_date,
                            len(same_hours),
                            len(wrong_bed_hours),
                            len(duplicate_meal_conflicts),
                            len(rw_same),
                            len(rw_wrong_bed),
                            len(rw_dup_meals),
                        )
                except Exception as exc:
                    logger.warning(
                        "schedule_planner guard rewrite failed for char=%s date=%s err=%s raw_preview=%r; keeping initial draft",
                        character_id,
                        target_date,
                        exc,
                        _preview_llm_text(rw_raw_content),
                    )

        manifest["subslot_hours_count"] = sum(1 for segs in final_slots.values() if len(segs) > 1)
        manifest["total_segments_count"] = sum(len(segs) for segs in final_slots.values())

        if not fallback_used:
            dup_conflicts_initial = int(manifest.get("duplicate_meal_conflicts_initial", 0))
            if pre_guard_trace_id and pre_guard_trace_id != trace_id:
                await self._sync_planner_trace_manifest_metrics(
                    pre_guard_trace_id,
                    subslot_hours_count=pre_guard_subslot_hours,
                    total_segments_count=pre_guard_total_segments,
                    duplicate_meal_conflicts_initial=dup_conflicts_initial,
                )
            if trace_id:
                await self._sync_planner_trace_manifest_metrics(
                    trace_id,
                    subslot_hours_count=int(manifest["subslot_hours_count"]),
                    total_segments_count=int(manifest["total_segments_count"]),
                    duplicate_meal_conflicts_initial=dup_conflicts_initial,
                )
        elif trace_id:
            logger.debug(
                "schedule_planner skipped trace manifest metrics sync on fallback_used=True (trace_id=%s)",
                trace_id,
            )

        if missing_hours:
            logger.warning(
                "schedule_planner missed hours=%s for char=%s date=%s; filled from default_routine",
                missing_hours,
                character_id,
                target_date,
            )

        if fallback_used:
            outfit_item_id = None
            daily_outfit_name = ""

        matched_item: dict[str, Any] | None = None
        matched_item_id: str | None = None
        if not outfit_locked and outfit_item_id:
            cand_item = wardrobe_items_by_id.get(outfit_item_id)
            if cand_item is None:
                cand_item = await wardrobe_store.get_wardrobe_item(self.db, outfit_item_id)
            if (
                isinstance(cand_item, dict)
                and str(cand_item.get("character_id") or "") == character_id
                and not cand_item.get("archived")
                and str(cand_item.get("category") or "") != "accessory"
            ):
                matched_item = cand_item
                matched_item_id = str(cand_item["id"])
            elif isinstance(cand_item, dict) and str(cand_item.get("category") or "") == "accessory":
                logger.warning(
                    "schedule_planner rejected accessory outfit_item_id=%r (%r) as main daily outfit for char=%s date=%s",
                    outfit_item_id,
                    cand_item.get("name"),
                    character_id,
                    target_date,
                )
            else:
                logger.warning(
                    "schedule_planner returned invalid/foreign outfit_item_id=%r for char=%s date=%s; ignoring item link",
                    outfit_item_id,
                    character_id,
                    target_date,
                )

        if snapshot:
            town_weather = existing_weather
        elif not town_weather:
            town_weather = _truncate_clean(_default_seasonal_weather(target_dt), 10)
        if not daily_outfit:
            if matched_item is not None:
                daily_outfit = _truncate_clean(
                    str(matched_item.get("description") or matched_item.get("name") or ""),
                    _OUTFIT_MAX_CHARS,
                )
            if not daily_outfit:
                daily_outfit = _truncate_clean(
                    _default_outfit(default_routine, target_dt, char_idx=char_idx),
                    _OUTFIT_MAX_CHARS,
                )

        should_apply_wear = (not outfit_locked) and (is_today or not has_today_current_outfit)
        layers = None
        layer_fields = None
        if should_apply_wear and layers_prompt and daily_layers and not fallback_used:
            try:
                layers = await _resolve_daily_layers(self.db, character_id, daily_layers)
                layer_fields = free_dressing.compose_fields(layers.active()) if layers else None
                if not layer_fields:
                    raise ValueError("Incomplete daily layers")
            except Exception as exc:
                logger.warning("Ignoring invalid daily_layers for %s (%s)", character_id, type(exc).__name__)
                layers = layer_fields = None
            else:
                matched_item = matched_item_id = None
                daily_outfit_name = "自由穿搭"

        now_iso = utc_now_iso()
        missing_hours_set = set(missing_hours)
        skipped_locked_hours: list[int] = []
        skipped_past_hours: list[int] = []
        current_hour_updated_slot: dict[str, Any] | None = None
        sync_diff: dict[str, Any] | None = None
        moved_event: dict[str, Any] | None = None
        direct_commit_arrived_at: float | None = None
        woke_up_triggered = False

        async with self.db.write_transaction() as conn:
            tx_char = await _conn_fetchone(
                conn,
                "SELECT name, enabled FROM characters WHERE id = ?",
                (character_id,),
            )
            if tx_char is None or not bool(tx_char["enabled"]):
                tx_name = str(tx_char["name"]) if (tx_char is not None and tx_char["name"]) else str(char_row.get("name") or character_id)
                logger.info(
                    "generate_daily_schedule aborted in tx (character_disabled): character_id=%s date=%s",
                    character_id,
                    target_date,
                )
                raise AppError(
                    "ERR_CHARACTER_DISABLED",
                    f"「{tx_name}」当前已停用封存，请先在角色页重新启用后再生成日程",
                    status_code=409,
                    detail={"character_id": character_id},
                )
            identity_index = await _load_character_identity_index(conn, enabled_only=True)
            for h in range(24):
                existing_segs = existing_by_hour.get(h)
                if h in locked_hours:
                    skipped_locked_hours.append(h)
                    logger.info(
                        "schedule_planner skipped locked hour: char=%s date=%s hour=%d",
                        character_id,
                        target_date,
                        h,
                    )
                    continue

                if existing_segs and force_unlocked and is_today and h < current_hour:
                    skipped_past_hours.append(h)
                    logger.info(
                        "schedule_planner preserved past slot on regen: char=%s date=%s hour=%d current_hour=%d",
                        character_id,
                        target_date,
                        h,
                        current_hour,
                    )
                    continue

                if existing_segs and not force_unlocked:
                    continue

                slot_source = "fallback" if (fallback_used or h in missing_hours_set) else "daily_gen"
                raw_hour_segs = _iter_hour_slot_segments(final_slots[h])
                if not raw_hour_segs:
                    raw_hour_segs = [dict(default_slots[h], hour=h, start_minute=0, duration_minutes=60)]

                inserted_segs: list[dict[str, Any]] = []
                for raw_seg in raw_hour_segs:
                    seg = dict(raw_seg)
                    seg["hour"] = h
                    seg["start_minute"] = int(seg.get("start_minute") or 0)
                    seg["duration_minutes"] = int(seg.get("duration_minutes") or 60)
                    seg_rid = str(seg.get("room_id") or "").strip()
                    seg_room_info = valid_rooms.get(seg_rid)
                    if seg_rid and (
                        is_auto_schedule_excluded_room(seg_room_info)
                        if seg_room_info is not None
                        else is_auto_schedule_excluded_room(seg_rid)
                    ):
                        corrected_rid = _resolve_safe_auto_fallback_room(
                            valid_rooms, default_slots[h]["room_id"], world_meta=world_meta
                        )
                        logger.info(
                            "schedule_planner pre-persist guard intercepted excluded private/basement room_id=%r "
                            "for char=%s date=%s hour=%d start_minute=%d; normalizing to %s",
                            seg_rid,
                            character_id,
                            target_date,
                            h,
                            seg["start_minute"],
                            corrected_rid,
                        )
                        seg["room_id"] = corrected_rid
                    normalized_companions = _normalize_companion_tokens(
                        seg.get("companion_with"),
                        identity_index,
                        self_char_id=character_id,
                    )
                    seg["companion_with"] = normalized_companions
                    seg["companion_with_json"] = json.dumps(normalized_companions, ensure_ascii=False)
                    seg["status"] = "planned"
                    seg["execution_receipt"] = None
                    seg["source"] = slot_source
                    seg["locked_by_user"] = 0
                    inserted_segs.append(seg)

                _assert_valid_hour_partition(inserted_segs)

                # Clear any existing unlocked sub-slots in this hour and insert validated [0, 60) segments
                await conn.execute(
                    "DELETE FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = ?",
                    (character_id, target_date, h),
                )
                for seg in inserted_segs:
                    await conn.execute(
                        """
                        INSERT INTO schedule_slots (
                          character_id, local_date, hour, start_minute, duration_minutes,
                          room_id, activity, detail_note, companion_with_json,
                          status, execution_receipt, source, locked_by_user, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'planned', NULL, ?, 0, ?)
                        """,
                        (
                            character_id,
                            target_date,
                            h,
                            seg["start_minute"],
                            seg["duration_minutes"],
                            seg["room_id"],
                            seg["activity"],
                            seg["detail_note"],
                            seg["companion_with_json"],
                            slot_source,
                            now_iso,
                        ),
                    )

                if existing_segs and force_unlocked:
                    primary_before = existing_segs[0]
                    before_obj: dict[str, Any] = {
                        "room_id": primary_before["room_id"],
                        "activity": primary_before["activity"],
                        "detail_note": primary_before["detail_note"],
                        "status": primary_before["status"],
                        "start_minute": int(primary_before.get("start_minute") or 0),
                        "duration_minutes": int(primary_before.get("duration_minutes") or 60),
                    }
                    if len(existing_segs) > 1:
                        before_obj["segments"] = [self._segment_snapshot(s) for s in existing_segs]

                    primary_after = inserted_segs[0]
                    after_obj: dict[str, Any] = {
                        "room_id": primary_after["room_id"],
                        "activity": primary_after["activity"],
                        "detail_note": primary_after["detail_note"],
                        "status": "planned",
                        "start_minute": int(primary_after["start_minute"]),
                        "duration_minutes": int(primary_after["duration_minutes"]),
                    }
                    if len(inserted_segs) > 1:
                        after_obj["segments"] = [self._segment_snapshot(s) for s in inserted_segs]
                    await conn.execute(
                        """
                        INSERT INTO schedule_revisions (
                          character_id, local_date, hour, start_minute, duration_minutes,
                          before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
                        )
                        VALUES (?, ?, ?, 0, 60, ?, ?, ?, 'daily_regen', NULL, ?, ?)
                        """,
                        (
                            character_id,
                            target_date,
                            h,
                            json.dumps(before_obj, ensure_ascii=False),
                            json.dumps(after_obj, ensure_ascii=False),
                            "重新生成当日日程",
                            trace_id,
                            now_iso,
                        ),
                    )

                if force_unlocked and is_today and h == current_hour:
                    matched_seg: dict[str, Any] | None = None
                    for seg in inserted_segs:
                        seg_sm = int(seg["start_minute"])
                        seg_dm = int(seg["duration_minutes"])
                        if seg_sm <= current_minute < seg_sm + seg_dm:
                            matched_seg = seg
                            break
                    current_hour_updated_slot = matched_seg if matched_seg is not None else inserted_segs[-1]

            # A-6: Immediately sync character_states when today's current_hour slot is regenerated
            if current_hour_updated_slot is not None:
                sync_diff = await sync_character_state_from_slot(
                    conn,
                    character_id,
                    current_hour_updated_slot,
                    now_iso=now_iso,
                    activity_basis="planned",
                )
                logger.info(
                    "schedule_planner synced current-hour character_states: char=%s date=%s hour=%d room=%s->%s sleep=%s",
                    character_id,
                    target_date,
                    current_hour,
                    sync_diff["old_room_id"],
                    sync_diff["new_room_id"],
                    sync_diff["new_sleep_state"],
                )
                moved_event = self._build_moved_event(
                    character_id=character_id,
                    character_name=str(char_row["name"]),
                    diff=sync_diff,
                    valid_rooms=valid_rooms,
                    activity_text=str(current_hour_updated_slot.get("activity") or ""),
                    reason="daily_regen",
                )
                if sync_diff["woke_up"]:
                    woke_up_triggered = True

            # Persist town_weather_by_date (and daily_outfit_by_char_date when unlocked & not delegated to wear_outfit)
            if not snapshot:
                weather_cfg = await self._read_config_dict_in_conn(conn, "town_weather_by_date")
                weather_cfg[target_date] = town_weather
                await self._write_config_dict_in_conn(conn, "town_weather_by_date", weather_cfg, now_iso, max_entries=30)

            if outfit_locked:
                logger.info(
                    "schedule_planner preserved user-locked outfit: char=%s date=%s outfit=%r",
                    character_id,
                    target_date,
                    locked_outfit_line,
                )
            elif not should_apply_wear:
                outfit_cfg = await self._read_config_dict_in_conn(conn, "daily_outfit_by_char_date")
                outfit_cfg[f"{character_id}:{target_date}"] = daily_outfit
                await self._write_config_dict_in_conn(
                    conn, "daily_outfit_by_char_date", outfit_cfg, now_iso, max_entries=60
                )

        if sync_diff is not None and not sync_diff.get("deferred_walk") and sync_diff.get("room_changed"):
            direct_commit_arrived_at = time.time()

        effective_daily_outfit = locked_outfit_line if outfit_locked else daily_outfit
        worn_outfit_obj: dict[str, Any] | None = None
        if should_apply_wear:
            if matched_item is not None:
                wear_name = str(matched_item.get("name") or "")
            else:
                wear_name = daily_outfit_name or _derive_outfit_name_from_text(daily_outfit)
                if not daily_outfit_name and wear_name:
                    logger.debug(
                        "schedule_planner derived free-form outfit_name=%r from daily_outfit for char=%s date=%s",
                        wear_name,
                        character_id,
                        target_date,
                    )
            wear_desc = (
                str(matched_item.get("description") or daily_outfit)
                if matched_item is not None
                else daily_outfit
            )
            wear_category = (
                str(matched_item.get("category") or "outdoor")
                if matched_item is not None
                else "outdoor"
            )
            wear_source = "fallback" if fallback_used else "daily_gen"
            # CAS write: abort when the user changed/locked the outfit or switched
            # world while the planner LLM was running — never clobber a fresh manual pick.
            # `respect_ai_dressing_guard=True` is explicit: both "daily_gen" and
            # "fallback" are AI/auto-driven outfit rewrites, and the fallback source
            # must not become a hole in the AI-dressing guard.
            wear_res = await wardrobe_store.wear_outfit_if_unchanged(
                self.db,
                character_id,
                expected_fingerprint=outfit_expected_fp,
                expected_world_id=outfit_expected_wid,
                respect_ai_dressing_guard=True,
                forbid_override_if_locked=True,
                wardrobe_item_id=matched_item_id,
                name=wear_name,
                description=layer_fields["description"] if layer_fields else wear_desc,
                visual_tags=layer_fields["visual_tags"] if layer_fields else "",
                free_layers=layers.model_dump() if layers else None,
                baseline_feels_like_c=(snapshot.get("current") or {}).get("feels_like_c") if layers else None,
                category=wear_category,
                source=wear_source,
                local_date=target_date,
                hour=current_hour if is_today else None,
            )
            wear_status = str((wear_res or {}).get("status") or "")
            if wear_status != "applied":
                # The CAS write was refused: the planned outfit was NOT applied, so
                # `effective_daily_outfit` must not keep advertising it. Report the
                # confirmed real current outfit instead.
                raw_current = (wear_res or {}).get("current_outfit")
                effective_daily_outfit = (
                    wardrobe_store.format_outfit_one_line(
                        raw_current if isinstance(raw_current, dict) else None,
                        max_chars=_OUTFIT_MAX_CHARS,
                    )
                    or ""
                )
                logger.info(
                    "schedule_planner skipped auto-wear via CAS: char=%s date=%s status=%s",
                    character_id,
                    target_date,
                    wear_status or "missing_status",
                )
            else:
                raw_cur = wear_res.get("current_outfit")
                worn_outfit_obj = raw_cur if isinstance(raw_cur, dict) else None
                if worn_outfit_obj is not None:
                    formatted = wardrobe_store.format_outfit_one_line(
                        worn_outfit_obj,
                        max_chars=_OUTFIT_MAX_CHARS,
                    )
                    if formatted:
                        effective_daily_outfit = formatted

        await self._broadcast(
            "schedule.updated",
            {
                "character_id": character_id,
                "character_name": str(char_row["name"]),
                "date": target_date,
                "local_date": target_date,
                "source": "daily_regen" if force_unlocked else "daily_gen",
                "reason": "daily_regen" if force_unlocked else "daily_gen",
                "fallback_used": fallback_used,
                "town_weather": town_weather,
                "daily_outfit": effective_daily_outfit,
            },
        )
        if worn_outfit_obj is not None:
            outfit_evt = {
                "action": "daily_regen" if force_unlocked else "daily_gen",
                "character_id": character_id,
                "local_date": target_date,
                "source": "fallback" if fallback_used else "daily_gen",
                "current_outfit": worn_outfit_obj,
            }
            await self._broadcast("outfit.updated", {**outfit_evt, "data": dict(outfit_evt)})
        if sync_diff is not None:
            await self._dispatch_sync_move_or_walk(
                character_id,
                sync_diff,
                source="daily_regen",
                moved_event=moved_event,
                arrived_at=direct_commit_arrived_at,
            )
        if woke_up_triggered:
            await self._emit_character_woke_up(
                character_id=character_id,
                character_name=str(char_row["name"]),
                sync_diff=sync_diff,
                source="daily_regen",
            )

        schedule = await self.get_schedule(character_id, local_date=target_date, now=local_dt)
        schedule["generated"] = True
        schedule["fallback_used"] = fallback_used
        schedule["guard_rewritten"] = guard_rewritten
        schedule["sfw_retry_used"] = sfw_retry_used
        schedule["minimal_safe_retry_used"] = minimal_safe_retry_used
        schedule["transient_retry_used"] = transient_retry_used
        schedule["utility_fallback_used"] = utility_fallback_used
        schedule["trace_id"] = trace_id
        schedule["repeat_motifs"] = repeat_motifs
        schedule["skipped_locked_hours"] = skipped_locked_hours
        schedule["skipped_past_hours"] = skipped_past_hours
        return schedule

    async def generate_coordinated_daily_schedules(
        self,
        tasks_spec: list[tuple[str, bool, str]],
        *,
        local_date: str | None = None,
        now: datetime | None = None,
        char_timeout_seconds: float | None = DEFAULT_COORDINATED_CHAR_TIMEOUT_SECONDS,
        force_meal_plan_regen: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate daily schedules with household meal-table coordination and intra-household serialization.

        - Distinct household groups and solo characters execute concurrently via ``asyncio.gather``.
        - Within each cohabiting household (>=2 tasks in this batch sharing a kitchen):
          1) Ensures a cached daily household meal plan card (at most 1 cheap LLM call per day & household),
             gracefully degrading to Scheme A (serial visibility + duplicate-cooking guard) on timeout/error.
          2) Generates members serially in deterministic date-rotated order, passing ``ignore_peer_char_ids``
             for later force-regenerated roommates so first movers never read stale unlocked schedules.
          3) Enforces strict per-member timeout isolation (default ``DEFAULT_COORDINATED_CHAR_TIMEOUT_SECONDS``
             = 150.0s; callers may override or pass ``None`` to disable) so one slow member never blocks roommates.
        - Always returns result dicts in the exact original order of ``tasks_spec``.
        """
        if not tasks_spec:
            return []

        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        today_str = local_dt.strftime("%Y-%m-%d")
        target_date = local_date or today_str
        if not _DATE_RE.match(target_date):
            raise AppError(
                "ERR_INVALID_DATE",
                f"非法日期格式: {target_date}（需 YYYY-MM-DD）",
                status_code=400,
            )
        target_dt = datetime.combine(date.fromisoformat(target_date), local_dt.timetz())
        now_utc = local_dt.astimezone(timezone.utc)

        world_meta = await load_active_world_meta(self.db)
        world_name = str(world_meta.get("name") or "潮汐小镇")
        valid_rooms = await self._load_valid_rooms()
        groups_by_place, enabled_chars_by_id, _bedroom_by_char = await self._resolve_all_household_groups(
            valid_rooms,
            world_meta=world_meta,
        )

        char_to_place: dict[str, str] = {}
        for place_id, grp in groups_by_place.items():
            for mid in grp.member_ids:
                char_to_place[mid] = place_id

        group_buckets: dict[str, list[tuple[int, str, bool, str]]] = {}
        solo_units: list[tuple[int, str, bool, str]] = []
        for orig_idx, (cid, force_unlocked, reason) in enumerate(tasks_spec):
            clean_cid = str(cid)
            pid = char_to_place.get(clean_cid)
            if pid is not None:
                group_buckets.setdefault(pid, []).append(
                    (orig_idx, clean_cid, bool(force_unlocked), str(reason))
                )
            else:
                solo_units.append((orig_idx, clean_cid, bool(force_unlocked), str(reason)))

        active_group_units: list[tuple[HouseholdGroup, list[tuple[int, str, bool, str]]]] = []
        for pid, items in group_buckets.items():
            if len(items) >= 2:
                active_group_units.append((groups_by_place[pid], items))
            else:
                solo_units.extend(items)

        # Shared read-only daily context loaded once when at least one household group coordinates
        calendar_ctx: dict[str, Any] = {}
        existing_weather = ""
        fridge_notes: list[str] = []
        planner_valid_room_ids: set[str] = set()
        if active_group_units:
            calendar_ctx = await self._resolve_calendar_context(target_dt)
            existing_weather = await wardrobe_store.get_town_weather(self.db, local_date=target_date)
            fridge_notes = await self._load_active_fridge_notes(now_utc)
            planner_valid_room_ids = {
                rid for rid, info in valid_rooms.items() if not is_auto_schedule_excluded_room(info)
            } or set(valid_rooms.keys())

        results_by_index: dict[int, dict[str, Any]] = {}

        async def _run_one_member(
            cid: str,
            force_unlocked: bool,
            reason: str,
            *,
            meal_plan: dict[str, Any] | None = None,
            ignore_peers: set[str] | None = None,
        ) -> dict[str, Any]:
            coro = self.generate_daily_schedule(
                cid,
                local_date=target_date,
                force_unlocked=force_unlocked,
                now=local_dt,
                household_meal_plan=meal_plan,
                ignore_peer_char_ids=ignore_peers or None,
            )
            try:
                if char_timeout_seconds is not None:
                    sched = await asyncio.wait_for(coro, timeout=float(char_timeout_seconds))
                else:
                    sched = await coro
                return {
                    "character_id": cid,
                    "reason": reason,
                    "ok": True,
                    "timed_out": False,
                    "error": None,
                    "schedule": sched,
                }
            except asyncio.TimeoutError:
                logger.warning(
                    "generate_coordinated_daily_schedules timed out (%.2fs) for char=%s date=%s reason=%s",
                    float(char_timeout_seconds or 0.0),
                    cid,
                    target_date,
                    reason,
                )
                return {
                    "character_id": cid,
                    "reason": reason,
                    "ok": False,
                    "timed_out": True,
                    "error": f"timeout after {float(char_timeout_seconds or 0.0):.2f}s",
                    "schedule": None,
                }
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "generate_coordinated_daily_schedules failed for char=%s date=%s reason=%s err=%s",
                    cid,
                    target_date,
                    reason,
                    exc,
                )
                return {
                    "character_id": cid,
                    "reason": reason,
                    "ok": False,
                    "timed_out": False,
                    "error": str(exc),
                    "exception": exc if isinstance(exc, AppError) else None,
                    "schedule": None,
                }

        async def _run_solo_unit(
            orig_idx: int,
            cid: str,
            force_unlocked: bool,
            reason: str,
        ) -> None:
            results_by_index[orig_idx] = await _run_one_member(cid, force_unlocked, reason)

        async def _run_household_group(
            group: HouseholdGroup,
            group_tasks: list[tuple[int, str, bool, str]],
        ) -> None:
            # Determine if at least one member in this group will actually generate (avoid wasted meal-plan LLM calls on full idempotent no-ops)
            placeholders = ",".join("?" for _ in group.member_ids)
            group_slot_rows = await self.db.fetchall(
                f"""
                SELECT character_id, hour, start_minute, room_id, activity, detail_note, locked_by_user
                FROM schedule_slots
                WHERE local_date = ? AND character_id IN ({placeholders})
                ORDER BY hour ASC, start_minute ASC
                """,
                (target_date, *group.member_ids),
            )
            hours_by_char: dict[str, set[int]] = {}
            for r in group_slot_rows:
                hours_by_char.setdefault(str(r["character_id"]), set()).add(int(r["hour"]))

            any_needs_generation = any(
                force_flag or len(hours_by_char.get(cid, set())) < 24
                for _, cid, force_flag, _ in group_tasks
            )

            meal_plan: dict[str, Any] | None = None
            if any_needs_generation or force_meal_plan_regen:
                force_char_ids = {cid for _, cid, force_flag, _ in group_tasks if force_flag}
                locked_meal_slots_by_char: dict[str, list[dict[str, Any]]] = {}
                seen_locked_meal_keys: set[tuple[str, int, str]] = set()
                existing_kitchen_anchors: list[dict[str, Any]] = []
                seen_anchor_keys: set[tuple[str, int, str]] = set()

                for r in group_slot_rows:
                    r_cid = str(r["character_id"])
                    r_hr = int(r["hour"])
                    r_rid = str(r["room_id"] or "")
                    r_act = str(r["activity"] or "")
                    r_note = str(r["detail_note"] or "")
                    r_locked = int(r["locked_by_user"] or 0) == 1
                    if not is_household_meal_reference_slot(
                        r_rid,
                        r_act,
                        r_note,
                        kitchen_room_ids=group.kitchen_room_ids,
                        living_room_ids=group.living_room_ids,
                    ):
                        continue
                    r_name = str((enabled_chars_by_id.get(r_cid) or {}).get("name") or r_cid)
                    if r_locked:
                        lk_key = (r_cid, r_hr, r_rid)
                        if lk_key not in seen_locked_meal_keys:
                            seen_locked_meal_keys.add(lk_key)
                            locked_meal_slots_by_char.setdefault(r_cid, []).append(
                                {
                                    "hour": r_hr,
                                    "room_id": r_rid,
                                    "activity": r_act,
                                    "detail_note": r_note,
                                }
                            )
                    if r_locked or r_cid not in force_char_ids:
                        anc_key = (r_cid, r_hr, r_rid)
                        if anc_key not in seen_anchor_keys:
                            seen_anchor_keys.add(anc_key)
                            existing_kitchen_anchors.append(
                                {
                                    "character_id": r_cid,
                                    "character_name": r_name,
                                    "hour": r_hr,
                                    "room_id": r_rid,
                                    "activity": r_act,
                                    "detail_note": r_note,
                                }
                            )

                member_briefs: list[dict[str, Any]] = []
                for mid in group.member_ids:
                    c_row = enabled_chars_by_id.get(mid) or {}
                    m_name = str(c_row.get("name") or mid)
                    m_bio = str(c_row.get("short_bio") or "").strip()
                    m_routine = _parse_json_dict(c_row.get("default_routine_json"))
                    routine_hint = _format_routine_hint(m_routine, valid_rooms)
                    m_persona_clean = _extract_persona_profile(
                        str(c_row.get("persona_text") or ""),
                        max_chars=240,
                    )
                    persona_parts = [p for p in (m_bio, m_persona_clean) if p]
                    persona_hint = _truncate_clean("；".join(persona_parts), 160)
                    try:
                        cont = await self._load_planner_continuity_context(mid, target_date, now_utc)
                        active_plans = list(cont.get("active_plans") or [])
                    except Exception as cont_exc:  # noqa: BLE001
                        logger.warning(
                            "Failed loading continuity context for household meal plan (char=%s): %s",
                            mid,
                            cont_exc,
                        )
                        active_plans = []
                    locked_slots = locked_meal_slots_by_char.get(mid, [])
                    member_briefs.append(
                        {
                            "id": mid,
                            "character_id": mid,
                            "name": m_name,
                            "short_bio": m_bio,
                            "routine_hint": routine_hint,
                            "persona_hint": persona_hint,
                            "active_plans": active_plans,
                            "commitments": active_plans,
                            "locked_meal_slots": locked_slots,
                            "locked_kitchen_slots": locked_slots,
                        }
                    )

                meal_timeout = (
                    min(20.0, float(char_timeout_seconds))
                    if char_timeout_seconds is not None
                    else 20.0
                )
                try:
                    meal_plan = await ensure_household_meal_plan(
                        self.db,
                        self.llm_client,
                        group=group,
                        target_date=target_date,
                        world_name=world_name,
                        calendar_summary=str(calendar_ctx.get("summary") or target_date),
                        existing_weather=existing_weather,
                        fridge_notes=fridge_notes,
                        member_briefs=member_briefs,
                        valid_room_ids=planner_valid_room_ids,
                        existing_kitchen_anchors=existing_kitchen_anchors or None,
                        force_regenerate=force_meal_plan_regen,
                        timeout_seconds=meal_timeout,
                    )
                except Exception as mp_exc:  # noqa: BLE001
                    logger.warning(
                        "Household meal plan coordination degraded to Scheme A (date=%s place=%s): %s",
                        target_date,
                        group.place_id,
                        mp_exc,
                    )
                    meal_plan = None
            else:
                meal_plan = await load_cached_household_meal_plan(
                    self.db,
                    target_date,
                    group.place_id,
                    group.member_ids,
                )

            ordered_cids = order_household_members_for_date(
                [cid for _, cid, _, _ in group_tasks],
                target_date,
                group.place_id,
            )
            tasks_by_cid: dict[str, list[tuple[int, str, bool, str]]] = {}
            for item in group_tasks:
                tasks_by_cid.setdefault(item[1], []).append(item)
            ordered_tasks: list[tuple[int, str, bool, str]] = []
            for cid in ordered_cids:
                ordered_tasks.extend(tasks_by_cid.get(cid, []))

            for idx, (orig_idx, cid, force_unlocked, reason) in enumerate(ordered_tasks):
                later_force_ids = {
                    cid2
                    for _, cid2, force2, _ in ordered_tasks[idx + 1 :]
                    if force2 and cid2 != cid
                }
                results_by_index[orig_idx] = await _run_one_member(
                    cid,
                    force_unlocked,
                    reason,
                    meal_plan=meal_plan,
                    ignore_peers=later_force_ids or None,
                )

        coros = [
            *(_run_household_group(grp, g_tasks) for grp, g_tasks in active_group_units),
            *(
                _run_solo_unit(orig_idx, cid, force_unlocked, reason)
                for orig_idx, cid, force_unlocked, reason in solo_units
            ),
        ]
        outcomes = await asyncio.gather(*coros, return_exceptions=True)
        for outcome in outcomes:
            if isinstance(outcome, Exception):
                logger.warning(
                    "generate_coordinated_daily_schedules unit raised unexpected exception: %s",
                    outcome,
                )

        ordered_results: list[dict[str, Any]] = []
        for orig_idx, (cid, _force_unlocked, reason) in enumerate(tasks_spec):
            item = results_by_index.get(orig_idx)
            if item is None:
                item = {
                    "character_id": str(cid),
                    "reason": str(reason),
                    "ok": False,
                    "timed_out": False,
                    "error": "coordination unit did not produce a result",
                    "schedule": None,
                }
            ordered_results.append(item)
        return ordered_results

    # ---- 2. Interactive Real-Time Schedule Revision (4-Gate Pipeline) ----

    @staticmethod
    def _parse_optional_quarter_minute(raw_val: Any) -> tuple[int | None, bool]:
        """Parse an optional start_minute and snap to 0/15/30/45. Returns (minute_or_none, was_snapped)."""
        if raw_val is None or isinstance(raw_val, bool):
            return None, False
        try:
            val = int(raw_val)
        except (TypeError, ValueError):
            return None, False
        if not (0 <= val <= 59):
            return None, False
        snapped = floor_quarter_minute(val)
        return snapped, snapped != val

    @staticmethod
    def _parse_optional_quarter_duration(raw_val: Any) -> tuple[int | None, bool]:
        """Parse an optional duration_minutes and snap to 15/30/45/60. Returns (duration_or_none, was_snapped)."""
        if raw_val is None or isinstance(raw_val, bool):
            return None, False
        try:
            val = int(raw_val)
        except (TypeError, ValueError):
            return None, False
        if val <= 0:
            return None, False
        snapped = max(15, min(60, ((val + 7) // 15) * 15))
        return snapped, snapped != val

    @staticmethod
    def _read_verdict_field(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @staticmethod
    def _has_verdict_field(obj: Any, key: str) -> bool:
        if obj is None:
            return False
        if isinstance(obj, dict):
            return key in obj
        return hasattr(obj, key)

    async def _is_decision_client_active(self, purpose: str = "decision_default") -> bool:
        client = self.decision_client
        if client is None or not callable(getattr(client, "decide", None)):
            return False
        has_active_fn = getattr(client, "has_active_decision_route", None)
        if callable(has_active_fn):
            try:
                res = has_active_fn(purpose)
                if inspect.isawaitable(res):
                    res = await res
                return bool(res)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "schedule_revisor gate1.5 route active check failed (%s); failing open to Gate 2: %s",
                    purpose,
                    exc,
                )
                return False
        resolve_fn = getattr(client, "resolve_decision_route", None)
        if callable(resolve_fn):
            try:
                res = resolve_fn(purpose)
                if inspect.isawaitable(res):
                    res = await res
                return res is not None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "schedule_revisor gate1.5 route resolution failed (%s); failing open to Gate 2: %s",
                    purpose,
                    exc,
                )
                return False
        return True

    async def _load_user_display_name(self) -> str:
        """Load custom user display name from system_config.user_persona (empty for generic defaults)."""
        try:
            raw_persona = await self.db.get_config("user_persona")
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed reading user_persona for promise fallback: err_type=%s", type(exc).__name__)
            return ""
        if not isinstance(raw_persona, dict):
            return ""
        name = str(raw_persona.get("name") or "").strip()
        if not name or name in ("你", "您", "用户", "我"):
            return ""
        return name

    async def _run_standalone_schedule_gate15(
        self,
        *,
        character_id: str,
        char_name: str,
        today_str: str,
        current_hour: int,
        current_minute: int,
        normalized_channel: str | None,
        gate1_trigger: str,
        user_text: str,
        effective_reply: str,
        has_pending_promise: bool = False,
    ) -> dict[str, Any] | None:
        """Run optional lightweight standalone Gate 1.5 when pre_decision was not provided."""
        if not await self._is_decision_client_active("decision_default"):
            return None

        from app.llm.decision_client import DecisionQuestion

        stripped_reply = strip_inner_monologue_blocks(effective_reply) if effective_reply else ""
        reply_display = stripped_reply or effective_reply
        pending_line = (
            f"待履行约定提醒：角色「{char_name}」当前存在待履行的提醒约定\n"
            if has_pending_promise
            else ""
        )
        state = (
            f"目标角色：{char_name}（id={character_id}）\n"
            f"当前本地时间：{today_str} {current_hour:02d}:{current_minute:02d}\n"
            f"通道：{normalized_channel or 'unknown'} | 触发词：{gate1_trigger}\n"
            f"{pending_line}"
            f"用户发言：{_preview_llm_text(user_text or '', limit=500)}\n"
            f"角色回复：{_preview_llm_text(reply_display or '（无）', limit=500)}"
        )
        if has_pending_promise:
            rev_instructions = (
                f"结合本轮对话与角色「{char_name}」的回复，判断「{char_name}」是否确实需要修改日程、移动去向或登记/取消/变更未来约定提醒"
                "（满足以下任一情形即应给高分：① 存在明确的答应前往、改期、提前/推迟或行程变化，"
                "或当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝；"
                "② 用户提出在稍后或某事完成后由角色主动发消息叫/喊/提醒自己"
                "（例如「煮好饭发消息叫我下楼」「半小时后提醒我吃药」「9点喊我看电视」），"
                "且角色已答应，即使暂不立刻换房间，也必须判定为需要修订日程/登记未来安排；"
                f"③ 该角色「{char_name}」当前存在待履行的提醒约定，若用户明确要求取消/不用再叫或改期，"
                "也必须判定为需要修订（高分），以便及时撤销或更新旧提醒。"
                "若只是随口闲聊、提起过去去过的地方、撒娇赖着不走、角色明确拒绝或未涉及行程与既有提醒变更，应给低分）。"
            )
            timing_instructions = (
                f"若角色「{char_name}」需要修改日程、移动去向或登记/取消/变更稍后主动发消息叫/提醒用户的未来约定，"
                "变动的时间范围属于哪一类？（注意：① 当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝时，"
                "属于 immediate，绝不可误判为 none（若同时伴随未来安排或提醒则选 both）；"
                "② 若角色已答应稍后或某事完成后发消息叫/提醒用户，"
                "即使暂不立刻换房间，也不要选 none，应选 future 或 both；"
                f"③ 该角色「{char_name}」当前存在待履行的提醒约定，若用户明确要求取消/不用再叫或改期，"
                "也必须判定为需要修订，不要选 none，应选 future，若同时伴随当前立刻换房或行动则选 both）"
            )
            timing_criteria = {
                "none": "无需修改日程、地点或变更/取消既有提醒约定（纯闲聊/过去回忆/口头玩笑/撒娇赖着不走/未确认）",
                "immediate": (
                    "仅需立刻改变当前时段活动、马上前往新房间，"
                    "或当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝"
                ),
                "future": (
                    "仅需安排或修改稍后/今晚/明天等未来时段，或登记/取消/改期稍后主动发消息叫或提醒用户的未来约定"
                    "（含用户取消或不用再叫既有待履行提醒，当前暂不立刻换房间）"
                ),
                "both": (
                    "同时涉及当前立刻变动（如立刻开始做事、换房或同房同行前往另一房间）以及后续未来时段安排或登记/取消/改期稍后提醒约定"
                ),
            }
        else:
            rev_instructions = (
                f"结合本轮对话与角色「{char_name}」的回复，判断「{char_name}」是否确实需要修改日程、移动去向或登记未来约定提醒"
                "（满足以下任一情形即应给高分：① 存在明确的答应前往、改期、提前/推迟或行程变化，"
                "或当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝；"
                "② 用户提出在稍后或某事完成后由角色主动发消息叫/喊/提醒自己"
                "（例如「煮好饭发消息叫我下楼」「半小时后提醒我吃药」「9点喊我看电视」），"
                "且角色已答应，即使暂不立刻换房间，也必须判定为需要修订日程/登记未来安排。"
                "若只是随口闲聊、提起过去去过的地方、撒娇赖着不走、用户明确拒绝提醒或角色尚未答应/拒绝同行，应给低分）。"
            )
            timing_instructions = (
                f"若角色「{char_name}」需要修改日程、移动去向或登记稍后主动发消息叫/提醒用户的未来约定，"
                "变动的时间范围属于哪一类？（注意：① 当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝时，"
                "属于 immediate，绝不可误判为 none（若同时伴随未来安排或提醒则选 both）；"
                "② 若角色已答应稍后或某事完成后发消息叫/提醒用户，"
                "即使暂不立刻换房间，也不要选 none，应选 future 或 both）"
            )
            timing_criteria = {
                "none": "无需修改日程、地点或未来提醒约定（纯闲聊/过去回忆/口头玩笑/撒娇赖着不走/未答应/明确拒绝提醒）",
                "immediate": (
                    "仅需立刻改变当前时段活动、马上前往新房间，"
                    "或当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝"
                ),
                "future": (
                    "仅需安排或修改稍后/今晚/明天等未来时段，或登记稍后/某事完成后主动发消息叫/提醒用户的未来约定"
                    "（当前暂不立刻换房间）"
                ),
                "both": (
                    "同时涉及当前立刻变动（如立刻开始做事、换房或同房同行前往另一房间）以及后续未来时段安排或稍后主动发消息叫/提醒用户的约定"
                ),
            }

        questions: dict[str, DecisionQuestion] = {
            "should_revise_schedule": DecisionQuestion(
                type="noul",
                instructions=rev_instructions,
            ),
            "revision_timing": DecisionQuestion(
                type="choice",
                instructions=timing_instructions,
                criteria=timing_criteria,
            ),
            "should_revise_outfit": DecisionQuestion(
                type="noul",
                instructions=(
                    f"判断本轮对话是否明确约定修改角色「{char_name}」在日程上的每日穿搭计划"
                    "（非顺口夸赞衣服或讨论天气）。"
                ),
            ),
        }

        try:
            res = await self.decision_client.decide(
                purpose="decision_default",
                state=state,
                questions=questions,
                timeout_s=3.5,
                character_id=character_id,
                task="schedule_revisor_gate15",
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "schedule_revisor gate1.5 standalone decision failed; failing open to Gate 2: "
                "character_id=%s err_type=%s",
                character_id,
                type(exc).__name__,
            )
            return None

        answers = getattr(res, "answers", None) or {}
        ans_sched = answers.get("should_revise_schedule")
        ans_timing = answers.get("revision_timing")
        ans_outfit = answers.get("should_revise_outfit")

        raw_sched_noul = getattr(ans_sched, "noul", None)
        raw_outfit_noul = getattr(ans_outfit, "noul", None)
        timing_choice = str(getattr(ans_timing, "choice", "") or "").strip().lower()
        if timing_choice not in ("none", "immediate", "future", "both"):
            timing_choice = ""

        # Conservative 0.42 threshold to preserve high recall on standalone Gate 1.5
        sched_pass = (raw_sched_noul is None or float(raw_sched_noul) >= 0.42) and timing_choice != "none"
        outfit_pass = raw_outfit_noul is not None and float(raw_outfit_noul) >= 0.42
        return {
            "should_revise_schedule": sched_pass,
            "revision_timing": timing_choice or ("none" if not sched_pass else ""),
            "should_revise_outfit": outfit_pass,
            "noul_schedule": float(raw_sched_noul) if raw_sched_noul is not None else None,
            "noul_outfit": float(raw_outfit_noul) if raw_outfit_noul is not None else None,
            "trace_id": getattr(res, "trace_id", None),
            "source": "standalone_decision",
        }

    @staticmethod
    def _build_gate15_prior_hint(
        *,
        revision_timing: str,
        should_revise_schedule: bool,
        should_revise_outfit: bool,
    ) -> str:
        norm_timing = str(revision_timing or "").strip().lower()
        if should_revise_schedule and norm_timing == "future":
            return (
                "前置语义预判提示：本轮对话主要涉及稍后/未来行程安排或未来约定提醒，角色尚未立刻动身换房；"
                "除非对话明确表明此刻已起身行动，否则不要改写当前正在进行的时段（勿输出 timing='now'），"
                "若存在稍后主动发消息叫/提醒用户的约定请务必填写 promises（改期请填 replaces_promise_id），"
                "若用户明确取消既有提醒请输出 cancel_promise_ids 或 cancel_promises=true。"
            )
        if should_revise_schedule and norm_timing == "immediate":
            return (
                "前置语义预判提示：本轮对话指向立刻生效的行动或即时换房，"
                "请结合规则 1 核实是否应输出 timing='now'。"
            )
        if should_revise_schedule and norm_timing == "both":
            return (
                "前置语义预判提示：本轮对话同时涉及当前立即变动与后续未来安排或约定提醒，"
                "请按规则 1、规则 2 与规则 8 分别准确排程并按需填写 promises（改期填 replaces_promise_id）、"
                "cancel_promise_ids 或 cancel_promises。"
            )
        if not should_revise_schedule and should_revise_outfit:
            return (
                "前置语义预判提示：本轮重点检测角色是否确实换上了新衣物（daily_outfit）；"
                "若行程未变，revisions 保持空数组。"
            )
        return ""

    async def revise_from_interaction(
        self,
        character_id: str,
        user_text: str,
        *,
        reply_content: str = "",
        trigger_message_id: int | None = None,
        reply_message_id: int | None = None,
        expected_epoch: int | None = None,
        now: datetime | None = None,
        channel: str | None = None,
        current_room_id: str | None = None,
        room_key: str | None = None,
        pre_decision: Any = None,
        allow_standalone_decision: bool = True,
    ) -> dict[str, Any]:
        """Run the 4-gate interactive schedule revision pipeline with minute-level sub-slots and safety fences."""
        normalized_channel = str(channel).strip().lower() if isinstance(channel, str) and channel.strip() else None
        pre_char_row = await self.db.fetchone(
            "SELECT id, enabled FROM characters WHERE id = ?",
            (character_id,),
        )
        if pre_char_row is not None and not bool(pre_char_row["enabled"]):
            logger.info(
                "schedule_revisor skipped (character_disabled): character_id=%s channel=%s",
                character_id,
                normalized_channel,
            )
            return {
                "revised": False,
                "skipped_reason": "character_disabled",
                "applied": [],
                "skipped": [],
                "moved": None,
                "daily_outfit": None,
                "trace_id": None,
            }
        explicit_room_id = (
            str(current_room_id).strip()
            if isinstance(current_room_id, str) and current_room_id.strip()
            else None
        )
        explicit_room_key = str(room_key).strip() if isinstance(room_key, str) and room_key.strip() else ""
        if explicit_room_key:
            resolved_source_room_key = explicit_room_key
        elif normalized_channel == "phone":
            resolved_source_room_key = f"phone:dm:{character_id}"
        elif explicit_room_id:
            resolved_source_room_key = f"room:{explicit_room_id}"
        else:
            resolved_source_room_key = ""
        valid_rooms = await self._load_valid_rooms()
        place_room_names = _build_place_room_match_names(valid_rooms)

        # Gate 1: 0ms fast intent pre-filter scanning BOTH user_text and reply_content (0 LLM calls on chitchat)
        effective_reply = (reply_content or "").strip()
        preloaded_rooms = False
        char_current_room_id = ""
        user_room_id = ""
        phone_cross_room = False

        gate1_trigger = _match_schedule_revision_trigger(user_text, place_room_names)
        gate1_source = "user" if gate1_trigger is not None else ""

        if gate1_trigger is None and normalized_channel == "phone":
            pre_state_row = await self.db.fetchone(
                "SELECT room_id FROM character_states WHERE character_id = ?",
                (character_id,),
            )
            char_current_room_id = (
                str(pre_state_row["room_id"]).strip()
                if pre_state_row is not None and pre_state_row["room_id"]
                else ""
            )
            if explicit_room_id:
                user_room_id = explicit_room_id
            else:
                raw_user_room = await self.db.get_config("user_room_id")
                user_room_id = (
                    str(raw_user_room).strip()
                    if isinstance(raw_user_room, str) and raw_user_room.strip()
                    else ""
                )
            preloaded_rooms = True
            phone_cross_room = bool(
                char_current_room_id and user_room_id and char_current_room_id != user_room_id
            )
            if phone_cross_room:
                phone_trigger = _match_schedule_revision_trigger(
                    user_text,
                    place_room_names,
                    include_phone_cross_room_summon=True,
                )
                if phone_trigger is not None:
                    gate1_trigger = phone_trigger
                    gate1_source = "user_phone_cross_room"

        if gate1_trigger is None:
            # If caller didn't pass reply_content explicitly, check the saved reply in DB
            if not effective_reply and reply_message_id is not None:
                reply_row = await self.db.fetchone(
                    """
                    SELECT content FROM timeline_messages
                    WHERE id = ?
                      AND sender_type = 'character'
                      AND sender_id = ?
                      AND recalled_at IS NULL
                    LIMIT 1
                    """,
                    (int(reply_message_id), character_id),
                )
                if reply_row is not None and reply_row["content"]:
                    effective_reply = str(reply_row["content"]).strip()
            elif not effective_reply and trigger_message_id is not None:
                reply_row = await self.db.fetchone(
                    """
                    SELECT content FROM timeline_messages
                    WHERE sender_type = 'character'
                      AND sender_id = ?
                      AND id > ?
                      AND recalled_at IS NULL
                      AND room_key NOT LIKE 'phone:peer:%'
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (character_id, int(trigger_message_id)),
                )
                if reply_row is not None and reply_row["content"]:
                    effective_reply = str(reply_row["content"]).strip()

            if effective_reply:
                reply_trigger = _match_reply_schedule_revision_trigger(
                    effective_reply,
                    place_room_names,
                    user_text=user_text,
                )
                if reply_trigger is not None:
                    gate1_trigger = reply_trigger
                    gate1_source = "reply"

        def _filter_pending_for_turn(raw_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if trigger_message_id is None:
                return list(raw_list)
            cutoff = int(trigger_message_id)
            filtered: list[dict[str, Any]] = []
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                src_mid = item.get("source_message_id")
                if isinstance(src_mid, int) and not isinstance(src_mid, bool) and src_mid > cutoff:
                    continue
                filtered.append(item)
            return filtered

        has_pending_promise: bool | None = None
        existing_pending_promises: list[dict[str, Any]] | None = None
        if gate1_trigger is None:
            is_cancel_cue = has_user_promise_cancel_cue(user_text)
            cleaned_reply_for_gate1 = strip_inner_monologue_blocks(effective_reply) if effective_reply else ""
            is_reschedule_cue = has_user_promise_reschedule_cue(user_text, cleaned_reply_for_gate1)
            if is_cancel_cue or is_reschedule_cue:
                try:
                    existing_pending_promises = _filter_pending_for_turn(
                        await list_pending_user_promises(
                            self.db,
                            character_id=character_id,
                        )
                    )
                    has_pending_promise = bool(existing_pending_promises)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "schedule_revisor failed checking pending promises at gate1 probe: "
                        "character_id=%s err_type=%s",
                        character_id,
                        type(exc).__name__,
                    )
                    existing_pending_promises = []
                    has_pending_promise = False
                if has_pending_promise:
                    gate1_trigger = "user_promise_cancel" if is_cancel_cue else "user_promise_reschedule"
                    gate1_source = gate1_trigger

        if gate1_trigger is None:
            logger.info(
                "schedule_revisor skipped at gate1: reason=no_schedule_intent character_id=%s channel=%s "
                "cross_room=%s user_len=%d reply_len=%d user_preview=%r reply_preview=%r",
                character_id,
                normalized_channel,
                phone_cross_room,
                len(user_text or ""),
                len(effective_reply),
                _preview_llm_text(user_text or "", limit=60),
                _preview_llm_text(effective_reply, limit=60),
            )
            return {
                "revised": False,
                "skipped_reason": "no_schedule_intent",
                "applied": [],
                "skipped": [],
                "moved": None,
                "daily_outfit": None,
                "trace_id": None,
            }
        logger.info(
            "schedule_revisor passed gate1: character_id=%s channel=%s cross_room=%s source=%s trigger=%s",
            character_id,
            normalized_channel,
            phone_cross_room,
            gate1_source,
            gate1_trigger,
        )

        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        today_str = local_dt.strftime("%Y-%m-%d")
        tomorrow_str = (local_dt.date() + timedelta(days=1)).isoformat()
        current_hour = local_dt.hour
        current_minute = local_dt.minute
        current_bucket_start = floor_quarter_minute(current_minute)
        char_row = await self._get_character(character_id)
        char_name = str(char_row["name"])

        # Pre-LLM snapshots for Fence 1 when trigger_message_id / reply_message_id is supplied
        trigger_existed_before_llm = False
        baseline_revision_id = 0
        if trigger_message_id is not None:
            trig_row = await self.db.fetchone(
                "SELECT id, recalled_at FROM timeline_messages WHERE id = ?",
                (int(trigger_message_id),),
            )
            if trig_row is not None:
                trigger_existed_before_llm = True
                if trig_row["recalled_at"] is not None:
                    logger.info(
                        "schedule_revisor skipped before LLM (trigger_message_recalled): "
                        "character_id=%s trigger_message_id=%s",
                        character_id,
                        trigger_message_id,
                    )
                    return {
                        "revised": False,
                        "skipped_reason": "trigger_message_recalled",
                        "applied": [],
                        "skipped": [],
                        "moved": None,
                        "daily_outfit": None,
                        "trace_id": None,
                    }

        if reply_message_id is not None:
            reply_msg_row = await self.db.fetchone(
                "SELECT id, recalled_at FROM timeline_messages WHERE id = ?",
                (int(reply_message_id),),
            )
            if reply_msg_row is None or reply_msg_row["recalled_at"] is not None:
                reason = "reply_message_deleted" if reply_msg_row is None else "reply_message_recalled"
                logger.info(
                    "schedule_revisor skipped before LLM (%s): "
                    "character_id=%s trigger_message_id=%s reply_message_id=%s",
                    reason,
                    character_id,
                    trigger_message_id,
                    reply_message_id,
                )
                return {
                    "revised": False,
                    "skipped_reason": reason,
                    "applied": [],
                    "skipped": [],
                    "moved": None,
                    "daily_outfit": None,
                    "trace_id": None,
                }

        # Gate 1.5: Post-turn decision model pre-gate (supports pre_decision dataclass/dict or standalone decision_client)
        gate15_info: dict[str, Any] | None = None
        gate15_prior_hint = ""
        # P1-01: immutable outfit/world CAS snapshot captured BEFORE gate 1.5 — i.e. before
        # this flow touches any decision / revision LLM at all. Gate 4 (all three wear
        # branches, incl. the utility fallback path) reuses these two values verbatim —
        # re-reading at commit time would compare against a state the LLM never saw and
        # silently accept a concurrent edit.
        revise_expected_fp = wardrobe_store.compute_outfit_fingerprint(
            await wardrobe_store.get_current_outfit_raw_for_cas(self.db, character_id)
        )
        revise_expected_wid = await get_active_world_id(self.db)

        if pre_decision is not None:
            has_sched = self._has_verdict_field(pre_decision, "should_revise_schedule")
            has_timing = self._has_verdict_field(pre_decision, "revision_timing")
            has_outfit = self._has_verdict_field(pre_decision, "should_revise_outfit")
            if has_sched or has_timing or has_outfit:
                raw_sched = self._read_verdict_field(pre_decision, "should_revise_schedule", None)
                raw_timing = str(self._read_verdict_field(pre_decision, "revision_timing", "") or "").strip().lower()
                raw_outfit = self._read_verdict_field(pre_decision, "should_revise_outfit", False)
                pre_trace_id = self._read_verdict_field(pre_decision, "trace_id", None)
                pre_noul_sched = self._read_verdict_field(pre_decision, "noul_schedule", None)
                pre_noul_outfit = self._read_verdict_field(pre_decision, "noul_outfit", None)

                should_sched = (bool(raw_sched) if raw_sched is not None else True) and raw_timing != "none"
                should_outfit = bool(raw_outfit)
                gate15_info = {
                    "source": "pre_decision",
                    "should_revise_schedule": should_sched,
                    "revision_timing": raw_timing,
                    "should_revise_outfit": should_outfit,
                    "noul_schedule": pre_noul_sched,
                    "noul_outfit": pre_noul_outfit,
                    "trace_id": pre_trace_id,
                }
            else:
                logger.warning(
                    "schedule_revisor gate1.5 ignored malformed pre_decision without expected fields: character_id=%s",
                    character_id,
                )
        elif allow_standalone_decision and self.decision_client is not None:
            if has_pending_promise is None:
                try:
                    existing_pending_promises = _filter_pending_for_turn(
                        await list_pending_user_promises(
                            self.db,
                            character_id=character_id,
                        )
                    )
                    has_pending_promise = bool(existing_pending_promises)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "schedule_revisor failed checking pending promises before standalone gate1.5: "
                        "character_id=%s err_type=%s",
                        character_id,
                        type(exc).__name__,
                    )
                    existing_pending_promises = []
                    has_pending_promise = False
            gate15_info = await self._run_standalone_schedule_gate15(
                character_id=character_id,
                char_name=char_name,
                today_str=today_str,
                current_hour=current_hour,
                current_minute=current_minute,
                normalized_channel=normalized_channel,
                gate1_trigger=gate1_trigger,
                user_text=user_text,
                effective_reply=effective_reply,
                has_pending_promise=has_pending_promise,
            )
        elif not allow_standalone_decision and self.decision_client is not None:
            logger.debug(
                "schedule_revisor skipped standalone gate1.5 (allow_standalone_decision=False): character_id=%s",
                character_id,
            )

        if gate15_info is not None:
            g15_sched = bool(gate15_info.get("should_revise_schedule"))
            g15_timing = str(gate15_info.get("revision_timing") or "").strip().lower()
            g15_outfit = bool(gate15_info.get("should_revise_outfit"))
            g15_trace_id = gate15_info.get("trace_id")
            if (not g15_sched or g15_timing == "none") and not g15_outfit:
                logger.info(
                    "schedule_revisor skipped at gate1.5: reason=decision_no_revision "
                    "character_id=%s source=%s timing=%s noul_schedule=%r noul_outfit=%r trace_id=%s",
                    character_id,
                    gate15_info.get("source"),
                    g15_timing or "none",
                    gate15_info.get("noul_schedule"),
                    gate15_info.get("noul_outfit"),
                    g15_trace_id,
                )
                return {
                    "revised": False,
                    "skipped_reason": "decision_no_revision",
                    "applied": [],
                    "skipped": [],
                    "moved": None,
                    "daily_outfit": None,
                    "trace_id": g15_trace_id,
                }
            gate15_prior_hint = self._build_gate15_prior_hint(
                revision_timing=g15_timing,
                should_revise_schedule=g15_sched,
                should_revise_outfit=g15_outfit,
            )
            logger.info(
                "schedule_revisor passed gate1.5: character_id=%s source=%s timing=%s "
                "should_schedule=%s should_outfit=%s trace_id=%s",
                character_id,
                gate15_info.get("source"),
                g15_timing or "unspecified",
                g15_sched,
                g15_outfit,
                g15_trace_id,
            )

        if trigger_message_id is not None:
            rev_base_row = await self.db.fetchone(
                """
                SELECT COALESCE(MAX(id), 0) AS max_id
                FROM schedule_revisions
                WHERE character_id = ? AND trigger_type IN ('user_interaction', 'manual')
                """,
                (character_id,),
            )
            baseline_revision_id = int(rev_base_row["max_id"]) if rev_base_row is not None else 0

        # Gate 2: Gather recent turns visible to this character + unlocked upcoming slots/sub-slots
        recent_rows = await self.db.fetchall(
            """
            SELECT id, sender_type, sender_id, content, visible_char_ids_json, created_at
            FROM timeline_messages
            WHERE recalled_at IS NULL
              AND room_key NOT LIKE 'phone:peer:%'
            ORDER BY seq DESC
            LIMIT 40
            """
        )
        visible_recent: list[dict[str, Any]] = []
        for r in recent_rows:
            vis = _parse_json_list(r["visible_char_ids_json"])
            if character_id in vis:
                visible_recent.append(dict(r))
                if len(visible_recent) >= 8:
                    break
        visible_recent.reverse()

        upcoming_rows = await self.db.fetchall(
            """
            SELECT local_date, hour, start_minute, duration_minutes, room_id, activity, detail_note,
                   companion_with_json, status
            FROM schedule_slots
            WHERE character_id = ?
              AND locked_by_user = 0
              AND (
                (local_date = ? AND (hour > ? OR (hour = ? AND (start_minute + duration_minutes) > ?)))
                OR local_date = ?
              )
            ORDER BY local_date ASC, hour ASC, start_minute ASC
            """,
            (character_id, today_str, current_hour, current_hour, current_bucket_start, tomorrow_str),
        )

        # A-5: Resolve true speaker labels (user / real character name / system event) to prevent misattribution
        char_name_rows = await self.db.fetchall("SELECT id, name FROM characters")
        char_name_map: dict[str, str] = {str(r["id"]): str(r["name"]) for r in char_name_rows}
        char_name_map.setdefault(character_id, char_name)

        dialogue_lines: list[str] = []
        for m in visible_recent:
            stype = str(m.get("sender_type") or "")
            sid = str(m.get("sender_id") or "")
            raw_content = str(m.get("content") or "")
            if stype == "user":
                speaker = "用户"
                display_content = raw_content
            elif stype == "system_event":
                speaker = "系统事件"
                display_content = raw_content
            elif stype == "character":
                speaker = char_name_map.get(sid) or sid or "同伴角色"
                stripped_content = strip_inner_monologue_blocks(raw_content)
                display_content = stripped_content if stripped_content else raw_content
            else:
                speaker = sid or "未知"
                display_content = raw_content
            dialogue_lines.append(f"{speaker}: {display_content}")

        has_recent_user_text = any(
            str(m.get("sender_type") or "") == "user" and user_text in str(m.get("content") or "")
            for m in visible_recent[-3:]
        )
        if not dialogue_lines or not has_recent_user_text:
            dialogue_lines.append(f"用户: {user_text}")

        if effective_reply:
            stripped_effective_reply = strip_inner_monologue_blocks(effective_reply)
            display_effective_reply = stripped_effective_reply if stripped_effective_reply else effective_reply
            has_recent_reply = any(
                str(m.get("sender_type") or "") == "character"
                and str(m.get("sender_id") or "") == character_id
                and (
                    effective_reply[:40] in str(m.get("content") or "")
                    or display_effective_reply[:40]
                    in (
                        strip_inner_monologue_blocks(str(m.get("content") or ""))
                        or str(m.get("content") or "")
                    )
                )
                for m in visible_recent[-3:]
            )
            if not has_recent_reply:
                dialogue_lines.append(f"{char_name}: {display_effective_reply}")

        if not preloaded_rooms:
            pre_state_row = await self.db.fetchone(
                "SELECT room_id FROM character_states WHERE character_id = ?",
                (character_id,),
            )
            char_current_room_id = (
                str(pre_state_row["room_id"]).strip()
                if pre_state_row is not None and pre_state_row["room_id"]
                else ""
            )
            if explicit_room_id:
                user_room_id = explicit_room_id
            else:
                raw_user_room = await self.db.get_config("user_room_id")
                user_room_id = (
                    str(raw_user_room).strip()
                    if isinstance(raw_user_room, str) and raw_user_room.strip()
                    else ""
                )
        same_room_in_person = (
            normalized_channel == "in_person"
            and bool(char_current_room_id)
            and char_current_room_id == user_room_id
        )

        def _fmt_room_label(rid: str) -> str:
            if not rid:
                return "未知房间"
            info = valid_rooms.get(rid)
            if info:
                return f"{info['place_name']} · {info['room_name']}（room_id={rid}）"
            return f"{rid}（room_id={rid}）"

        if normalized_channel == "in_person":
            channel_desc = (
                "当面同房聊（用户与目标角色此刻正在同一房间面对面相处）"
                if same_room_in_person
                else "当面聊（跨房）"
            )
        elif normalized_channel == "phone":
            channel_desc = "手机聊天"
        else:
            channel_desc = "互动聊天（未指定通道）"

        slot_lines = [
            f"- {r['local_date']} {format_slot_time_label(int(r['hour']), int(r['start_minute'] or 0), int(r['duration_minutes'] or 60))} "
            f"| room_id={r['room_id']} | {r['activity']} ({r['status']})"
            for r in upcoming_rows
        ]
        room_lines = [
            f"- {rid}: {info['place_name']} · {info['room_name']}"
            + ("（私密空间，仅当对话明确约定前往时选用）" if is_auto_schedule_excluded_room(info) else "")
            for rid, info in valid_rooms.items()
        ]

        remaining_in_hour = 60 - current_bucket_start
        world_meta = await load_active_world_meta(self.db)
        world_name = str(world_meta.get("name") or "潮汐小镇")
        user_bedroom_id = _resolve_user_bedroom_room_id(valid_rooms, world_meta)
        overnight_rule = (
            f"6. 虽然角色平时默认回各自专属卧室休息，但若对话中用户与「{char_name}」（或双角色一起）明确约定去用户卧室"
            f"（{user_bedroom_id}）一起睡、留宿或过夜，应将对应今日晚间/入睡的未锁定槽位（如晚间睡前至 23:00，或凌晨当前小时起的睡眠时段）"
            f'的 room_id 改写为 "{user_bedroom_id}"，并在 companion_with 中包含 "user"。\n'
            if user_bedroom_id
            else (
                f"6. 虽然角色平时默认回各自专属卧室休息，但若对话中用户与「{char_name}」（或双角色一起）明确约定一起睡、留宿或过夜，"
                "应将对应今日晚间/入睡的未锁定槽位（如晚间睡前至 23:00，或凌晨当前小时起的睡眠时段）"
                '改写为约定的卧室 room_id，并在 companion_with 中包含 "user"。\n'
            )
        )
        system_prompt = (
            f"你是{world_name}的互动日程实时改写器。请根据最近对话判断是否需要改写当前目标角色的当前或后续日程（或今日穿搭），以及是否需要登记或取消用户约定提醒。\n"
            "严格只输出一个 JSON 对象，格式如下：\n"
            '{"should_revise": true/false, "daily_outfit": "可选，仅当角色确实换上了另一套不同衣服时填写<=80字；仅提及当前已穿衣服时务必留空或省略", '
            '"revisions": [{"local_date": "YYYY-MM-DD", "hour": 14, "timing": "now或scheduled", '
            '"start_minute": 0, "duration_minutes": 60, "room_id": "合法room_id", '
            '"activity": "改写后的活动", "detail_note": "与改写后活动一致的简短补充细节（<=40字，无补充留空字符串）", '
            '"companion_with": ["user"], "move_with_user": false, "reason": "改写原因"}], '
            '"promises": [{"local_date": "YYYY-MM-DD", "trigger_time": "HH:MM", '
            '"purpose": "到期要发手机消息通知用户的具体事项（<=80字）", "target_room_id": "可选合法room_id或空字符串", '
            '"replaces_promise_id": "可选，仅改期替换某条既有待履行提醒时填写对应的 promise_id，否则省略"}], '
            '"cancel_promise_ids": ["可选，仅定向取消特定既有待履行提醒时填写对应的 promise_id 列表"], '
            '"cancel_promises": false}\n'
            "规则：\n"
            "1. 【立即生效与同房留人规则】严格区分两类情形：\n"
            "   (a) 已实际起身行动、明确立刻独自离开（如「我去厨房给你热牛奶」「我先回房拿东西」），或手机聊天中约好立刻前往某地："
            "必须修改当前小时（hour 等于当前小时），输出 \"timing\": \"now\"（以及 start_minute 等于当前15分钟刻度起点、"
            "duration_minutes 为剩余时长或具体分钟数），立即生效，绝不要拖延到下一整点。"
            "特别地：当用户在手机聊天中喊角色「快来/过来/来找我/下楼/上楼」（即使没提房间名），且角色已答应现在过去时，"
            "目标 room_id 必须填用户当前所在房间 ID、timing 必须填 \"now\"、companion_with 含 \"user\"；"
            "角色顺口撒娇/调侃一句但明确答应立刻动身的（如「急什么嘛这就下来」），属于 1(a) 不得误判为 1(b)；"
            "接近整点（当前分钟 >= 45）立刻去找用户时，应同时规划下一小时前段（如 0..30）延续陪伴。\n"
            "   (b) 仍在口头提议、商量、撒娇赖着不走、讨条件等用户先动作（如腿软要抱下去、不抱不走、再赖一会儿），或角色明确拒绝被带走："
            "严禁输出 \"timing\": \"now\" 立即换房，也不要设 move_with_user=true；若无其他明确未来行程，返回 should_revise: false。\n"
            "   (c) 当面同房聊中涉及与用户同行前往另一房间（companion_with 含 \"user\"）时，严格区分「已立刻同行」与「尚未动身」：\n"
            "       ① 若用户此刻已主动实施带着、抱着、牵着、拉着角色或与角色并肩立刻一同前往另一房间（不限表述方式），且角色接受同行、没有拒绝："
            "必须修改当前小时，输出 \"timing\": \"now\"、\"companion_with\": [\"user\"] 且 \"move_with_user\": true，由系统同步将用户与角色一起迁至目标房间；\n"
            "       ② 若双方尚未动身（仅口头商量或计划稍后同行），严禁把当前正在进行的时段改到别的房间把角色单方面拉走（move_with_user 保持 false），仅可改写下一整点或未来子时段计划。\n"
            "2. 【精确子时段规则】若约定稍后具体时刻（如 14:30 / 半小时后 / 下午3点），输出 \"timing\": \"scheduled\"，"
            "并指定对应 hour、start_minute（仅允许 0/15/30/45）与 duration_minutes（仅允许 15/30/45/60，且 start_minute + duration_minutes <= 60）。"
            "若活动跨整点，拆为多个小时条目；整点常规安排可设 start_minute=0, duration_minutes=60。\n"
            "3. 禁止修改已经过去的小时或当前小时内已结束的子时段（仅允许修改当前15分钟刻度及之后）。\n"
            "4. room_id 必须严格来自合法房间列表。\n"
            f"5. 多角色同场对话时，请严格核对每条发言的真实说话人；仅当约定明确涉及当前目标角色「{char_name}」"
            f"（或明确包含所有在场角色）时才输出改写，切勿把仅针对其他同伴的约定套用到「{char_name}」身上。\n"
            f"{overnight_rule}"
            "7. 改写房间或活动时，请同步更新与改写后活动一致的简短 detail_note（<=40字）或留空字符串 \"\"，切勿沿用旧活动细节。\n"
            "8. 【用户约定提醒 promises 规则】仅当用户明确要求稍后/做完某事后主动发消息叫/喊/提醒"
            "（或角色明确主动承诺到点主动发消息通知用户）且角色已答应时才填写 promises；日常无提醒诉求的普通日程改写留空 []。"
            "trigger_time 必须为 24 小时制 \"HH:MM\" 且在当前本地时间之后"
            "（若约的是“做完某事后叫我”，应把 trigger_time 设为该改写后活动结束的时刻，例如 17:30–18:30 做饭 → \"18:30\"；"
            "若约“10分钟后提醒我”且当前 20:10 → \"20:20\"）；target_room_id 仅在约定前往特定房间时填合法 room_id，否则留空 \"\"。"
            "若本次是改期或替换下方待履行列表中的某条既有提醒（如把 18:10 的提醒改到 20:00），务必在对应新条目中填写 \"replaces_promise_id\": \"原promise_id\"；"
            "若用户仅取消其中某一条或特定几条既有提醒，请优先使用顶层 \"cancel_promise_ids\": [\"prm_xxx\"] 定向取消，切勿误删同角色其他无关提醒；"
            "\"cancel_promises\": true 仅用于用户明确取消全部既有提醒，或仅存在单条提醒且用户明确取消时填写，否则填 false 或省略。"
            "即使无需改动房间日程（should_revise: false, revisions: []），只要存在需登记的新提醒、改期或取消既有提醒，仍可输出 promises、cancel_promise_ids 或 \"cancel_promises\": true。\n"
            "9. 若对话并未改变任何行程、穿搭，且无需登记或取消约定提醒，返回 {\"should_revise\": false, \"revisions\": [], \"promises\": []}。"
        )
        if existing_pending_promises is None:
            try:
                existing_pending_promises = _filter_pending_for_turn(
                    await list_pending_user_promises(
                        self.db,
                        character_id=character_id,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "schedule_revisor failed loading pending promises for prompt: character_id=%s err_type=%s",
                    character_id,
                    type(exc).__name__,
                )
                existing_pending_promises = []
        else:
            existing_pending_promises = _filter_pending_for_turn(existing_pending_promises)

        baseline_pending_promise_ids: frozenset[str] = frozenset(
            str(p["id"]).strip()
            for p in existing_pending_promises
            if isinstance(p, dict) and str(p.get("id") or "").strip()
        )

        pending_promise_block = ""
        if existing_pending_promises:
            promise_lines = [
                f"- promise_id={p.get('id', '')} | {p.get('local_date', '')} {p.get('trigger_local_time', '')} "
                f"| {_truncate_clean(str(p.get('purpose') or ''), 80)}"
                for p in existing_pending_promises
                if isinstance(p, dict) and p.get("id")
            ]
            if promise_lines:
                pending_promise_block = (
                    "当前角色已登记的待履行约定提醒（改期请填 replaces_promise_id，定向取消请填 cancel_promise_ids）：\n"
                    + "\n".join(promise_lines)
                    + "\n\n"
                )

        location_context_lines = [
            f"当前通道：{channel_desc}",
            f"目标角色当前所在房间：{_fmt_room_label(char_current_room_id)}",
        ]
        if user_room_id:
            location_context_lines.append(f"用户当前所在房间：{_fmt_room_label(user_room_id)}")
        prior_hint_block = f"{gate15_prior_hint}\n" if gate15_prior_hint else ""
        user_prompt = (
            f"当前目标角色：{char_name}（id={character_id}）\n"
            f"当前本地时间：{today_str} {current_hour:02d}:{current_minute:02d}"
            f"（当前15分钟刻度：{current_hour:02d}:{current_bucket_start:02d}，本小时剩余 {remaining_in_hour} 分钟）\n"
            + "\n".join(location_context_lines)
            + "\n"
            + prior_hint_block
            + f"最近对话：\n" + "\n".join(dialogue_lines) + "\n\n"
            + pending_promise_block
            + f"当前及后续未锁定日程：\n" + ("\n".join(slot_lines) if slot_lines else "（暂无已排槽位）") + "\n\n"
            f"合法房间列表：\n" + "\n".join(room_lines)
        )

        manifest = {
            "purpose": "schedule_revisor",
            "character_id": character_id,
            "local_date": today_str,
            "current_hour": current_hour,
            "current_minute": current_minute,
            "current_bucket_start": current_bucket_start,
            "channel": normalized_channel,
            "current_room_id": explicit_room_id,
            "char_current_room_id": char_current_room_id or None,
            "same_room_in_person": same_room_in_person,
            "expected_epoch": expected_epoch,
            "trigger_message_id": trigger_message_id,
            "reply_message_id": reply_message_id,
            "gate1_source": gate1_source,
            "gate1_trigger": gate1_trigger,
            "slots": [
                {"slot_key": "revisor_system", "rendered_text": system_prompt},
                {"slot_key": "revisor_input", "rendered_text": user_prompt},
            ],
        }
        if gate15_info is not None:
            manifest["gate15_decision"] = gate15_info

        trace_id: str | None = None
        raw_revisor_content = ""
        patch: dict[str, Any] | None = None
        last_exc: Exception | None = None
        is_refusal = False

        if self.llm_client is None:
            last_exc = RuntimeError("llm_client is not configured")
            logger.warning(
                "schedule_revisor LLM call/parse failed: character_id=%s trace_id=%s refusal=False err_type=%s raw_len=0",
                character_id,
                trace_id,
                type(last_exc).__name__,
            )
            return {
                "revised": False,
                "skipped_reason": "llm_error",
                "error": type(last_exc).__name__,
                "applied": [],
                "skipped": [],
                "moved": None,
                "daily_outfit": None,
                "trace_id": trace_id,
            }

        complete_fn = self.llm_client.complete
        pass_disable_thinking = _supports_disable_thinking_kwarg(complete_fn)

        def _build_revisor_call_kwargs(target_purpose: str, target_manifest: dict[str, Any]) -> dict[str, Any]:
            kw: dict[str, Any] = {
                "purpose": target_purpose,
                "system_prompt": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
                "manifest": target_manifest,
                "character_id": character_id,
            }
            if pass_disable_thinking:
                kw["disable_thinking"] = True
            return kw

        try:
            llm_res = await complete_fn(**_build_revisor_call_kwargs("schedule_revisor", manifest))
            trace_id = getattr(llm_res, "trace_id", None)
            raw_revisor_content = str(getattr(llm_res, "content", "") or "")
            if _is_moderation_refusal(raw_revisor_content):
                is_refusal = True
                raise ValueError("LLM moderation refusal detected in schedule_revisor response")
            patch = _extract_json_object(raw_revisor_content)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            last_exc = exc
            is_refusal = is_refusal or _is_moderation_refusal_error(exc, raw_revisor_content)
            logger.warning(
                "schedule_revisor LLM call/parse failed: character_id=%s trace_id=%s refusal=%s "
                "err_type=%s raw_len=%d",
                character_id,
                trace_id,
                is_refusal,
                type(exc).__name__,
                len(raw_revisor_content),
            )
            if is_refusal:
                logger.info(
                    "schedule_revisor skipping utility_default fallback due to non-retryable moderation refusal: "
                    "character_id=%s trace_id=%s err_type=%s",
                    character_id,
                    trace_id,
                    type(exc).__name__,
                )
            else:
                logger.warning(
                    "schedule_revisor falling back once to utility_default (disable_thinking=True): "
                    "character_id=%s prev_trace_id=%s err_type=%s",
                    character_id,
                    trace_id,
                    type(exc).__name__,
                )
                utility_manifest = {
                    **manifest,
                    "purpose": "utility_default",
                    "fallback_from": "schedule_revisor",
                    "utility_fallback": True,
                }
                try:
                    fb_res = await complete_fn(**_build_revisor_call_kwargs("utility_default", utility_manifest))
                    trace_id = getattr(fb_res, "trace_id", None) or trace_id
                    raw_revisor_content = str(getattr(fb_res, "content", "") or "")
                    if _is_moderation_refusal(raw_revisor_content):
                        is_refusal = True
                        raise ValueError("LLM moderation refusal detected in utility_default fallback response")
                    patch = _extract_json_object(raw_revisor_content)
                    last_exc = None
                    logger.info(
                        "schedule_revisor utility_default fallback succeeded: character_id=%s trace_id=%s",
                        character_id,
                        trace_id,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as fb_exc:
                    last_exc = fb_exc
                    is_refusal = is_refusal or _is_moderation_refusal_error(fb_exc, raw_revisor_content)
                    logger.warning(
                        "schedule_revisor utility_default fallback also failed: character_id=%s trace_id=%s "
                        "refusal=%s err_type=%s raw_len=%d",
                        character_id,
                        trace_id,
                        is_refusal,
                        type(fb_exc).__name__,
                        len(raw_revisor_content),
                    )

        if patch is None:
            return {
                "revised": False,
                "skipped_reason": "llm_error",
                "error": type(last_exc).__name__ if last_exc is not None else "schedule_revisor_failed",
                "applied": [],
                "skipped": [],
                "moved": None,
                "daily_outfit": None,
                "trace_id": trace_id,
            }

        should_revise = bool(patch.get("should_revise"))
        raw_revisions = patch.get("revisions") if isinstance(patch.get("revisions"), list) else []
        raw_outfit = patch.get("daily_outfit")
        new_outfit = (
            _truncate_clean(raw_outfit, _OUTFIT_MAX_CHARS)
            if isinstance(raw_outfit, str) and raw_outfit.strip()
            else None
        )
        raw_promises_field = patch.get("promises")
        if isinstance(raw_promises_field, list):
            raw_promises = raw_promises_field
        elif isinstance(raw_promises_field, dict):
            logger.warning(
                "schedule_revisor received single dict for promises; wrapping in list: character_id=%s trace_id=%s",
                character_id,
                trace_id,
            )
            raw_promises = [raw_promises_field]
        elif raw_promises_field is not None:
            logger.warning(
                "schedule_revisor ignored non-list promises field (%s): character_id=%s trace_id=%s",
                type(raw_promises_field).__name__,
                character_id,
                trace_id,
            )
            raw_promises = []
        else:
            raw_promises = []

        raw_cancel_promises = patch.get("cancel_promises")
        if isinstance(raw_cancel_promises, bool):
            cancel_promises = raw_cancel_promises
        elif isinstance(raw_cancel_promises, str):
            cancel_promises = raw_cancel_promises.strip().lower() == "true"
        else:
            cancel_promises = False

        raw_cancel_ids_field = patch.get("cancel_promise_ids")
        cancel_promise_ids: list[str] = []
        if isinstance(raw_cancel_ids_field, list):
            seen_cancel_ids: set[str] = set()
            for raw_cid in raw_cancel_ids_field:
                if isinstance(raw_cid, str):
                    cleaned_cid = raw_cid.strip()
                    if cleaned_cid and cleaned_cid not in seen_cancel_ids:
                        seen_cancel_ids.add(cleaned_cid)
                        cancel_promise_ids.append(cleaned_cid)
        elif isinstance(raw_cancel_ids_field, str):
            cleaned_cid = raw_cancel_ids_field.strip()
            if cleaned_cid:
                cancel_promise_ids.append(cleaned_cid)
        elif raw_cancel_ids_field is not None:
            logger.warning(
                "schedule_revisor ignored non-list cancel_promise_ids field (%s): character_id=%s trace_id=%s",
                type(raw_cancel_ids_field).__name__,
                character_id,
                trace_id,
            )

        if (
            not should_revise
            and not raw_revisions
            and not new_outfit
            and not raw_promises
            and not cancel_promises
            and not cancel_promise_ids
        ):
            logger.info(
                "schedule_revisor decided no revision needed: character_id=%s trace_id=%s",
                character_id,
                trace_id,
            )
            return {
                "revised": False,
                "skipped_reason": "no_revision_needed",
                "applied": [],
                "skipped": [],
                "moved": None,
                "daily_outfit": None,
                "trace_id": trace_id,
            }

        # Gate 3: Safety fences + transactional sub-segment commit + 0s immediate live state sync
        applied: list[dict[str, Any]] = []
        applied_for_fallback: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        sync_diff: dict[str, Any] | None = None
        moved_event: dict[str, Any] | None = None
        direct_commit_arrived_at: float | None = None
        woke_up_triggered = False
        outfit_updated: str | None = None
        pending_outfit_text: str | None = None
        walk_enabled = self._is_walk_enabled()
        now_iso = utc_now_iso()
        guard_dt = local_dt
        tx_char_room_id = ""
        written_date_hours: set[tuple[str, int]] = set()
        pending_joint_move_spec: dict[str, Any] | None = None

        async with self.db.write_transaction() as conn:
            tx_char = await _conn_fetchone(
                conn,
                "SELECT enabled FROM characters WHERE id = ?",
                (character_id,),
            )
            if tx_char is None or not bool(tx_char["enabled"]):
                logger.info(
                    "schedule_revisor dropped patch in tx (character_disabled): character_id=%s trace_id=%s",
                    character_id,
                    trace_id,
                )
                return {
                    "revised": False,
                    "skipped_reason": "character_disabled",
                    "applied": [],
                    "skipped": [],
                    "moved": None,
                    "daily_outfit": None,
                    "trace_id": trace_id,
                }
            # Fence 1: Trigger-message recall / newer-revision guard (or legacy epoch check when trigger_message_id omitted)
            state_row = await _conn_fetchone(
                conn,
                "SELECT room_id, activity_text, sleep_state, input_epoch FROM character_states WHERE character_id = ?",
                (character_id,),
            )
            current_epoch = int(state_row["input_epoch"]) if state_row is not None else 0
            tx_char_room_id = (
                str(state_row["room_id"]).strip()
                if state_row is not None and state_row["room_id"]
                else ""
            )
            tx_db_user_room_id = await self._read_config_str_in_conn(conn, "user_room_id")
            tx_user_room_id = explicit_room_id or tx_db_user_room_id
            is_in_person_same_room = (
                normalized_channel == "in_person"
                and bool(tx_char_room_id)
                and tx_char_room_id == tx_user_room_id
            )
            guard_dt = _resolve_local_dt(tz, None) if now is None else local_dt
            guard_date = guard_dt.strftime("%Y-%m-%d")
            guard_hour = guard_dt.hour
            guard_bucket = floor_quarter_minute(guard_dt.minute)

            if trigger_message_id is not None:
                trig_now = await _conn_fetchone(
                    conn,
                    "SELECT id, recalled_at FROM timeline_messages WHERE id = ?",
                    (int(trigger_message_id),),
                )
                if trig_now is not None and trig_now["recalled_at"] is not None:
                    logger.info(
                        "schedule_revisor dropped patch (trigger_message_recalled): "
                        "character_id=%s trigger_message_id=%s trace_id=%s",
                        character_id,
                        trigger_message_id,
                        trace_id,
                    )
                    return {
                        "revised": False,
                        "skipped_reason": "trigger_message_recalled",
                        "applied": [],
                        "skipped": [],
                        "moved": None,
                        "daily_outfit": None,
                        "trace_id": trace_id,
                    }
                if trig_now is None and trigger_existed_before_llm:
                    logger.info(
                        "schedule_revisor dropped patch (trigger_message_deleted): "
                        "character_id=%s trigger_message_id=%s trace_id=%s",
                        character_id,
                        trigger_message_id,
                        trace_id,
                    )
                    return {
                        "revised": False,
                        "skipped_reason": "trigger_message_deleted",
                        "applied": [],
                        "skipped": [],
                        "moved": None,
                        "daily_outfit": None,
                        "trace_id": trace_id,
                    }

            if reply_message_id is not None:
                reply_now = await _conn_fetchone(
                    conn,
                    "SELECT id, recalled_at FROM timeline_messages WHERE id = ?",
                    (int(reply_message_id),),
                )
                if reply_now is None or reply_now["recalled_at"] is not None:
                    reason = "reply_message_deleted" if reply_now is None else "reply_message_recalled"
                    logger.info(
                        "schedule_revisor dropped patch (%s): "
                        "character_id=%s trigger_message_id=%s reply_message_id=%s trace_id=%s",
                        reason,
                        character_id,
                        trigger_message_id,
                        reply_message_id,
                        trace_id,
                    )
                    return {
                        "revised": False,
                        "skipped_reason": reason,
                        "applied": [],
                        "skipped": [],
                        "moved": None,
                        "daily_outfit": None,
                        "trace_id": trace_id,
                    }

            if trigger_message_id is not None:
                newer_rev = await _conn_fetchone(
                    conn,
                    """
                    SELECT id, trigger_type, trigger_message_id
                    FROM schedule_revisions
                    WHERE character_id = ?
                      AND id > ?
                      AND (
                        trigger_type = 'manual'
                        OR (
                          trigger_type = 'user_interaction'
                          AND (trigger_message_id IS NULL OR trigger_message_id >= ?)
                        )
                      )
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (character_id, baseline_revision_id, int(trigger_message_id)),
                )
                if newer_rev is not None:
                    logger.info(
                        "schedule_revisor dropped superseded patch: character_id=%s trigger_message_id=%s "
                        "baseline_rev_id=%d newer_rev_id=%d newer_trigger=%s trace_id=%s",
                        character_id,
                        trigger_message_id,
                        baseline_revision_id,
                        int(newer_rev["id"]),
                        str(newer_rev["trigger_type"]),
                        trace_id,
                    )
                    return {
                        "revised": False,
                        "skipped_reason": "superseded_by_newer_revision",
                        "newer_revision_id": int(newer_rev["id"]),
                        "applied": [],
                        "skipped": [],
                        "moved": None,
                        "daily_outfit": None,
                        "trace_id": trace_id,
                    }

                if expected_epoch is not None and current_epoch != expected_epoch:
                    logger.info(
                        "schedule_revisor proceeding despite input_epoch advance (normal consecutive turn): "
                        "character_id=%s trigger_message_id=%s expected_epoch=%d current_epoch=%d trace_id=%s",
                        character_id,
                        trigger_message_id,
                        expected_epoch,
                        current_epoch,
                        trace_id,
                    )
            elif expected_epoch is not None and current_epoch != expected_epoch:
                logger.info(
                    "schedule_revisor dropped stale patch (legacy epoch fence): "
                    "character_id=%s expected_epoch=%d current_epoch=%d trace_id=%s",
                    character_id,
                    expected_epoch,
                    current_epoch,
                    trace_id,
                )
                return {
                    "revised": False,
                    "skipped_reason": "stale_epoch",
                    "expected_epoch": expected_epoch,
                    "current_epoch": current_epoch,
                    "applied": [],
                    "skipped": [],
                    "moved": None,
                    "daily_outfit": None,
                    "trace_id": trace_id,
                }

            written_slot_reasons: dict[int, str] = {}
            written_date_hours: set[tuple[str, int]] = set()
            identity_index = await _load_character_identity_index(conn, enabled_only=True)
            peer_detach_specs: list[dict[str, Any]] = []

            for rev in raw_revisions:
                if not isinstance(rev, dict) or "hour" not in rev:
                    logger.info(
                        "schedule_revisor skipped malformed revision entry: character_id=%s item_type=%s",
                        character_id,
                        type(rev).__name__,
                    )
                    skipped.append({"reason": "malformed_entry", "entry": rev})
                    continue

                slot_date = str(rev.get("local_date") or today_str).strip()
                if not _DATE_RE.match(slot_date):
                    logger.info(
                        "schedule_revisor skipped invalid date: character_id=%s date_len=%d",
                        character_id,
                        len(slot_date),
                    )
                    skipped.append({"local_date": slot_date, "reason": "invalid_date"})
                    continue

                try:
                    hour = int(rev["hour"])
                except (TypeError, ValueError):
                    logger.info(
                        "schedule_revisor skipped non-integer hour: character_id=%s hour_type=%s",
                        character_id,
                        type(rev.get("hour")).__name__,
                    )
                    skipped.append({"local_date": slot_date, "reason": "invalid_hour"})
                    continue

                if not (0 <= hour <= 23):
                    logger.info("schedule_revisor skipped out-of-range hour=%d", hour)
                    skipped.append({"local_date": slot_date, "hour": hour, "reason": "invalid_hour"})
                    continue

                # Parse & normalize sub-hour timing / start_minute / duration_minutes
                timing = str(rev.get("timing") or "").strip().lower()
                parsed_sm, sm_snapped = self._parse_optional_quarter_minute(rev.get("start_minute"))
                parsed_dm, dm_snapped = self._parse_optional_quarter_duration(rev.get("duration_minutes"))
                if sm_snapped:
                    logger.info(
                        "schedule_revisor snapped start_minute -> %d: char=%s date=%s hour=%d sm_type=%s",
                        parsed_sm,
                        character_id,
                        slot_date,
                        hour,
                        type(rev.get("start_minute")).__name__,
                    )
                if dm_snapped:
                    logger.info(
                        "schedule_revisor snapped duration_minutes -> %d: char=%s date=%s hour=%d dm_type=%s",
                        parsed_dm,
                        character_id,
                        slot_date,
                        hour,
                        type(rev.get("duration_minutes")).__name__,
                    )

                is_pre_llm_current_hour = (slot_date == today_str and hour == current_hour)
                is_commit_current_hour = (slot_date == guard_date and hour == guard_hour)
                is_immediate_now = (
                    timing == "now" or (timing != "scheduled" and parsed_sm is None)
                ) and (is_pre_llm_current_hour or is_commit_current_hour)

                if is_immediate_now:
                    crossed_hour_or_day = is_pre_llm_current_hour and (guard_date, guard_hour) > (today_str, current_hour)
                    crossed_quarter_same_hour = (
                        is_pre_llm_current_hour
                        and guard_date == today_str
                        and guard_hour == current_hour
                        and guard_bucket > current_bucket_start
                    )
                    if crossed_hour_or_day:
                        prev_remaining = 60 - current_bucket_start
                        slot_date = guard_date
                        hour = guard_hour
                        start_minute = guard_bucket
                        max_dur = 60 - start_minute
                        if parsed_dm is not None:
                            if parsed_dm <= prev_remaining and parsed_dm < 30 and max_dur >= 30:
                                duration_minutes = 30
                            else:
                                duration_minutes = max(15, min(parsed_dm, max_dur))
                        else:
                            duration_minutes = min(30, max_dur) if max_dur >= 30 else max_dur
                        logger.info(
                            "schedule_revisor rolled timing='now' across hour/day boundary: "
                            "char=%s pre_llm=%s %02d:%02d commit=%s %02d:%02d -> %s %02d:%02d+%dm",
                            character_id,
                            today_str,
                            current_hour,
                            current_minute,
                            guard_date,
                            guard_hour,
                            guard_dt.minute,
                            slot_date,
                            hour,
                            start_minute,
                            duration_minutes,
                        )
                    elif crossed_quarter_same_hour:
                        start_minute = guard_bucket
                        max_dur = 60 - start_minute
                        duration_minutes = (
                            max(15, min(parsed_dm, max_dur)) if parsed_dm is not None else max_dur
                        )
                        logger.info(
                            "schedule_revisor shifted timing='now' across 15m boundary: "
                            "char=%s pre_llm=%s %02d:%02d commit=%s %02d:%02d -> %02d:%02d+%dm",
                            character_id,
                            today_str,
                            current_hour,
                            current_minute,
                            guard_date,
                            guard_hour,
                            guard_dt.minute,
                            hour,
                            start_minute,
                            duration_minutes,
                        )
                    else:
                        if parsed_sm is not None and parsed_sm != guard_bucket:
                            logger.info(
                                "schedule_revisor aligned timing='now' start_minute %d -> %d: char=%s date=%s hour=%d",
                                parsed_sm,
                                guard_bucket,
                                character_id,
                                slot_date,
                                hour,
                            )
                        start_minute = guard_bucket
                        max_dur = 60 - start_minute
                        if parsed_dm is not None and parsed_dm > max_dur:
                            logger.info(
                                "schedule_revisor capped duration_minutes %d -> %d for current hour: char=%s date=%s hour=%d start=%d",
                                parsed_dm,
                                max_dur,
                                character_id,
                                slot_date,
                                hour,
                                start_minute,
                            )
                        duration_minutes = min(parsed_dm, max_dur) if parsed_dm is not None else max_dur
                        if duration_minutes < 15:
                            duration_minutes = 15
                else:
                    start_minute = parsed_sm if parsed_sm is not None else 0
                    max_dur = 60 - start_minute
                    if parsed_dm is not None and parsed_dm > max_dur:
                        logger.info(
                            "schedule_revisor capped duration_minutes %d -> %d to fit hour boundary: char=%s date=%s hour=%d start=%d",
                            parsed_dm,
                            max_dur,
                            character_id,
                            slot_date,
                            hour,
                            start_minute,
                        )
                    duration_minutes = min(parsed_dm if parsed_dm is not None else max_dur, max_dur)
                    if duration_minutes < 15:
                        duration_minutes = 15

                # Fence 2a (commit-time): Block past-day / past-hour slots for ALL revisions (including explicit scheduled slots)
                if slot_date < guard_date or (slot_date == guard_date and hour < guard_hour):
                    logger.info(
                        "schedule_revisor blocked past slot at commit time: character_id=%s date=%s hour=%d "
                        "commit_date=%s commit_hour=%d pre_llm=%s %02d:%02d",
                        character_id,
                        slot_date,
                        hour,
                        guard_date,
                        guard_hour,
                        today_str,
                        current_hour,
                        current_minute,
                    )
                    skipped.append({"local_date": slot_date, "hour": hour, "reason": "past_slot"})
                    continue

                # Fence 2b (commit-time): Minute-level past sub-slot guard & forward clipping inside commit hour
                if slot_date == guard_date and hour == guard_hour:
                    end_minute = start_minute + duration_minutes
                    if end_minute <= guard_bucket:
                        logger.info(
                            "schedule_revisor blocked past sub-slot at commit time: character_id=%s date=%s hour=%d "
                            "start_minute=%d duration_minutes=%d commit_bucket=%d pre_llm=%s %02d:%02d",
                            character_id,
                            slot_date,
                            hour,
                            start_minute,
                            duration_minutes,
                            guard_bucket,
                            today_str,
                            current_hour,
                            current_minute,
                        )
                        skipped.append(
                            {
                                "local_date": slot_date,
                                "hour": hour,
                                "start_minute": start_minute,
                                "duration_minutes": duration_minutes,
                                "reason": "past_slot",
                            }
                        )
                        continue
                    if start_minute < guard_bucket:
                        logger.info(
                            "schedule_revisor clipped revision crossing commit bucket: character_id=%s "
                            "date=%s hour=%d %02d..%02d -> %02d..%02d (commit_bucket=%d)",
                            character_id,
                            slot_date,
                            hour,
                            start_minute,
                            end_minute,
                            guard_bucket,
                            end_minute,
                            guard_bucket,
                        )
                        start_minute = guard_bucket
                        duration_minutes = end_minute - guard_bucket

                target_end_min = start_minute + duration_minutes

                # Fence 3: Manual user lock guard (check existing segments overlapping target interval)
                existing_hour_rows = await _conn_fetchall(
                    conn,
                    """
                    SELECT * FROM schedule_slots
                    WHERE character_id = ? AND local_date = ? AND hour = ?
                    ORDER BY start_minute ASC, id ASC
                    """,
                    (character_id, slot_date, hour),
                )
                overlapping_existing = [
                    r
                    for r in existing_hour_rows
                    if int(r["start_minute"] or 0) < target_end_min
                    and start_minute < (int(r["start_minute"] or 0) + int(r["duration_minutes"] or 60))
                ]
                if overlapping_existing and all(int(r["locked_by_user"] or 0) == 1 for r in overlapping_existing):
                    logger.info(
                        "schedule_revisor blocked locked slot: character_id=%s date=%s hour=%d range=%02d..%02d",
                        character_id,
                        slot_date,
                        hour,
                        start_minute,
                        target_end_min,
                    )
                    skipped.append(
                        {
                            "local_date": slot_date,
                            "hour": hour,
                            "start_minute": start_minute,
                            "duration_minutes": duration_minutes,
                            "reason": "locked_by_user",
                        }
                    )
                    continue

                # Fence 4: Valid room guard (with exact unique Chinese room name mapping tolerance)
                raw_room_id = str(rev.get("room_id") or "").strip()
                resolved_room_id, room_resolve_via = _resolve_room_id_from_raw(
                    raw_room_id,
                    valid_rooms,
                )
                if resolved_room_id is None:
                    logger.info(
                        "schedule_revisor blocked invalid room (%s): character_id=%s date=%s hour=%d room_id=%r",
                        room_resolve_via,
                        character_id,
                        slot_date,
                        hour,
                        raw_room_id,
                    )
                    skip_entry: dict[str, Any] = {
                        "local_date": slot_date,
                        "hour": hour,
                        "start_minute": start_minute,
                        "duration_minutes": duration_minutes,
                        "room_id": raw_room_id,
                        "reason": "invalid_room",
                    }
                    if room_resolve_via != "invalid_room":
                        skip_entry["detail"] = room_resolve_via
                    skipped.append(skip_entry)
                    continue
                if room_resolve_via != "exact_id":
                    logger.info(
                        "schedule_revisor mapped room %r -> room_id=%s (via=%s): character_id=%s date=%s hour=%d",
                        raw_room_id,
                        resolved_room_id,
                        room_resolve_via,
                        character_id,
                        slot_date,
                        hour,
                    )
                new_room_id = resolved_room_id

                primary_existing = overlapping_existing[0] if overlapping_existing else (
                    existing_hour_rows[0] if existing_hour_rows else None
                )
                new_activity = str(rev.get("activity") or "").strip()
                if not new_activity:
                    new_activity = (
                        str(primary_existing["activity"])
                        if primary_existing is not None
                        else f"在{valid_rooms[new_room_id]['room_name']}活动"
                    )
                raw_activity_for_fallback = new_activity
                old_room_id = (
                    str(primary_existing["room_id"] or "").strip()
                    if primary_existing is not None
                    else ""
                )
                old_activity = (
                    str(primary_existing["activity"] or "").strip()
                    if primary_existing is not None
                    else ""
                )
                old_detail = (
                    str(primary_existing["detail_note"] or "").strip()
                    if primary_existing is not None
                    else ""
                )
                room_or_activity_changed = (
                    (primary_existing is None)
                    or (new_room_id != old_room_id)
                    or (new_activity != old_activity)
                )
                if rev.get("detail_note") is not None:
                    raw_detail_for_fallback = re.sub(r"\s+", " ", str(rev.get("detail_note") or "").strip())
                    new_detail = _truncate_clean(raw_detail_for_fallback, 120)
                elif room_or_activity_changed:
                    raw_detail_for_fallback = ""
                    new_detail = ""
                    if old_detail:
                        logger.info(
                            "schedule_revisor cleared stale detail_note on room/activity change: "
                            "character_id=%s date=%s hour=%d range=%02d..%02d room=%s->%s activity=%r->%r old_detail=%r",
                            character_id,
                            slot_date,
                            hour,
                            start_minute,
                            target_end_min,
                            old_room_id,
                            new_room_id,
                            old_activity,
                            new_activity,
                            _truncate_clean(old_detail, 40),
                        )
                else:
                    raw_detail_for_fallback = old_detail
                    new_detail = old_detail
                comp_raw = rev.get("companion_with")
                companions = _normalize_companion_tokens(
                    comp_raw if isinstance(comp_raw, list) else [],
                    identity_index,
                    self_char_id=character_id,
                )
                reason_text = str(rev.get("reason") or "聊天互动实时调整").strip()
                move_with_user = _parse_bool_flag(rev.get("move_with_user"))

                # Fence 5 & Joint-Move Path B:
                # During same-room in-person chat, an active-slot revision leaving the current room:
                # - If LLM explicitly confirms `move_with_user=True`, defer to atomic `_execute_joint_room_move`
                #   (outside this transaction to avoid nested write locks) so user & character move together;
                # - Otherwise (`move_with_user` is False/omitted), Fence 5 keeps blocking unilateral companion
                #   departures unless the user has ALREADY moved to `new_room_id`.
                covers_pre_llm_bucket = (
                    slot_date == today_str
                    and hour == current_hour
                    and start_minute <= current_bucket_start < target_end_min
                )
                covers_commit_bucket = (
                    slot_date == guard_date
                    and hour == guard_hour
                    and start_minute <= guard_bucket < target_end_min
                )
                if (
                    is_in_person_same_room
                    and new_room_id != tx_char_room_id
                    and (covers_pre_llm_bucket or covers_commit_bucket)
                ):
                    if move_with_user:
                        pending_joint_move_spec = {
                            "from_room_id": tx_char_room_id,
                            "target_room_id": new_room_id,
                            "slot_date": slot_date,
                            "hour": hour,
                            "start_minute": start_minute,
                            "duration_minutes": duration_minutes,
                            "activity_text": new_activity,
                            "raw_activity": raw_activity_for_fallback,
                            "detail_note": new_detail,
                            "raw_detail": raw_detail_for_fallback,
                            "companions": list(companions),
                            "reason_text": reason_text,
                        }
                        logger.info(
                            "schedule_revisor queued semantic joint room move (move_with_user=True): "
                            "character_id=%s date=%s hour=%d range=%02d..%02d from_room=%s to_room=%s trace_id=%s",
                            character_id,
                            slot_date,
                            hour,
                            start_minute,
                            target_end_min,
                            tx_char_room_id,
                            new_room_id,
                            trace_id,
                        )
                        continue
                    if (
                        _is_companion_with_user_revision(companions, new_activity)
                        and tx_db_user_room_id != new_room_id
                    ):
                        logger.info(
                            "schedule_revisor blocked in-person companion unilateral departure: "
                            "character_id=%s date=%s hour=%d range=%02d..%02d from_room=%s to_room=%s "
                            "companions=%s activity=%r",
                            character_id,
                            slot_date,
                            hour,
                            start_minute,
                            target_end_min,
                            tx_char_room_id,
                            new_room_id,
                            companions,
                            new_activity,
                        )
                        skipped.append(
                            {
                                "local_date": slot_date,
                                "hour": hour,
                                "start_minute": start_minute,
                                "duration_minutes": duration_minutes,
                                "room_id": new_room_id,
                                "reason": "in_person_companion_no_unilateral_departure",
                            }
                        )
                        continue

                upsert_res = await self.upsert_hour_segment(
                    conn,
                    character_id,
                    slot_date,
                    hour,
                    start_minute,
                    duration_minutes,
                    {
                        "room_id": new_room_id,
                        "activity": new_activity,
                        "detail_note": new_detail,
                        "companion_with": companions,
                        "status": "modified",
                        "execution_receipt": None,
                        "source": "user_interaction",
                        "locked_by_user": 0,
                    },
                    respect_locked=True,
                    now_iso=now_iso,
                )
                if not upsert_res["written"]:
                    skipped.append(
                        {
                            "local_date": slot_date,
                            "hour": hour,
                            "start_minute": start_minute,
                            "duration_minutes": duration_minutes,
                            "reason": upsert_res["skipped_reason"] or "locked_by_user",
                        }
                    )
                    continue

                before_segs = upsert_res["before_segments"]
                peer_detach_specs.extend(
                    _collect_overlapping_peer_detach_specs(
                        before_segs,
                        upsert_res["written_segments"],
                        local_date=slot_date,
                        hour=hour,
                        new_room_id=new_room_id,
                        new_companions=companions,
                        identity_index=identity_index,
                        self_char_id=character_id,
                    )
                )
                if before_segs:
                    primary_before = before_segs[0]
                    before_obj: dict[str, Any] = {
                        "start_minute": int(primary_before.get("start_minute") or 0),
                        "duration_minutes": int(primary_before.get("duration_minutes") or 60),
                        "room_id": primary_before["room_id"],
                        "activity": primary_before["activity"],
                        "detail_note": primary_before["detail_note"],
                        "companion_with": _parse_json_list(primary_before["companion_with_json"]),
                        "status": primary_before["status"],
                        "source": primary_before["source"],
                    }
                    if len(before_segs) > 1:
                        before_obj["segments"] = [self._segment_snapshot(s) for s in before_segs]
                else:
                    before_obj = {}

                for wseg in upsert_res["written_segments"]:
                    w_sm = int(wseg["start_minute"])
                    w_dm = int(wseg["duration_minutes"])
                    after_obj = {
                        "start_minute": w_sm,
                        "duration_minutes": w_dm,
                        "room_id": new_room_id,
                        "activity": new_activity,
                        "detail_note": new_detail,
                        "companion_with": companions,
                        "status": "modified",
                        "source": "user_interaction",
                    }
                    await conn.execute(
                        """
                        INSERT INTO schedule_revisions (
                          character_id, local_date, hour, start_minute, duration_minutes,
                          before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'user_interaction', ?, ?, ?)
                        """,
                        (
                            character_id,
                            slot_date,
                            hour,
                            w_sm,
                            w_dm,
                            json.dumps(before_obj, ensure_ascii=False),
                            json.dumps(after_obj, ensure_ascii=False),
                            reason_text,
                            trigger_message_id,
                            trace_id,
                            now_iso,
                        ),
                    )

                    applied_entry = {
                        "slot_id": int(wseg["id"]),
                        "local_date": slot_date,
                        "hour": hour,
                        "start_minute": w_sm,
                        "duration_minutes": w_dm,
                        "end_minute": w_sm + w_dm,
                        "time_label": format_slot_time_label(hour, w_sm, w_dm),
                        "room_id": new_room_id,
                        "room_name": valid_rooms[new_room_id]["room_name"],
                        "place_name": valid_rooms[new_room_id]["place_name"],
                        "activity": new_activity,
                        "detail_note": new_detail,
                        "companion_with": companions,
                        "reason": reason_text,
                    }
                    applied.append(applied_entry)
                    applied_for_fallback.append(
                        {
                            **applied_entry,
                            "_raw_activity": raw_activity_for_fallback,
                            "_raw_detail_note": raw_detail_for_fallback,
                        }
                    )

                    written_slot_reasons[int(wseg["id"])] = reason_text
                    written_date_hours.add((slot_date, hour))

            # Immediately sync character_states if any written sub-segment covers the commit-time active (date, hour, minute).
            # When now is None (live runtime), re-sample current local clock so an LLM call spanning a
            # 15-minute/hour boundary (e.g. 14:14:56 -> 14:15:02) never writes back an already-ended sub-slot.
            if written_slot_reasons:
                commit_dt = guard_dt
                commit_date = commit_dt.strftime("%Y-%m-%d")
                commit_hour = commit_dt.hour
                commit_minute = commit_dt.minute
                if (commit_date, commit_hour) in written_date_hours:
                    active_slot = await get_active_slot_for_time(
                        conn, character_id, commit_date, commit_hour, commit_minute
                    )
                    active_slot_id = int(active_slot["id"]) if active_slot is not None else None
                    if active_slot is not None and active_slot_id in written_slot_reasons:
                        ref_utc = (
                            commit_dt.astimezone(timezone.utc)
                            if commit_dt.tzinfo is not None
                            else commit_dt.replace(tzinfo=timezone.utc)
                        )
                        held, hold_reason = await has_active_wake_or_hot_chat_hold(
                            conn,
                            character_id,
                            room_id=None,
                            reference_utc=ref_utc,
                        )
                        sync_diff = await sync_character_state_from_slot(
                            conn,
                            character_id,
                            active_slot,
                            now_iso=now_iso,
                            defer_room_move=walk_enabled,
                            preserve_awake_from_asleep=held,
                            target_preserved_sleep=(
                                "awake" if hold_reason == "manual_wake_hold" else "drowsy"
                            ),
                            preserve_reason=hold_reason or None,
                        )
                        logger.info(
                            "schedule_revisor synced active sub-slot immediately: char=%s date=%s time=%02d:%02d "
                            "slot_id=%d room=%s->%s sleep=%s->%s deferred_walk=%s",
                            character_id,
                            commit_date,
                            commit_hour,
                            commit_minute,
                            active_slot_id,
                            sync_diff["old_room_id"],
                            sync_diff["new_room_id"],
                            sync_diff["old_sleep_state"],
                            sync_diff["new_sleep_state"],
                            sync_diff["deferred_walk"],
                        )
                        moved_event = self._build_moved_event(
                            character_id=character_id,
                            character_name=char_name,
                            diff=sync_diff,
                            valid_rooms=valid_rooms,
                            activity_text=str(active_slot["activity"] or ""),
                            reason=written_slot_reasons[active_slot_id],
                        )
                        if sync_diff["woke_up"]:
                            woke_up_triggered = True
                    elif (today_str, current_hour) in written_date_hours:
                        logger.info(
                            "schedule_revisor deferred immediate state sync (written sub-slot does not cover commit time): "
                            "char=%s pre_llm=%s %02d:%02d commit=%s %02d:%02d active_slot_id=%s",
                            character_id,
                            today_str,
                            current_hour,
                            current_minute,
                            commit_date,
                            commit_hour,
                            commit_minute,
                            active_slot_id,
                        )
                elif (today_str, current_hour) in written_date_hours:
                    logger.info(
                        "schedule_revisor skipped immediate state sync (crossed hour/day boundary during LLM): "
                        "char=%s pre_llm=%s %02d:%02d commit=%s %02d:%02d",
                        character_id,
                        today_str,
                        current_hour,
                        current_minute,
                        commit_date,
                        commit_hour,
                        commit_minute,
                    )

            if new_outfit:
                pending_outfit_text = new_outfit

        if sync_diff is not None and not sync_diff.get("deferred_walk") and sync_diff.get("room_changed"):
            direct_commit_arrived_at = time.time()

        # Execute deferred semantic joint room move (Path B: LLM returned move_with_user=True)
        # outside the transaction above so write_transaction is never nested.
        non_joint_applied = list(applied)
        joint_move_applied = False
        joint_user_moved = False
        if pending_joint_move_spec is not None:
            next_hr_dt = guard_dt.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
            next_hr_already_written = (next_hr_dt.strftime("%Y-%m-%d"), next_hr_dt.hour) in written_date_hours
            joint_res = await self._execute_joint_room_move(
                character_id=character_id,
                char_name=char_name,
                from_room_id=pending_joint_move_spec["from_room_id"],
                target_room_id=pending_joint_move_spec["target_room_id"],
                valid_rooms=valid_rooms,
                local_dt=guard_dt,
                activity_text=pending_joint_move_spec["activity_text"],
                detail_note=pending_joint_move_spec["detail_note"],
                companions=pending_joint_move_spec["companions"],
                reason_text=pending_joint_move_spec["reason_text"],
                trigger_message_id=trigger_message_id,
                reply_message_id=reply_message_id,
                trace_id=trace_id,
                override_current_locked=False,
                carry_over_next_hour=not next_hr_already_written,
                duration_minutes_override=pending_joint_move_spec["duration_minutes"],
            )
            if joint_res.get("moved"):
                joint_move_applied = bool(joint_res.get("joint_move"))
                joint_user_moved = bool(joint_res.get("user_moved"))
                joint_applied = list(joint_res.get("applied") or [])
                applied = [*joint_applied, *applied]
                joint_fallback = [
                    {
                        **entry,
                        "_raw_activity": pending_joint_move_spec["raw_activity"],
                        "_raw_detail_note": pending_joint_move_spec["raw_detail"],
                    }
                    for entry in joint_applied
                ]
                applied_for_fallback = [*joint_fallback, *applied_for_fallback]
                if joint_res.get("moved_event") is not None:
                    moved_event = joint_res["moved_event"]
                if joint_res.get("woke_up"):
                    woke_up_triggered = True
                if not joint_move_applied and joint_res.get("skipped_reason"):
                    skipped.append(
                        {
                            "local_date": pending_joint_move_spec["slot_date"],
                            "hour": pending_joint_move_spec["hour"],
                            "start_minute": pending_joint_move_spec["start_minute"],
                            "duration_minutes": pending_joint_move_spec["duration_minutes"],
                            "room_id": pending_joint_move_spec["target_room_id"],
                            "reason": str(joint_res["skipped_reason"]),
                        }
                    )
            else:
                skipped.append(
                    {
                        "local_date": pending_joint_move_spec["slot_date"],
                        "hour": pending_joint_move_spec["hour"],
                        "start_minute": pending_joint_move_spec["start_minute"],
                        "duration_minutes": pending_joint_move_spec["duration_minutes"],
                        "room_id": pending_joint_move_spec["target_room_id"],
                        "reason": str(joint_res.get("skipped_reason") or "joint_move_skipped"),
                    }
                )

        # Gate 4: Smart wardrobe match & sync to wardrobe_store (prevents wiping wardrobe metadata on outfit mentions)
        revised_outfit_obj: dict[str, Any] | None = None

        def _outfit_sync_result(wear_res: Any, fallback_label: str) -> tuple[dict[str, Any] | None, str | None]:
            """Map a CAS wear result to ``(revised_outfit_obj, outfit_updated)``.

            Only an ``applied`` write may be published: any skip
            (``skipped_locked`` / ``skipped_changed`` / ``skipped_ai_disabled`` /
            ``skipped_world_changed`` / …) leaves the state untouched, so it must not
            reach the broadcast, the summary or the returned ``daily_outfit``.
            """
            status = str((wear_res or {}).get("status") or "")
            if status != "applied":
                logger.info(
                    "schedule_revisor skipped outfit sync via CAS: char=%s status=%s",
                    character_id,
                    status or "missing_status",
                )
                return None, None
            raw_cur = wear_res.get("current_outfit")
            applied_obj = raw_cur if isinstance(raw_cur, dict) else None
            applied_text = (
                wardrobe_store.format_outfit_one_line(applied_obj, max_chars=_OUTFIT_MAX_CHARS)
                if applied_obj is not None
                else ""
            )
            return applied_obj, applied_text or fallback_label

        if pending_outfit_text:
            try:
                existing_outfit = await wardrobe_store.get_current_outfit(
                    self.db,
                    character_id,
                    local_date=today_str,
                )
                if existing_outfit is None:
                    existing_outfit = await wardrobe_store.get_current_outfit(self.db, character_id)
                matched_wardrobe_item = await wardrobe_store.match_wardrobe_item_by_text(
                    self.db,
                    character_id,
                    pending_outfit_text,
                    current_outfit=existing_outfit,
                )
                existing_item_id = (
                    str(existing_outfit.get("wardrobe_item_id") or "").strip()
                    if isinstance(existing_outfit, dict)
                    else ""
                )

                if matched_wardrobe_item is not None and existing_item_id and matched_wardrobe_item["id"] == existing_item_id:
                    # Mentioned the already-worn wardrobe item -> preserve all wardrobe metadata verbatim!
                    logger.info(
                        "schedule_revisor matched currently worn wardrobe item %s (%r) for char=%s; "
                        "preserving wardrobe_item_id/name/visual_tags/image_asset_id/image_style",
                        matched_wardrobe_item["id"],
                        matched_wardrobe_item["name"],
                        character_id,
                    )
                    if isinstance(existing_outfit, dict) and str(existing_outfit.get("local_date") or "") != today_str:
                        wear_res = await wardrobe_store.wear_outfit_if_unchanged(
                            self.db,
                            character_id,
                            expected_fingerprint=revise_expected_fp,
                            expected_world_id=revise_expected_wid,
                            forbid_override_if_locked=True,
                            wardrobe_item_id=matched_wardrobe_item["id"],
                            name=str(matched_wardrobe_item.get("name") or ""),
                            description=str(matched_wardrobe_item.get("description") or ""),
                            category=str(matched_wardrobe_item.get("category") or "outdoor"),
                            visual_tags=str(matched_wardrobe_item.get("visual_tags") or ""),
                            accessories_text=str(existing_outfit.get("accessories_text") or ""),
                            state_note=str(existing_outfit.get("state_note") or ""),
                            image_asset_id=matched_wardrobe_item.get("image_asset_id"),
                            image_etag=matched_wardrobe_item.get("image_etag"),
                            image_style=str(matched_wardrobe_item.get("image_style") or ""),
                            source="chat_change",
                            trigger_message_id=trigger_message_id,
                            local_date=today_str,
                            hour=current_hour,
                        )
                        revised_outfit_obj, outfit_updated = _outfit_sync_result(
                            wear_res,
                            str(matched_wardrobe_item.get("name") or pending_outfit_text),
                        )
                    else:
                        # Already wearing this exact wardrobe item today; keep current_outfit untouched.
                        outfit_updated = None
                elif matched_wardrobe_item is not None:
                    # Matched another wardrobe item -> switch with full wardrobe metadata!
                    logger.info(
                        "schedule_revisor matched wardrobe item %s (%r) for char=%s; "
                        "switching outfit with full wardrobe metadata",
                        matched_wardrobe_item["id"],
                        matched_wardrobe_item["name"],
                        character_id,
                    )
                    wear_res = await wardrobe_store.wear_outfit_if_unchanged(
                        self.db,
                        character_id,
                        expected_fingerprint=revise_expected_fp,
                        expected_world_id=revise_expected_wid,
                        forbid_override_if_locked=True,
                        wardrobe_item_id=matched_wardrobe_item["id"],
                        name=str(matched_wardrobe_item.get("name") or ""),
                        description=str(matched_wardrobe_item.get("description") or pending_outfit_text),
                        category=str(matched_wardrobe_item.get("category") or "outdoor"),
                        visual_tags=str(matched_wardrobe_item.get("visual_tags") or ""),
                        image_asset_id=matched_wardrobe_item.get("image_asset_id"),
                        image_etag=matched_wardrobe_item.get("image_etag"),
                        image_style=str(matched_wardrobe_item.get("image_style") or ""),
                        source="chat_change",
                        trigger_message_id=trigger_message_id,
                        local_date=today_str,
                        hour=current_hour,
                    )
                    revised_outfit_obj, outfit_updated = _outfit_sync_result(wear_res, pending_outfit_text)
                else:
                    # Genuinely custom non-wardrobe temporary outfit -> populate English visual_tags & log!
                    custom_visual_tags = ""
                    try:
                        from app.world.wardrobe_service import translate_outfit_to_visual_tags

                        custom_visual_tags = translate_outfit_to_visual_tags(
                            description=pending_outfit_text,
                            category="outdoor",
                        )
                    except Exception as tag_exc:
                        logger.debug(
                            "Lightweight outfit visual_tags translation failed for char=%s: %s",
                            character_id,
                            tag_exc,
                        )
                    custom_outfit_name = _derive_outfit_name_from_text(pending_outfit_text)
                    logger.info(
                        "schedule_revisor applying custom non-wardrobe outfit for char=%s: name=%r desc=%r visual_tags=%r",
                        character_id,
                        custom_outfit_name,
                        pending_outfit_text,
                        custom_visual_tags,
                    )
                    wear_res = await wardrobe_store.wear_outfit_if_unchanged(
                        self.db,
                        character_id,
                        expected_fingerprint=revise_expected_fp,
                        expected_world_id=revise_expected_wid,
                        forbid_override_if_locked=True,
                        name=custom_outfit_name,
                        description=pending_outfit_text,
                        visual_tags=custom_visual_tags,
                        source="chat_change",
                        trigger_message_id=trigger_message_id,
                        local_date=today_str,
                        hour=current_hour,
                    )
                    revised_outfit_obj, outfit_updated = _outfit_sync_result(wear_res, pending_outfit_text)
            except Exception as exc:
                logger.warning(
                    "schedule_revisor failed syncing revised outfit to wardrobe_store for char=%s: %s; "
                    "outfit write skipped (no bypass of CAS/lock/world guards)",
                    character_id,
                    exc,
                )
                revised_outfit_obj = None
                outfit_updated = None

        # Gate 4b: Normalize, 0ms-fallback extract, and atomically persist user promises (error-isolated)
        saved_promises: list[dict[str, Any]] = []
        promises_cancelled = False
        cancelled_promise_ids: list[str] = []
        fallback_promises_used = False
        try:
            valid_room_id_set = set(valid_rooms.keys())
            now_utc = guard_dt.astimezone(timezone.utc)
            fallback_reply = effective_reply
            if not fallback_reply and reply_message_id is not None:
                for msg in reversed(visible_recent):
                    if (
                        int(msg.get("id") or 0) == int(reply_message_id)
                        and str(msg.get("sender_id") or "") == character_id
                    ):
                        fallback_reply = str(msg.get("content") or "").strip()
                        break
            cleaned_reply_for_promise = strip_inner_monologue_blocks(fallback_reply)

            user_display_name: str | None = None

            async def _get_user_display_name() -> str:
                nonlocal user_display_name
                if user_display_name is None:
                    user_display_name = await self._load_user_display_name()
                return user_display_name

            normalized_promises: list[dict[str, Any]] = []
            for idx, raw_item in enumerate(raw_promises):
                if not isinstance(raw_item, dict):
                    logger.warning(
                        "schedule_revisor dropped non-dict promise item[%d]: character_id=%s trace_id=%s item_type=%s",
                        idx,
                        character_id,
                        trace_id,
                        type(raw_item).__name__,
                    )
                    continue
                norm_item = normalize_promise_item(
                    raw_item,
                    character_id=character_id,
                    tz=tz,
                    now_utc=now_utc,
                    valid_room_ids=valid_room_id_set,
                    source_room_key=resolved_source_room_key,
                    source_message_id=trigger_message_id,
                    reply_message_id=reply_message_id,
                    user_name=await _get_user_display_name(),
                )
                if norm_item is None:
                    logger.warning(
                        "schedule_revisor dropped invalid promise item[%d]: character_id=%s trace_id=%s item_type=%s field_count=%d",
                        idx,
                        character_id,
                        trace_id,
                        type(raw_item).__name__,
                        len(raw_item),
                    )
                    continue
                normalized_promises.append(norm_item)

            if not normalized_promises and not cancel_promises and not cancel_promise_ids and applied:
                if has_user_promise_notify_cue(user_text, cleaned_reply_for_promise):
                    fallback_items = extract_fallback_promises_from_revisions(
                        character_id=character_id,
                        user_text=user_text,
                        reply_text=cleaned_reply_for_promise,
                        applied_revisions=applied_for_fallback,
                        tz=tz,
                        now_utc=now_utc,
                        source_room_key=resolved_source_room_key,
                        source_message_id=trigger_message_id,
                        reply_message_id=reply_message_id,
                        user_name=await _get_user_display_name(),
                    )
                    if fallback_items:
                        normalized_promises = fallback_items
                        fallback_promises_used = True

            if normalized_promises or cancel_promises or cancel_promise_ids:
                allow_topic_reschedule = has_user_promise_reschedule_cue(
                    user_text,
                    cleaned_reply_for_promise,
                )
                saved_promises = await upsert_user_promises(
                    self.db,
                    character_id=character_id,
                    new_promises=normalized_promises,
                    cancel_existing=cancel_promises,
                    cancel_promise_ids=cancel_promise_ids or None,
                    cancel_scope_ids=baseline_pending_promise_ids,
                    cancel_max_source_message_id=trigger_message_id,
                    allow_topic_reschedule=allow_topic_reschedule,
                    user_name=await _get_user_display_name(),
                    now_utc=now_utc,
                )
                promises_cancelled = bool(cancel_promises or cancel_promise_ids)
                cancelled_promise_ids = list(cancel_promise_ids)
                logger.info(
                    "schedule_revisor persisted user promises: character_id=%s saved=%d "
                    "cancel_existing=%s cancel_ids_count=%d fallback=%s source_room_key=%r trace_id=%s",
                    character_id,
                    len(saved_promises),
                    cancel_promises,
                    len(cancelled_promise_ids),
                    fallback_promises_used,
                    resolved_source_room_key,
                    trace_id,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "schedule_revisor failed persisting user promises (isolated): "
                "character_id=%s cancel_existing=%s cancel_ids_count=%d trace_id=%s err_type=%s",
                character_id,
                cancel_promises,
                len(cancel_promise_ids),
                trace_id,
                type(exc).__name__,
            )
            saved_promises = []
            promises_cancelled = False
            cancelled_promise_ids = []

        revised = bool(applied or outfit_updated or joint_move_applied)
        promise_changed = bool(saved_promises or promises_cancelled)
        if non_joint_applied or outfit_updated:
            changed_slots = [
                {
                    "slot_id": item.get("slot_id"),
                    "hour": item["hour"],
                    "start_minute": item["start_minute"],
                    "duration_minutes": item["duration_minutes"],
                    "time_label": item["time_label"],
                    "room_id": item["room_id"],
                    "room_name": item["room_name"],
                    "place_name": item["place_name"],
                    "activity": item["activity"],
                }
                for item in non_joint_applied
            ]
            summary = _build_schedule_update_summary(changed_slots, daily_outfit=outfit_updated)
            broadcast_date = str(non_joint_applied[0]["local_date"]) if non_joint_applied else today_str
            await self._broadcast(
                "schedule.updated",
                {
                    "character_id": character_id,
                    "character_name": char_name,
                    "date": broadcast_date,
                    "local_date": broadcast_date,
                    "source": "user_interaction",
                    "trigger_type": "user_interaction",
                    "summary": summary,
                    "changed_slots": changed_slots,
                    "applied": non_joint_applied,
                    "daily_outfit": outfit_updated,
                    "trace_id": trace_id,
                },
            )
        if revised_outfit_obj is not None:
            outfit_evt = {
                "action": "schedule_revisor",
                "character_id": character_id,
                "local_date": today_str,
                "source": "chat_change",
                "current_outfit": revised_outfit_obj,
            }
            await self._broadcast("outfit.updated", {**outfit_evt, "data": dict(outfit_evt)})
        transit_payload: dict[str, Any] | None = None
        if sync_diff is not None:
            transit_payload = await self._dispatch_sync_move_or_walk(
                character_id,
                sync_diff,
                source="user_interaction",
                moved_event=moved_event,
                arrived_at=direct_commit_arrived_at,
            )
        if woke_up_triggered:
            await self._emit_character_woke_up(
                character_id=character_id,
                character_name=char_name,
                sync_diff=sync_diff,
                source="user_interaction",
            )
        for detach_spec in peer_detach_specs:
            await self.detach_departed_companion_from_peers(
                departed_char_id=character_id,
                local_date=detach_spec["local_date"],
                hour=detach_spec["hour"],
                start_minute=detach_spec["start_minute"],
                duration_minutes=detach_spec["duration_minutes"],
                old_room_id=detach_spec["old_room_id"],
                new_room_id=detach_spec["new_room_id"],
                old_companions=detach_spec["old_companions"],
                new_companions=detach_spec["new_companions"],
                now=local_dt,
                trigger_source="user_interaction",
            )

        # Post-write catch-up check (eliminates the 2-5s async race where user manually switched
        # to the promised destination room BEFORE schedule_revisor finished writing the slot).
        if (
            not joint_move_applied
            and normalized_channel == "in_person"
            and tx_char_room_id
            and applied
        ):
            promised_user_rooms: list[str] = []
            for item in applied:
                item_rid = str(item.get("room_id") or "").strip()
                item_comps = [str(c).strip().lower() for c in (item.get("companion_with") or ())]
                if item_rid and item_rid != tx_char_room_id and "user" in item_comps:
                    if item_rid not in promised_user_rooms:
                        promised_user_rooms.append(item_rid)
            if promised_user_rooms:
                raw_latest_user_room = await self.db.get_config("user_room_id")
                latest_user_room_id = (
                    str(raw_latest_user_room).strip()
                    if isinstance(raw_latest_user_room, str) and raw_latest_user_room.strip()
                    else ""
                )
                if (
                    latest_user_room_id in promised_user_rooms
                    and not (
                        sync_diff is not None
                        and str(sync_diff.get("new_room_id") or "").strip() == latest_user_room_id
                    )
                ):
                    latest_state = await self.db.fetchone(
                        "SELECT room_id, sleep_state FROM character_states WHERE character_id = ?",
                        (character_id,),
                    )
                    latest_char_room = (
                        str(latest_state["room_id"]).strip()
                        if latest_state is not None and latest_state["room_id"]
                        else ""
                    )
                    latest_char_sleep = (
                        str(latest_state["sleep_state"] or "awake").strip().lower()
                        if latest_state is not None
                        else "awake"
                    )
                    if latest_char_room == tx_char_room_id and latest_char_sleep != "asleep":
                        logger.info(
                            "schedule_revisor post-write catch-up: user already moved to promised room=%s "
                            "while char=%s remained in %s; advancing character via follow_user_to_room_if_promised",
                            latest_user_room_id,
                            character_id,
                            tx_char_room_id,
                        )
                        catchup_res = await self.follow_user_to_room_if_promised(
                            tx_char_room_id,
                            latest_user_room_id,
                            now=guard_dt,
                            target_character_id=character_id,
                        )
                        if catchup_res:
                            if transit_payload is None and catchup_res[0].get("transit") is not None:
                                transit_payload = catchup_res[0]["transit"]
                            if moved_event is None and catchup_res[0].get("moved_event") is not None:
                                moved_event = catchup_res[0]["moved_event"]

        return {
            "revised": revised,
            "skipped_reason": (
                None
                if (revised or promise_changed)
                else ("all_revisions_blocked" if skipped else "no_changes")
            ),
            "applied": applied,
            "skipped": skipped,
            "moved": (
                None
                if (transit_payload is not None or (sync_diff and sync_diff.get("walk_superseded")))
                else moved_event
            ),
            "transit": transit_payload,
            "joint_move": joint_move_applied,
            "user_moved": joint_user_moved,
            "daily_outfit": outfit_updated,
            "promises": saved_promises,
            "cancel_promises": promises_cancelled,
            "cancel_promise_ids": cancelled_promise_ids,
            "trace_id": trace_id,
        }

    async def retain_character_in_room_for_active_slot(
        self,
        character_id: str,
        room_id: str,
        *,
        only_if_source: str = "user_interaction",
        now: datetime | None = None,
    ) -> bool:
        """Revert the currently active unlocked sub-slot back to ``room_id`` after cancelling a departure walk.

        Only mutates the active sub-slot when ``locked_by_user == 0``, ``source == only_if_source``,
        and its ``room_id`` currently differs from ``room_id`` so subsequent minute_sync ticks do not
        re-trigger a departure walk.
        """
        clean_room_id = str(room_id or "").strip()
        if not character_id or not clean_room_id:
            return False

        valid_rooms = await self._load_valid_rooms()
        if clean_room_id not in valid_rooms:
            logger.warning(
                "retain_character_in_room_for_active_slot skipped (invalid room_id): char=%s room_id=%r",
                character_id,
                clean_room_id,
            )
            return False

        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        today_str = local_dt.strftime("%Y-%m-%d")
        current_hour = local_dt.hour
        current_minute = local_dt.minute
        now_iso = utc_now_iso()

        updated_slot_dict: dict[str, Any] | None = None
        char_name = character_id
        old_room_id = ""
        restored_activity = ""
        restore_source = ""
        aborted_companions: list[str] = []
        retained_companions: list[str] = []

        async with self.db.write_transaction() as conn:
            active_slot = await get_active_slot_for_time(
                conn, character_id, today_str, current_hour, current_minute
            )
            if active_slot is None:
                logger.info(
                    "retain_character_in_room_for_active_slot skipped (no active slot): "
                    "char=%s date=%s time=%02d:%02d room_id=%s",
                    character_id,
                    today_str,
                    current_hour,
                    current_minute,
                    clean_room_id,
                )
                return False

            slot_id = int(active_slot["id"])
            slot_hour = int(active_slot["hour"])
            slot_sm = int(active_slot["start_minute"] or 0)
            slot_dm = int(active_slot["duration_minutes"] or 60)
            slot_locked = int(active_slot["locked_by_user"] or 0)
            slot_source = str(active_slot["source"] or "")
            old_room_id = str(active_slot["room_id"] or "").strip()

            if slot_locked != 0 or slot_source != only_if_source or old_room_id == clean_room_id:
                logger.info(
                    "retain_character_in_room_for_active_slot skipped: char=%s slot_id=%d "
                    "locked=%d source=%s expected_source=%s slot_room=%s target_room=%s",
                    character_id,
                    slot_id,
                    slot_locked,
                    slot_source,
                    only_if_source,
                    old_room_id,
                    clean_room_id,
                )
                return False

            char_row = await _conn_fetchone(
                conn,
                "SELECT id, name FROM characters WHERE id = ?",
                (character_id,),
            )
            if char_row is not None and char_row["name"]:
                char_name = str(char_row["name"])

            identity_index = await _load_character_identity_index(conn)
            aborted_companions = _normalize_companion_tokens(
                _parse_json_list(active_slot["companion_with_json"]),
                identity_index,
                self_char_id=character_id,
            )
            known_peer_ids = [
                tok
                for tok in aborted_companions
                if tok != "user" and tok in (identity_index.get("by_id") or {})
            ]
            peer_state_rooms: dict[str, str | None] = {}
            if known_peer_ids:
                placeholders = ",".join("?" for _ in known_peer_ids)
                peer_state_rows = await _conn_fetchall(
                    conn,
                    f"SELECT character_id, room_id FROM character_states WHERE character_id IN ({placeholders})",
                    tuple(known_peer_ids),
                )
                for psr in peer_state_rows:
                    peer_state_rooms[str(psr["character_id"])] = (
                        str(psr["room_id"]).strip() if psr["room_id"] else None
                    )

            dropped_companions: list[str] = []
            for tok in aborted_companions:
                if tok == "user":
                    retained_companions.append("user")
                    continue
                if tok in (identity_index.get("by_id") or {}):
                    peer_room = peer_state_rooms.get(tok)
                    if peer_room is None:
                        peer_active = await get_active_slot_for_time(
                            conn, tok, today_str, slot_hour, current_minute
                        )
                        if peer_active is not None and peer_active["room_id"]:
                            peer_room = str(peer_active["room_id"]).strip()
                    if peer_room == clean_room_id:
                        retained_companions.append(tok)
                    else:
                        dropped_companions.append(tok)
                else:
                    dropped_companions.append(tok)
            if dropped_companions:
                logger.info(
                    "retain_character_in_room_for_active_slot pruned off-room companions: "
                    "char=%s slot_id=%d aborted_room=%s retained_room=%s dropped=%s kept=%s",
                    character_id,
                    slot_id,
                    old_room_id,
                    clean_room_id,
                    dropped_companions,
                    retained_companions,
                )

            restored_activity = str(active_slot["activity"] or "")
            restored_detail = str(active_slot["detail_note"] or "")
            restore_source = "keep_slot_activity"

            rev_row = await _conn_fetchone(
                conn,
                """
                SELECT before_json
                FROM schedule_revisions
                WHERE character_id = ?
                  AND local_date = ?
                  AND hour = ?
                  AND start_minute = ?
                  AND trigger_type = 'user_interaction'
                ORDER BY id DESC
                LIMIT 1
                """,
                (character_id, today_str, slot_hour, slot_sm),
            )
            before_obj = _parse_json_dict(rev_row["before_json"]) if rev_row is not None else {}
            matched_before: dict[str, Any] | None = None
            if (
                str(before_obj.get("room_id") or "").strip() == clean_room_id
                and str(before_obj.get("activity") or "").strip()
            ):
                matched_before = before_obj
            elif isinstance(before_obj.get("segments"), list):
                slot_end = slot_sm + slot_dm
                for seg in before_obj["segments"]:
                    if not isinstance(seg, dict):
                        continue
                    seg_sm = int(seg.get("start_minute") or 0)
                    seg_dm = int(seg.get("duration_minutes") or 60)
                    if (
                        seg_sm < slot_end
                        and slot_sm < (seg_sm + seg_dm)
                        and str(seg.get("room_id") or "").strip() == clean_room_id
                        and str(seg.get("activity") or "").strip()
                    ):
                        matched_before = seg
                        break

            if matched_before is not None:
                restored_activity = str(matched_before["activity"]).strip()
                if "detail_note" in matched_before and matched_before["detail_note"] is not None:
                    restored_detail = str(matched_before["detail_note"])
                restore_source = "revision_before"
            else:
                state_row = await _conn_fetchone(
                    conn,
                    "SELECT activity_text FROM character_states WHERE character_id = ?",
                    (character_id,),
                )
                state_activity = (
                    str(state_row["activity_text"]).strip()
                    if state_row is not None and state_row["activity_text"]
                    else ""
                )
                if state_activity:
                    restored_activity = state_activity
                    restore_source = "character_states"

            await conn.execute(
                """
                UPDATE schedule_slots
                SET room_id = ?, activity = ?, detail_note = ?, companion_with_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    clean_room_id,
                    restored_activity,
                    restored_detail,
                    json.dumps(retained_companions, ensure_ascii=False),
                    now_iso,
                    slot_id,
                ),
            )

            updated_slot_dict = {
                "id": slot_id,
                "hour": slot_hour,
                "start_minute": slot_sm,
                "duration_minutes": slot_dm,
                "room_id": clean_room_id,
                "activity": restored_activity,
                "detail_note": restored_detail,
                "companion_with": retained_companions,
            }

        assert updated_slot_dict is not None
        logger.info(
            "Retained character in room for active slot: char=%s date=%s hour=%d range=%02d..%02d "
            "slot_id=%d room=%s->%s activity=%r restore_source=%s",
            character_id,
            today_str,
            updated_slot_dict["hour"],
            updated_slot_dict["start_minute"],
            updated_slot_dict["start_minute"] + updated_slot_dict["duration_minutes"],
            updated_slot_dict["id"],
            old_room_id,
            clean_room_id,
            restored_activity,
            restore_source,
        )
        changed_slots = [self._build_changed_slot_item(updated_slot_dict, valid_rooms)]
        summary = _build_schedule_update_summary(changed_slots)
        await self._broadcast(
            "schedule.updated",
            {
                "character_id": character_id,
                "character_name": char_name,
                "date": today_str,
                "local_date": today_str,
                "hour": updated_slot_dict["hour"],
                "slot_id": updated_slot_dict["id"],
                "source": "in_person_chat_retained",
                "trigger_type": "in_person_chat_retained",
                "reason": "in_person_chat_retained",
                "summary": summary,
                "changed_slots": changed_slots,
            },
        )
        await self.detach_departed_companion_from_peers(
            departed_char_id=character_id,
            local_date=today_str,
            hour=updated_slot_dict["hour"],
            start_minute=updated_slot_dict["start_minute"],
            duration_minutes=updated_slot_dict["duration_minutes"],
            old_room_id=old_room_id or None,
            new_room_id=clean_room_id,
            old_companions=aborted_companions,
            new_companions=retained_companions,
            now=local_dt,
            trigger_source="in_person_chat_retained",
        )
        return True

    # ---- 2b. Peer Companion Detach Cascade (Step 1 Sync + Step 2 Async LLM Rewrite) ----

    async def detach_departed_companion_from_peers(
        self,
        *,
        departed_char_id: str,
        local_date: str,
        hour: int,
        start_minute: int = 0,
        duration_minutes: int = 60,
        old_room_id: str | None = None,
        new_room_id: str | None = None,
        old_companions: Sequence[str] | None = None,
        new_companions: Sequence[str] | None = None,
        now: datetime | None = None,
        trigger_source: str = "peer_interaction",
    ) -> list[dict[str, Any]]:
        """Cascade-detach a departed companion B from affected peers C (Step 1 sync + Step 2 async LLM).

        Step 1 (0ms synchronous):
        - Queries peer slots overlapping ``(local_date, hour, start_minute, duration_minutes)``.
        - Hard-skips ``locked_by_user == 1``, ``status in ('completed', 'skipped')``, and
          ``C.room_id == new_room_id`` (never breaks up companions who remain in the same room).
        - Matches peers satisfying (a) C.companion_with contains B, (b) B's old_companions
          contained C in old_room_id, or (c) C in old_room_id mentions B's name (>=2 chars) or
          unique alias in activity/detail_note.
        - Splits only the overlapping sub-interval via ``upsert_hour_segment`` when partially covered,
          otherwise updates in place; removes B from companion_with, deterministically cleans B text,
          writes ``schedule_revisions`` (``trigger_type='peer_interaction'``), updates active
          ``character_states.activity_text`` WITHOUT ever touching ``sleep_state``, and broadcasts
          C's ``schedule.updated``.

        Step 2 (non-blocking background task):
        - For affected slots whose original activity/detail_note actually mentioned B, launches an
          async rewrite task via ``purpose='schedule_revisor'`` with ``disable_thinking=True`` and
          optimistic concurrency checks.
        """
        clean_departed = str(departed_char_id or "").strip()
        clean_date = str(local_date or "").strip()
        if not clean_departed or not _DATE_RE.match(clean_date) or int(duration_minutes) <= 0:
            logger.debug(
                "detach_departed_companion_from_peers skipped (invalid args): char=%r date=%r hour=%r sm=%r dm=%r",
                departed_char_id,
                local_date,
                hour,
                start_minute,
                duration_minutes,
            )
            return []

        clean_old_room = str(old_room_id).strip() if old_room_id else None
        clean_new_room = str(new_room_id).strip() if new_room_id else None

        identity_index = await _load_character_identity_index(self.db)
        old_comp_norm = _normalize_companion_tokens(
            list(old_companions or []),
            identity_index,
            self_char_id=clean_departed,
        )
        new_comp_norm = _normalize_companion_tokens(
            list(new_companions or []),
            identity_index,
            self_char_id=clean_departed,
        )
        old_peer_ids = {tok for tok in old_comp_norm if tok != "user"}
        new_peer_ids = {tok for tok in new_comp_norm if tok != "user"}
        removed_peer_ids = old_peer_ids - new_peer_ids

        if clean_old_room == clean_new_room and not removed_peer_ids:
            logger.debug(
                "detach_departed_companion_from_peers skipped (same room and no removed peers): "
                "char=%s date=%s hour=%d room=%s source=%s",
                clean_departed,
                clean_date,
                int(hour),
                clean_new_room,
                trigger_source,
            )
            return []

        windows = _split_interval_into_hour_windows(
            clean_date,
            int(hour),
            int(start_minute),
            int(duration_minutes),
        )
        if not windows:
            return []

        valid_rooms = await self._load_valid_rooms()
        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        today_str = local_dt.strftime("%Y-%m-%d")
        current_hour = local_dt.hour
        current_minute = local_dt.minute

        by_id = identity_index.get("by_id") or {}
        b_info = by_id.get(clean_departed) or {}
        b_name = str(b_info.get("name") or clean_departed)
        b_match_tokens = _get_character_text_match_tokens(clean_departed, identity_index)
        detach_reason = f"同伴{b_name}临时改约离开，已自动转为独自安排"
        now_iso = utc_now_iso()

        detached_records: list[dict[str, Any]] = []
        broadcast_batches: dict[tuple[str, str], dict[str, Any]] = {}

        async with self.db.write_transaction() as conn:
            for win_date, win_hour, win_sm, win_dm in windows:
                win_end = win_sm + win_dm
                peer_rows = await _conn_fetchall(
                    conn,
                    """
                    SELECT *
                    FROM schedule_slots
                    WHERE local_date = ?
                      AND hour = ?
                      AND character_id != ?
                      AND start_minute < ?
                      AND (start_minute + duration_minutes) > ?
                    ORDER BY character_id ASC, start_minute ASC, id ASC
                    """,
                    (win_date, win_hour, clean_departed, win_end, win_sm),
                )
                for row in peer_rows:
                    c_slot_id = int(row["id"])
                    c_char_id = str(row["character_id"])
                    c_status = str(row["status"] or "planned")
                    c_locked = int(row["locked_by_user"] or 0)
                    c_room_id = str(row["room_id"]).strip() if row["room_id"] else None
                    c_sm = int(row["start_minute"] or 0)
                    c_dm = int(row["duration_minutes"] or 60)
                    c_end = c_sm + c_dm

                    if c_locked == 1:
                        logger.info(
                            "detach_departed_companion_from_peers skipped locked peer slot: "
                            "departed=%s peer=%s slot_id=%d date=%s %02d:%02d..%02d",
                            clean_departed,
                            c_char_id,
                            c_slot_id,
                            win_date,
                            win_hour,
                            c_sm,
                            c_end,
                        )
                        continue
                    if c_status in ("completed", "skipped"):
                        logger.info(
                            "detach_departed_companion_from_peers skipped terminal peer slot: "
                            "departed=%s peer=%s slot_id=%d status=%s date=%s %02d:%02d..%02d",
                            clean_departed,
                            c_char_id,
                            c_slot_id,
                            c_status,
                            win_date,
                            win_hour,
                            c_sm,
                            c_end,
                        )
                        continue
                    if clean_new_room is not None and c_room_id == clean_new_room:
                        logger.info(
                            "detach_departed_companion_from_peers skipped same-room peer (guard): "
                            "departed=%s peer=%s slot_id=%d room=%s date=%s %02d:%02d..%02d",
                            clean_departed,
                            c_char_id,
                            c_slot_id,
                            c_room_id,
                            win_date,
                            win_hour,
                            c_sm,
                            c_end,
                        )
                        continue

                    c_raw_comps = _parse_json_list(row["companion_with_json"])
                    c_activity = str(row["activity"] or "")
                    c_detail = str(row["detail_note"] or "")

                    match_a = _companion_tokens_contain_character(
                        c_raw_comps, clean_departed, identity_index
                    )
                    match_b = bool(
                        clean_old_room
                        and c_room_id == clean_old_room
                        and c_char_id in old_peer_ids
                    )
                    orig_mentions_b = _text_mentions_any_token(
                        c_activity, b_match_tokens
                    ) or _text_mentions_any_token(c_detail, b_match_tokens)
                    match_c = bool(
                        clean_old_room
                        and c_room_id == clean_old_room
                        and orig_mentions_b
                    )

                    if not (match_a or match_b or match_c):
                        logger.debug(
                            "detach_departed_companion_from_peers skipped unrelated peer slot: "
                            "departed=%s peer=%s slot_id=%d room=%s old_room=%s",
                            clean_departed,
                            c_char_id,
                            c_slot_id,
                            c_room_id,
                            clean_old_room,
                        )
                        continue

                    cleaned_companions, removed_from_comp = _remove_character_from_companions(
                        c_raw_comps,
                        clean_departed,
                        identity_index,
                        self_char_id=c_char_id,
                    )
                    if not removed_from_comp and not orig_mentions_b:
                        logger.debug(
                            "detach_departed_companion_from_peers no-op (peer slot has neither companion link nor text mention): "
                            "departed=%s peer=%s slot_id=%d match=(%s,%s,%s)",
                            clean_departed,
                            c_char_id,
                            c_slot_id,
                            match_a,
                            match_b,
                            match_c,
                        )
                        continue

                    room_meta = valid_rooms.get(c_room_id or "") or {}
                    c_room_name = str(room_meta.get("room_name") or "")
                    c_place_name = str(room_meta.get("place_name") or "")
                    if orig_mentions_b:
                        step1_activity, step1_detail = _strip_departed_companion_text(
                            c_activity,
                            c_detail,
                            b_match_tokens,
                            room_name=c_room_name,
                        )
                    else:
                        step1_activity = c_activity
                        step1_detail = c_detail

                    ov_sm = max(c_sm, win_sm)
                    ov_end = min(c_end, win_end)
                    # Snap to 15-min grid safely inside [c_sm, c_end]
                    ov_sm = max(c_sm, floor_quarter_minute(ov_sm))
                    ov_end = min(c_end, ((ov_end + 14) // 15) * 15)
                    ov_dm = ov_end - ov_sm
                    if ov_dm <= 0:
                        continue

                    new_status = "in_progress" if c_status == "in_progress" else "modified"
                    is_full_cover = (ov_sm == c_sm and ov_dm == c_dm)
                    before_snapshot = {
                        "start_minute": c_sm,
                        "duration_minutes": c_dm,
                        "room_id": c_room_id,
                        "activity": c_activity,
                        "detail_note": c_detail,
                        "companion_with": [str(x) for x in c_raw_comps],
                        "status": c_status,
                        "source": str(row["source"] or "daily_gen"),
                    }

                    written_targets: list[dict[str, Any]] = []
                    if is_full_cover:
                        await conn.execute(
                            """
                            UPDATE schedule_slots
                            SET activity = ?, detail_note = ?, companion_with_json = ?,
                                status = ?, source = 'peer_interaction', updated_at = ?
                            WHERE id = ?
                            """,
                            (
                                step1_activity,
                                step1_detail,
                                json.dumps(cleaned_companions, ensure_ascii=False),
                                new_status,
                                now_iso,
                                c_slot_id,
                            ),
                        )
                        written_targets.append(
                            {
                                "id": c_slot_id,
                                "hour": win_hour,
                                "start_minute": c_sm,
                                "duration_minutes": c_dm,
                                "room_id": c_room_id,
                                "activity": step1_activity,
                                "detail_note": step1_detail,
                                "companion_with": cleaned_companions,
                                "status": new_status,
                                "source": "peer_interaction",
                                "updated_at": now_iso,
                            }
                        )
                    else:
                        upsert_res = await self.upsert_hour_segment(
                            conn,
                            c_char_id,
                            win_date,
                            win_hour,
                            ov_sm,
                            ov_dm,
                            {
                                "room_id": c_room_id,
                                "activity": step1_activity,
                                "detail_note": step1_detail,
                                "companion_with": cleaned_companions,
                                "status": new_status,
                                "execution_receipt": row["execution_receipt"],
                                "source": "peer_interaction",
                                "locked_by_user": 0,
                            },
                            respect_locked=True,
                            now_iso=now_iso,
                        )
                        if not upsert_res.get("written"):
                            logger.info(
                                "detach_departed_companion_from_peers partial upsert skipped: "
                                "departed=%s peer=%s date=%s %02d:%02d..%02d reason=%s",
                                clean_departed,
                                c_char_id,
                                win_date,
                                win_hour,
                                ov_sm,
                                ov_end,
                                upsert_res.get("skipped_reason"),
                            )
                            continue
                        for wseg in upsert_res.get("written_segments") or []:
                            written_targets.append(
                                {
                                    "id": int(wseg["id"]),
                                    "hour": win_hour,
                                    "start_minute": int(wseg["start_minute"]),
                                    "duration_minutes": int(wseg["duration_minutes"]),
                                    "room_id": wseg["room_id"],
                                    "activity": str(wseg["activity"]),
                                    "detail_note": str(wseg["detail_note"] or ""),
                                    "companion_with": list(cleaned_companions),
                                    "status": str(wseg["status"]),
                                    "source": "peer_interaction",
                                    "updated_at": str(wseg["updated_at"] or now_iso),
                                }
                            )

                    c_char_info = by_id.get(c_char_id) or {}
                    c_char_name = str(c_char_info.get("name") or c_char_id)

                    for wt in written_targets:
                        wt_id = int(wt["id"])
                        wt_sm = int(wt["start_minute"])
                        wt_dm = int(wt["duration_minutes"])
                        wt_updated_at = str(wt["updated_at"])
                        after_snapshot = {
                            "start_minute": wt_sm,
                            "duration_minutes": wt_dm,
                            "room_id": wt["room_id"],
                            "activity": wt["activity"],
                            "detail_note": wt["detail_note"],
                            "companion_with": list(cleaned_companions),
                            "status": wt["status"],
                            "source": "peer_interaction",
                        }
                        await conn.execute(
                            """
                            INSERT INTO schedule_revisions (
                              character_id, local_date, hour, start_minute, duration_minutes,
                              before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'peer_interaction', NULL, NULL, ?)
                            """,
                            (
                                c_char_id,
                                win_date,
                                win_hour,
                                wt_sm,
                                wt_dm,
                                json.dumps(before_snapshot, ensure_ascii=False),
                                json.dumps(after_snapshot, ensure_ascii=False),
                                detach_reason,
                                now_iso,
                            ),
                        )

                        # If active right now, sync ONLY character_states.activity_text (NEVER touch sleep_state!)
                        is_active_now = (
                            win_date == today_str
                            and win_hour == current_hour
                            and wt_sm <= current_minute < (wt_sm + wt_dm)
                        )
                        if is_active_now:
                            await conn.execute(
                                """
                                UPDATE character_states
                                SET activity_text = ?, updated_at = ?
                                WHERE character_id = ?
                                """,
                                (wt["activity"], now_iso, c_char_id),
                            )

                        rec = {
                            "slot_id": wt_id,
                            "character_id": c_char_id,
                            "character_name": c_char_name,
                            "local_date": win_date,
                            "hour": win_hour,
                            "start_minute": wt_sm,
                            "duration_minutes": wt_dm,
                            "room_id": wt["room_id"],
                            "room_name": c_room_name,
                            "place_name": c_place_name,
                            "orig_activity": c_activity,
                            "orig_detail_note": c_detail,
                            "activity": wt["activity"],
                            "detail_note": wt["detail_note"],
                            "companion_with": list(cleaned_companions),
                            "status": wt["status"],
                            "step1_updated_at": wt_updated_at,
                            "orig_mentions_b": orig_mentions_b,
                            "is_full_cover": is_full_cover,
                            "active_synced": is_active_now,
                            "departed_char_id": clean_departed,
                            "departed_char_name": b_name,
                            "match_flags": (match_a, match_b, match_c),
                        }
                        detached_records.append(rec)

                        batch_key = (c_char_id, win_date)
                        batch = broadcast_batches.setdefault(
                            batch_key,
                            {
                                "character_id": c_char_id,
                                "character_name": c_char_name,
                                "local_date": win_date,
                                "changed_slots": [],
                            },
                        )
                        changed_item = self._build_changed_slot_item(
                            {
                                "id": wt_id,
                                "hour": win_hour,
                                "start_minute": wt_sm,
                                "duration_minutes": wt_dm,
                                "room_id": wt["room_id"],
                                "room_name": c_room_name,
                                "place_name": c_place_name,
                                "activity": wt["activity"],
                                "detail_note": wt["detail_note"],
                            },
                            valid_rooms,
                        )
                        changed_item["companion_with"] = list(cleaned_companions)
                        batch["changed_slots"].append(changed_item)

                        logger.info(
                            "detach_departed_companion_from_peers Step1 detached: "
                            "departed=%s(%s) peer=%s(%s) slot_id=%d date=%s %02d:%02d..%02d "
                            "full_cover=%s active_synced=%s mentions_b=%s trigger=%s act=%r->%r",
                            clean_departed,
                            b_name,
                            c_char_id,
                            c_char_name,
                            wt_id,
                            win_date,
                            win_hour,
                            wt_sm,
                            wt_sm + wt_dm,
                            is_full_cover,
                            is_active_now,
                            orig_mentions_b,
                            trigger_source,
                            _truncate_clean(c_activity, 30),
                            _truncate_clean(wt["activity"], 30),
                        )

        # Broadcast Step 1 schedule.updated for each affected peer
        for batch in broadcast_batches.values():
            changed_slots = batch["changed_slots"]
            if not changed_slots:
                continue
            first_item = changed_slots[0]
            summary = _build_schedule_update_summary(changed_slots)
            await self._broadcast(
                "schedule.updated",
                {
                    "character_id": batch["character_id"],
                    "character_name": batch["character_name"],
                    "date": batch["local_date"],
                    "local_date": batch["local_date"],
                    "hour": first_item["hour"],
                    "slot_id": first_item["slot_id"],
                    "source": "peer_interaction",
                    "trigger_type": "peer_interaction",
                    "reason": detach_reason,
                    "summary": summary,
                    "changed_slots": changed_slots,
                },
            )

        # Step 2 (non-blocking async LLM polish) ONLY for slots whose original text mentioned B
        for rec in detached_records:
            if not rec["orig_mentions_b"]:
                continue
            if self.llm_client is None:
                logger.warning(
                    "peer_schedule_rewrite skipped (llm_client is not configured); keeping Step 1 text: "
                    "peer=%s slot_id=%d departed=%s",
                    rec["character_id"],
                    rec["slot_id"],
                    clean_departed,
                )
                continue
            task = asyncio.create_task(
                self._rewrite_detached_peer_slot_async(
                    slot_id=int(rec["slot_id"]),
                    peer_char_id=str(rec["character_id"]),
                    peer_char_name=str(rec["character_name"]),
                    local_date=str(rec["local_date"]),
                    hour=int(rec["hour"]),
                    start_minute=int(rec["start_minute"]),
                    duration_minutes=int(rec["duration_minutes"]),
                    expected_room_id=rec["room_id"],
                    room_name=str(rec["room_name"]),
                    place_name=str(rec["place_name"]),
                    orig_activity=str(rec["orig_activity"]),
                    orig_detail_note=str(rec["orig_detail_note"]),
                    step1_activity=str(rec["activity"]),
                    step1_detail_note=str(rec["detail_note"]),
                    step1_updated_at=str(rec["step1_updated_at"]),
                    remaining_companions=list(rec["companion_with"]),
                    departed_char_id=clean_departed,
                    departed_char_name=b_name,
                    forbidden_tokens=list(b_match_tokens),
                    detach_reason=detach_reason,
                    valid_rooms=valid_rooms,
                    identity_index=identity_index,
                    now=now,
                ),
                name=f"peer-detach-rewrite-{rec['character_id']}-{rec['slot_id']}",
            )
            self._peer_rewrite_tasks.add(task)
            task.add_done_callback(self._peer_rewrite_tasks.discard)

        return detached_records

    async def _rewrite_detached_peer_slot_async(
        self,
        *,
        slot_id: int,
        peer_char_id: str,
        peer_char_name: str,
        local_date: str,
        hour: int,
        start_minute: int,
        duration_minutes: int,
        expected_room_id: str | None,
        room_name: str,
        place_name: str,
        orig_activity: str,
        orig_detail_note: str,
        step1_activity: str,
        step1_detail_note: str,
        step1_updated_at: str,
        remaining_companions: list[str],
        departed_char_id: str,
        departed_char_name: str,
        forbidden_tokens: list[str],
        detach_reason: str,
        valid_rooms: dict[str, dict[str, Any]],
        identity_index: dict[str, Any],
        now: datetime | None = None,
    ) -> bool:
        """Step 2 background task: polish a detached peer's single slot with a fast utility LLM call.

        Protected by timeout, forbidden-token validation, and optimistic concurrency checks on
        ``locked_by_user``, ``status``, ``room_id``, and ``updated_at``. Never modifies ``sleep_state``.
        """
        if self.llm_client is None:
            logger.warning(
                "peer_schedule_rewrite skipped (llm_client is None): peer=%s slot_id=%d",
                peer_char_id,
                slot_id,
            )
            return False

        try:
            short_bio = ""
            try:
                crow = await self.db.fetchone(
                    "SELECT short_bio FROM characters WHERE id = ?",
                    (peer_char_id,),
                )
                if crow is not None and crow["short_bio"]:
                    short_bio = str(crow["short_bio"]).strip()
            except Exception as exc:  # noqa: BLE001
                logger.debug("peer_schedule_rewrite short_bio lookup failed for %s: %s", peer_char_id, exc)

            by_id = identity_index.get("by_id") or {}
            remaining_labels: list[str] = []
            for comp in remaining_companions:
                if comp == "user":
                    remaining_labels.append("用户")
                elif comp in by_id and by_id[comp].get("name"):
                    remaining_labels.append(str(by_id[comp]["name"]))
                else:
                    remaining_labels.append(str(comp))

            time_label = format_slot_time_label(hour, start_minute, duration_minutes)
            loc_label = (
                f"{place_name}·{room_name}"
                if (place_name and room_name)
                else (room_name or place_name or str(expected_room_id or "当前房间"))
            )
            forbidden_desc = "、".join(forbidden_tokens) if forbidden_tokens else departed_char_name
            companion_hint = (
                f"剩余同行者：{'、'.join(remaining_labels)}"
                if remaining_labels
                else "剩余同行者：无（转为独自安排）"
            )

            system_prompt = (
                "你是小镇日程文案润色助手。同伴临时改约离开后，请仅把目标角色这一条时段自然改写为留在原房间的安排。\n"
                "严格只输出一个 JSON 对象，格式如下：\n"
                '{"activity": "简短自然的活动描述(<=24字)", "detail_note": "可选简短细节(<=40字，无补充留空字符串)"}\n'
                "规则：\n"
                "1. 不得更换房间或时间段。\n"
                "2. activity 与 detail_note 中严禁再出现已离开同伴的名字或任何别名。\n"
                "3. 贴合角色特点与当前地点，保持自然日常；若原安排偏安静/休息/睡眠，保持相近节奏。\n"
                "4. 若原 detail_note 与离开的同伴强绑定且无需补充，detail_note 输出空字符串 \"\"。"
            )
            user_prompt = (
                f"目标角色：{peer_char_name}（id={peer_char_id}）"
                + (f"，简介：{short_bio}" if short_bio else "")
                + "\n"
                f"时段：{local_date} {time_label}\n"
                f"所在房间：{loc_label}\n"
                f"已离开的同伴：{departed_char_name}（严禁再提及：{forbidden_desc}）\n"
                f"{companion_hint}\n"
                f"原活动：{orig_activity}\n"
                f"原细节：{orig_detail_note or '（无）'}\n"
                f"初步清洗参考：{step1_activity}"
                + (f"（细节：{step1_detail_note}）" if step1_detail_note else "")
            )
            manifest = {
                "purpose": "schedule_revisor",
                "sub_purpose": "peer_detach_rewrite",
                "character_id": peer_char_id,
                "departed_char_id": departed_char_id,
                "slot_id": slot_id,
                "local_date": local_date,
                "hour": hour,
                "start_minute": start_minute,
                "duration_minutes": duration_minutes,
                "slots": [
                    {"slot_key": "peer_rewrite_system", "rendered_text": system_prompt},
                    {"slot_key": "peer_rewrite_input", "rendered_text": user_prompt},
                ],
            }

            complete_fn = self.llm_client.complete
            call_kwargs: dict[str, Any] = {
                "purpose": "schedule_revisor",
                "system_prompt": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
                "manifest": manifest,
                "character_id": peer_char_id,
            }
            try:
                sig = inspect.signature(complete_fn)
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if has_var_kw or "disable_thinking" in sig.parameters:
                    call_kwargs["disable_thinking"] = True
            except (TypeError, ValueError):
                call_kwargs["disable_thinking"] = True

            timeout_s = max(0.05, float(self.peer_rewrite_timeout_seconds))
            llm_res = await asyncio.wait_for(complete_fn(**call_kwargs), timeout=timeout_s)
            trace_id = getattr(llm_res, "trace_id", None)
            raw_content = str(getattr(llm_res, "content", "") or "")
            if _is_moderation_refusal(raw_content):
                logger.warning(
                    "peer_schedule_rewrite rejected moderation refusal; keeping Step 1 text: "
                    "peer=%s slot_id=%d trace_id=%s",
                    peer_char_id,
                    slot_id,
                    trace_id,
                )
                return False

            parsed = _extract_json_object(raw_content)
            rewritten_activity = _truncate_clean(str(parsed.get("activity") or "").strip(), 60)
            rewritten_detail = _truncate_clean(str(parsed.get("detail_note") or "").strip(), 120)

            if not rewritten_activity:
                logger.warning(
                    "peer_schedule_rewrite returned empty activity; keeping Step 1 text: "
                    "peer=%s slot_id=%d trace_id=%s",
                    peer_char_id,
                    slot_id,
                    trace_id,
                )
                return False

            check_tokens = list(forbidden_tokens)
            if departed_char_name and len(departed_char_name) >= 2 and departed_char_name not in check_tokens:
                check_tokens.append(departed_char_name)
            if _text_mentions_any_token(rewritten_activity, check_tokens) or _text_mentions_any_token(
                rewritten_detail, check_tokens
            ):
                logger.warning(
                    "peer_schedule_rewrite output still mentions departed companion %r; keeping Step 1 text: "
                    "peer=%s slot_id=%d trace_id=%s act=%r detail=%r",
                    departed_char_name,
                    peer_char_id,
                    slot_id,
                    trace_id,
                    _truncate_clean(rewritten_activity, 40),
                    _truncate_clean(rewritten_detail, 40),
                )
                return False

            # Optimistic concurrency validation + write-back
            tz = await self._get_timezone()
            commit_dt = _resolve_local_dt(tz, now)
            commit_date = commit_dt.strftime("%Y-%m-%d")
            commit_hour = commit_dt.hour
            commit_minute = commit_dt.minute
            step2_now_iso = utc_now_iso()
            written = False
            final_slot_payload: dict[str, Any] | None = None

            async with self.db.write_transaction() as conn:
                cur_row = await _conn_fetchone(
                    conn,
                    "SELECT * FROM schedule_slots WHERE id = ?",
                    (slot_id,),
                )
                if cur_row is None:
                    logger.info(
                        "peer_schedule_rewrite discarded (slot disappeared): peer=%s slot_id=%d trace_id=%s",
                        peer_char_id,
                        slot_id,
                        trace_id,
                    )
                    return False

                cur_locked = int(cur_row["locked_by_user"] or 0)
                cur_status = str(cur_row["status"] or "")
                cur_room = str(cur_row["room_id"]).strip() if cur_row["room_id"] else None
                cur_updated_at = str(cur_row["updated_at"] or "")

                if cur_locked != 0:
                    logger.info(
                        "peer_schedule_rewrite discarded (slot locked_by_user=1): peer=%s slot_id=%d trace_id=%s",
                        peer_char_id,
                        slot_id,
                        trace_id,
                    )
                    return False
                if cur_status in ("completed", "skipped"):
                    logger.info(
                        "peer_schedule_rewrite discarded (terminal status=%s): peer=%s slot_id=%d trace_id=%s",
                        cur_status,
                        peer_char_id,
                        slot_id,
                        trace_id,
                    )
                    return False
                if cur_room != expected_room_id:
                    logger.info(
                        "peer_schedule_rewrite discarded (room changed %s->%s): peer=%s slot_id=%d trace_id=%s",
                        expected_room_id,
                        cur_room,
                        peer_char_id,
                        slot_id,
                        trace_id,
                    )
                    return False
                if cur_updated_at != step1_updated_at:
                    logger.info(
                        "peer_schedule_rewrite discarded (optimistic lock mismatch updated_at %s != %s): "
                        "peer=%s slot_id=%d trace_id=%s",
                        cur_updated_at,
                        step1_updated_at,
                        peer_char_id,
                        slot_id,
                        trace_id,
                    )
                    return False

                upd_cur = await conn.execute(
                    """
                    UPDATE schedule_slots
                    SET activity = ?, detail_note = ?, updated_at = ?
                    WHERE id = ? AND updated_at = ?
                    """,
                    (rewritten_activity, rewritten_detail, step2_now_iso, slot_id, step1_updated_at),
                )
                if int(upd_cur.rowcount or 0) != 1:
                    logger.info(
                        "peer_schedule_rewrite discarded (concurrent rowcount=%s): peer=%s slot_id=%d trace_id=%s",
                        upd_cur.rowcount,
                        peer_char_id,
                        slot_id,
                        trace_id,
                    )
                    return False

                cur_sm = int(cur_row["start_minute"] or 0)
                cur_dm = int(cur_row["duration_minutes"] or 60)
                cur_hour = int(cur_row["hour"])
                cur_date = str(cur_row["local_date"])
                is_active_now = (
                    cur_date == commit_date
                    and cur_hour == commit_hour
                    and cur_sm <= commit_minute < (cur_sm + cur_dm)
                )
                if is_active_now:
                    # Strictly update activity_text only — NEVER touch sleep_state!
                    await conn.execute(
                        """
                        UPDATE character_states
                        SET activity_text = ?, updated_at = ?
                        WHERE character_id = ?
                        """,
                        (rewritten_activity, step2_now_iso, peer_char_id),
                    )
                written = True
                final_slot_payload = {
                    "id": slot_id,
                    "hour": cur_hour,
                    "start_minute": cur_sm,
                    "duration_minutes": cur_dm,
                    "room_id": cur_room,
                    "room_name": room_name,
                    "place_name": place_name,
                    "activity": rewritten_activity,
                    "detail_note": rewritten_detail,
                    "companion_with": _parse_json_list(cur_row["companion_with_json"]),
                }

            if written and final_slot_payload is not None:
                changed_item = self._build_changed_slot_item(final_slot_payload, valid_rooms)
                changed_item["companion_with"] = [str(x) for x in final_slot_payload["companion_with"]]
                summary = _build_schedule_update_summary([changed_item])
                await self._broadcast(
                    "schedule.updated",
                    {
                        "character_id": peer_char_id,
                        "character_name": peer_char_name,
                        "date": local_date,
                        "local_date": local_date,
                        "hour": final_slot_payload["hour"],
                        "slot_id": slot_id,
                        "source": "peer_interaction",
                        "trigger_type": "peer_interaction",
                        "reason": detach_reason,
                        "summary": summary,
                        "changed_slots": [changed_item],
                        "trace_id": trace_id,
                    },
                )
                logger.info(
                    "peer_schedule_rewrite Step2 applied: peer=%s slot_id=%d trace_id=%s act=%r->%r",
                    peer_char_id,
                    slot_id,
                    trace_id,
                    _truncate_clean(step1_activity, 30),
                    _truncate_clean(rewritten_activity, 30),
                )
                return True
            return False
        except asyncio.CancelledError:
            logger.debug(
                "peer_schedule_rewrite cancelled: peer=%s slot_id=%d",
                peer_char_id,
                slot_id,
            )
            return False
        except asyncio.TimeoutError:
            logger.warning(
                "peer_schedule_rewrite timed out after %.1fs; keeping Step 1 text: peer=%s slot_id=%d departed=%s",
                float(self.peer_rewrite_timeout_seconds),
                peer_char_id,
                slot_id,
                departed_char_id,
            )
            return False
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "peer_schedule_rewrite failed; keeping Step 1 text: peer=%s slot_id=%d departed=%s err=%s",
                peer_char_id,
                slot_id,
                departed_char_id,
                exc,
            )
            return False

    # ---- 3. Query, Manual Split/Merge, Slot Patch & Revision Audit ----

    async def _fetch_enriched_hour_slots(
        self,
        character_id: str,
        local_date: str,
        hour: int,
    ) -> list[dict[str, Any]]:
        rows = await self.db.fetchall(
            """
            SELECT s.*, r.name AS room_name, r.place_id AS place_id, p.name AS place_name
            FROM schedule_slots s
            LEFT JOIN rooms r ON r.id = s.room_id
            LEFT JOIN town_places p ON p.id = r.place_id
            WHERE s.character_id = ? AND s.local_date = ? AND s.hour = ?
            ORDER BY s.start_minute ASC, s.id ASC
            """,
            (character_id, local_date, int(hour)),
        )
        return [serialize_slot_row(r) for r in rows]

    async def split_hour(
        self,
        character_id: str,
        local_date: str,
        hour: int,
        mode: str = "split_at",
        split_at_minute: int | None = None,
        second_room_id: str | None = None,
        second_activity: str | None = None,
        *,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Manually split an hour into 15-minute sub-segments ('split_at' or 'quarters'), sync state, and broadcast."""
        if not _DATE_RE.match(local_date):
            raise AppError("ERR_INVALID_DATE", f"非法日期格式: {local_date}（需 YYYY-MM-DD）", status_code=400)
        try:
            date.fromisoformat(local_date)
        except ValueError as exc:
            raise AppError("ERR_INVALID_DATE", f"无效日期: {local_date}", status_code=400) from exc

        h = int(hour)
        if not (0 <= h <= 23):
            raise AppError("ERR_INVALID_HOUR", f"非法小时: {h}（需 0..23）", status_code=400)

        norm_mode = (mode or "split_at").strip().lower()
        if norm_mode not in ("split_at", "quarters"):
            raise AppError(
                "ERR_INVALID_SPLIT_MODE",
                f"非法拆分模式: {mode}（仅支持 split_at 或 quarters）",
                status_code=400,
            )

        target_split_min: int | None = None
        if norm_mode == "split_at":
            if split_at_minute is None or isinstance(split_at_minute, bool):
                raise AppError("ERR_INVALID_SPLIT_MINUTE", "split_at 模式必须提供 split_at_minute（15/30/45）", status_code=400)
            try:
                target_split_min = int(split_at_minute)
            except (TypeError, ValueError) as exc:
                raise AppError("ERR_INVALID_SPLIT_MINUTE", "split_at_minute 必须为 15、30 或 45", status_code=400) from exc
            if target_split_min not in (15, 30, 45):
                raise AppError("ERR_INVALID_SPLIT_MINUTE", "split_at_minute 必须为 15、30 或 45", status_code=400)

        char_row = await self._get_character(character_id)
        char_name = str(char_row["name"])
        valid_rooms = await self._load_valid_rooms()

        cleaned_second_room: str | None = None
        if second_room_id is not None and str(second_room_id).strip():
            cand_room = str(second_room_id).strip()
            if cand_room not in valid_rooms:
                raise AppError(
                    "ERR_INVALID_ROOM",
                    f"房间 '{cand_room}' 不存在或未启用",
                    status_code=400,
                    detail={"room_id": cand_room},
                )
            cleaned_second_room = cand_room

        cleaned_second_activity: str | None = None
        if second_activity is not None and str(second_activity).strip():
            cleaned_second_activity = str(second_activity).strip()

        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        today_str = local_dt.strftime("%Y-%m-%d")
        now_iso = utc_now_iso()

        sync_diff: dict[str, Any] | None = None
        moved_event: dict[str, Any] | None = None
        direct_commit_arrived_at: float | None = None
        woke_up_triggered = False
        walk_enabled = self._is_walk_enabled()
        mutated = False

        async with self.db.write_transaction() as conn:
            existing_rows = await _conn_fetchall(
                conn,
                """
                SELECT * FROM schedule_slots
                WHERE character_id = ? AND local_date = ? AND hour = ?
                ORDER BY start_minute ASC, id ASC
                """,
                (character_id, local_date, h),
            )
            if not existing_rows:
                raise AppError(
                    "ERR_SLOT_NOT_FOUND",
                    f"{local_date} {h:02d}:00 暂无日程槽位可拆分",
                    status_code=404,
                )

            existing_segs = [
                {
                    "id": int(r["id"]),
                    "character_id": str(r["character_id"]),
                    "local_date": str(r["local_date"]),
                    "hour": int(r["hour"]),
                    "start_minute": int(r["start_minute"] or 0),
                    "duration_minutes": int(r["duration_minutes"] or 60),
                    "room_id": r["room_id"],
                    "activity": str(r["activity"]),
                    "detail_note": str(r["detail_note"] or ""),
                    "companion_with_json": str(r["companion_with_json"] or "[]"),
                    "status": str(r["status"] or "planned"),
                    "execution_receipt": r["execution_receipt"],
                    "source": str(r["source"] or "daily_gen"),
                    "locked_by_user": int(r["locked_by_user"] or 0),
                    "updated_at": str(r["updated_at"] or now_iso),
                }
                for r in existing_rows
            ]

            before_snaps = [self._segment_snapshot(s) for s in existing_segs]
            new_segments: list[dict[str, Any]] = []
            rev_start = 0
            rev_dur = 60
            rev_reason = "手动细化时段"

            if norm_mode == "quarters":
                rev_start = 0
                rev_dur = 60
                rev_reason = "手动将整点细分为 4×15 分钟时段"
                used_old_ids: set[int] = set()
                for q_start in VALID_START_MINUTES:
                    owner = next(
                        (
                            s
                            for s in existing_segs
                            if s["start_minute"] <= q_start < (s["start_minute"] + s["duration_minutes"])
                        ),
                        existing_segs[-1],
                    )
                    seg_id = (
                        int(owner["id"])
                        if (int(owner["start_minute"]) == q_start and int(owner["id"]) not in used_old_ids)
                        else None
                    )
                    if seg_id is not None:
                        used_old_ids.add(seg_id)
                    new_segments.append(
                        {
                            **owner,
                            "id": seg_id,
                            "start_minute": q_start,
                            "duration_minutes": 15,
                            "updated_at": now_iso,
                        }
                    )
                mutated = len(existing_segs) != 4
            else:
                assert target_split_min is not None
                rev_reason = f"手动在 {h:02d}:{target_split_min:02d} 拆分子时段"
                split_done = False
                for seg in existing_segs:
                    s_start = int(seg["start_minute"])
                    s_end = s_start + int(seg["duration_minutes"])
                    if s_start < target_split_min < s_end:
                        # Split this segment into [s_start, target_split_min) and [target_split_min, s_end)
                        first_seg = {
                            **seg,
                            "start_minute": s_start,
                            "duration_minutes": target_split_min - s_start,
                            "updated_at": now_iso,
                        }
                        has_override = cleaned_second_room is not None or cleaned_second_activity is not None
                        second_seg = {
                            **seg,
                            "id": None,
                            "start_minute": target_split_min,
                            "duration_minutes": s_end - target_split_min,
                            "room_id": cleaned_second_room if cleaned_second_room is not None else seg["room_id"],
                            "activity": cleaned_second_activity if cleaned_second_activity is not None else seg["activity"],
                            "source": "manual" if has_override else seg["source"],
                            "status": "modified" if has_override else seg["status"],
                            "execution_receipt": None if has_override else seg["execution_receipt"],
                            "updated_at": now_iso,
                        }
                        new_segments.append(first_seg)
                        new_segments.append(second_seg)
                        rev_start = target_split_min
                        rev_dur = s_end - target_split_min
                        split_done = True
                        mutated = True
                    elif s_start == target_split_min and (
                        cleaned_second_room is not None or cleaned_second_activity is not None
                    ):
                        # Already split at target_split_min, apply second_* overrides to the segment starting there
                        new_segments.append(
                            {
                                **seg,
                                "room_id": cleaned_second_room if cleaned_second_room is not None else seg["room_id"],
                                "activity": cleaned_second_activity if cleaned_second_activity is not None else seg["activity"],
                                "source": "manual",
                                "status": "modified",
                                "execution_receipt": None,
                                "updated_at": now_iso,
                            }
                        )
                        rev_start = target_split_min
                        rev_dur = int(seg["duration_minutes"])
                        split_done = True
                        mutated = True
                    else:
                        new_segments.append(seg)

                if not split_done:
                    logger.info(
                        "split_hour no-op (already split at %02d:%02d): char=%s date=%s",
                        h,
                        target_split_min,
                        character_id,
                        local_date,
                    )

            if mutated:
                await self._persist_hour_segments(conn, character_id, local_date, h, new_segments)
                after_snaps = [self._segment_snapshot(s) for s in new_segments]
                primary_before = before_snaps[0] if before_snaps else {}
                primary_after = next(
                    (s for s in after_snaps if int(s["start_minute"]) == rev_start),
                    after_snaps[0] if after_snaps else {},
                )
                before_obj = {**primary_before, "segments": before_snaps}
                after_obj = {**primary_after, "segments": after_snaps}
                await conn.execute(
                    """
                    INSERT INTO schedule_revisions (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'manual', NULL, NULL, ?)
                    """,
                    (
                        character_id,
                        local_date,
                        h,
                        rev_start,
                        rev_dur,
                        json.dumps(before_obj, ensure_ascii=False),
                        json.dumps(after_obj, ensure_ascii=False),
                        rev_reason,
                        now_iso,
                    ),
                )

                if local_date == today_str and h == local_dt.hour:
                    tx_char = await _conn_fetchone(
                        conn,
                        "SELECT enabled FROM characters WHERE id = ?",
                        (character_id,),
                    )
                    if tx_char is not None and not bool(tx_char["enabled"]):
                        logger.info(
                            "split_hour skipped live state sync for disabled character: "
                            "character_id=%s date=%s hour=%d",
                            character_id,
                            local_date,
                            h,
                        )
                    else:
                        active_slot = await get_active_slot_for_time(
                            conn, character_id, local_date, local_dt.hour, local_dt.minute
                        )
                        if active_slot is not None:
                            sync_diff = await sync_character_state_from_slot(
                                conn,
                                character_id,
                                active_slot,
                                now_iso=now_iso,
                                defer_room_move=walk_enabled,
                            )
                            moved_event = self._build_moved_event(
                                character_id=character_id,
                                character_name=char_name,
                                diff=sync_diff,
                                valid_rooms=valid_rooms,
                                activity_text=str(active_slot["activity"] or ""),
                                reason=rev_reason,
                            )
                            if sync_diff["woke_up"]:
                                woke_up_triggered = True

        if sync_diff is not None and not sync_diff.get("deferred_walk") and sync_diff.get("room_changed"):
            direct_commit_arrived_at = time.time()

        result_slots = await self._fetch_enriched_hour_slots(character_id, local_date, h)
        if mutated:
            changed_slots = [self._build_changed_slot_item(s, valid_rooms) for s in result_slots]
            summary = _build_schedule_update_summary(changed_slots)
            await self._broadcast(
                "schedule.updated",
                {
                    "character_id": character_id,
                    "character_name": char_name,
                    "date": local_date,
                    "local_date": local_date,
                    "hour": h,
                    "source": "manual",
                    "trigger_type": "manual",
                    "action": "split_hour",
                    "summary": summary,
                    "changed_slots": changed_slots,
                },
            )
            if sync_diff is not None:
                await self._dispatch_sync_move_or_walk(
                    character_id,
                    sync_diff,
                    source="manual",
                    moved_event=moved_event,
                    arrived_at=direct_commit_arrived_at,
                )
            if woke_up_triggered:
                await self._emit_character_woke_up(
                    character_id=character_id,
                    character_name=char_name,
                    sync_diff=sync_diff,
                    source="split_hour",
                )

        return result_slots

    async def merge_hour(
        self,
        character_id: str,
        local_date: str,
        hour: int,
        keep_slot_id: int | None = None,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Merge all sub-segments of an hour back into one full-hour [0, 60) slot, sync state, and broadcast."""
        if not _DATE_RE.match(local_date):
            raise AppError("ERR_INVALID_DATE", f"非法日期格式: {local_date}（需 YYYY-MM-DD）", status_code=400)
        try:
            date.fromisoformat(local_date)
        except ValueError as exc:
            raise AppError("ERR_INVALID_DATE", f"无效日期: {local_date}", status_code=400) from exc

        h = int(hour)
        if not (0 <= h <= 23):
            raise AppError("ERR_INVALID_HOUR", f"非法小时: {h}（需 0..23）", status_code=400)

        char_row = await self._get_character(character_id)
        char_name = str(char_row["name"])
        valid_rooms = await self._load_valid_rooms()
        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        today_str = local_dt.strftime("%Y-%m-%d")
        now_iso = utc_now_iso()

        sync_diff: dict[str, Any] | None = None
        moved_event: dict[str, Any] | None = None
        direct_commit_arrived_at: float | None = None
        woke_up_triggered = False
        walk_enabled = self._is_walk_enabled()
        chosen_id = 0
        mutated = False

        async with self.db.write_transaction() as conn:
            existing_rows = await _conn_fetchall(
                conn,
                """
                SELECT * FROM schedule_slots
                WHERE character_id = ? AND local_date = ? AND hour = ?
                ORDER BY start_minute ASC, id ASC
                """,
                (character_id, local_date, h),
            )
            if not existing_rows:
                raise AppError(
                    "ERR_SLOT_NOT_FOUND",
                    f"{local_date} {h:02d}:00 暂无日程槽位可合并",
                    status_code=404,
                )

            existing_segs = [dict(r) for r in existing_rows]
            chosen: dict[str, Any] | None = None
            if keep_slot_id is not None:
                chosen = next((s for s in existing_segs if int(s["id"]) == int(keep_slot_id)), None)
                if chosen is None:
                    raise AppError(
                        "ERR_SLOT_NOT_FOUND",
                        f"槽位 {keep_slot_id} 不属于 {local_date} {h:02d}:00",
                        status_code=400,
                        detail={"keep_slot_id": keep_slot_id, "local_date": local_date, "hour": h},
                    )
            elif local_date == today_str and h == local_dt.hour:
                chosen = next(
                    (
                        s
                        for s in existing_segs
                        if int(s["start_minute"] or 0)
                        <= local_dt.minute
                        < (int(s["start_minute"] or 0) + int(s["duration_minutes"] or 60))
                    ),
                    existing_segs[0],
                )
            else:
                chosen = existing_segs[0]

            chosen_id = int(chosen["id"])
            already_full = (
                len(existing_segs) == 1
                and int(chosen["start_minute"] or 0) == 0
                and int(chosen["duration_minutes"] or 60) == 60
            )
            if not already_full:
                mutated = True
                before_snaps = [self._segment_snapshot(s) for s in existing_segs]
                merged_seg = {
                    "id": chosen_id,
                    "character_id": character_id,
                    "local_date": local_date,
                    "hour": h,
                    "start_minute": 0,
                    "duration_minutes": 60,
                    "room_id": chosen["room_id"],
                    "activity": str(chosen["activity"]),
                    "detail_note": str(chosen["detail_note"] or ""),
                    "companion_with_json": str(chosen["companion_with_json"] or "[]"),
                    "status": str(chosen["status"] or "planned"),
                    "execution_receipt": chosen["execution_receipt"],
                    "source": str(chosen["source"] or "manual"),
                    "locked_by_user": int(chosen["locked_by_user"] or 0),
                    "updated_at": now_iso,
                }
                await self._persist_hour_segments(conn, character_id, local_date, h, [merged_seg])

                before_obj = {**before_snaps[0], "segments": before_snaps}
                after_obj = self._segment_snapshot(merged_seg)
                await conn.execute(
                    """
                    INSERT INTO schedule_revisions (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
                    )
                    VALUES (?, ?, ?, 0, 60, ?, ?, ?, 'manual', NULL, NULL, ?)
                    """,
                    (
                        character_id,
                        local_date,
                        h,
                        json.dumps(before_obj, ensure_ascii=False),
                        json.dumps(after_obj, ensure_ascii=False),
                        "手动合并为整点时段",
                        now_iso,
                    ),
                )

                if local_date == today_str and h == local_dt.hour:
                    tx_char = await _conn_fetchone(
                        conn,
                        "SELECT enabled FROM characters WHERE id = ?",
                        (character_id,),
                    )
                    if tx_char is not None and not bool(tx_char["enabled"]):
                        logger.info(
                            "merge_hour skipped live state sync for disabled character: "
                            "character_id=%s date=%s hour=%d",
                            character_id,
                            local_date,
                            h,
                        )
                    else:
                        sync_diff = await sync_character_state_from_slot(
                            conn,
                            character_id,
                            merged_seg,
                            now_iso=now_iso,
                            defer_room_move=walk_enabled,
                        )
                        moved_event = self._build_moved_event(
                            character_id=character_id,
                            character_name=char_name,
                            diff=sync_diff,
                            valid_rooms=valid_rooms,
                            activity_text=str(merged_seg["activity"] or ""),
                            reason="手动合并为整点时段",
                        )
                        if sync_diff["woke_up"]:
                            woke_up_triggered = True
            else:
                logger.info(
                    "merge_hour no-op (already full hour): char=%s date=%s hour=%d",
                    character_id,
                    local_date,
                    h,
                )

        if sync_diff is not None and not sync_diff.get("deferred_walk") and sync_diff.get("room_changed"):
            direct_commit_arrived_at = time.time()

        merged_row = await self.db.fetchone(
            """
            SELECT s.*, r.name AS room_name, r.place_id AS place_id, p.name AS place_name
            FROM schedule_slots s
            LEFT JOIN rooms r ON r.id = s.room_id
            LEFT JOIN town_places p ON p.id = r.place_id
            WHERE s.id = ?
            """,
            (chosen_id,),
        )
        assert merged_row is not None
        merged_dict = serialize_slot_row(merged_row)

        if mutated:
            changed_slots = [self._build_changed_slot_item(merged_dict, valid_rooms)]
            summary = _build_schedule_update_summary(changed_slots)
            await self._broadcast(
                "schedule.updated",
                {
                    "character_id": character_id,
                    "character_name": char_name,
                    "date": local_date,
                    "local_date": local_date,
                    "hour": h,
                    "slot_id": chosen_id,
                    "source": "manual",
                    "trigger_type": "manual",
                    "action": "merge_hour",
                    "summary": summary,
                    "changed_slots": changed_slots,
                },
            )
            if sync_diff is not None:
                await self._dispatch_sync_move_or_walk(
                    character_id,
                    sync_diff,
                    source="manual",
                    moved_event=moved_event,
                    arrived_at=direct_commit_arrived_at,
                )
            if woke_up_triggered:
                await self._emit_character_woke_up(
                    character_id=character_id,
                    character_name=char_name,
                    sync_diff=sync_diff,
                    source="merge_hour",
                )

        return merged_dict

    async def get_schedule(
        self,
        character_id: str,
        local_date: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Return a character's 24h schedule (with 15-min sub-slots) enriched with room/place/weather/outfit/revisions."""
        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        target_date = local_date or local_dt.strftime("%Y-%m-%d")
        if not _DATE_RE.match(target_date):
            raise AppError("ERR_INVALID_DATE", f"非法日期格式: {target_date}（需 YYYY-MM-DD）", status_code=400)

        char_row = await self._get_character(character_id)

        rows = await self.db.fetchall(
            """
            SELECT s.*, r.name AS room_name, r.place_id AS place_id, p.name AS place_name
            FROM schedule_slots s
            LEFT JOIN rooms r ON r.id = s.room_id
            LEFT JOIN town_places p ON p.id = r.place_id
            WHERE s.character_id = ? AND s.local_date = ?
            ORDER BY s.hour ASC, s.start_minute ASC, s.id ASC
            """,
            (character_id, target_date),
        )

        rev_rows = await self.db.fetchall(
            """
            SELECT hour, start_minute, duration_minutes, trigger_type, reason, created_at
            FROM schedule_revisions
            WHERE character_id = ? AND local_date = ?
            ORDER BY created_at ASC, id ASC
            """,
            (character_id, target_date),
        )
        revs_by_hour: dict[int, list[dict[str, Any]]] = {}
        for rv in rev_rows:
            h = int(rv["hour"])
            revs_by_hour.setdefault(h, []).append(
                {
                    "start_minute": int(rv["start_minute"] or 0),
                    "duration_minutes": int(rv["duration_minutes"] or 60),
                    "trigger_type": str(rv["trigger_type"]),
                    "reason": str(rv["reason"]),
                    "created_at": str(rv["created_at"]),
                }
            )

        town_weather = await wardrobe_store.get_town_weather(self.db, local_date=target_date)

        current_outfit = await wardrobe_store.get_current_outfit(
            self.db,
            character_id,
            local_date=target_date,
        )
        outfit_map = await self.db.get_config("daily_outfit_by_char_date", {})
        fallback_outfit = (
            str(outfit_map.get(f"{character_id}:{target_date}", "") or "")
            if isinstance(outfit_map, dict)
            else ""
        )
        outfit_matches_date = bool(
            isinstance(current_outfit, dict)
            and str(current_outfit.get("local_date") or target_date) == target_date
        )
        effective_current_outfit = current_outfit if outfit_matches_date else None
        daily_outfit = (
            wardrobe_store.format_outfit_one_line(effective_current_outfit, max_chars=_OUTFIT_MAX_CHARS)
            if effective_current_outfit is not None
            else ""
        ) or fallback_outfit

        slots: list[dict[str, Any]] = []
        for row in rows:
            h = int(row["hour"])
            sm = int(row["start_minute"] or 0)
            dm = int(row["duration_minutes"] or 60)
            end_min = sm + dm
            overlapping_revs = [
                rv
                for rv in revs_by_hour.get(h, [])
                if rv["start_minute"] < end_min and sm < (rv["start_minute"] + rv["duration_minutes"])
            ]
            last_rev = overlapping_revs[-1] if overlapping_revs else None
            has_interaction = (
                any(rv["trigger_type"] in ("user_interaction", "peer_interaction") for rv in overlapping_revs)
                or row["source"] in ("user_interaction", "peer_interaction")
            )
            slots.append(
                serialize_slot_row(
                    row,
                    has_interaction_revision=has_interaction,
                    last_revision_reason=last_rev["reason"] if last_rev else None,
                )
            )

        return {
            "character_id": character_id,
            "character_name": str(char_row["name"]),
            "local_date": target_date,
            "current_hour": local_dt.hour,
            "current_minute": local_dt.minute,
            "town_weather": town_weather,
            "daily_outfit": daily_outfit,
            "current_outfit": effective_current_outfit,
            "slots": slots,
        }

    async def patch_slot(
        self,
        slot_id: int,
        patch_data: dict[str, Any],
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Manually update a schedule slot (or sub-slot), record audit, sync state if currently active, and broadcast."""
        existing = await self.db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (slot_id,))
        if existing is None:
            raise AppError(
                "ERR_SLOT_NOT_FOUND",
                f"日程槽位 {slot_id} 不存在",
                status_code=404,
                detail={"slot_id": slot_id},
            )

        valid_rooms = await self._load_valid_rooms()
        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        today_str = local_dt.strftime("%Y-%m-%d")
        current_hour = local_dt.hour
        current_minute = local_dt.minute

        character_id = str(existing["character_id"])
        char_row = await self._get_character(character_id)
        char_name = str(char_row["name"])
        slot_hour = int(existing["hour"])
        slot_sm = int(existing["start_minute"] or 0)
        slot_dm = int(existing["duration_minutes"] or 60)

        new_room_id = existing["room_id"]
        if "room_id" in patch_data and patch_data["room_id"] is not None:
            cand_room = str(patch_data["room_id"]).strip()
            if cand_room not in valid_rooms:
                raise AppError(
                    "ERR_INVALID_ROOM",
                    f"房间 '{cand_room}' 不存在或未启用",
                    status_code=400,
                    detail={"room_id": cand_room},
                )
            new_room_id = cand_room

        new_activity = str(existing["activity"])
        if "activity" in patch_data and patch_data["activity"] is not None:
            cand_act = str(patch_data["activity"]).strip()
            if not cand_act:
                raise AppError("ERR_INVALID_ACTIVITY", "日程活动描述不能为空", status_code=400)
            new_activity = cand_act

        existing_detail = str(existing["detail_note"] or "")
        room_or_activity_changed = (
            new_room_id != existing["room_id"]
            or new_activity != existing["activity"]
        )
        if "detail_note" in patch_data and patch_data["detail_note"] is not None:
            new_detail = str(patch_data["detail_note"])
        elif room_or_activity_changed:
            new_detail = ""
            if existing_detail.strip():
                logger.info(
                    "patch_slot cleared stale detail_note on room/activity change: "
                    "slot_id=%d character_id=%s date=%s hour=%d room=%s->%s activity=%r->%r old_detail=%r",
                    slot_id,
                    character_id,
                    existing["local_date"],
                    slot_hour,
                    existing["room_id"],
                    new_room_id,
                    existing["activity"],
                    new_activity,
                    _truncate_clean(existing_detail, 40),
                )
        else:
            new_detail = existing_detail

        identity_index = await _load_character_identity_index(self.db)
        old_room_id = str(existing["room_id"]).strip() if existing["room_id"] else None
        raw_old_companions = _parse_json_list(existing["companion_with_json"])
        old_companions_norm = _normalize_companion_tokens(
            raw_old_companions,
            identity_index,
            self_char_id=character_id,
        )

        new_companions = [str(x) for x in raw_old_companions]
        new_companions_norm = list(old_companions_norm)
        if "companion_with" in patch_data and patch_data["companion_with"] is not None:
            if not isinstance(patch_data["companion_with"], list):
                raise AppError("ERR_INVALID_COMPANION", "companion_with 必须为数组", status_code=400)
            new_companions = _normalize_companion_tokens(
                patch_data["companion_with"],
                identity_index,
                self_char_id=character_id,
            )
            new_companions_norm = list(new_companions)

        new_locked = int(existing["locked_by_user"])
        if "locked_by_user" in patch_data and patch_data["locked_by_user"] is not None:
            new_locked = 1 if bool(patch_data["locked_by_user"]) else 0

        new_status = str(existing["status"])
        if "status" in patch_data and patch_data["status"] is not None:
            cand_status = str(patch_data["status"]).strip()
            if cand_status not in _VALID_SLOT_STATUSES:
                raise AppError("ERR_INVALID_STATUS", f"非法槽位状态: {cand_status}", status_code=400)
            new_status = cand_status

        new_receipt = existing["execution_receipt"]
        if "execution_receipt" in patch_data:
            raw_rcpt = patch_data["execution_receipt"]
            new_receipt = str(raw_rcpt).strip() if isinstance(raw_rcpt, str) and raw_rcpt.strip() else None

        content_changed = (
            new_room_id != existing["room_id"]
            or new_activity != existing["activity"]
            or new_detail != (existing["detail_note"] or "")
            or new_companions != _parse_json_list(existing["companion_with_json"])
        )
        new_source = "manual" if content_changed else str(existing["source"])
        reason = str(patch_data.get("reason") or "用户手动调整日程").strip()

        before_obj = {
            "start_minute": slot_sm,
            "duration_minutes": slot_dm,
            "room_id": existing["room_id"],
            "activity": existing["activity"],
            "detail_note": existing["detail_note"],
            "companion_with": _parse_json_list(existing["companion_with_json"]),
            "status": existing["status"],
            "execution_receipt": existing["execution_receipt"],
            "locked_by_user": bool(existing["locked_by_user"]),
            "source": existing["source"],
        }
        after_obj = {
            "start_minute": slot_sm,
            "duration_minutes": slot_dm,
            "room_id": new_room_id,
            "activity": new_activity,
            "detail_note": new_detail,
            "companion_with": new_companions,
            "status": new_status,
            "execution_receipt": new_receipt,
            "locked_by_user": bool(new_locked),
            "source": new_source,
        }

        now_iso = utc_now_iso()
        sync_diff: dict[str, Any] | None = None
        moved_event: dict[str, Any] | None = None
        direct_commit_arrived_at: float | None = None
        woke_up_triggered = False
        walk_enabled = self._is_walk_enabled()

        async with self.db.write_transaction() as conn:
            await conn.execute(
                """
                UPDATE schedule_slots
                SET room_id = ?, activity = ?, detail_note = ?, companion_with_json = ?,
                    status = ?, execution_receipt = ?, source = ?, locked_by_user = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    new_room_id,
                    new_activity,
                    new_detail,
                    json.dumps(new_companions, ensure_ascii=False),
                    new_status,
                    new_receipt,
                    new_source,
                    new_locked,
                    now_iso,
                    slot_id,
                ),
            )

            await conn.execute(
                """
                INSERT INTO schedule_revisions (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'manual', NULL, NULL, ?)
                """,
                (
                    character_id,
                    existing["local_date"],
                    slot_hour,
                    slot_sm,
                    slot_dm,
                    json.dumps(before_obj, ensure_ascii=False),
                    json.dumps(after_obj, ensure_ascii=False),
                    reason,
                    now_iso,
                ),
            )

            # Sync character_states if editing today's currently active (hour, minute) segment
            if (
                str(existing["local_date"]) == today_str
                and slot_hour == current_hour
                and slot_sm <= current_minute < (slot_sm + slot_dm)
            ):
                tx_char = await _conn_fetchone(
                    conn,
                    "SELECT enabled FROM characters WHERE id = ?",
                    (character_id,),
                )
                if tx_char is not None and not bool(tx_char["enabled"]):
                    logger.info(
                        "patch_slot skipped live state sync for disabled character: "
                        "character_id=%s slot_id=%d date=%s hour=%d",
                        character_id,
                        slot_id,
                        existing["local_date"],
                        slot_hour,
                    )
                else:
                    sync_diff = await sync_character_state_from_slot(
                        conn,
                        character_id,
                        {
                            "hour": slot_hour,
                            "room_id": new_room_id,
                            "activity": new_activity,
                            "detail_note": new_detail,
                            "status": new_status,
                            "execution_receipt": new_receipt,
                        },
                        now_iso=now_iso,
                        defer_room_move=walk_enabled,
                    )
                    moved_event = self._build_moved_event(
                        character_id=character_id,
                        character_name=char_name,
                        diff=sync_diff,
                        valid_rooms=valid_rooms,
                        activity_text=new_activity,
                        reason=reason,
                    )
                    if sync_diff["woke_up"]:
                        woke_up_triggered = True

        if sync_diff is not None and not sync_diff.get("deferred_walk") and sync_diff.get("room_changed"):
            direct_commit_arrived_at = time.time()

        updated_row = await self.db.fetchone(
            """
            SELECT s.*, r.name AS room_name, r.place_id AS place_id, p.name AS place_name
            FROM schedule_slots s
            LEFT JOIN rooms r ON r.id = s.room_id
            LEFT JOIN town_places p ON p.id = r.place_id
            WHERE s.id = ?
            """,
            (slot_id,),
        )
        assert updated_row is not None
        updated_slot = serialize_slot_row(updated_row)

        changed_slots = [self._build_changed_slot_item(updated_slot, valid_rooms)]
        summary = _build_schedule_update_summary(changed_slots)
        await self._broadcast(
            "schedule.updated",
            {
                "character_id": character_id,
                "character_name": char_name,
                "date": str(existing["local_date"]),
                "local_date": str(existing["local_date"]),
                "hour": slot_hour,
                "slot_id": slot_id,
                "source": "manual",
                "trigger_type": "manual",
                "summary": summary,
                "changed_slots": changed_slots,
            },
        )
        if sync_diff is not None:
            await self._dispatch_sync_move_or_walk(
                character_id,
                sync_diff,
                source="manual",
                moved_event=moved_event,
                arrived_at=direct_commit_arrived_at,
            )
        if woke_up_triggered:
            await self._emit_character_woke_up(
                character_id=character_id,
                character_name=char_name,
                sync_diff=sync_diff,
                source="patch_slot",
            )

        clean_new_room = str(new_room_id).strip() if new_room_id else None
        removed_peers = {tok for tok in old_companions_norm if tok != "user"} - {
            tok for tok in new_companions_norm if tok != "user"
        }
        if old_room_id != clean_new_room or removed_peers:
            await self.detach_departed_companion_from_peers(
                departed_char_id=character_id,
                local_date=str(existing["local_date"]),
                hour=slot_hour,
                start_minute=slot_sm,
                duration_minutes=slot_dm,
                old_room_id=old_room_id,
                new_room_id=clean_new_room,
                old_companions=old_companions_norm,
                new_companions=new_companions_norm,
                now=local_dt,
                trigger_source="manual",
            )

        return updated_slot

    async def list_revisions(
        self,
        character_id: str | None = None,
        local_date: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List schedule revision audit history with optional character and date filters."""
        capped = max(1, min(int(limit), 200))
        clauses: list[str] = []
        params: list[Any] = []
        if character_id:
            clauses.append("character_id = ?")
            params.append(character_id)
        if local_date:
            if not _DATE_RE.match(local_date):
                raise AppError("ERR_INVALID_DATE", f"非法日期格式: {local_date}（需 YYYY-MM-DD）", status_code=400)
            clauses.append("local_date = ?")
            params.append(local_date)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(capped)
        rows = await self.db.fetchall(
            f"""
            SELECT * FROM schedule_revisions
            {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            params,
        )
        items: list[dict[str, Any]] = []
        for r in rows:
            h = int(r["hour"])
            sm = int(r["start_minute"] or 0)
            dm = int(r["duration_minutes"] or 60)
            items.append(
                {
                    "id": int(r["id"]),
                    "character_id": str(r["character_id"]),
                    "local_date": str(r["local_date"]),
                    "hour": h,
                    "start_minute": sm,
                    "duration_minutes": dm,
                    "end_minute": sm + dm,
                    "time_label": format_slot_time_label(h, sm, dm),
                    "before": _parse_json_dict(r["before_json"]),
                    "after": _parse_json_dict(r["after_json"]),
                    "reason": str(r["reason"]),
                    "trigger_type": str(r["trigger_type"]),
                    "trigger_message_id": r["trigger_message_id"],
                    "trace_id": r["trace_id"],
                    "created_at": str(r["created_at"]),
                }
            )
        return items

    # ---- 4. Prompt Schedule Context: Continuous Folding & On-Demand Self-Timeline ----

    async def build_prompt_schedule_context(
        self,
        character_id: str,
        user_text: str,
        *,
        prev_fingerprint: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Build single-newline dynamic-block-safe schedule context for <live_state> & <current_state>.

        - Preserves all 15-minute sub-slots without hour-key collision.
        - Continuous same-state chat folds next-3-hour table into a 1-line anchor when fingerprint
          is unchanged and user is neither asking to revise schedule nor asking for past timeline.
        - On-demand self-timeline is strictly '' (0 tokens) unless user asks about earlier today.
        """
        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        today_str = local_dt.strftime("%Y-%m-%d")
        current_hour = local_dt.hour
        current_minute = local_dt.minute

        valid_rooms = await self._load_valid_rooms()
        place_room_names = _build_place_room_match_names(valid_rooms)
        world_meta = await load_active_world_meta(self.db)
        world_name = str(world_meta.get("name") or "潮汐小镇")

        rows = await self.db.fetchall(
            """
            SELECT s.*, r.name AS room_name, p.name AS place_name
            FROM schedule_slots s
            LEFT JOIN rooms r ON r.id = s.room_id
            LEFT JOIN town_places p ON p.id = r.place_id
            WHERE s.character_id = ? AND s.local_date = ?
            ORDER BY s.hour ASC, s.start_minute ASC, s.id ASC
            """,
            (character_id, today_str),
        )
        all_slots: list[dict[str, Any]] = [dict(r) for r in rows]

        def _slot_timing(slot: dict[str, Any]) -> tuple[int, int, int]:
            return (
                int(slot["hour"]),
                int(slot.get("start_minute") or 0),
                int(slot.get("duration_minutes") or 60),
            )

        state_row = await self.db.fetchone(
            "SELECT room_id, activity_text, activity_basis FROM character_states WHERE character_id = ?",
            (character_id,),
        )

        # Resolve exact active sub-slot covering (current_hour, current_minute)
        same_hour_slots = [s for s in all_slots if int(s["hour"]) == current_hour]
        cur_slot: dict[str, Any] | None = None
        for s in same_hour_slots:
            _h, sm, dm = _slot_timing(s)
            if sm <= current_minute < (sm + dm):
                cur_slot = s
                break
        if cur_slot is None and same_hour_slots:
            cur_slot = same_hour_slots[-1]

        cur_room_id = ""
        if state_row is not None and state_row["room_id"]:
            cur_room_id = str(state_row["room_id"])
        elif cur_slot is not None and cur_slot.get("room_id"):
            cur_room_id = str(cur_slot["room_id"])

        # Upcoming sub-slots: remaining sub-slots in current hour + all slots in next 3 hours
        cur_end_min = (
            int(cur_slot.get("start_minute") or 0) + int(cur_slot.get("duration_minutes") or 60)
            if cur_slot is not None
            else current_minute
        )
        max_future_hour = min(23, current_hour + 3)
        next3_slots: list[dict[str, Any]] = []
        for s in all_slots:
            h, sm, _dm = _slot_timing(s)
            if h == current_hour:
                if cur_slot is not None and s is not cur_slot and sm >= cur_end_min:
                    next3_slots.append(s)
                elif cur_slot is None and sm > current_minute:
                    next3_slots.append(s)
            elif current_hour < h <= max_future_hour:
                next3_slots.append(s)

        fp_payload = [
            (
                int(s["hour"]),
                int(s.get("start_minute") or 0),
                int(s.get("duration_minutes") or 60),
                str(s["room_id"] or ""),
                str(s["activity"] or ""),
                str(s.get("detail_note") or ""),
                str(s.get("companion_with_json") or ""),
                str(s["status"] or ""),
                str(s["execution_receipt"] or ""),
            )
            for s in ([cur_slot] if cur_slot is not None else []) + next3_slots
        ]
        next3_hash = hashlib.sha256(
            json.dumps(fp_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:12]
        cur_sm = int(cur_slot.get("start_minute") or 0) if cur_slot is not None else 0
        cur_dm = int(cur_slot.get("duration_minutes") or 60) if cur_slot is not None else 60
        fingerprint = f"{today_str}:{current_hour}:{cur_sm}:{cur_dm}:{cur_room_id}:{next3_hash}"

        wants_revision = needs_schedule_revision(user_text, place_room_names)
        wants_timeline = should_include_self_timeline(user_text)
        folded = bool(
            prev_fingerprint is not None
            and prev_fingerprint == fingerprint
            and not wants_revision
            and not wants_timeline
        )

        identity_index = await _load_character_identity_index(self.db)
        user_persona_cfg = await self.db.get_config("user_persona", {})
        raw_user_name = (
            str(user_persona_cfg.get("name") or "").strip()
            if isinstance(user_persona_cfg, dict)
            else ""
        )
        user_display_name = raw_user_name if (raw_user_name and raw_user_name != "你") else "用户"

        def _resolve_companion_names(raw_comp: Any) -> list[str]:
            names: list[str] = []
            seen: set[str] = set()
            by_id = identity_index.get("by_id") or {}
            token_to_id = identity_index.get("token_to_id") or {}
            for item in _parse_json_list(raw_comp):
                tok = str(item or "").strip()
                if not tok:
                    continue
                low = tok.lower()
                if low == "user":
                    resolved_name = user_display_name
                else:
                    cid = tok if tok in by_id else token_to_id.get(low)
                    if cid is not None:
                        if cid == character_id:
                            continue
                        resolved_name = str(by_id[cid].get("name") or "").strip()
                        if not resolved_name:
                            continue
                    elif low.startswith("char_"):
                        logger.debug(
                            "Skipped unresolved internal companion id %r in prompt schedule context for char=%s",
                            tok,
                            character_id,
                        )
                        continue
                    else:
                        resolved_name = tok
                if resolved_name and resolved_name not in seen:
                    seen.add(resolved_name)
                    names.append(resolved_name)
            return names

        def _format_slot_extras(slot: dict[str, Any]) -> str:
            extras: list[str] = []
            act_compact = re.sub(r"\s+", "", str(slot.get("activity") or ""))
            clean_note = _truncate_clean(str(slot.get("detail_note") or ""), 40)
            note_compact = re.sub(r"\s+", "", clean_note)
            if clean_note and note_compact and note_compact not in act_compact:
                extras.append(clean_note)
            comp_names = _resolve_companion_names(slot.get("companion_with_json"))
            if comp_names:
                extras.append(f"同行：{'、'.join(comp_names)}")
            return f"（{'；'.join(extras)}）" if extras else ""

        # Render live_schedule_text (strictly single-newline, zero blank lines for dynamic-block safety)
        def _loc_label(slot: dict[str, Any]) -> str:
            pname = str(slot.get("place_name") or "").strip()
            rname = str(slot.get("room_name") or "").strip()
            if pname and rname:
                return f"{pname}·{rname}"
            return rname or pname or str(slot.get("room_id") or world_name)

        def _time_label(slot: dict[str, Any]) -> str:
            h, sm, dm = _slot_timing(slot)
            return format_slot_time_label(h, sm, dm)

        if cur_slot is not None:
            cur_tag = _format_slot_status_tag(str(cur_slot["status"]), cur_slot.get("execution_receipt"))
            cur_extra = _format_slot_extras(cur_slot)
            cur_anchor = (
                f"当前安排({_time_label(cur_slot)})：{_loc_label(cur_slot)} · {cur_slot['activity']}{cur_extra} {cur_tag}"
            )
        elif state_row is not None and state_row["activity_text"]:
            basis_tag = "[已确认]" if state_row["activity_basis"] == "confirmed" else "[计划中/未确认执行]"
            cur_anchor = f"当前安排({current_hour:02d}:00)：{state_row['activity_text']} {basis_tag}"
        else:
            cur_anchor = f"当前安排({current_hour:02d}:00)：暂无明确日程安排"

        if folded:
            live_schedule_text = cur_anchor
        else:
            lines = [cur_anchor]
            if next3_slots:
                lines.append("未来3小时日程：")
                for idx, s in enumerate(next3_slots):
                    tag = _format_slot_status_tag(str(s["status"]), s.get("execution_receipt"))
                    extra = _format_slot_extras(s) if idx == 0 else ""
                    lines.append(f"- {_time_label(s)} {_loc_label(s)} · {s['activity']}{extra} {tag}")
            live_schedule_text = "\n".join(lines)

        # Render on_demand_timeline_text (0 tokens when not asked!)
        on_demand_timeline_text = ""
        if wants_timeline:
            past_slots = [
                s
                for s in all_slots
                if int(s["hour"]) < current_hour
                or (
                    int(s["hour"]) == current_hour
                    and (int(s.get("start_minute") or 0) + int(s.get("duration_minutes") or 60)) <= current_minute
                )
            ]
            # Also gather today's backstage records visible to this character (with real speaker names)
            day_start_local = datetime(local_dt.year, local_dt.month, local_dt.day, tzinfo=tz)
            day_start_iso = day_start_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            day_end_iso = (day_start_local + timedelta(days=1)).astimezone(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"
            )
            backstage_rows = await self.db.fetchall(
                """
                SELECT tm.sender_id, tm.content, tm.visible_char_ids_json, tm.created_at,
                       c.name AS sender_name, r.name AS room_name
                FROM timeline_messages tm
                LEFT JOIN characters c ON c.id = tm.sender_id
                LEFT JOIN rooms r ON r.id = tm.room_id
                WHERE tm.channel = 'backstage'
                  AND tm.recalled_at IS NULL
                  AND tm.created_at >= ?
                  AND tm.created_at < ?
                  AND EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)
                ORDER BY tm.seq ASC
                LIMIT 20
                """,
                (day_start_iso, day_end_iso, character_id),
            )
            by_id_map = identity_index.get("by_id") or {}
            backstage_notes: list[str] = []
            for br in backstage_rows:
                if character_id not in _parse_json_list(br["visible_char_ids_json"]):
                    logger.warning(
                        "On-demand timeline backstage isolation safeguard blocked row for char=%s",
                        character_id,
                    )
                    continue
                snippet = _truncate_clean(str(br["content"] or ""), 80)
                if not snippet:
                    continue
                sid = str(br["sender_id"] or "").strip()
                speaker_name = str(br["sender_name"] or "").strip()
                if not speaker_name and sid in by_id_map:
                    speaker_name = str(by_id_map[sid].get("name") or "").strip()
                if not speaker_name:
                    speaker_name = "同伴"
                bs_dt = _parse_iso_utc(br["created_at"])
                hhmm = bs_dt.astimezone(tz).strftime("%H:%M") if bs_dt is not None else ""
                room_nm = str(br["room_name"] or "").strip()
                prefix_parts = [p for p in (hhmm, room_nm) if p]
                prefix = f"{' '.join(prefix_parts)} · " if prefix_parts else ""
                backstage_notes.append(f"- [幕后发生] {prefix}{speaker_name}：{snippet}")

            if not past_slots and not backstage_notes:
                on_demand_timeline_text = (
                    "当日已过时段暂无明确记录（若用户追问请诚实说记不太清了，切勿编造）。"
                )
            else:
                tl_lines = [
                    "当日已过时段真实时间线（仅带执行回执的条目代表确实发生，标注为「未确认执行」的条目仅为原计划、严禁说成已完成）："
                ]
                for s in past_slots:
                    st = str(s["status"])
                    rcpt = (s.get("execution_receipt") or "").strip()
                    if rcpt:
                        mark = f"[{st}/已确认执行: {rcpt}]"
                    elif st == "completed":
                        mark = "[已过原计划/未确认执行]"
                    elif st == "skipped":
                        mark = f"[{st}/已跳过]"
                    else:
                        mark = f"[{st}/仅计划未确认执行]"
                    tl_lines.append(f"- {_time_label(s)} {_loc_label(s)} · {s['activity']} {mark}")
                tl_lines.extend(backstage_notes)
                on_demand_timeline_text = "\n".join(tl_lines)

        town_weather = await wardrobe_store.get_town_weather(self.db, local_date=today_str)

        current_outfit = await wardrobe_store.get_current_outfit(
            self.db,
            character_id,
            local_date=today_str,
        )
        outfit_map = await self.db.get_config("daily_outfit_by_char_date", {})
        fallback_outfit = (
            str(outfit_map.get(f"{character_id}:{today_str}", "") or "")
            if isinstance(outfit_map, dict)
            else ""
        )
        daily_outfit = (
            wardrobe_store.format_outfit_one_line(current_outfit, max_chars=_OUTFIT_MAX_CHARS)
            if isinstance(current_outfit, dict)
            else ""
        ) or fallback_outfit

        return {
            "live_schedule_text": live_schedule_text,
            "fingerprint": fingerprint,
            "folded": folded,
            "on_demand_timeline_text": on_demand_timeline_text,
            "daily_outfit": daily_outfit,
            "current_outfit": current_outfit,
            "town_weather": town_weather,
        }

    # ---- 6. Immediate <move> Tag Dispatch, Semantic Joint Move & Promised Follow-User Hook ----

    @staticmethod
    async def _invoke_map_move_user(
        map_service: Any,
        target_room_id: str,
        *,
        source: str,
        companion_char_ids: list[str],
        companion_names: list[str],
        reason: str,
        expected_from_room_id: str | None = None,
    ) -> Any:
        """Invoke ``map_service.move_user`` forwarding optional metadata and CAS kwargs when accepted."""
        move_fn = getattr(map_service, "move_user", None)
        if not callable(move_fn):
            return None
        kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(move_fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            optional_pairs: list[tuple[str, Any]] = [
                ("source", source),
                ("companion_char_ids", companion_char_ids),
                ("companion_names", companion_names),
                ("reason", reason),
            ]
            if expected_from_room_id is not None:
                optional_pairs.append(("expected_from_room_id", expected_from_room_id))
            for key, val in optional_pairs:
                if has_var_kw or key in sig.parameters:
                    kwargs[key] = val
        except (TypeError, ValueError):
            pass
        res = move_fn(target_room_id, **kwargs)
        if inspect.isawaitable(res):
            return await res
        return res

    async def _execute_joint_room_move(
        self,
        *,
        character_id: str,
        char_name: str,
        from_room_id: str,
        target_room_id: str,
        valid_rooms: dict[str, dict[str, Any]],
        local_dt: datetime,
        activity_text: str | None = None,
        detail_note: str = "",
        companions: Sequence[str] | None = None,
        reason_text: str = "与用户一同前往目标房间",
        trigger_message_id: int | None = None,
        reply_message_id: int | None = None,
        trace_id: str | None = None,
        override_current_locked: bool = True,
        carry_over_next_hour: bool = True,
        duration_minutes_override: int | None = None,
        ws_hub: Any = None,
        transit_service: Any = None,
        map_service: Any = None,
    ) -> dict[str, Any]:
        """Atomically move an awake companion character and the user together to ``target_room_id``.

        Shared by Path A (`<move room="..." together="true" />`) and Path B (`schedule_revisor`
        `move_with_user=True`). Enforces strict transactional re-verification of character sleep,
        origin room, recall status, and DB ``user_room_id``:
        - User still in ``from_room_id`` -> sync character immediately (`defer_room_move=False`,
          cancelling any stale walk), then move user via ``map_service.move_user(..., source="joint_move")``
          (or DB + ``user.moved`` fallback), and broadcast ``schedule.updated`` & ``character.moved``
          with ``source="joint_move"``;
        - User already moved to ``target_room_id`` -> skip duplicate user move and advance character
          immediately (`defer_room_move=False`), closing async races;
        - User moved to a third room -> abort cleanly with ``skipped_reason="user_moved_elsewhere"``
          and structured INFO log, never pulling the user back from their chosen room.
        """
        effective_ws_hub = ws_hub if ws_hub is not None else self.ws_hub
        effective_transit = transit_service if transit_service is not None else self.transit_service
        effective_map_service = map_service if map_service is not None else self.map_service

        def _abort(reason: str) -> dict[str, Any]:
            return {
                "moved": False,
                "joint_move": False,
                "user_moved": False,
                "user_already_at_target": False,
                "target_room_id": target_room_id,
                "from_room_id": from_room_id,
                "applied": [],
                "skipped_reason": reason,
                "transit": None,
                "moved_event": None,
                "woke_up": False,
            }

        clean_from = str(from_room_id or "").strip()
        clean_target = str(target_room_id or "").strip()
        if not clean_from or not clean_target or clean_target not in valid_rooms:
            logger.info(
                "joint_room_move aborted (invalid_room): char=%s from=%r target=%r",
                character_id,
                clean_from,
                clean_target,
            )
            return _abort("invalid_room")
        if clean_from == clean_target:
            logger.info(
                "joint_room_move skipped (already_in_target_room): char=%s room=%s",
                character_id,
                clean_target,
            )
            return _abort("already_in_target_room")

        target_room_info = valid_rooms[clean_target]
        target_room_name = target_room_info["room_name"]
        effective_activity = (
            str(activity_text).strip()
            if isinstance(activity_text, str) and activity_text.strip()
            else f"与用户一起在{target_room_name}"
        )
        effective_detail = _truncate_clean(str(detail_note or "").strip(), 120) if detail_note else ""
        effective_reason = str(reason_text or "与用户一同前往目标房间").strip()

        today_str = local_dt.strftime("%Y-%m-%d")
        current_hour = local_dt.hour
        current_minute = local_dt.minute
        current_bucket = floor_quarter_minute(current_minute)
        now_iso = utc_now_iso()

        applied: list[dict[str, Any]] = []
        peer_detach_specs: list[dict[str, Any]] = []
        sync_diff: dict[str, Any] | None = None
        moved_event: dict[str, Any] | None = None
        should_move_user = False
        user_already_at_target = False

        async with self.db.write_transaction() as conn:
            tx_char = await _conn_fetchone(
                conn,
                "SELECT id, enabled FROM characters WHERE id = ?",
                (character_id,),
            )
            if tx_char is None or int(tx_char["enabled"] or 0) != 1:
                logger.info(
                    "joint_room_move aborted in tx (character_unavailable): char=%s target=%s",
                    character_id,
                    clean_target,
                )
                return _abort("character_unavailable")

            if trigger_message_id is not None:
                trig_now = await _conn_fetchone(
                    conn,
                    "SELECT id, recalled_at FROM timeline_messages WHERE id = ?",
                    (int(trigger_message_id),),
                )
                if trig_now is not None and trig_now["recalled_at"] is not None:
                    logger.info(
                        "joint_room_move aborted in tx (trigger_message_recalled): char=%s trigger_message_id=%s",
                        character_id,
                        trigger_message_id,
                    )
                    return _abort("trigger_message_recalled")

            if reply_message_id is not None:
                rep_now = await _conn_fetchone(
                    conn,
                    "SELECT id, recalled_at FROM timeline_messages WHERE id = ?",
                    (int(reply_message_id),),
                )
                if rep_now is None or rep_now["recalled_at"] is not None:
                    abort_reason = "reply_message_deleted" if rep_now is None else "reply_message_recalled"
                    logger.info(
                        "joint_room_move aborted in tx (%s): char=%s reply_message_id=%s",
                        abort_reason,
                        character_id,
                        reply_message_id,
                    )
                    return _abort(abort_reason)

            tx_state = await _conn_fetchone(
                conn,
                "SELECT room_id, sleep_state FROM character_states WHERE character_id = ?",
                (character_id,),
            )
            tx_sleep = (
                str(tx_state["sleep_state"] or "awake").strip().lower()
                if tx_state is not None
                else "awake"
            )
            if tx_sleep == "asleep":
                logger.info(
                    "joint_room_move aborted in tx (character_asleep): char=%s from=%s target=%s",
                    character_id,
                    clean_from,
                    clean_target,
                )
                return _abort("character_asleep")

            tx_char_room = (
                str(tx_state["room_id"]).strip()
                if tx_state is not None and tx_state["room_id"]
                else ""
            )
            if tx_char_room == clean_target:
                logger.info(
                    "joint_room_move aborted in tx (already_in_target_room): char=%s room=%s",
                    character_id,
                    clean_target,
                )
                return _abort("already_in_target_room")
            if tx_char_room != clean_from:
                logger.info(
                    "joint_room_move aborted in tx (character_left_origin_room): "
                    "char=%s expected_from=%s actual_room=%s target=%s",
                    character_id,
                    clean_from,
                    tx_char_room,
                    clean_target,
                )
                return _abort("character_left_origin_room")

            tx_db_user_room = await self._read_config_str_in_conn(conn, "user_room_id")
            if tx_db_user_room == clean_from:
                should_move_user = True
            elif tx_db_user_room == clean_target:
                should_move_user = False
                user_already_at_target = True
                logger.info(
                    "joint_room_move: user already at target_room=%s; advancing char=%s directly "
                    "without re-moving user (from_room=%s)",
                    clean_target,
                    character_id,
                    clean_from,
                )
            else:
                logger.info(
                    "joint_room_move aborted in tx (user_moved_elsewhere): "
                    "char=%s from_room=%s target_room=%s current_user_room=%s",
                    character_id,
                    clean_from,
                    clean_target,
                    tx_db_user_room,
                )
                return _abort("user_moved_elsewhere")

            identity_index = await _load_character_identity_index(conn, enabled_only=True)
            raw_comp_list = list(companions or ())
            if not any(str(c or "").strip().lower() == "user" for c in raw_comp_list):
                raw_comp_list.insert(0, "user")
            norm_companions = _normalize_companion_tokens(
                raw_comp_list,
                identity_index,
                self_char_id=character_id,
            )
            if "user" not in [c.lower() for c in norm_companions]:
                norm_companions.insert(0, "user")

            cur_existing = await _conn_fetchall(
                conn,
                """
                SELECT id, start_minute, duration_minutes, room_id, locked_by_user
                FROM schedule_slots
                WHERE character_id = ? AND local_date = ? AND hour = ?
                ORDER BY start_minute ASC, id ASC
                """,
                (character_id, today_str, current_hour),
            )
            future_locked_starts = [
                int(r["start_minute"] or 0)
                for r in cur_existing
                if int(r["locked_by_user"] or 0) == 1
                and int(r["start_minute"] or 0) > current_bucket
            ]
            if (
                isinstance(duration_minutes_override, int)
                and not isinstance(duration_minutes_override, bool)
                and duration_minutes_override >= 15
            ):
                requested_end = min(60, current_bucket + duration_minutes_override)
            else:
                requested_end = 60
            write_end = requested_end
            if future_locked_starts:
                raw_boundary = min(future_locked_starts)
                aligned_boundary = floor_quarter_minute(min(59, max(0, raw_boundary)))
                if current_bucket < aligned_boundary < write_end:
                    write_end = aligned_boundary
                    logger.info(
                        "joint_room_move clipped current-hour rewrite before future user-locked sub-slot: "
                        "char=%s date=%s hour=%d range=%02d..%02d protected_from=%02d target=%s",
                        character_id,
                        today_str,
                        current_hour,
                        current_bucket,
                        write_end,
                        aligned_boundary,
                        clean_target,
                    )
            write_duration = max(15, write_end - current_bucket)

            overlapping_cur = [
                r
                for r in cur_existing
                if int(r["start_minute"] or 0) < write_end
                and current_bucket < (int(r["start_minute"] or 0) + int(r["duration_minutes"] or 60))
            ]
            if not override_current_locked and overlapping_cur and all(
                int(r["locked_by_user"] or 0) == 1 for r in overlapping_cur
            ):
                logger.info(
                    "joint_room_move aborted in tx (locked_by_user): char=%s date=%s hour=%d range=%02d..%02d",
                    character_id,
                    today_str,
                    current_hour,
                    current_bucket,
                    write_end,
                )
                return _abort("locked_by_user")

            slot_fields = {
                "room_id": clean_target,
                "activity": effective_activity,
                "detail_note": effective_detail,
                "companion_with": norm_companions,
                "status": "modified",
                "execution_receipt": None,
                "source": "user_interaction",
                "locked_by_user": 0,
            }

            async def _record_joint_segments(
                s_date: str,
                s_hour: int,
                upsert_res: dict[str, Any],
            ) -> None:
                before_segs = upsert_res["before_segments"]
                peer_detach_specs.extend(
                    _collect_overlapping_peer_detach_specs(
                        before_segs,
                        upsert_res["written_segments"],
                        local_date=s_date,
                        hour=s_hour,
                        new_room_id=clean_target,
                        new_companions=norm_companions,
                        identity_index=identity_index,
                        self_char_id=character_id,
                    )
                )
                if before_segs:
                    primary_before = before_segs[0]
                    before_obj: dict[str, Any] = {
                        "start_minute": int(primary_before.get("start_minute") or 0),
                        "duration_minutes": int(primary_before.get("duration_minutes") or 60),
                        "room_id": primary_before["room_id"],
                        "activity": primary_before["activity"],
                        "detail_note": primary_before["detail_note"],
                        "companion_with": _parse_json_list(primary_before["companion_with_json"]),
                        "status": primary_before["status"],
                        "source": primary_before["source"],
                    }
                    if len(before_segs) > 1:
                        before_obj["segments"] = [self._segment_snapshot(s) for s in before_segs]
                else:
                    before_obj = {}

                for wseg in upsert_res["written_segments"]:
                    w_sm = int(wseg["start_minute"])
                    w_dm = int(wseg["duration_minutes"])
                    after_obj = {
                        "start_minute": w_sm,
                        "duration_minutes": w_dm,
                        "room_id": clean_target,
                        "activity": effective_activity,
                        "detail_note": effective_detail,
                        "companion_with": norm_companions,
                        "status": "modified",
                        "source": "user_interaction",
                    }
                    await conn.execute(
                        """
                        INSERT INTO schedule_revisions (
                          character_id, local_date, hour, start_minute, duration_minutes,
                          before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'user_interaction', ?, ?, ?)
                        """,
                        (
                            character_id,
                            s_date,
                            s_hour,
                            w_sm,
                            w_dm,
                            json.dumps(before_obj, ensure_ascii=False),
                            json.dumps(after_obj, ensure_ascii=False),
                            effective_reason,
                            trigger_message_id,
                            trace_id,
                            now_iso,
                        ),
                    )
                    applied.append(
                        {
                            "slot_id": int(wseg["id"]),
                            "local_date": s_date,
                            "hour": s_hour,
                            "start_minute": w_sm,
                            "duration_minutes": w_dm,
                            "end_minute": w_sm + w_dm,
                            "time_label": format_slot_time_label(s_hour, w_sm, w_dm),
                            "room_id": clean_target,
                            "room_name": target_room_info["room_name"],
                            "place_name": target_room_info["place_name"],
                            "activity": effective_activity,
                            "detail_note": effective_detail,
                            "companion_with": list(norm_companions),
                            "reason": effective_reason,
                        }
                    )

            cur_upsert = await self.upsert_hour_segment(
                conn,
                character_id,
                today_str,
                current_hour,
                current_bucket,
                write_duration,
                slot_fields,
                respect_locked=not override_current_locked,
                now_iso=now_iso,
            )
            if not cur_upsert["written"]:
                logger.info(
                    "joint_room_move aborted in tx (%s): char=%s date=%s hour=%d range=%02d..%02d",
                    cur_upsert.get("skipped_reason") or "locked_by_user",
                    character_id,
                    today_str,
                    current_hour,
                    current_bucket,
                    write_end,
                )
                return _abort(str(cur_upsert.get("skipped_reason") or "locked_by_user"))
            await _record_joint_segments(today_str, current_hour, cur_upsert)

            # Near top-of-hour (minute >= 45) and not clipped before :60: seamlessly extend into
            # next hour [0, 30) while respecting any user-locked next-hour slot.
            if carry_over_next_hour and current_minute >= 45 and write_end == 60:
                next_hour_dt = local_dt.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
                next_date = next_hour_dt.strftime("%Y-%m-%d")
                next_hour = next_hour_dt.hour
                next_start_row = await _conn_fetchone(
                    conn,
                    """
                    SELECT id, locked_by_user FROM schedule_slots
                    WHERE character_id = ? AND local_date = ? AND hour = ?
                      AND start_minute = 0
                    LIMIT 1
                    """,
                    (character_id, next_date, next_hour),
                )
                if next_start_row is not None and int(next_start_row["locked_by_user"] or 0) == 1:
                    logger.info(
                        "joint_room_move skipped next-hour continuation (locked_by_user): "
                        "char=%s next=%s %02d:00..00:30 target=%s",
                        character_id,
                        next_date,
                        next_hour,
                        clean_target,
                    )
                else:
                    next_upsert = await self.upsert_hour_segment(
                        conn,
                        character_id,
                        next_date,
                        next_hour,
                        0,
                        30,
                        slot_fields,
                        respect_locked=True,
                        now_iso=now_iso,
                    )
                    if next_upsert["written"]:
                        await _record_joint_segments(next_date, next_hour, next_upsert)
                    else:
                        logger.info(
                            "joint_room_move skipped next-hour continuation (%s): "
                            "char=%s next=%s %02d:00..00:30",
                            next_upsert.get("skipped_reason"),
                            character_id,
                            next_date,
                            next_hour,
                        )

            active_slot = await get_active_slot_for_time(
                conn,
                character_id,
                today_str,
                current_hour,
                current_minute,
            )
            if active_slot is not None:
                ref_utc = (
                    local_dt.astimezone(timezone.utc)
                    if local_dt.tzinfo is not None
                    else local_dt.replace(tzinfo=timezone.utc)
                )
                held, hold_reason = await has_active_wake_or_hot_chat_hold(
                    conn,
                    character_id,
                    room_id=None,
                    reference_utc=ref_utc,
                )
                # Direct synchronous placement (`defer_room_move=False`): never leave a
                # joint-moving companion behind in a slow walk animation.
                sync_diff = await sync_character_state_from_slot(
                    conn,
                    character_id,
                    active_slot,
                    now_iso=now_iso,
                    defer_room_move=False,
                    preserve_awake_from_asleep=held,
                    target_preserved_sleep=(
                        "awake" if hold_reason == "manual_wake_hold" else "drowsy"
                    ),
                    preserve_reason=hold_reason or None,
                )
                moved_event = self._build_moved_event(
                    character_id=character_id,
                    character_name=char_name,
                    diff=sync_diff,
                    valid_rooms=valid_rooms,
                    activity_text=str(active_slot["activity"] or effective_activity),
                    reason=effective_reason,
                    source="joint_move",
                )

        direct_commit_arrived_at: float | None = (
            time.time() if (sync_diff is not None and sync_diff.get("room_changed")) else None
        )

        # Cancel any stale transit walk before migrating the user or broadcasting arrivals.
        if effective_transit is not None:
            active_tr = (
                effective_transit.get_transit(character_id)
                if callable(getattr(effective_transit, "get_transit", None))
                else None
            )
            if active_tr is not None:
                active_walk_id = str(active_tr.get("walk_id") or "").strip() or None
                logger.info(
                    "joint_room_move cancelling stale active walk: char=%s prev_to=%s new_to=%s walk_id=%s",
                    character_id,
                    active_tr.get("to_room_id"),
                    clean_target,
                    active_walk_id,
                )
                await cancel_walk_safe(
                    effective_transit,
                    character_id,
                    reason="joint_move",
                    expected_walk_id=active_walk_id,
                )
            invalidate_pending_walks_safe(
                effective_transit,
                character_id,
                reason="joint_move",
            )

        user_moved = False
        user_move_skipped_reason: str | None = None
        if should_move_user:
            if effective_map_service is not None and callable(
                getattr(effective_map_service, "move_user", None)
            ):
                try:
                    move_res = await self._invoke_map_move_user(
                        effective_map_service,
                        clean_target,
                        source="joint_move",
                        companion_char_ids=[character_id],
                        companion_names=[char_name],
                        reason=effective_reason,
                        expected_from_room_id=clean_from,
                    )
                    if isinstance(move_res, dict) and move_res.get("moved") is False:
                        user_moved = False
                        user_move_skipped_reason = str(
                            move_res.get("skipped_reason") or "user_moved_elsewhere"
                        )
                        logger.info(
                            "joint_room_move user move aborted by map_service CAS guard: "
                            "char=%s expected_from=%r actual=%r target=%r skipped_reason=%r",
                            character_id,
                            clean_from,
                            move_res.get("user_room_id"),
                            clean_target,
                            user_move_skipped_reason,
                        )
                    else:
                        user_moved = True
                except Exception as exc:  # noqa: BLE001
                    user_move_skipped_reason = "user_move_failed"
                    logger.warning(
                        "joint_room_move map_service.move_user failed for char=%s target=%s err_type=%s",
                        character_id,
                        clean_target,
                        type(exc).__name__,
                    )
            else:
                fallback_prev_room_id: str | None = None
                fallback_skipped_reason: str | None = None
                fb_now_iso = utc_now_iso()
                fb_payload_json = json.dumps(clean_target, ensure_ascii=False)
                async with self.db.write_transaction() as conn:
                    fb_row = await _conn_fetchone(
                        conn,
                        "SELECT value_json FROM system_config WHERE key = 'user_room_id'",
                    )
                    if fb_row is not None and fb_row["value_json"]:
                        try:
                            fb_raw = json.loads(fb_row["value_json"])
                        except (TypeError, ValueError):
                            logger.warning(
                                "joint_room_move fallback found malformed user_room_id JSON in system_config"
                            )
                            fb_raw = None
                        if isinstance(fb_raw, str) and fb_raw.strip():
                            fallback_prev_room_id = fb_raw.strip()

                    if fallback_prev_room_id != clean_from:
                        fallback_skipped_reason = (
                            "already_in_target_room"
                            if fallback_prev_room_id == clean_target
                            else "user_moved_elsewhere"
                        )
                    else:
                        await conn.execute(
                            """
                            INSERT INTO system_config (key, value_json, updated_at)
                            VALUES ('user_room_id', ?, ?)
                            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                            """,
                            (fb_payload_json, fb_now_iso),
                        )

                if fallback_skipped_reason is not None:
                    user_move_skipped_reason = fallback_skipped_reason
                    logger.info(
                        "joint_room_move fallback user move aborted by CAS mismatch: "
                        "char=%s expected_from=%r actual=%r target=%r skipped_reason=%r",
                        character_id,
                        clean_from,
                        fallback_prev_room_id,
                        clean_target,
                        fallback_skipped_reason,
                    )
                else:
                    active_wid = await get_active_world_id(self.db)
                    user_moved_payload: dict[str, Any] = {
                        "from_room_id": clean_from,
                        "to_room_id": clean_target,
                        "user_room_id": clean_target,
                        "world_id": active_wid,
                        "room": {
                            "id": clean_target,
                            "place_id": target_room_info["place_id"],
                            "floor_id": target_room_info.get("floor_id", "1f"),
                            "name": target_room_info["room_name"],
                        },
                        "place": {
                            "id": target_room_info["place_id"],
                            "name": target_room_info["place_name"],
                        },
                        "source": "joint_move",
                        "companion_char_ids": [character_id],
                        "companion_names": [char_name],
                        "reason": effective_reason,
                    }
                    await self._broadcast_via(effective_ws_hub, "user.moved", user_moved_payload)
                    user_moved = True

        if applied:
            changed_slots = [
                {
                    "slot_id": item.get("slot_id"),
                    "hour": item["hour"],
                    "start_minute": item["start_minute"],
                    "duration_minutes": item["duration_minutes"],
                    "time_label": item["time_label"],
                    "room_id": item["room_id"],
                    "room_name": item["room_name"],
                    "place_name": item["place_name"],
                    "activity": item["activity"],
                }
                for item in applied
            ]
            summary = _build_schedule_update_summary(changed_slots)
            await self._broadcast_via(
                effective_ws_hub,
                "schedule.updated",
                {
                    "character_id": character_id,
                    "character_name": char_name,
                    "date": today_str,
                    "local_date": today_str,
                    "source": "joint_move",
                    "trigger_type": "user_interaction",
                    "summary": summary,
                    "changed_slots": changed_slots,
                    "applied": applied,
                    "trace_id": trace_id,
                },
            )

        if sync_diff is not None:
            await self._dispatch_sync_move_or_walk(
                character_id,
                sync_diff,
                source="joint_move",
                moved_event=moved_event,
                transit_service_override=effective_transit,
                ws_hub_override=effective_ws_hub,
                arrived_at=direct_commit_arrived_at,
            )

        for detach_spec in peer_detach_specs:
            await self.detach_departed_companion_from_peers(
                departed_char_id=character_id,
                local_date=detach_spec["local_date"],
                hour=detach_spec["hour"],
                start_minute=detach_spec["start_minute"],
                duration_minutes=detach_spec["duration_minutes"],
                old_room_id=detach_spec["old_room_id"],
                new_room_id=detach_spec["new_room_id"],
                old_companions=detach_spec["old_companions"],
                new_companions=detach_spec["new_companions"],
                now=local_dt,
                trigger_source="user_interaction",
            )

        if user_move_skipped_reason == "already_in_target_room":
            user_already_at_target = True
            joint_move_ok = True
            final_skipped_reason: str | None = "already_in_target_room"
        elif user_move_skipped_reason is not None:
            joint_move_ok = False
            final_skipped_reason = user_move_skipped_reason
        else:
            joint_move_ok = True
            final_skipped_reason = None

        logger.info(
            "joint_room_move completed: char=%s %s->%s joint_move=%s user_moved=%s "
            "user_already_at_target=%s skipped_reason=%r slots=%d",
            character_id,
            clean_from,
            clean_target,
            joint_move_ok,
            user_moved,
            user_already_at_target,
            final_skipped_reason,
            len(applied),
        )
        return {
            "moved": True,
            "joint_move": joint_move_ok,
            "user_moved": user_moved,
            "user_already_at_target": user_already_at_target,
            "target_room_id": clean_target,
            "from_room_id": clean_from,
            "applied": applied,
            "skipped_reason": final_skipped_reason,
            "transit": None,
            "moved_event": moved_event,
            "woke_up": bool(sync_diff and sync_diff.get("woke_up")),
        }

    async def apply_immediate_chat_move(
        self,
        character_id: str,
        raw_target_room: str,
        *,
        user_room_id: str | None = None,
        channel: str | None = None,
        trigger_message_id: int | None = None,
        reply_message_id: int | None = None,
        user_text: str = "",
        reply_text: str = "",
        ws_hub: Any = None,
        transit_service: Any = None,
        now: datetime | None = None,
        allow_untriggered: bool = False,
        together: bool = False,
        map_service: Any = None,
    ) -> dict[str, Any]:
        """Execute a zero-LLM immediate room move triggered by a streamed `<move>` tag.

        Enforces explicit trigger-message authorization (requires ``trigger_message_id`` unless
        ``allow_untriggered=True``), active-world room validation, sleep guard, semantic joint-move
        dispatch when ``together=True`` during same-room in-person chat, same-room in-person
        anti-unilateral-departure guard when ``together=False``, transactional sub-slot rewrite
        protecting any independent future user-locked sub-slots in the same hour (with near-hour
        continuation at minute >= 45), peer detach, and fast-walk or direct-arrival dispatch.
        """
        effective_ws_hub = ws_hub if ws_hub is not None else self.ws_hub
        effective_transit = transit_service if transit_service is not None else self.transit_service
        effective_map_service = map_service if map_service is not None else self.map_service
        normalized_channel = str(channel or "").strip().lower() or None

        def _skip(reason: str, *, target_rid: str | None = None) -> dict[str, Any]:
            return {
                "moved": False,
                "joint_move": False,
                "user_moved": False,
                "target_room_id": target_rid,
                "from_room_id": None,
                "applied": [],
                "skipped_reason": reason,
                "transit": None,
                "moved_event": None,
            }

        has_valid_trigger = trigger_message_id is not None and not isinstance(trigger_message_id, bool)
        if not has_valid_trigger and not allow_untriggered:
            logger.info(
                "apply_immediate_chat_move blocked (missing_trigger_message): "
                "char=%s raw_target=%r channel=%s",
                character_id,
                raw_target_room,
                normalized_channel,
            )
            return _skip("missing_trigger_message")

        valid_rooms = await self._load_valid_rooms()
        if isinstance(user_room_id, str) and user_room_id.strip():
            effective_user_room_id = user_room_id.strip()
        else:
            raw_ur = await self.db.get_config("user_room_id")
            effective_user_room_id = str(raw_ur).strip() if isinstance(raw_ur, str) and raw_ur.strip() else ""

        target_room_id, resolve_via = _resolve_room_id_from_raw(
            raw_target_room,
            valid_rooms,
            user_room_id=effective_user_room_id,
            allow_user_alias=True,
        )
        if target_room_id is None:
            logger.info(
                "apply_immediate_chat_move skipped (%s): char=%s raw_target=%r user_room=%r",
                resolve_via,
                character_id,
                raw_target_room,
                effective_user_room_id,
            )
            return _skip(resolve_via)

        char_row = await self.db.fetchone(
            "SELECT id, name, enabled FROM characters WHERE id = ?",
            (character_id,),
        )
        if char_row is None or int(char_row["enabled"] or 0) != 1:
            logger.info(
                "apply_immediate_chat_move skipped (character_unavailable): char=%s target=%s",
                character_id,
                target_room_id,
            )
            return _skip("character_unavailable", target_rid=target_room_id)
        char_name = str(char_row["name"] or character_id)

        if trigger_message_id is not None:
            trig_row = await self.db.fetchone(
                "SELECT id, recalled_at FROM timeline_messages WHERE id = ?",
                (int(trigger_message_id),),
            )
            if trig_row is not None and trig_row["recalled_at"] is not None:
                logger.info(
                    "apply_immediate_chat_move skipped (trigger_message_recalled): char=%s trigger_message_id=%s",
                    character_id,
                    trigger_message_id,
                )
                return _skip("trigger_message_recalled", target_rid=target_room_id)

        if reply_message_id is not None:
            rep_row = await self.db.fetchone(
                "SELECT id, recalled_at FROM timeline_messages WHERE id = ?",
                (int(reply_message_id),),
            )
            if rep_row is None or rep_row["recalled_at"] is not None:
                reason = "reply_message_deleted" if rep_row is None else "reply_message_recalled"
                logger.info(
                    "apply_immediate_chat_move skipped (%s): char=%s reply_message_id=%s",
                    reason,
                    character_id,
                    reply_message_id,
                )
                return _skip(reason, target_rid=target_room_id)

        pre_state = await self.db.fetchone(
            "SELECT room_id, sleep_state FROM character_states WHERE character_id = ?",
            (character_id,),
        )
        char_current_room_id = (
            str(pre_state["room_id"]).strip()
            if pre_state is not None and pre_state["room_id"]
            else ""
        )
        char_sleep_state = (
            str(pre_state["sleep_state"] or "awake").strip().lower()
            if pre_state is not None
            else "awake"
        )
        if char_sleep_state == "asleep":
            logger.info(
                "apply_immediate_chat_move blocked (character_asleep): char=%s current_room=%s target=%s",
                character_id,
                char_current_room_id,
                target_room_id,
            )
            return _skip("character_asleep", target_rid=target_room_id)

        active_walk = (
            effective_transit.get_transit(character_id)
            if effective_transit is not None and callable(getattr(effective_transit, "get_transit", None))
            else None
        )
        has_walk_away = bool(active_walk is not None and active_walk.get("to_room_id") != target_room_id)
        if char_current_room_id == target_room_id and not has_walk_away:
            logger.info(
                "apply_immediate_chat_move skipped (already_in_target_room): char=%s room=%s",
                character_id,
                target_room_id,
            )
            return _skip("already_in_target_room", target_rid=target_room_id)

        # Path A: Semantic joint room move (<move room="..." together="true" />) during in-person chat.
        if together:
            if (
                normalized_channel == "in_person"
                and bool(char_current_room_id)
                and target_room_id != char_current_room_id
            ):
                tz = await self._get_timezone()
                local_dt = _resolve_local_dt(tz, now)
                target_room_name = valid_rooms[target_room_id]["room_name"]
                joint_res = await self._execute_joint_room_move(
                    character_id=character_id,
                    char_name=char_name,
                    from_room_id=char_current_room_id,
                    target_room_id=target_room_id,
                    valid_rooms=valid_rooms,
                    local_dt=local_dt,
                    activity_text=f"与用户一起在{target_room_name}",
                    companions=["user"],
                    reason_text="与用户一同前往目标房间",
                    trigger_message_id=trigger_message_id,
                    reply_message_id=reply_message_id,
                    override_current_locked=True,
                    carry_over_next_hour=True,
                    ws_hub=effective_ws_hub,
                    transit_service=effective_transit,
                    map_service=effective_map_service,
                )
                return {
                    "moved": bool(joint_res.get("moved")),
                    "joint_move": bool(joint_res.get("joint_move")),
                    "user_moved": bool(joint_res.get("user_moved")),
                    "target_room_id": joint_res.get("target_room_id"),
                    "from_room_id": joint_res.get("from_room_id"),
                    "applied": list(joint_res.get("applied") or []),
                    "skipped_reason": joint_res.get("skipped_reason"),
                    "transit": None,
                    "moved_event": joint_res.get("moved_event"),
                }
            logger.info(
                "apply_immediate_chat_move ignoring together=True outside same-room in-person chat: "
                "char=%s channel=%s char_room=%s user_room=%s target=%s",
                character_id,
                normalized_channel,
                char_current_room_id,
                effective_user_room_id,
                target_room_id,
            )

        # In-person same-room anti-unilateral-departure guard
        if (
            normalized_channel == "in_person"
            and bool(char_current_room_id)
            and char_current_room_id == effective_user_room_id
            and target_room_id != effective_user_room_id
        ):
            joint_cue = _detect_in_person_joint_move_cue(user_text, reply_text)
            if joint_cue is not None:
                logger.info(
                    "apply_immediate_chat_move blocked (in_person_companion_no_unilateral_departure): "
                    "char=%s from_room=%s to_room=%s cue=%r",
                    character_id,
                    char_current_room_id,
                    target_room_id,
                    joint_cue,
                )
                return _skip("in_person_companion_no_unilateral_departure", target_rid=target_room_id)

        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        today_str = local_dt.strftime("%Y-%m-%d")
        current_hour = local_dt.hour
        current_minute = local_dt.minute
        current_bucket = floor_quarter_minute(current_minute)
        now_iso = utc_now_iso()

        is_to_user = bool(effective_user_room_id and target_room_id == effective_user_room_id)
        companions = ["user"] if is_to_user else []
        target_room_info = valid_rooms[target_room_id]
        target_room_name = target_room_info["room_name"]
        activity_text = f"在{target_room_name}陪用户" if is_to_user else f"前往{target_room_name}"
        reason_text = "聊天中决定立刻动身前往目标房间"
        walk_enabled = self._is_walk_enabled(effective_transit)

        applied: list[dict[str, Any]] = []
        peer_detach_specs: list[dict[str, Any]] = []
        sync_diff: dict[str, Any] | None = None
        moved_event: dict[str, Any] | None = None
        direct_commit_arrived_at: float | None = None
        from_room_id_at_tx: str | None = char_current_room_id or None

        async with self.db.write_transaction() as conn:
            tx_state = await _conn_fetchone(
                conn,
                "SELECT room_id, sleep_state FROM character_states WHERE character_id = ?",
                (character_id,),
            )
            tx_sleep = (
                str(tx_state["sleep_state"] or "awake").strip().lower()
                if tx_state is not None
                else "awake"
            )
            if tx_sleep == "asleep":
                logger.info(
                    "apply_immediate_chat_move aborted in tx (character_asleep): char=%s target=%s",
                    character_id,
                    target_room_id,
                )
                return _skip("character_asleep", target_rid=target_room_id)
            tx_room = (
                str(tx_state["room_id"]).strip()
                if tx_state is not None and tx_state["room_id"]
                else ""
            )
            from_room_id_at_tx = tx_room or None
            if tx_room == target_room_id and not has_walk_away:
                logger.info(
                    "apply_immediate_chat_move aborted in tx (already_in_target_room): char=%s room=%s",
                    character_id,
                    target_room_id,
                )
                return _skip("already_in_target_room", target_rid=target_room_id)

            identity_index = await _load_character_identity_index(conn, enabled_only=True)

            # Inspect all existing sub-slots in the current hour:
            # - Allow overriding the currently active sub-slot covering current_bucket (even if locked_by_user=1)
            # - Strictly preserve any independent future user-locked sub-slot (start_minute > current_bucket)
            #   by clipping the overwrite window at first_future_locked_start.
            cur_existing = await _conn_fetchall(
                conn,
                """
                SELECT id, start_minute, duration_minutes, room_id, locked_by_user
                FROM schedule_slots
                WHERE character_id = ? AND local_date = ? AND hour = ?
                ORDER BY start_minute ASC, id ASC
                """,
                (character_id, today_str, current_hour),
            )
            future_locked_starts = [
                int(r["start_minute"] or 0)
                for r in cur_existing
                if int(r["locked_by_user"] or 0) == 1
                and int(r["start_minute"] or 0) > current_bucket
            ]
            write_end = 60
            if future_locked_starts:
                raw_boundary = min(future_locked_starts)
                aligned_boundary = floor_quarter_minute(min(59, max(0, raw_boundary)))
                if current_bucket < aligned_boundary < 60:
                    write_end = aligned_boundary
                    logger.info(
                        "apply_immediate_chat_move clipped current-hour rewrite before future user-locked sub-slot: "
                        "char=%s date=%s hour=%d range=%02d..%02d protected_from=%02d target=%s",
                        character_id,
                        today_str,
                        current_hour,
                        current_bucket,
                        write_end,
                        aligned_boundary,
                        target_room_id,
                    )
            write_duration = write_end - current_bucket

            overridden_locked = [
                r
                for r in cur_existing
                if int(r["locked_by_user"] or 0) == 1
                and int(r["start_minute"] or 0) < write_end
                and current_bucket < (int(r["start_minute"] or 0) + int(r["duration_minutes"] or 60))
            ]
            if overridden_locked:
                logger.info(
                    "apply_immediate_chat_move overriding locked current slot for immediate chat summon: "
                    "char=%s date=%s hour=%d range=%02d..%02d target=%s",
                    character_id,
                    today_str,
                    current_hour,
                    current_bucket,
                    write_end,
                    target_room_id,
                )

            slot_fields = {
                "room_id": target_room_id,
                "activity": activity_text,
                "detail_note": "",
                "companion_with": companions,
                "status": "modified",
                "execution_receipt": None,
                "source": "user_interaction",
                "locked_by_user": 0,
            }

            async def _record_written_segments(
                s_date: str,
                s_hour: int,
                upsert_res: dict[str, Any],
            ) -> None:
                before_segs = upsert_res["before_segments"]
                peer_detach_specs.extend(
                    _collect_overlapping_peer_detach_specs(
                        before_segs,
                        upsert_res["written_segments"],
                        local_date=s_date,
                        hour=s_hour,
                        new_room_id=target_room_id,
                        new_companions=companions,
                        identity_index=identity_index,
                        self_char_id=character_id,
                    )
                )
                if before_segs:
                    primary_before = before_segs[0]
                    before_obj: dict[str, Any] = {
                        "start_minute": int(primary_before.get("start_minute") or 0),
                        "duration_minutes": int(primary_before.get("duration_minutes") or 60),
                        "room_id": primary_before["room_id"],
                        "activity": primary_before["activity"],
                        "detail_note": primary_before["detail_note"],
                        "companion_with": _parse_json_list(primary_before["companion_with_json"]),
                        "status": primary_before["status"],
                        "source": primary_before["source"],
                    }
                    if len(before_segs) > 1:
                        before_obj["segments"] = [self._segment_snapshot(s) for s in before_segs]
                else:
                    before_obj = {}

                for wseg in upsert_res["written_segments"]:
                    w_sm = int(wseg["start_minute"])
                    w_dm = int(wseg["duration_minutes"])
                    after_obj = {
                        "start_minute": w_sm,
                        "duration_minutes": w_dm,
                        "room_id": target_room_id,
                        "activity": activity_text,
                        "detail_note": "",
                        "companion_with": companions,
                        "status": "modified",
                        "source": "user_interaction",
                    }
                    await conn.execute(
                        """
                        INSERT INTO schedule_revisions (
                          character_id, local_date, hour, start_minute, duration_minutes,
                          before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'user_interaction', ?, NULL, ?)
                        """,
                        (
                            character_id,
                            s_date,
                            s_hour,
                            w_sm,
                            w_dm,
                            json.dumps(before_obj, ensure_ascii=False),
                            json.dumps(after_obj, ensure_ascii=False),
                            reason_text,
                            trigger_message_id,
                            now_iso,
                        ),
                    )
                    applied.append(
                        {
                            "slot_id": int(wseg["id"]),
                            "local_date": s_date,
                            "hour": s_hour,
                            "start_minute": w_sm,
                            "duration_minutes": w_dm,
                            "end_minute": w_sm + w_dm,
                            "time_label": format_slot_time_label(s_hour, w_sm, w_dm),
                            "room_id": target_room_id,
                            "room_name": target_room_info["room_name"],
                            "place_name": target_room_info["place_name"],
                            "activity": activity_text,
                            "companion_with": list(companions),
                            "reason": reason_text,
                        }
                    )

            cur_upsert = await self.upsert_hour_segment(
                conn,
                character_id,
                today_str,
                current_hour,
                current_bucket,
                write_duration,
                slot_fields,
                respect_locked=False,
                now_iso=now_iso,
            )
            if cur_upsert["written"]:
                await _record_written_segments(today_str, current_hour, cur_upsert)

            # Near top-of-hour (minute >= 45) and not clipped by a future locked sub-slot:
            # seamlessly carry over into next hour [0, 30) without overwriting any user-locked slot.
            if current_minute >= 45 and write_end == 60:
                next_hour_dt = local_dt.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
                next_date = next_hour_dt.strftime("%Y-%m-%d")
                next_hour = next_hour_dt.hour
                next_start_row = await _conn_fetchone(
                    conn,
                    """
                    SELECT id, locked_by_user FROM schedule_slots
                    WHERE character_id = ? AND local_date = ? AND hour = ?
                      AND start_minute = 0
                    LIMIT 1
                    """,
                    (character_id, next_date, next_hour),
                )
                if next_start_row is not None and int(next_start_row["locked_by_user"] or 0) == 1:
                    logger.info(
                        "apply_immediate_chat_move skipped next-hour continuation (locked_by_user): "
                        "char=%s next=%s %02d:00..00:30 target=%s",
                        character_id,
                        next_date,
                        next_hour,
                        target_room_id,
                    )
                else:
                    next_upsert = await self.upsert_hour_segment(
                        conn,
                        character_id,
                        next_date,
                        next_hour,
                        0,
                        30,
                        slot_fields,
                        respect_locked=True,
                        now_iso=now_iso,
                    )
                    if next_upsert["written"]:
                        await _record_written_segments(next_date, next_hour, next_upsert)
                    else:
                        logger.info(
                            "apply_immediate_chat_move skipped next-hour continuation (%s): "
                            "char=%s next=%s %02d:00..00:30",
                            next_upsert.get("skipped_reason"),
                            character_id,
                            next_date,
                            next_hour,
                        )

            active_slot = await get_active_slot_for_time(
                conn,
                character_id,
                today_str,
                current_hour,
                current_minute,
            )
            if active_slot is not None:
                sync_diff = await sync_character_state_from_slot(
                    conn,
                    character_id,
                    active_slot,
                    now_iso=now_iso,
                    defer_room_move=walk_enabled,
                )
                moved_event = self._build_moved_event(
                    character_id=character_id,
                    character_name=char_name,
                    diff=sync_diff,
                    valid_rooms=valid_rooms,
                    activity_text=str(active_slot["activity"] or activity_text),
                    reason=reason_text,
                )

        if sync_diff is not None and not sync_diff.get("deferred_walk") and sync_diff.get("room_changed"):
            direct_commit_arrived_at = time.time()

        if applied:
            changed_slots = [
                {
                    "slot_id": item.get("slot_id"),
                    "hour": item["hour"],
                    "start_minute": item["start_minute"],
                    "duration_minutes": item["duration_minutes"],
                    "time_label": item["time_label"],
                    "room_id": item["room_id"],
                    "room_name": item["room_name"],
                    "place_name": item["place_name"],
                    "activity": item["activity"],
                }
                for item in applied
            ]
            summary = _build_schedule_update_summary(changed_slots)
            await self._broadcast_via(
                effective_ws_hub,
                "schedule.updated",
                {
                    "character_id": character_id,
                    "character_name": char_name,
                    "date": today_str,
                    "local_date": today_str,
                    "source": "move_tag",
                    "trigger_type": "user_interaction",
                    "summary": summary,
                    "changed_slots": changed_slots,
                    "applied": applied,
                },
            )

        transit_payload: dict[str, Any] | None = None
        if sync_diff is not None:
            transit_payload = await self._dispatch_sync_move_or_walk(
                character_id,
                sync_diff,
                source="move_tag",
                moved_event=moved_event,
                transit_service_override=effective_transit,
                ws_hub_override=effective_ws_hub,
                arrived_at=direct_commit_arrived_at,
            )

        for detach_spec in peer_detach_specs:
            await self.detach_departed_companion_from_peers(
                departed_char_id=character_id,
                local_date=detach_spec["local_date"],
                hour=detach_spec["hour"],
                start_minute=detach_spec["start_minute"],
                duration_minutes=detach_spec["duration_minutes"],
                old_room_id=detach_spec["old_room_id"],
                new_room_id=detach_spec["new_room_id"],
                old_companions=detach_spec["old_companions"],
                new_companions=detach_spec["new_companions"],
                now=local_dt,
                trigger_source="user_interaction",
            )

        logger.info(
            "apply_immediate_chat_move completed: char=%s %s->%s (via=%s, channel=%s, slots=%d, walking=%s)",
            character_id,
            from_room_id_at_tx,
            target_room_id,
            resolve_via,
            normalized_channel,
            len(applied),
            transit_payload is not None,
        )
        return {
            "moved": True,
            "joint_move": False,
            "user_moved": False,
            "target_room_id": target_room_id,
            "from_room_id": from_room_id_at_tx,
            "applied": applied,
            "skipped_reason": None,
            "transit": transit_payload,
            "moved_event": (
                None
                if (transit_payload is not None or (sync_diff and sync_diff.get("walk_superseded")))
                else moved_event
            ),
        }

    async def follow_user_to_room_if_promised(
        self,
        old_user_room_id: str | None,
        new_user_room_id: str,
        *,
        ws_hub: Any = None,
        transit_service: Any = None,
        now: datetime | None = None,
        promise_window_minutes: int = 75,
        recent_update_minutes: int = 15,
        target_character_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Advance promised companion characters from ``old_user_room_id`` to ``new_user_room_id`` when user moves.

        Matches enabled, non-asleep characters still at ``old_user_room_id`` who have a recently updated
        (within ``recent_update_minutes``) ``source='user_interaction'`` slot starting within
        ``promise_window_minutes`` whose ``room_id == new_user_room_id`` and ``companion_with`` includes ``"user"``.
        """
        old_rid = str(old_user_room_id or "").strip()
        new_rid = str(new_user_room_id or "").strip()
        if not old_rid or not new_rid or old_rid == new_rid:
            return []

        effective_ws_hub = ws_hub if ws_hub is not None else self.ws_hub
        effective_transit = transit_service if transit_service is not None else self.transit_service
        valid_rooms = await self._load_valid_rooms()
        if new_rid not in valid_rooms:
            logger.debug(
                "follow_user_to_room_if_promised skipped (invalid target room): old=%s new=%s",
                old_rid,
                new_rid,
            )
            return []

        tz = await self._get_timezone()
        local_dt = _resolve_local_dt(tz, now)
        today_str = local_dt.strftime("%Y-%m-%d")
        tomorrow_str = (local_dt.date() + timedelta(days=1)).isoformat()
        current_hour = local_dt.hour
        current_minute = local_dt.minute
        current_bucket = floor_quarter_minute(current_minute)
        horizon_dt = local_dt + timedelta(minutes=max(1, int(promise_window_minutes)))
        fresh_max_s = max(60.0, float(recent_update_minutes) * 60.0)
        wall_utc = datetime.now(timezone.utc)
        local_utc = (
            local_dt.astimezone(timezone.utc)
            if local_dt.tzinfo is not None
            else local_dt.replace(tzinfo=timezone.utc)
        )
        walk_enabled = self._is_walk_enabled(effective_transit)

        clean_target_char = (
            str(target_character_id).strip()
            if isinstance(target_character_id, str) and target_character_id.strip()
            else None
        )
        if clean_target_char:
            candidate_rows = await self.db.fetchall(
                """
                SELECT cs.character_id, cs.room_id, cs.sleep_state, c.name
                FROM character_states cs
                JOIN characters c ON c.id = cs.character_id
                WHERE cs.room_id = ?
                  AND cs.character_id = ?
                  AND c.enabled = 1
                  AND COALESCE(cs.sleep_state, 'awake') != 'asleep'
                ORDER BY c.sort_order ASC, c.id ASC
                """,
                (old_rid, clean_target_char),
            )
        else:
            candidate_rows = await self.db.fetchall(
                """
                SELECT cs.character_id, cs.room_id, cs.sleep_state, c.name
                FROM character_states cs
                JOIN characters c ON c.id = cs.character_id
                WHERE cs.room_id = ?
                  AND c.enabled = 1
                  AND COALESCE(cs.sleep_state, 'awake') != 'asleep'
                ORDER BY c.sort_order ASC, c.id ASC
                """,
                (old_rid,),
            )
        if not candidate_rows:
            return []

        followed: list[dict[str, Any]] = []
        reason_text = "用户前往约定房间，角色提前跟进"
        new_room_info = valid_rooms[new_rid]

        for crow in candidate_rows:
            char_id = str(crow["character_id"])
            char_name = str(crow["name"] or char_id)

            if effective_transit is not None and callable(getattr(effective_transit, "get_transit", None)):
                active_tr = effective_transit.get_transit(char_id)
                if active_tr is not None and active_tr.get("to_room_id") == new_rid:
                    active_src = str(active_tr.get("source") or "").strip()
                    if active_src in FAST_SUMMON_WALK_SOURCES:
                        logger.debug(
                            "follow_user_to_room_if_promised skipped (already fast-walking to target): "
                            "char=%s to=%s source=%s",
                            char_id,
                            new_rid,
                            active_src,
                        )
                        continue
                    logger.info(
                        "follow_user_to_room_if_promised detected slow walk to target; "
                        "continuing to promote speed if promised: char=%s to=%s prev_source=%s",
                        char_id,
                        new_rid,
                        active_src,
                    )

            slot_rows = await self.db.fetchall(
                """
                SELECT * FROM schedule_slots
                WHERE character_id = ?
                  AND local_date IN (?, ?)
                  AND room_id = ?
                  AND source = 'user_interaction'
                ORDER BY local_date ASC, hour ASC, start_minute ASC
                """,
                (char_id, today_str, tomorrow_str, new_rid),
            )
            promised_slot: dict[str, Any] | None = None
            for srow in slot_rows:
                comps = [str(x).strip().lower() for x in _parse_json_list(srow["companion_with_json"])]
                if "user" not in comps:
                    continue
                try:
                    s_date_obj = date.fromisoformat(str(srow["local_date"]))
                    s_hour = int(srow["hour"])
                    s_sm = int(srow["start_minute"] or 0)
                    s_dm = int(srow["duration_minutes"] or 60)
                    slot_start_dt = datetime(
                        s_date_obj.year, s_date_obj.month, s_date_obj.day, s_hour, s_sm, tzinfo=tz
                    )
                    slot_end_dt = slot_start_dt + timedelta(minutes=s_dm)
                except (TypeError, ValueError):
                    continue
                if slot_end_dt <= local_dt or slot_start_dt > horizon_dt:
                    continue

                updated_dt = _parse_iso_utc(srow["updated_at"])
                if updated_dt is None:
                    continue
                age_wall = (wall_utc - updated_dt).total_seconds()
                is_fresh = -5.0 <= age_wall <= fresh_max_s
                if not is_fresh and now is not None:
                    age_local = (local_utc - updated_dt).total_seconds()
                    is_fresh = -5.0 <= age_local <= fresh_max_s
                if not is_fresh:
                    logger.debug(
                        "follow_user_to_room_if_promised skipped stale promise: char=%s slot_id=%s age_wall=%.1fs",
                        char_id,
                        srow["id"],
                        age_wall,
                    )
                    continue

                promised_slot = dict(srow)
                break

            if promised_slot is None:
                continue

            now_iso = utc_now_iso()
            promised_activity = str(promised_slot.get("activity") or f"在{new_room_info['room_name']}陪用户").strip()
            promised_detail = str(promised_slot.get("detail_note") or "")
            promised_comps = [str(x) for x in _parse_json_list(promised_slot.get("companion_with_json"))]
            if not any(c.strip().lower() == "user" for c in promised_comps):
                promised_comps.append("user")

            applied_items: list[dict[str, Any]] = []
            peer_detach_specs: list[dict[str, Any]] = []
            sync_diff: dict[str, Any] | None = None
            moved_event: dict[str, Any] | None = None
            direct_commit_arrived_at: float | None = None

            async with self.db.write_transaction() as conn:
                tx_state = await _conn_fetchone(
                    conn,
                    "SELECT room_id, sleep_state FROM character_states WHERE character_id = ?",
                    (char_id,),
                )
                if (
                    tx_state is None
                    or str(tx_state["room_id"] or "").strip() != old_rid
                    or str(tx_state["sleep_state"] or "awake").strip().lower() == "asleep"
                ):
                    continue

                cur_active = await get_active_slot_for_time(
                    conn, char_id, today_str, current_hour, current_minute
                )
                already_active_target = bool(
                    cur_active is not None and str(cur_active["room_id"] or "").strip() == new_rid
                )
                if not already_active_target:
                    identity_index = await _load_character_identity_index(conn, enabled_only=True)
                    norm_comps = _normalize_companion_tokens(
                        promised_comps,
                        identity_index,
                        self_char_id=char_id,
                    )
                    if (
                        str(promised_slot["local_date"]) == today_str
                        and int(promised_slot["hour"]) == current_hour
                    ):
                        p_end = int(promised_slot["start_minute"] or 0) + int(
                            promised_slot["duration_minutes"] or 60
                        )
                        write_dur = max(15, min(60 - current_bucket, p_end - current_bucket))
                    else:
                        write_dur = 60 - current_bucket

                    upsert_res = await self.upsert_hour_segment(
                        conn,
                        char_id,
                        today_str,
                        current_hour,
                        current_bucket,
                        write_dur,
                        {
                            "room_id": new_rid,
                            "activity": promised_activity,
                            "detail_note": promised_detail,
                            "companion_with": norm_comps,
                            "status": "modified",
                            "execution_receipt": None,
                            "source": "user_interaction",
                            "locked_by_user": 0,
                        },
                        respect_locked=True,
                        now_iso=now_iso,
                    )
                    if not upsert_res["written"]:
                        logger.info(
                            "follow_user_to_room_if_promised skipped (current slot locked): "
                            "char=%s date=%s hour=%d range=%02d..%02d",
                            char_id,
                            today_str,
                            current_hour,
                            current_bucket,
                            current_bucket + write_dur,
                        )
                        continue

                    before_segs = upsert_res["before_segments"]
                    peer_detach_specs.extend(
                        _collect_overlapping_peer_detach_specs(
                            before_segs,
                            upsert_res["written_segments"],
                            local_date=today_str,
                            hour=current_hour,
                            new_room_id=new_rid,
                            new_companions=norm_comps,
                            identity_index=identity_index,
                            self_char_id=char_id,
                        )
                    )
                    before_obj = (
                        {
                            "start_minute": int(before_segs[0].get("start_minute") or 0),
                            "duration_minutes": int(before_segs[0].get("duration_minutes") or 60),
                            "room_id": before_segs[0]["room_id"],
                            "activity": before_segs[0]["activity"],
                            "detail_note": before_segs[0]["detail_note"],
                            "companion_with": _parse_json_list(before_segs[0]["companion_with_json"]),
                            "status": before_segs[0]["status"],
                            "source": before_segs[0]["source"],
                        }
                        if before_segs
                        else {}
                    )
                    for wseg in upsert_res["written_segments"]:
                        w_sm = int(wseg["start_minute"])
                        w_dm = int(wseg["duration_minutes"])
                        after_obj = {
                            "start_minute": w_sm,
                            "duration_minutes": w_dm,
                            "room_id": new_rid,
                            "activity": promised_activity,
                            "detail_note": promised_detail,
                            "companion_with": norm_comps,
                            "status": "modified",
                            "source": "user_interaction",
                        }
                        await conn.execute(
                            """
                            INSERT INTO schedule_revisions (
                              character_id, local_date, hour, start_minute, duration_minutes,
                              before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'user_interaction', NULL, NULL, ?)
                            """,
                            (
                                char_id,
                                today_str,
                                current_hour,
                                w_sm,
                                w_dm,
                                json.dumps(before_obj, ensure_ascii=False),
                                json.dumps(after_obj, ensure_ascii=False),
                                reason_text,
                                now_iso,
                            ),
                        )
                        applied_items.append(
                            {
                                "slot_id": int(wseg["id"]),
                                "local_date": today_str,
                                "hour": current_hour,
                                "start_minute": w_sm,
                                "duration_minutes": w_dm,
                                "end_minute": w_sm + w_dm,
                                "time_label": format_slot_time_label(current_hour, w_sm, w_dm),
                                "room_id": new_rid,
                                "room_name": new_room_info["room_name"],
                                "place_name": new_room_info["place_name"],
                                "activity": promised_activity,
                                "companion_with": list(norm_comps),
                                "reason": reason_text,
                            }
                        )

                active_slot = await get_active_slot_for_time(
                    conn, char_id, today_str, current_hour, current_minute
                )
                if active_slot is not None:
                    sync_diff = await sync_character_state_from_slot(
                        conn,
                        char_id,
                        active_slot,
                        now_iso=now_iso,
                        defer_room_move=walk_enabled,
                    )
                    moved_event = self._build_moved_event(
                        character_id=char_id,
                        character_name=char_name,
                        diff=sync_diff,
                        valid_rooms=valid_rooms,
                        activity_text=str(active_slot["activity"] or promised_activity),
                        reason=reason_text,
                    )

            if sync_diff is None:
                continue

            if not sync_diff.get("deferred_walk") and sync_diff.get("room_changed"):
                direct_commit_arrived_at = time.time()

            if applied_items:
                changed_slots = [
                    {
                        "slot_id": item.get("slot_id"),
                        "hour": item["hour"],
                        "start_minute": item["start_minute"],
                        "duration_minutes": item["duration_minutes"],
                        "time_label": item["time_label"],
                        "room_id": item["room_id"],
                        "room_name": item["room_name"],
                        "place_name": item["place_name"],
                        "activity": item["activity"],
                    }
                    for item in applied_items
                ]
                await self._broadcast_via(
                    effective_ws_hub,
                    "schedule.updated",
                    {
                        "character_id": char_id,
                        "character_name": char_name,
                        "date": today_str,
                        "local_date": today_str,
                        "source": "follow_user",
                        "trigger_type": "user_interaction",
                        "summary": _build_schedule_update_summary(changed_slots),
                        "changed_slots": changed_slots,
                        "applied": applied_items,
                    },
                )

            transit_payload = await self._dispatch_sync_move_or_walk(
                char_id,
                sync_diff,
                source="follow_user",
                moved_event=moved_event,
                transit_service_override=effective_transit,
                ws_hub_override=effective_ws_hub,
                arrived_at=direct_commit_arrived_at,
            )

            for detach_spec in peer_detach_specs:
                await self.detach_departed_companion_from_peers(
                    departed_char_id=char_id,
                    local_date=detach_spec["local_date"],
                    hour=detach_spec["hour"],
                    start_minute=detach_spec["start_minute"],
                    duration_minutes=detach_spec["duration_minutes"],
                    old_room_id=detach_spec["old_room_id"],
                    new_room_id=detach_spec["new_room_id"],
                    old_companions=detach_spec["old_companions"],
                    new_companions=detach_spec["new_companions"],
                    now=local_dt,
                    trigger_source="user_interaction",
                )

            logger.info(
                "follow_user_to_room_if_promised triggered fast follow: char=%s %s->%s walking=%s",
                char_id,
                old_rid,
                new_rid,
                transit_payload is not None,
            )
            followed.append(
                {
                    "character_id": char_id,
                    "from_room_id": old_rid,
                    "to_room_id": new_rid,
                    "applied": applied_items,
                    "transit": transit_payload,
                    "moved_event": (
                        None
                        if (transit_payload is not None or (sync_diff and sync_diff.get("walk_superseded")))
                        else moved_event
                    ),
                }
            )

        return followed


async def apply_immediate_chat_move(
    db: Database,
    character_id: str,
    raw_target_room: str,
    user_room_id: str | None = None,
    channel: str | None = None,
    trigger_message_id: int | None = None,
    reply_message_id: int | None = None,
    user_text: str = "",
    reply_text: str = "",
    ws_hub: Any = None,
    transit_service: Any = None,
    *,
    settings: Settings | None = None,
    now: datetime | None = None,
    schedule_service: ScheduleService | None = None,
    allow_untriggered: bool = False,
    together: bool = False,
    map_service: Any = None,
) -> dict[str, Any]:
    """Module-level entrypoint delegating to ``ScheduleService.apply_immediate_chat_move``."""
    svc = schedule_service or ScheduleService(
        db=db,
        settings=settings or Settings(),
        llm_client=None,
        ws_hub=ws_hub,
        transit_service=transit_service,
        map_service=map_service,
    )
    return await svc.apply_immediate_chat_move(
        character_id,
        raw_target_room,
        user_room_id=user_room_id,
        channel=channel,
        trigger_message_id=trigger_message_id,
        reply_message_id=reply_message_id,
        user_text=user_text,
        reply_text=reply_text,
        ws_hub=ws_hub,
        transit_service=transit_service,
        now=now,
        allow_untriggered=allow_untriggered,
        together=together,
        map_service=map_service,
    )


async def follow_user_to_room_if_promised(
    db: Database,
    old_user_room_id: str | None,
    new_user_room_id: str,
    *,
    ws_hub: Any = None,
    transit_service: Any = None,
    settings: Settings | None = None,
    now: datetime | None = None,
    promise_window_minutes: int = 75,
    recent_update_minutes: int = 15,
    target_character_id: str | None = None,
    schedule_service: ScheduleService | None = None,
) -> list[dict[str, Any]]:
    """Module-level entrypoint delegating to ``ScheduleService.follow_user_to_room_if_promised``."""
    svc = schedule_service or ScheduleService(
        db=db,
        settings=settings or Settings(),
        llm_client=None,
        ws_hub=ws_hub,
        transit_service=transit_service,
    )
    return await svc.follow_user_to_room_if_promised(
        old_user_room_id,
        new_user_room_id,
        ws_hub=ws_hub,
        transit_service=transit_service,
        now=now,
        promise_window_minutes=promise_window_minutes,
        recent_update_minutes=recent_update_minutes,
        target_character_id=target_character_id,
    )
