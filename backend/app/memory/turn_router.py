"""0ms pure-local turn signal gate and Chinese relative time-window router.

Zero LLM calls, zero DB I/O. Classifies each incoming user turn into one of
6 canonical `route_layer` values before hybrid memory retrieval runs:
  1. `skip_low_info`          - pure short replies / affectionate gestures (skip digging up old memories)
  2. `current_state_guard`    - present-state questions (guard against stale daily logs fighting <live_state>)
  3. `time_window`            - Chinese relative time retrospective queries with exact UTC bounds
  4. `open_loop_followup`     - continuation cues targeting unresolved promises/topics
  5. `correction_or_explicit` - correction / preference flip / taboo / explicit remember cues
  6. `standard_recall`        - normal hybrid recall (with `strong_recall_cue` flag)
"""

from __future__ import annotations

import calendar
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger(__name__)

RouteLayer = Literal[
    "skip_low_info",
    "current_state_guard",
    "time_window",
    "open_loop_followup",
    "correction_or_explicit",
    "standard_recall",
]


@dataclass(slots=True)
class TurnRouteDecision:
    """Result of 0ms local turn routing."""

    route_layer: RouteLayer
    reason: str
    window_start_utc: str | None = None
    window_end_utc: str | None = None
    window_label: str | None = None
    strong_recall_cue: bool = False
    should_curate: bool = False
    matched_signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_layer": self.route_layer,
            "reason": self.reason,
            "window_start_utc": self.window_start_utc,
            "window_end_utc": self.window_end_utc,
            "window_label": self.window_label,
            "strong_recall_cue": self.strong_recall_cue,
            "should_curate": self.should_curate,
            "matched_signals": list(self.matched_signals),
        }


# ---------------------------------------------------------------------------
# Signal patterns (compiled once at import time -> <0.1ms per call)
# ---------------------------------------------------------------------------

_STRONG_RECALL_RE = re.compile(
    r"(?:还记得|记得吗|记不记得|以前聊过|之前说过|之前聊过|上次聊过|曾经说过|还记着|以前说过|你还记得)"
)

# Correction / preference update / taboo / explicit remember
_CORRECTION_EXPLICIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "correction_negation",
        re.compile(
            r"(?:^|[，,。！？!\s])(?:不对|你记错了|记错了|说错了|弄错了|搞错了|不是的)"
        ),
    ),
    (
        "fact_revision",
        re.compile(
            r"(?:改成了?|换成了?|已经不(?:吃|喜欢|讨厌|住|用|喝|怕|讨厌|养)|不再(?:吃|喜欢|讨厌|住|用|喝|怕)"
            r"|其实我(?:喜欢|爱|不|讨厌|过敏|习惯|是|住)|现在(?:喜欢|爱|超喜欢|很喜欢|不吃|不喝|改|住)"
            r"|早就改|后来改|领养了.{0,8}(?:超喜欢|很喜欢|好喜欢))"
        ),
    ),
    (
        "explicit_taboo",
        re.compile(r"(?:别再提|别提了|不要再提|别说起|别老提|不想再提|忘掉这个|忘了这事|不要提)"),
    ),
    (
        "explicit_remember",
        re.compile(r"(?:记住这个|帮我记住|你要记住|请记住|牢牢记住|记一下|给我记住|记在心里)"),
    ),
)

# Retrospective cue required alongside relative time expression for `time_window`
_TIME_RETROSPECTIVE_CUE_RE = re.compile(
    r"(?:聊了|聊过|聊啥|聊什么|说了|说过|说啥|说什么|干了|干过|干啥|干什么|做了|做过|做啥|做什么"
    r"|发生|提过|提到|去哪|去了哪|记得|往事|回忆|什么事|啥事|写过|日记|约了|约过|谈过|讲过|玩了)"
)

_CN_DIGIT_MAP: dict[str, int] = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}

_RECENT_N_DAYS_RE = re.compile(r"(?:最近|近)\s*(\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天")

# Present-state questions answered by <live_state> instead of stale daily trivia
_CURRENT_STATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "meal_status",
        re.compile(r"(?:吃晚饭了吗|吃午饭了吗|吃早饭了吗|吃早餐了吗|吃晚餐了吗|吃饭了吗|吃过了吗|吃饱了吗|饿不饿|饿了吗)"),
    ),
    (
        "activity_status",
        re.compile(r"(?:在干嘛|在干什么|在做什么|在忙什么|在忙吗|忙不忙|现在忙吗|此刻在做什么)"),
    ),
    (
        "condition_status",
        re.compile(r"(?:累不累|困不困|冷不冷|热不热|睡了吗|醒了吗|起床了吗|睡醒了吗|还在睡吗|精神吗)"),
    ),
    (
        "location_status",
        re.compile(r"(?:现在在哪里|现在在哪|你在哪(?:里|儿)?|此刻在哪|在哪个房间)"),
    ),
)

# Continuation / open-loop follow-ups
_OPEN_LOOP_RE = re.compile(
    r"(?:刚才(?:说的|聊的|那个|那件事|提到)|继续(?:说|讲|聊)?|后来呢|后来怎么(?:样)?|上次那个|上次说的|上次聊的"
    r"|接着说|接着讲|接着聊|然后呢|那件事后来|怎么样了|后续呢|还没说完|上次答应|之前约好)"
)

# Pure low-info tokens (after stripping punctuation & trailing modal particles)
_PUNCT_STRIP_RE = re.compile(r"[\s\.,!?;:~～，。！？；：、…·\-—_()（）\[\]【】\"'“”‘’❤️💕🥰😘😊😂🤣👍✨🌸]+")

_LOW_INFO_TOKENS: tuple[str, ...] = (
    "哈哈哈",
    "哈哈",
    "嘻嘻",
    "嘿嘿",
    "呵呵",
    "嗯嗯",
    "嗯呐",
    "嗯哼",
    "嗯",
    "哦哦",
    "噢噢",
    "哦",
    "噢",
    "好滴",
    "好哒",
    "好呀",
    "好耶",
    "好的",
    "好呢",
    "好嘛",
    "好吧",
    "好",
    "行的",
    "行呀",
    "行",
    "可以",
    "ok",
    "okay",
    "摸摸头",
    "揉揉头",
    "摸摸",
    "揉揉",
    "贴贴",
    "抱抱",
    "蹭蹭",
    "亲亲",
    "拍拍",
    "举高高",
    "么么哒",
    "么么",
    "mua",
    "晚安",
    "早安",
    "早上好",
    "午安",
    "晚上好",
    "拜拜",
    "再见",
    "收到",
    "明白",
    "懂了",
    "知道了",
    "谢谢",
    "谢啦",
    "辛苦了",
    "爱你",
    "想你",
    "真乖",
    "乖乖",
    "乖",
    "真棒",
    "厉害",
    "略略略",
    "呜呜",
    "哼",
    "哇",
    "呀",
    "哈",
)

# Sort longest first so greedy full-consumption works reliably
_LOW_INFO_CONSUME_RE = re.compile(
    r"^(?:"
    + "|".join(re.escape(tok) for tok in sorted(_LOW_INFO_TOKENS, key=len, reverse=True))
    + r"|[啊呀呢啦嘛喔哦哈哇诶~～])+$",
    re.IGNORECASE,
)


def _resolve_tz(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        logger.warning("Invalid timezone %r in turn_router; falling back to Asia/Shanghai", tz_name)
        return ZoneInfo("Asia/Shanghai")


def _parse_cn_or_int(raw: str) -> int | None:
    if raw.isdigit():
        return int(raw)
    if raw in _CN_DIGIT_MAP:
        return _CN_DIGIT_MAP[raw]
    if raw.startswith("十") and len(raw) == 2 and raw[1] in _CN_DIGIT_MAP:
        return 10 + _CN_DIGIT_MAP[raw[1]]
    if len(raw) == 2 and raw[0] in _CN_DIGIT_MAP and raw[1] == "十":
        return _CN_DIGIT_MAP[raw[0]] * 10
    if len(raw) == 3 and raw[0] in _CN_DIGIT_MAP and raw[1] == "十" and raw[2] in _CN_DIGIT_MAP:
        return _CN_DIGIT_MAP[raw[0]] * 10 + _CN_DIGIT_MAP[raw[2]]
    return None


def _to_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _local_day_bounds_utc(start_date: date, end_date: date, tz: ZoneInfo) -> tuple[str, str]:
    start_local = datetime.combine(start_date, time(0, 0, 0), tzinfo=tz)
    end_local = datetime.combine(end_date, time(23, 59, 59), tzinfo=tz)
    return _to_utc_iso(start_local), _to_utc_iso(end_local)


def _extract_time_window(
    text: str,
    *,
    now_local: datetime,
    tz: ZoneInfo,
) -> tuple[str, str, str, str] | None:
    """Detect Chinese relative time window + retrospective cue.

    Returns `(window_start_utc, window_end_utc, window_label, matched_signal)` or None.
    """
    if not _TIME_RETROSPECTIVE_CUE_RE.search(text):
        return None

    today = now_local.date()

    # Specific multi-day expressions first
    m_recent = _RECENT_N_DAYS_RE.search(text)
    if m_recent:
        n_days = _parse_cn_or_int(m_recent.group(1))
        if n_days is not None and 1 <= n_days <= 90:
            start_d = today - timedelta(days=n_days - 1)
            start_local = datetime.combine(start_d, time(0, 0, 0), tzinfo=tz)
            return (
                _to_utc_iso(start_local),
                _to_utc_iso(now_local),
                f"最近{n_days}天（{start_d.isoformat()} 至 {today.isoformat()}）",
                m_recent.group(0),
            )

    if "大前天" in text:
        target = today - timedelta(days=3)
        s_utc, e_utc = _local_day_bounds_utc(target, target, tz)
        return s_utc, e_utc, f"大前天（{target.isoformat()}）", "大前天"

    if "前天" in text:
        target = today - timedelta(days=2)
        s_utc, e_utc = _local_day_bounds_utc(target, target, tz)
        return s_utc, e_utc, f"前天（{target.isoformat()}）", "前天"

    if "昨天" in text or "昨日" in text:
        target = today - timedelta(days=1)
        s_utc, e_utc = _local_day_bounds_utc(target, target, tz)
        return s_utc, e_utc, f"昨天（{target.isoformat()}）", "昨天"

    if "这几天" in text or "最近几天" in text or "前几天" in text:
        start_d = today - timedelta(days=3)
        start_local = datetime.combine(start_d, time(0, 0, 0), tzinfo=tz)
        return (
            _to_utc_iso(start_local),
            _to_utc_iso(now_local),
            f"这几天（{start_d.isoformat()} 至 {today.isoformat()}）",
            "这几天",
        )

    if "上周" in text or "上星期" in text or "上礼拜" in text:
        this_monday = today - timedelta(days=today.weekday())
        last_monday = this_monday - timedelta(days=7)
        last_sunday = this_monday - timedelta(days=1)
        s_utc, e_utc = _local_day_bounds_utc(last_monday, last_sunday, tz)
        return (
            s_utc,
            e_utc,
            f"上周（{last_monday.isoformat()} 至 {last_sunday.isoformat()}）",
            "上周",
        )

    if "本周" in text or "这周" in text or "这星期" in text or "这礼拜" in text:
        this_monday = today - timedelta(days=today.weekday())
        start_local = datetime.combine(this_monday, time(0, 0, 0), tzinfo=tz)
        return (
            _to_utc_iso(start_local),
            _to_utc_iso(now_local),
            f"本周（{this_monday.isoformat()} 至今）",
            "本周",
        )

    if "上个月" in text or "上月" in text:
        if today.month == 1:
            prev_year, prev_month = today.year - 1, 12
        else:
            prev_year, prev_month = today.year, today.month - 1
        last_day = calendar.monthrange(prev_year, prev_month)[1]
        start_d = date(prev_year, prev_month, 1)
        end_d = date(prev_year, prev_month, last_day)
        s_utc, e_utc = _local_day_bounds_utc(start_d, end_d, tz)
        return (
            s_utc,
            e_utc,
            f"上个月（{start_d.isoformat()} 至 {end_d.isoformat()}）",
            "上个月",
        )

    if "本月" in text or "这个月" in text:
        start_d = date(today.year, today.month, 1)
        start_local = datetime.combine(start_d, time(0, 0, 0), tzinfo=tz)
        return (
            _to_utc_iso(start_local),
            _to_utc_iso(now_local),
            f"本月（{start_d.isoformat()} 至今）",
            "本月",
        )

    if "今天" in text or "今日" in text:
        start_local = datetime.combine(today, time(0, 0, 0), tzinfo=tz)
        return (
            _to_utc_iso(start_local),
            _to_utc_iso(now_local),
            f"今天（{today.isoformat()}）",
            "今天",
        )

    return None


def _is_low_info_turn(text: str) -> tuple[bool, str]:
    cleaned = _PUNCT_STRIP_RE.sub("", text).strip()
    if not cleaned:
        return True, "empty_or_punctuation_only"
    if len(cleaned) <= 12 and _LOW_INFO_CONSUME_RE.fullmatch(cleaned):
        return True, f"low_info:{cleaned}"
    return False, ""


def route_turn(
    text: str,
    *,
    tz_name: str = "Asia/Shanghai",
    now_utc: datetime | None = None,
) -> TurnRouteDecision:
    """0ms local turn router classifying incoming user text into a retrieval policy."""
    raw = text or ""
    trimmed = raw.strip()
    if not trimmed:
        return TurnRouteDecision(
            route_layer="skip_low_info",
            reason="empty_input",
            matched_signals=["empty"],
        )

    if now_utc is None:
        now_dt = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_dt = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_dt = now_utc.astimezone(timezone.utc)

    tz = _resolve_tz(tz_name)
    now_local = now_dt.astimezone(tz)
    strong_cue = bool(_STRONG_RECALL_RE.search(trimmed))

    # 1. Correction / preference update / explicit remember / taboo
    corr_signals: list[str] = []
    for sig_name, pat in _CORRECTION_EXPLICIT_PATTERNS:
        m = pat.search(trimmed)
        if m:
            corr_signals.append(f"{sig_name}:{m.group(0).strip()}")
    if corr_signals:
        return TurnRouteDecision(
            route_layer="correction_or_explicit",
            reason="detected_correction_or_explicit_memory_intent",
            strong_recall_cue=strong_cue,
            should_curate=True,
            matched_signals=corr_signals,
        )

    # 2. Chinese relative time-window retrospective query
    tw = _extract_time_window(trimmed, now_local=now_local, tz=tz)
    if tw is not None:
        start_utc, end_utc, label, sig = tw
        return TurnRouteDecision(
            route_layer="time_window",
            reason="matched_relative_time_window_query",
            window_start_utc=start_utc,
            window_end_utc=end_utc,
            window_label=label,
            strong_recall_cue=strong_cue,
            matched_signals=[sig],
        )

    # 3. Present-state guard (unless explicitly asking about long-term memory)
    if not strong_cue:
        state_signals: list[str] = []
        for sig_name, pat in _CURRENT_STATE_PATTERNS:
            m = pat.search(trimmed)
            if m:
                state_signals.append(f"{sig_name}:{m.group(0)}")
        if state_signals:
            return TurnRouteDecision(
                route_layer="current_state_guard",
                reason="present_state_question_handled_by_live_state",
                strong_recall_cue=False,
                matched_signals=state_signals,
            )

    # 4. Open-loop / continuation follow-up
    m_loop = _OPEN_LOOP_RE.search(trimmed)
    if m_loop:
        return TurnRouteDecision(
            route_layer="open_loop_followup",
            reason="continuation_or_open_loop_cue",
            strong_recall_cue=strong_cue,
            matched_signals=[m_loop.group(0)],
        )

    # 5. Low-info short reply / affectionate gesture suppression
    is_low, low_sig = _is_low_info_turn(trimmed)
    if is_low:
        return TurnRouteDecision(
            route_layer="skip_low_info",
            reason="low_info_or_pure_affection_turn",
            strong_recall_cue=False,
            matched_signals=[low_sig],
        )

    # 6. Standard hybrid recall
    signals = ["strong_recall_cue"] if strong_cue else []
    return TurnRouteDecision(
        route_layer="standard_recall",
        reason="standard_hybrid_recall",
        strong_recall_cue=strong_cue,
        matched_signals=signals,
    )

