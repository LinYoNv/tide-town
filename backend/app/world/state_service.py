"""Lightweight 0ms emotion-attribution state machine, half-life decay, care warmth, and prompt clipping."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from app.config import AppError, Settings
from app.db.database import Database
from app.world.rest_gate import is_sleep_gate_enabled

logger = logging.getLogger(__name__)

MOOD_BASELINE: float = 6.0
MOOD_MIN: float = 1.0
MOOD_MAX: float = 10.0
MAX_MOOD_DELTA: float = 1.5
MOOD_HALF_LIFE_MINUTES: float = 90.0

DEFAULT_ENERGY: int = 80
ENERGY_MIN: int = 0
ENERGY_MAX: int = 100
MAX_CONDITIONS: int = 16

CARE_WARMTH_LABEL: str = "被你照顾后的回暖余温"
CARE_WARMTH_HOURS: float = 5.0  # Strictly inside 4~6h window
SELF_DEPRECATION_CARE_LABEL: str = "想安慰有点低落的你"
SELF_DEPRECATION_CARE_HOURS: float = 3.0

_CONDITION_WHISPER_MAP: dict[str, str] = {
    CARE_WARMTH_LABEL: "被你照顾后暖暖的",
    SELF_DEPRECATION_CARE_LABEL: "悄悄记挂着想安慰你",
}
_DIGIT_RE = re.compile(r"\d")
_WHISPER_MAX_CHARS: int = 24
_MOOD_WHISPER_HIGH_DELTA: float = 0.8
_MOOD_WHISPER_STRONG_DELTA: float = 1.6
_MOOD_WHISPER_LOW_JOY: float = 4.8
_MOOD_WHISPER_VERY_LOW_JOY: float = 4.2

_MOOD_AXES: tuple[str, ...] = ("mood_joy", "mood_anger", "mood_sorrow", "mood_fear")

VALID_DECISION_EMOTION_CATEGORIES: frozenset[str] = frozenset(
    {
        "neutral",
        "third_party_vent",
        "user_self_deprecation",
        "apology",
        "user_care",
        "direct_to_char_negative",
        "direct_to_char_positive",
        "playful_teasing",
    }
)
_EMOTION_INTENSITY_MULTIPLIERS: dict[str, float] = {
    "mild": 0.6,
    "moderate": 1.0,
    "strong": 1.35,
}

# --- 0ms Local Attribution Patterns ---

_CODE_OR_ERROR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("code_fence", re.compile(r"```")),
    ("traceback", re.compile(r"traceback\s*\(most recent call last\)", re.IGNORECASE)),
    (
        "named_exception",
        re.compile(
            r"\b(?:ValueError|TypeError|KeyError|AttributeError|IndexError|RuntimeError|"
            r"SyntaxError|ImportError|ModuleNotFoundError|NameError|ZeroDivisionError|"
            r"AssertionError|OSError|IOError|FileNotFoundError|PermissionError|TimeoutError|"
            r"ConnectionError|MemoryError|RecursionError|NullPointerException|"
            r"ReferenceError|RangeError|Segfault|Segmentation fault)\b",
            re.IGNORECASE,
        ),
    ),
    ("error_colon", re.compile(r"(?:^|[\s(\[])(?:[A-Za-z_]*Error|[A-Za-z_]*Exception)\s*:", re.MULTILINE)),
    ("http_error", re.compile(r"\bHTTP\s*[45]\d{2}\b|\b(?:status|code|错误码|状态码)\s*[:=]?\s*[45]\d{2}\b", re.IGNORECASE)),
    ("stack_line", re.compile(r'File\s+"[^"]+",\s+line\s+\d+|^\s*at\s+[\w.$<>]+\([^\n]*:\d+', re.MULTILINE)),
    ("caused_by", re.compile(r"\bCaused by:\s+|\bexit code\s+[1-9]\d*", re.IGNORECASE)),
)

_QUOTED_SEGMENTS_RE = re.compile(r'[“"「『][^”"」』]{1,200}[”"」』]')

_THIRD_PARTY_SUBJECT_RE = re.compile(
    r"(?:老板|上司|领导|主管|经理|同事|甲方|客户|乙方|HR|快递|外卖|物业|房东|"
    r"地铁|公交|堵车|司机|游戏队友|队友|同学|导师|教授|老师|班主任|亲戚|邻居|"
    r"路人|店员|客服|黄牛|骗子|前任|公司|加班|调休|通勤|朋友说|同学说|同事说|"
    r"老板说|人家说|别人说|别人骂|他说|她说|他们说|那个人|那家伙|他真|她真|他太|她太|"
    r"破电脑|破手机|断网)"
)

_VENT_SENTIMENT_RE = re.compile(
    r"(?:烦|讨厌|气死|气人|恶心|傻逼|无语|离谱|坑|累死|崩溃|骂|委屈|"
    r"受不了|糟糕|差劲|倒霉|疯了|抓狂|逼我|催我|甩锅|画饼|PUA|摆烂|真蠢|真笨|烂透)"
)

_QUOTE_REPORT_RE = re.compile(r"(?:他说|她说|他们说|别人说|别人骂|朋友说|同事说|老板说|转述|原话|跟我说|吐槽)")

_DIRECT_NEG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"你(?:真|好|太|怎么这么|也太|真是)?(?:烦|讨厌|蠢|笨|没用|差劲|无聊|恶心|坏|过分|冷漠)"),
    re.compile(r"(?:讨厌|烦死|恨死|受够|懒得理|不想理|不想看见|不想和|别烦|少管)你"),
    re.compile(r"(?:你给我|你快|请你)?闭嘴|你滚|滚开|离我远点|别理我|别说话了|你别说话"),
    re.compile(r"关你什么事|用不着你管|你懂个屁|你有什么用|真后悔认识你|别来烦我"),
)

_USER_SELF_DEPRECATION_RE = re.compile(
    r"(?:我(?:好|真|太|怎么这么)?(?:蠢|笨|菜|失败|差劲|糟糕|丢人|废|没用|讨厌自己|嫌弃自己)|"
    r"真没用|好没用|太没用|我是废物|像个废物|我什么都做不好|嫌弃自己|讨厌自己)"
)

_APOLOGY_RE = re.compile(
    r"(?:对不起|抱歉|我错了|是我错了|别生气|别生我气|原谅我|消消气|不气了|"
    r"向你道歉|给你道歉|是我不好|我态度不好|刚才冲动了|是我说重了|哄哄你|别难过了|别难过啦)"
)

_USER_CARE_RE = re.compile(
    r"(?:多喝热水|多喝温水|喝点热的|早点休息|早点睡|别着凉|注意保暖|多穿点|别冻着|"
    r"抱抱|揉揉|摸摸头|辛苦了|辛苦啦|别熬夜|盖好被子|盖紧被子|照顾好自己|记得吃饭|按时吃饭|"
    r"别太累|休息一下|给你暖暖|暖暖手|心疼你|注意身体|别感冒|"
    r"披件衣服|别淋雨|记得带伞|热牛奶|泡杯热茶|煮碗面|靠在我肩上|好好歇着|别硬撑|累了就歇|睡个好觉|擦擦头发|吹干头发)"
)

_DIRECT_POS_RE = re.compile(
    r"(?:喜欢你|好喜欢|最喜欢你|爱你|你真好|你最好了|你好棒|你真棒|你真可爱|你好可爱|超可爱|"
    r"好开心|真开心|谢谢你|感谢你|有你真好|想你了|好想你|想见你|好想见你|夸夸你|"
    r"你真厉害|你真贴心|你真温柔|好温柔|陪着你真好|遇见你真好|和你在一起真好|"
    r"贴贴|亲亲|蹭蹭|真好看|好好看|真暖心|晚安好梦|真让人安心|和你聊天真开心)"
)


@dataclass(frozen=True, slots=True)
class EmotionAttribution:
    """Zero-millisecond rule classification of who/what the user's message targets."""

    category: str
    reason: str
    matched_signals: tuple[str, ...] = ()


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _to_iso(dt: datetime) -> str:
    return _ensure_utc(dt).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_iso(raw: str | None, fallback: datetime) -> datetime:
    if not raw:
        return fallback
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        logger.warning("Failed to parse ISO timestamp %r, using fallback", raw)
        return fallback
    return _ensure_utc(parsed)


def _has_direct_negative(text: str) -> list[str]:
    hits: list[str] = []
    for pat in _DIRECT_NEG_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def classify_emotion_target(text: str) -> EmotionAttribution:
    """Classify user utterance target in 0ms without any LLM call."""
    raw = text or ""
    if not raw.strip():
        return EmotionAttribution(category="neutral", reason="empty_text")

    # 1. Code blocks / tracebacks / error logs -> strictly 0 emotional harm
    code_hits: list[str] = []
    for sig_name, pat in _CODE_OR_ERROR_PATTERNS:
        if pat.search(raw):
            code_hits.append(sig_name)
    if code_hits:
        return EmotionAttribution(
            category="code_or_error",
            reason="code_or_error_detected_zero_harm",
            matched_signals=tuple(code_hits),
        )

    # Strip quoted speech before checking whether the user directly attacks the character
    unquoted = _QUOTED_SEGMENTS_RE.sub(" ", raw)
    direct_neg_outside_quotes = _has_direct_negative(unquoted)

    # 2. Third-party venting or quoted third-party speech (unless directly blaming character outside quotes)
    has_quotes = bool(_QUOTED_SEGMENTS_RE.search(raw))
    quote_report = _QUOTE_REPORT_RE.search(unquoted)
    if has_quotes and quote_report and not direct_neg_outside_quotes:
        return EmotionAttribution(
            category="third_party_vent",
            reason="quoted_third_party_speech_zero_harm",
            matched_signals=(quote_report.group(0),),
        )

    third_party_match = _THIRD_PARTY_SUBJECT_RE.search(unquoted)
    vent_match = _VENT_SENTIMENT_RE.search(unquoted)
    if third_party_match and vent_match and not direct_neg_outside_quotes:
        return EmotionAttribution(
            category="third_party_vent",
            reason="third_party_vent_zero_harm",
            matched_signals=(third_party_match.group(0), vent_match.group(0)),
        )

    # 3. User self-deprecation -> does not hurt character; elicits gentle care condition
    self_dep = _USER_SELF_DEPRECATION_RE.search(unquoted)
    if self_dep and not direct_neg_outside_quotes:
        return EmotionAttribution(
            category="user_self_deprecation",
            reason="user_self_deprecation_trigger_care",
            matched_signals=(self_dep.group(0),),
        )

    # 4. Apology / soothing -> prioritize clearing negative mood residue
    apology_match = _APOLOGY_RE.search(unquoted)
    if apology_match and not direct_neg_outside_quotes:
        return EmotionAttribution(
            category="apology",
            reason="user_apology_reduce_negative_first",
            matched_signals=(apology_match.group(0),),
        )

    # 5. User care / warmth -> accelerate negative recovery + energy + 5h warm condition
    care_match = _USER_CARE_RE.search(unquoted)
    if care_match and not direct_neg_outside_quotes:
        return EmotionAttribution(
            category="user_care",
            reason="user_care_accelerate_recovery_and_warmth",
            matched_signals=(care_match.group(0),),
        )

    # 6. Explicit direct-to-character negative criticism / hostility
    if direct_neg_outside_quotes:
        return EmotionAttribution(
            category="direct_to_char_negative",
            reason="direct_negative_to_character",
            matched_signals=tuple(direct_neg_outside_quotes),
        )

    # 7. Direct positive affection / praise
    pos_match = _DIRECT_POS_RE.search(unquoted)
    if pos_match:
        return EmotionAttribution(
            category="direct_to_char_positive",
            reason="direct_positive_to_character",
            matched_signals=(pos_match.group(0),),
        )

    return EmotionAttribution(category="neutral", reason="ordinary_chat")


def _parse_conditions(raw_json: str | None) -> list[dict[str, Any]]:
    if not raw_json:
        return []
    try:
        parsed = json.loads(raw_json)
    except (ValueError, TypeError):
        logger.warning("Corrupted conditions_json detected; resetting to empty list")
        return []
    if not isinstance(parsed, list):
        return []
    return [c for c in parsed if isinstance(c, dict) and c.get("label")]


def _prune_expired_conditions(conditions: list[dict[str, Any]], now_dt: datetime) -> list[dict[str, Any]]:
    active: list[dict[str, Any]] = []
    for cond in conditions:
        exp_raw = cond.get("expires_at")
        if not exp_raw:
            active.append(cond)
            continue
        exp_dt = _parse_iso(str(exp_raw), fallback=now_dt - timedelta(seconds=1))
        if exp_dt > now_dt:
            active.append(cond)
    return active[:MAX_CONDITIONS]


def _upsert_condition(
    conditions: list[dict[str, Any]],
    new_cond: dict[str, Any],
) -> list[dict[str, Any]]:
    label = str(new_cond["label"])
    updated = [c for c in conditions if str(c.get("label")) != label]
    updated.append(new_cond)
    if len(updated) > MAX_CONDITIONS:
        updated = updated[-MAX_CONDITIONS:]
    return updated


def _row_field(row: Any, key: str, default: Any = None) -> Any:
    if row is None:
        return default
    if isinstance(row, dict):
        return row.get(key, default)
    if hasattr(row, "keys"):
        try:
            if key in row.keys():
                val = row[key]
                return default if val is None else val
        except Exception:
            return default
    return getattr(row, key, default)


def _safe_float(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def format_mood_whisper(state_row: Any, *, now: datetime | None = None) -> str | None:
    """Return a concise, poetic, strictly digit-free Chinese mood whisper, or None near baseline.

    Priority:
    1. Most recent non-expired active condition from ``conditions`` / ``conditions_json``
       (mapped to a soft poetic short tag; any digit-bearing label is skipped to preserve
       the zero-number guarantee).
    2. Subtle qualitative Chinese mood whisper only when one of the 4 mood axes clearly
       deviates from ``MOOD_BASELINE`` (6.0). Near baseline returns ``None``.
    """
    if state_row is None:
        return None

    now_dt = _ensure_utc(now)
    raw_conds = _row_field(state_row, "conditions")
    if isinstance(raw_conds, list):
        conds = [c for c in raw_conds if isinstance(c, dict) and c.get("label")]
    else:
        conds = _parse_conditions(_row_field(state_row, "conditions_json"))

    active_conds = _prune_expired_conditions(conds, now_dt)
    for cond in reversed(active_conds):
        raw_label = str(cond.get("label") or "").strip()
        if not raw_label:
            continue
        mapped = _CONDITION_WHISPER_MAP.get(raw_label, raw_label)
        cleaned = re.sub(r"\s+", " ", mapped).strip()
        if not cleaned or _DIGIT_RE.search(cleaned):
            continue
        if len(cleaned) > _WHISPER_MAX_CHARS:
            return cleaned[: _WHISPER_MAX_CHARS - 1].rstrip("，、；：,. ") + "…"
        return cleaned

    joy = _safe_float(_row_field(state_row, "mood_joy"), MOOD_BASELINE)
    anger = _safe_float(_row_field(state_row, "mood_anger"), MOOD_BASELINE)
    sorrow = _safe_float(_row_field(state_row, "mood_sorrow"), MOOD_BASELINE)
    fear = _safe_float(_row_field(state_row, "mood_fear"), MOOD_BASELINE)

    high_thresh = MOOD_BASELINE + _MOOD_WHISPER_HIGH_DELTA
    strong_thresh = MOOD_BASELINE + _MOOD_WHISPER_STRONG_DELTA

    # Prioritize clearly elevated emotional tension by dominant deviation.
    neg_candidates: list[tuple[float, str]] = []
    if anger >= strong_thresh:
        neg_candidates.append((anger - MOOD_BASELINE, "心里还存着一点小别扭"))
    elif anger >= high_thresh:
        neg_candidates.append((anger - MOOD_BASELINE, "语气里悄悄带着点小脾气"))

    if sorrow >= strong_thresh:
        neg_candidates.append((sorrow - MOOD_BASELINE, "眼底泛着一点轻浅的委屈"))
    elif sorrow >= high_thresh:
        neg_candidates.append((sorrow - MOOD_BASELINE, "心里似乎落了一点小失落"))

    if fear >= strong_thresh:
        neg_candidates.append((fear - MOOD_BASELINE, "心头轻轻悬着一丝不安"))
    elif fear >= high_thresh:
        neg_candidates.append((fear - MOOD_BASELINE, "隐约带着一点点小忐忑"))

    if neg_candidates:
        neg_candidates.sort(key=lambda item: item[0], reverse=True)
        return neg_candidates[0][1]

    if joy >= strong_thresh:
        return "眉眼间漾着明朗的欢喜"
    if joy >= high_thresh:
        return "唇角带着轻轻扬起的暖意"
    if joy <= _MOOD_WHISPER_VERY_LOW_JOY:
        return "安静得有些提不起兴致"
    if joy <= _MOOD_WHISPER_LOW_JOY:
        return "窝在角落里有点小小犯懒"

    return None


class StateService:
    """Manages character mood, energy, short-term conditions, decay, and input_epoch fences."""

    format_mood_whisper = staticmethod(format_mood_whisper)

    def __init__(
        self,
        db: Database,
        settings: Settings,
        decision_client: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.decision_client = decision_client

    async def _ensure_state_row(self, character_id: str, now_dt: datetime | None = None) -> dict[str, Any]:
        row = await self.db.fetchone(
            "SELECT * FROM character_states WHERE character_id = ?",
            (character_id,),
        )
        if row is not None:
            return self._row_to_dict(row)

        char_row = await self.db.fetchone("SELECT id FROM characters WHERE id = ?", (character_id,))
        if char_row is None:
            raise AppError(
                "ERR_CHARACTER_NOT_FOUND",
                f"角色不存在：{character_id}",
                status_code=404,
                detail={"character_id": character_id},
            )

        now_iso = _to_iso(_ensure_utc(now_dt))
        async with self.db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT OR IGNORE INTO character_states (
                  character_id, room_id, activity_text, activity_basis,
                  energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
                  mood_updated_at, sleep_state, busy_until, conditions_json,
                  input_epoch, updated_at
                )
                VALUES (?, NULL, '', 'planned', ?, ?, ?, ?, ?, ?, 'awake', NULL, '[]', 0, ?)
                """,
                (
                    character_id,
                    DEFAULT_ENERGY,
                    MOOD_BASELINE,
                    MOOD_BASELINE,
                    MOOD_BASELINE,
                    MOOD_BASELINE,
                    now_iso,
                    now_iso,
                ),
            )

        fresh = await self.db.fetchone(
            "SELECT * FROM character_states WHERE character_id = ?",
            (character_id,),
        )
        assert fresh is not None
        return self._row_to_dict(fresh)

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        conditions = _parse_conditions(row["conditions_json"])
        return {
            "character_id": row["character_id"],
            "room_id": row["room_id"],
            "activity_text": row["activity_text"],
            "activity_basis": row["activity_basis"],
            "energy": int(row["energy"]),
            "mood_joy": float(row["mood_joy"]),
            "mood_anger": float(row["mood_anger"]),
            "mood_sorrow": float(row["mood_sorrow"]),
            "mood_fear": float(row["mood_fear"]),
            "mood_updated_at": row["mood_updated_at"],
            "sleep_state": row["sleep_state"],
            "busy_until": row["busy_until"],
            "conditions_json": row["conditions_json"],
            "conditions": conditions,
            "input_epoch": int(row["input_epoch"]),
            "updated_at": row["updated_at"],
        }

    async def get_state(self, character_id: str) -> dict[str, Any]:
        """Fetch character state, auto-initializing baseline row (6.0 / energy 80) if absent."""
        return await self._ensure_state_row(character_id)

    async def settle_interaction(
        self,
        character_id: str,
        user_text: str,
        now: datetime | None = None,
        pre_emotion: Any = None,
    ) -> dict[str, Any]:
        """Settle 4-axis mood & short-term conditions for a user turn with 0ms attribution and <=1.5 clamp."""
        now_dt = _ensure_utc(now)
        now_iso = _to_iso(now_dt)
        state = await self._ensure_state_row(character_id, now_dt=now_dt)

        local_attr = classify_emotion_target(user_text)
        attr = local_attr
        intensity_scale = 1.0
        used_pre_emotion = False

        # Invariant: 0ms code_or_error zero-harm short-circuit NEVER gets overridden by any decision model.
        if local_attr.category == "code_or_error":
            if pre_emotion is not None:
                logger.info(
                    "Emotion attribution kept 0ms code_or_error zero-harm protection for character_id=%s "
                    "(ignoring pre_emotion category=%r)",
                    character_id,
                    _row_field(pre_emotion, "category"),
                )
        elif pre_emotion is not None:
            raw_cat = str(_row_field(pre_emotion, "category") or "").strip().lower()
            raw_intensity = str(_row_field(pre_emotion, "intensity") or "moderate").strip().lower()
            pre_trace_id = _row_field(pre_emotion, "trace_id")
            if raw_cat in VALID_DECISION_EMOTION_CATEGORIES:
                intensity_key = (
                    raw_intensity if raw_intensity in _EMOTION_INTENSITY_MULTIPLIERS else "moderate"
                )
                intensity_scale = _EMOTION_INTENSITY_MULTIPLIERS[intensity_key]
                attr = EmotionAttribution(
                    category=raw_cat,
                    reason=f"decision_model:{raw_cat}:{intensity_key}",
                    matched_signals=(),
                )
                used_pre_emotion = True
                logger.info(
                    "Emotion attribution applied decision verdict for character_id=%s category=%s "
                    "intensity=%s local_category=%s trace_id=%s",
                    character_id,
                    raw_cat,
                    intensity_key,
                    local_attr.category,
                    pre_trace_id,
                )
            else:
                logger.warning(
                    "Emotion attribution ignored invalid pre_emotion category=%r for character_id=%s; "
                    "falling back to local rule (%s)",
                    raw_cat,
                    character_id,
                    local_attr.category,
                )

        before = {
            "mood_joy": float(state["mood_joy"]),
            "mood_anger": float(state["mood_anger"]),
            "mood_sorrow": float(state["mood_sorrow"]),
            "mood_fear": float(state["mood_fear"]),
            "energy": int(state["energy"]),
        }

        raw_deltas: dict[str, float] = {axis: 0.0 for axis in _MOOD_AXES}
        energy_delta = 0
        added_conditions: list[dict[str, Any]] = []

        if attr.category in ("code_or_error", "third_party_vent", "neutral"):
            if attr.category != "neutral":
                logger.info(
                    "Emotion attribution suppressed harm for character_id=%s category=%s signals=%s",
                    character_id,
                    attr.category,
                    attr.matched_signals,
                )

        elif attr.category == "playful_teasing":
            # Gentle positive warmth (joy +0.35 * intensity), strictly zero anger/sorrow harm
            raw_deltas["mood_joy"] = 0.35 * intensity_scale

        elif attr.category == "user_self_deprecation":
            logger.info(
                "User self-deprecation detected for character_id=%s; skipping harm and adding care condition",
                character_id,
            )
            added_conditions.append(
                {
                    "label": SELF_DEPRECATION_CARE_LABEL,
                    "category": "empathy",
                    "created_at": now_iso,
                    "expires_at": _to_iso(now_dt + timedelta(hours=SELF_DEPRECATION_CARE_HOURS)),
                }
            )

        elif attr.category == "apology":
            # Prioritize draining existing anger/sorrow/fear above baseline (<=1.5 per turn),
            # keep joy increase restrained so character cools down naturally instead of snapping sweet.
            has_residual_negative = (
                before["mood_anger"] > MOOD_BASELINE + 0.1
                or before["mood_sorrow"] > MOOD_BASELINE + 0.1
                or before["mood_fear"] > MOOD_BASELINE + 0.1
            )
            for neg_axis in ("mood_anger", "mood_sorrow", "mood_fear"):
                excess = before[neg_axis] - MOOD_BASELINE
                if excess > 0.0:
                    base_step = max(excess * 0.7, min(excess, 0.8))
                    step = min(MAX_MOOD_DELTA, min(excess, base_step * intensity_scale))
                    raw_deltas[neg_axis] = -step
            raw_deltas["mood_joy"] = (0.15 if has_residual_negative else 0.3) * intensity_scale

        elif attr.category == "user_care":
            # Accelerate recovery of negative moods toward baseline 6.0 + gentle joy & energy recovery + 5h warmth
            for neg_axis in ("mood_anger", "mood_sorrow", "mood_fear"):
                excess = before[neg_axis] - MOOD_BASELINE
                if excess > 0.0:
                    base_step = max(excess * 0.55, min(excess, 0.6))
                    step = min(MAX_MOOD_DELTA, min(excess, base_step * intensity_scale))
                    raw_deltas[neg_axis] = -step
            joy_deficit = max(0.0, MOOD_BASELINE - before["mood_joy"])
            raw_deltas["mood_joy"] = min(MAX_MOOD_DELTA, (joy_deficit * 0.5 + 0.4) * intensity_scale)
            energy_delta = max(1, int(round(5 * intensity_scale)))
            added_conditions.append(
                {
                    "label": CARE_WARMTH_LABEL,
                    "category": "care_warmth",
                    "created_at": now_iso,
                    "expires_at": _to_iso(now_dt + timedelta(hours=CARE_WARMTH_HOURS)),
                }
            )

        elif attr.category == "direct_to_char_negative":
            if used_pre_emotion:
                raw_deltas["mood_anger"] = 1.0 * intensity_scale
                raw_deltas["mood_sorrow"] = 0.6 * intensity_scale
                raw_deltas["mood_joy"] = -0.6 * intensity_scale
            else:
                intensity = min(len(attr.matched_signals), 2)
                raw_deltas["mood_anger"] = 1.0 if intensity == 1 else 1.3
                raw_deltas["mood_sorrow"] = 0.6 if intensity == 1 else 0.9
                raw_deltas["mood_joy"] = -0.6 if intensity == 1 else -0.9

        elif attr.category == "direct_to_char_positive":
            raw_deltas["mood_joy"] = 0.8 * intensity_scale
            for neg_axis in ("mood_anger", "mood_sorrow", "mood_fear"):
                excess = before[neg_axis] - MOOD_BASELINE
                if excess > 0.0:
                    raw_deltas[neg_axis] = -min(0.3 * intensity_scale, excess)

        # Enforce strict single-turn step clamp |delta| <= 1.5 and value range [1.0, 10.0]
        after: dict[str, Any] = {}
        applied_deltas: dict[str, Any] = {}
        for axis in _MOOD_AXES:
            clamped_delta = _clamp(raw_deltas[axis], -MAX_MOOD_DELTA, MAX_MOOD_DELTA)
            if abs(raw_deltas[axis]) > MAX_MOOD_DELTA:
                logger.info(
                    "Clamped mood delta for character_id=%s axis=%s raw=%.3f clamped=%.3f",
                    character_id,
                    axis,
                    raw_deltas[axis],
                    clamped_delta,
                )
            new_val = round(_clamp(before[axis] + clamped_delta, MOOD_MIN, MOOD_MAX), 4)
            after[axis] = new_val
            applied_deltas[axis] = round(new_val - before[axis], 4)

        new_energy = int(_clamp(before["energy"] + energy_delta, ENERGY_MIN, ENERGY_MAX))
        after["energy"] = new_energy
        applied_deltas["energy"] = new_energy - before["energy"]

        conditions = _prune_expired_conditions(state["conditions"], now_dt)
        for cond in added_conditions:
            conditions = _upsert_condition(conditions, cond)
        conditions_json = json.dumps(conditions, ensure_ascii=False)

        async with self.db.write_transaction() as conn:
            await conn.execute(
                """
                UPDATE character_states
                SET mood_joy = ?,
                    mood_anger = ?,
                    mood_sorrow = ?,
                    mood_fear = ?,
                    energy = ?,
                    conditions_json = ?,
                    mood_updated_at = ?,
                    updated_at = ?
                WHERE character_id = ?
                """,
                (
                    after["mood_joy"],
                    after["mood_anger"],
                    after["mood_sorrow"],
                    after["mood_fear"],
                    after["energy"],
                    conditions_json,
                    now_iso,
                    now_iso,
                    character_id,
                ),
            )

        return {
            "category": attr.category,
            "reason": attr.reason,
            "deltas": applied_deltas,
            "before": before,
            "after": after,
            "added_conditions": added_conditions,
        }

    async def decay_all_states(self, now: datetime | None = None) -> int:
        """Smoothly decay all characters' 4-axis moods toward 6.0 (90-min half-life), update energy, prune conditions."""
        now_dt = _ensure_utc(now)
        now_iso = _to_iso(now_dt)
        rows = await self.db.fetchall("SELECT * FROM character_states")
        if not rows:
            return 0

        updated_count = 0
        async with self.db.write_transaction() as conn:
            for row in rows:
                prev_dt = _parse_iso(row["mood_updated_at"] or row["updated_at"], fallback=now_dt)
                elapsed_min = max(0.0, (now_dt - prev_dt).total_seconds() / 60.0)
                decay_factor = 0.5 ** (elapsed_min / MOOD_HALF_LIFE_MINUTES) if elapsed_min > 0.0 else 1.0

                new_moods: dict[str, float] = {}
                for axis in _MOOD_AXES:
                    old_val = float(row[axis])
                    decayed = MOOD_BASELINE + (old_val - MOOD_BASELINE) * decay_factor
                    new_moods[axis] = round(_clamp(decayed, MOOD_MIN, MOOD_MAX), 4)

                sleep_state = str(row["sleep_state"] or "awake")
                old_energy = int(row["energy"])
                if elapsed_min > 0.0:
                    elapsed_hours = elapsed_min / 60.0
                    if sleep_state == "asleep":
                        energy_rate = 12.0
                    elif sleep_state == "drowsy":
                        energy_rate = -1.0
                    else:
                        energy_rate = -3.0
                    new_energy = int(round(_clamp(old_energy + energy_rate * elapsed_hours, ENERGY_MIN, ENERGY_MAX)))
                else:
                    new_energy = old_energy

                active_conds = _prune_expired_conditions(_parse_conditions(row["conditions_json"]), now_dt)
                conds_json = json.dumps(active_conds, ensure_ascii=False)

                await conn.execute(
                    """
                    UPDATE character_states
                    SET mood_joy = ?,
                        mood_anger = ?,
                        mood_sorrow = ?,
                        mood_fear = ?,
                        energy = ?,
                        conditions_json = ?,
                        mood_updated_at = ?,
                        updated_at = ?
                    WHERE character_id = ?
                    """,
                    (
                        new_moods["mood_joy"],
                        new_moods["mood_anger"],
                        new_moods["mood_sorrow"],
                        new_moods["mood_fear"],
                        new_energy,
                        conds_json,
                        now_iso,
                        now_iso,
                        row["character_id"],
                    ),
                )
                updated_count += 1

        return updated_count

    async def format_state_for_prompt(
        self,
        character_id: str,
        *,
        include_care_context: bool = False,
        now: datetime | None = None,
    ) -> str:
        """Format natural-language mood & active conditions for prompts with ZERO raw numeric leaks."""
        now_dt = _ensure_utc(now)
        state = await self._ensure_state_row(character_id, now_dt=now_dt)

        joy = float(state["mood_joy"])
        anger = float(state["mood_anger"])
        sorrow = float(state["mood_sorrow"])
        fear = float(state["mood_fear"])
        energy = int(state["energy"])
        sleep_state = str(state["sleep_state"] or "awake")

        mood_phrases: list[str] = []
        if anger >= 7.5:
            mood_phrases.append("心里还带着些恼火，余气未消")
        elif anger >= 6.6:
            mood_phrases.append("隐约有些小脾气，语气略微闷着")

        if sorrow >= 7.5:
            mood_phrases.append("情绪有些低落委屈")
        elif sorrow >= 6.6:
            mood_phrases.append("心里微微有些失落")

        if fear >= 7.5:
            mood_phrases.append("有些不安与紧张")
        elif fear >= 6.6:
            mood_phrases.append("隐约有一点忐忑")

        if not mood_phrases:
            if joy >= 7.5:
                mood_phrases.append("心情明朗愉悦，语气轻快")
            elif joy >= 6.6:
                mood_phrases.append("心情不错，神态温和放松")
            elif joy <= 4.5:
                mood_phrases.append("兴致不算高，略显安静沉闷")
            else:
                mood_phrases.append("情绪平稳自然")

        segments: list[str] = [f"当前心境：{'，'.join(mood_phrases)}"]

        # Only surface qualitative fatigue/rest in explicit care context or genuinely drowsy/asleep state.
        # Never expose raw energy/mood numbers; when sleep_gate_enabled=False, avoid injecting contradictory
        # asleep-isolation status while the character is actively replying.
        sleep_gate_on = await is_sleep_gate_enabled(self.db)
        if sleep_state == "asleep" and sleep_gate_on:
            segments.append("作息状态：正在安睡休息")
        elif sleep_state == "drowsy":
            segments.append("作息状态：带着困意，准备歇息")
        elif include_care_context:
            if energy <= 30:
                segments.append("精神状态：略显疲惫，想好好缓口气")
            elif energy >= 75:
                segments.append("精神状态：精力还算充沛")
            else:
                segments.append("精神状态：精力平和")

        active_conds = _prune_expired_conditions(state["conditions"], now_dt)
        if active_conds:
            labels = [str(c["label"]).strip() for c in active_conds if str(c.get("label") or "").strip()]
            if labels:
                segments.append(f"近期心境余韵：{'、'.join(labels)}")

        return "；".join(segments)

    async def bump_input_epoch(self, character_id: str) -> int:
        """Atomically increment character_states.input_epoch and return the new epoch."""
        await self._ensure_state_row(character_id)
        now_iso = _to_iso(datetime.now(timezone.utc))
        async with self.db.write_transaction() as conn:
            await conn.execute(
                """
                UPDATE character_states
                SET input_epoch = input_epoch + 1, updated_at = ?
                WHERE character_id = ?
                """,
                (now_iso, character_id),
            )
            async with conn.execute(
                "SELECT input_epoch FROM character_states WHERE character_id = ?",
                (character_id,),
            ) as cur:
                row = await cur.fetchone()
        return int(row["input_epoch"]) if row is not None else 0

    async def get_input_epoch(self, character_id: str) -> int:
        """Return current input_epoch for character_id (initializing default state if needed)."""
        state = await self._ensure_state_row(character_id)
        return int(state["input_epoch"])
