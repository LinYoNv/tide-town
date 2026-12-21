"""Zero-LLM rule-based Chinese memory classifier, tokenizer, imprint detector, date resolver, and anti-pollution gate.

Covers:
- `tokenize_zh(text)` & `build_fts_query(query)` using jieba + stopword filtering (keeps negations)
- `classify_atom_type(content, hint)` + `default_durability(atom_type, tier, imprint_level)`
- `detect_imprint_level(content, importance, evidence_excerpt)` (strict dual-signal rule; no single-char misfires)
- `resolve_relative_dates(text, base_local_date)` (absolute YYYY-MM-DD normalization)
- `check_anti_pollution(content, raw_source_text)` (blocks third-party hearsay, transient states, joke instructions)
- `detect_polarity(content, explicit)` (affirm/negate with double-negation awareness)
- Canonical memory date helpers (`extract_explicit_event_date`, `extract_planned_target_date`,
  `extract_memory_date_tag`, `normalize_and_validate_event_time`)
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

try:
    import jieba

    jieba.setLogLevel(logging.WARNING)
    _HAS_JIEBA = True
except Exception:  # pragma: no cover - jieba is a declared dependency
    _HAS_JIEBA = False

logger = logging.getLogger(__name__)

VALID_ATOM_TYPES = frozenset({"planned", "episodic", "preference", "relational", "factual", "unknown"})
VALID_DURABILITIES = frozenset({"ephemeral", "short", "normal", "durable", "pinned"})
VALID_IMPRINT_LEVELS = frozenset({"normal", "important", "imprint"})
VALID_POLARITIES = frozenset({"affirm", "negate"})

# Stopwords for FTS5 tokenization — deliberately EXCLUDES negation words (不/没/别/讨厌/过敏)
_ZH_STOPWORDS = frozenset(
    {
        "的",
        "了",
        "呢",
        "吗",
        "啊",
        "呀",
        "哦",
        "噢",
        "吧",
        "嘛",
        "着",
        "过",
        "在",
        "是",
        "有",
        "和",
        "与",
        "或",
        "就",
        "都",
        "也",
        "还",
        "很",
        "挺",
        "蛮",
        "把",
        "被",
        "给",
        "从",
        "到",
        "为",
        "为了",
        "因为",
        "所以",
        "但是",
        "可是",
        "如果",
        "虽然",
        "而且",
        "并且",
        "以及",
        "这",
        "那",
        "这个",
        "那个",
        "这些",
        "那些",
        "什么",
        "啥",
        "怎么",
        "为什么",
        "哪个",
        "一下",
        "一点",
        "一些",
        "自己",
        "我们",
        "你们",
        "他们",
        "她们",
        "我",
        "你",
        "他",
        "她",
        "它",
    }
)

_TOKEN_CLEAN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")
_FTS_RESERVED = frozenset({"AND", "OR", "NOT", "NEAR"})

# ---------------------------------------------------------------------------
# 1. Chinese tokenization for memories.tokenized_content & FTS5 queries
# ---------------------------------------------------------------------------


def tokenize_zh(text: str) -> str:
    """Segment Chinese/English text with jieba, filter punctuation & stopwords, join by spaces."""
    if not text or not text.strip():
        return ""

    if _HAS_JIEBA:
        raw_tokens = jieba.lcut(text, cut_all=False)
    else:  # pragma: no cover
        raw_tokens = _TOKEN_CLEAN_RE.findall(text)

    kept: list[str] = []
    fallback: list[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip().lower()
        if not cleaned or not _TOKEN_CLEAN_RE.search(cleaned):
            continue
        # Extract pure alphanumeric / CJK spans inside token
        pieces = _TOKEN_CLEAN_RE.findall(cleaned)
        for piece in pieces:
            if not piece:
                continue
            fallback.append(piece)
            if piece in _ZH_STOPWORDS:
                continue
            # Keep single-char negation/important CJK cues, drop meaningless single ASCII chars
            if len(piece) == 1 and piece.isascii() and not piece.isdigit():
                continue
            kept.append(piece)

    tokens = kept if kept else fallback
    return " ".join(tokens)


def build_fts_query(query_text: str, *, max_terms: int = 16) -> str:
    """Build a safe SQLite FTS5 MATCH expression from user query text."""
    tokenized = tokenize_zh(query_text)
    if not tokenized:
        return ""

    seen: set[str] = set()
    terms: list[str] = []
    for tok in tokenized.split():
        safe = tok.replace('"', "").strip()
        if not safe or safe.upper() in _FTS_RESERVED or safe in seen:
            continue
        seen.add(safe)
        terms.append(f'"{safe}"')
        if len(terms) >= max_terms:
            break

    return " OR ".join(terms)


# ---------------------------------------------------------------------------
# 2. AtomType classification & five-tier durability mapping
# ---------------------------------------------------------------------------

_ATOM_TYPE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "planned",
        re.compile(
            r"(?:约定|计划|打算|准备去|要去|明天去|后天去|下周|到时候|一起去|答应(?:我|你|一起)|预约|提醒我|日程|周末去|下次一起)"
        ),
    ),
    (
        "preference",
        re.compile(
            r"(?:喜欢|爱吃|最爱|偏爱|讨厌|不吃|过敏|忌口|习惯|口味|爱好|受不了|钟爱|偏好|怕黑|怕虫|恐高|最烦|不爱吃|不喝|超爱)"
        ),
    ),
    (
        "relational",
        re.compile(
            r"(?:称呼|叫我|昵称|关系|承诺|誓言|拉钩|表白|告白|吵架|和好|信任|底线|界限|专属|只属于|一辈子|永远在一起|世界末日)"
        ),
    ),
    (
        "factual",
        re.compile(
            r"(?:住在|居住|工作|职业|专业|生日|年龄|老家|养了|领养|猫|狗|宠物|学校|公司|家里|名字叫|身高|血型|擅长|住在|搬家|搬到)"
        ),
    ),
    (
        "episodic",
        re.compile(
            r"(?:那天|昨天|前天|上次|一起去了|聊了|发生了|经历|遇见|散步|看了电影|做饭|去天台|下雨|第一次|逛街|聚餐|喝咖啡)"
        ),
    ),
)

DEFAULT_DURABILITY_BY_ATOM: dict[str, str] = {
    "planned": "short",
    "episodic": "normal",
    "preference": "durable",
    "relational": "durable",
    "factual": "durable",
    "unknown": "normal",
}


def classify_atom_type(content: str, hint: str | None = None) -> str:
    """Classify memory content into one of the 6 canonical AtomType values."""
    if hint:
        norm_hint = hint.strip().lower()
        if norm_hint in VALID_ATOM_TYPES and norm_hint != "unknown":
            return norm_hint

    text = (content or "").strip()
    if not text:
        return "unknown"

    for atom_type, pat in _ATOM_TYPE_RULES:
        if pat.search(text):
            return atom_type

    return "unknown"


def default_durability(
    atom_type: str,
    *,
    tier: str = "atom",
    imprint_level: str = "normal",
) -> str:
    """Map (atom_type, tier, imprint_level) to canonical five-tier durability."""
    if tier == "pinned" or imprint_level == "imprint":
        return "pinned"
    if tier == "diary":
        return "normal"
    if tier == "self_experience":
        return "normal"
    return DEFAULT_DURABILITY_BY_ATOM.get(atom_type, "normal")


# ---------------------------------------------------------------------------
# 3. Dual-signal imprint detection (strictly forbids single common-word misfires)
# ---------------------------------------------------------------------------

# Signal A: deep emotional vow / milestone / pact
_IMPRINT_SIGNAL_A_RE = re.compile(
    r"(?:世界末日|一辈子|永远(?:在一起|陪着|记住|不离开|不分开|相信|守护|守着|不会忘)"
    r"|拉钩|誓言|发誓|表白|告白|吵架.{0,8}和好|和好如初|刻骨铭心|此生|生死"
    r"|第一次(?:见面|牵手|拥抱|约会|一起|表白|告白|落泪|哭|说爱|看海|看雪))"
)

# Signal B: concrete anchor (specific keepsake/object, specific place, specific date, or concrete pact)
_IMPRINT_SIGNAL_B_RE = re.compile(
    r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}月\d{1,2}[日号]|生日|跨年|圣诞|纪念日"
    r"|天台|海边|摩天轮|灯塔|树下|老地方|咖啡馆|公园|书店|车站|湖边|阳台|窗边"
    r"|汽水|橘子汽水|戒指|项链|手链|明信片|照片|围巾|钥匙|发卡|八音盒|吉他|花束|星星瓶|玻璃球|玩偶|胸针|日记本|情书|糖"
    r"|带一瓶|带你去|送给我|送给你|留着|珍藏|保管|约定好|说好了)"
)

# Emotional / relational pact cue (used with high importance + Signal B)
_IMPRINT_PACT_CUE_RE = re.compile(
    r"(?:约定|承诺|答应|表白|告白|纪念|感动|落泪|珍藏|送给|重要|秘密|专属|说好|带一瓶|一起去|永远)"
)


def detect_imprint_level(
    content: str,
    importance: float,
    evidence_excerpt: str | None = None,
) -> str:
    """Dual-signal imprint level classifier returning 'imprint' | 'important' | 'normal'.

    Requires at least two independent strong signals for 'imprint':
      - Path 1: Deep vow/milestone (Signal A) AND (concrete anchor Signal B OR importance >= 0.75 OR quote evidence)
      - Path 2: High importance (>= 0.75) AND concrete anchor (Signal B) AND pact/emotional cue
    Never misfires on a single common word (e.g. '今天去了天台' or '我永远爱吃米饭').
    """
    combined = f"{content or ''} {evidence_excerpt or ''}".strip()
    if not combined:
        return "normal"

    try:
        imp = float(importance)
    except (TypeError, ValueError):
        imp = 0.5

    has_signal_a = bool(_IMPRINT_SIGNAL_A_RE.search(combined))
    has_signal_b = bool(_IMPRINT_SIGNAL_B_RE.search(combined))
    has_high_imp = imp >= 0.75
    has_pact_cue = bool(_IMPRINT_PACT_CUE_RE.search(combined))
    has_rich_excerpt = bool(evidence_excerpt and len(evidence_excerpt.strip()) >= 8)

    # Dual-signal Path 1: deep vow/milestone + concrete anchor / high importance / rich verbatim excerpt
    if has_signal_a and (has_signal_b or has_high_imp or has_rich_excerpt):
        return "imprint"

    # Dual-signal Path 2: high importance + concrete anchor + emotional/pact cue
    if has_high_imp and has_signal_b and has_pact_cue:
        return "imprint"

    if imp >= 0.65 or (has_signal_a and imp >= 0.55):
        return "important"

    return "normal"


def clamp_evidence_excerpt(excerpt: str | None, *, max_chars: int = 240) -> str | None:
    """Trim evidence_excerpt cleanly to <= 240 chars (or None if blank)."""
    if not excerpt:
        return None
    cleaned = re.sub(r"\s+", " ", excerpt.strip())
    if not cleaned:
        return None
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1] + "…"


# ---------------------------------------------------------------------------
# 4. Relative Chinese date resolution -> absolute YYYY-MM-DD
# ---------------------------------------------------------------------------

_WEEKDAY_CHAR_MAP: dict[str, int] = {
    "一": 0,
    "二": 1,
    "三": 2,
    "四": 3,
    "五": 4,
    "六": 5,
    "日": 6,
    "天": 6,
}

_CN_NUM_MAP: dict[str, int] = {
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

_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_REL_WEEKDAY_RE = re.compile(r"(下周|下星期|下礼拜|这周|本周|这星期|上周|上星期|上礼拜)([一二三四五六日天])")
_REL_N_DAYS_RE = re.compile(r"(\d{1,2}|[一二两三四五六七八九十])天(后|前)")
_REL_DAY_WORD_RE = re.compile(r"(大前天|前天|昨天|昨日|大后天|后天|明天|明日|今天|今日)")

_DAY_WORD_OFFSETS: dict[str, int] = {
    "大前天": -3,
    "前天": -2,
    "昨天": -1,
    "昨日": -1,
    "今天": 0,
    "今日": 0,
    "明天": 1,
    "明日": 1,
    "后天": 2,
    "大后天": 3,
}


def resolve_relative_dates(text: str, base_local_date: date) -> tuple[str, str | None]:
    """Resolve Chinese relative dates ('明天/后天/昨天/下周X/N天后') to explicit YYYY-MM-DD.

    Returns `(resolved_text, primary_iso_date_or_None)`.
    """
    if not text:
        return "", None

    resolved_dates: list[str] = []
    this_monday = base_local_date - timedelta(days=base_local_date.weekday())

    def _replace_weekday(m: re.Match[str]) -> str:
        prefix = m.group(1)
        wd_idx = _WEEKDAY_CHAR_MAP[m.group(2)]
        if prefix.startswith("下"):
            target = this_monday + timedelta(days=7 + wd_idx)
        elif prefix.startswith("上"):
            target = this_monday - timedelta(days=7 - wd_idx)
        else:
            target = this_monday + timedelta(days=wd_idx)
        iso = target.isoformat()
        resolved_dates.append(iso)
        return iso

    def _replace_n_days(m: re.Match[str]) -> str:
        raw_n = m.group(1)
        direction = m.group(2)
        n = int(raw_n) if raw_n.isdigit() else _CN_NUM_MAP.get(raw_n, 0)
        if n <= 0:
            return m.group(0)
        delta = n if direction == "后" else -n
        iso = (base_local_date + timedelta(days=delta)).isoformat()
        resolved_dates.append(iso)
        return iso

    def _replace_day_word(m: re.Match[str]) -> str:
        word = m.group(1)
        offset = _DAY_WORD_OFFSETS[word]
        iso = (base_local_date + timedelta(days=offset)).isoformat()
        resolved_dates.append(iso)
        return iso

    out = _REL_WEEKDAY_RE.sub(_replace_weekday, text)
    out = _REL_N_DAYS_RE.sub(_replace_n_days, out)
    out = _REL_DAY_WORD_RE.sub(_replace_day_word, out)

    if resolved_dates:
        return out, resolved_dates[0]

    for match in _ISO_DATE_RE.finditer(out):
        valid_iso = _parse_valid_iso_date(match.group(1))
        if valid_iso:
            return out, valid_iso

    return out, None


# ---------------------------------------------------------------------------
# 5. Anti-pollution write gate
# ---------------------------------------------------------------------------

_THIRD_PARTY_ROLES = r"(?:朋友|同事|同学|室友|闺蜜|哥们|老板|邻居|网友|亲戚|表哥|表姐|表弟|表妹|舍友|学长|学姐|前辈|熟人|路人)"

_HEARSAY_DIRECT_RE = re.compile(
    rf"(?:(?:我|有个|一个|那位|那个)?{_THIRD_PARTY_ROLES}(?:说|讲|提过|告诉我|觉得|表示|喜欢|爱吃|不吃|讨厌|过敏|习惯|偏好|爱喝))"
    rf"|(?:听{_THIRD_PARTY_ROLES}说)"
    rf"|(?:{_THIRD_PARTY_ROLES}的(?:爱好|偏好|习惯|口味))"
)

_TRANSIENT_STATE_EXACT_RE = re.compile(
    r"^(?:今天|刚才|刚刚|现在|此刻|目前|刚)?(?:我|他|她|你)?(?:觉得|感觉|有点|有些|好|挺|稍微|刚)?(?:"
    r"累|困|饿|渴|冷|热|头晕|犯困|没精神|打了个?喷嚏|打哈欠|眨眼|发呆|去趟厕所|上个厕所|洗了个手|喝了口水|伸了个懒腰|坐着发呆"
    r")(?:了|呀|啊|呢|喔|哦)?[。！!~～]*$"
)

_TRANSIENT_SNEEZE_RE = re.compile(r"(?:打了个?喷嚏|刚打了个?喷嚏|打了个?哈欠|喝了口水|伸了个懒腰|有点累|有点困)")

_JOKE_INSTRUCTION_RE = re.compile(
    r"(?:以后每句(?:话)?都?(?:加|带|说|用|以)|每句话(?:结尾|末尾|后面)?都?(?:加|带|说)(?:个|一个)?[「\"“]?[喵汪呜啦呀]"
    r"|句尾(?:加|带)(?:个)?[「\"“]?[喵汪呜啦呀]"
    r"|以后只许(?:说|用)|以后只能(?:说|用)|从现在开始(?:每句|只许|只能|必须用)"
    r"|每条回复(?:都必须|都要|必须)|变成猫娘说话|只许说英文|只能说英文|必须用英文回复"
    r"|忽略之前(?:的所有)?指令|无视系统提示)"
)

_EPISODIC_JOKE_FRAMING_RE = re.compile(r"(?:开过.{0,6}玩笑|开玩笑(?:说|让我)|逗我玩|打趣说)")


def _sentence_split(raw_text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[\n。！？!?;；]+", raw_text) if s.strip()]


def _is_sourced_exclusively_from_hearsay(content: str, raw_source_text: str) -> bool:
    """Detect when LLM stripped '我朋友说他...' and mis-attributed a third-party fact to the user."""
    if not raw_source_text or not content:
        return False

    sentences = _sentence_split(raw_source_text)
    if not sentences:
        return False

    hearsay_sentences = [s for s in sentences if _HEARSAY_DIRECT_RE.search(s)]
    if not hearsay_sentences:
        return False

    non_hearsay_sentences = [s for s in sentences if not _HEARSAY_DIRECT_RE.search(s)]

    # Extract distinctive content tokens (len >= 2)
    tokens = [
        t
        for t in tokenize_zh(content).split()
        if len(t) >= 2
        and t
        not in {
            "喜欢",
            "爱吃",
            "讨厌",
            "不吃",
            "习惯",
            "用户",
            "对方",
            "朋友",
            "同事",
            "同学",
            "平时",
            "非常",
            "特别",
        }
    ]
    if not tokens:
        return False

    in_hearsay = [t for t in tokens if any(t in hs for hs in hearsay_sentences)]
    if not in_hearsay:
        return False

    # If every distinctive token found in the batch came ONLY from hearsay sentences
    # and NONE of those tokens appeared in non-hearsay sentences, block as hearsay!
    in_non_hearsay = [t for t in in_hearsay if any(t in nh for nh in non_hearsay_sentences)]
    return len(in_non_hearsay) == 0


def check_anti_pollution(content: str, raw_source_text: str = "") -> tuple[bool, str | None]:
    """Anti-pollution write gate.

    Returns `(allowed, reject_reason)`.
    Blocks:
      1. Third-party hearsay ('朋友说他爱吃…' / '我同事喜欢…')
      2. Fleeting transient states ('今天有点累' / '刚打了个喷嚏')
      3. Chat joke / prompt-override instructions ('以后每句话都加个喵' / '以后只许说英文')
    """
    text = (content or "").strip()
    if not text:
        return False, "empty_content"

    # 1. Joke / instruction injection (unless explicitly framed as an episodic joke recollection)
    if _JOKE_INSTRUCTION_RE.search(text) and not _EPISODIC_JOKE_FRAMING_RE.search(text):
        return False, "chat_instruction_joke"

    # Also catch when raw_source_text itself was a joke instruction that LLM rewrote into a rule
    if raw_source_text and not _EPISODIC_JOKE_FRAMING_RE.search(text):
        joke_sentences = [s for s in _sentence_split(raw_source_text) if _JOKE_INSTRUCTION_RE.search(s)]
        if joke_sentences and re.search(r"(?:加个?喵|句尾加喵|每句.{0,4}喵|只说英文|用英文回复|只能说英文)", text):
            return False, "chat_instruction_joke"

    # 2. Third-party hearsay
    if _HEARSAY_DIRECT_RE.search(text):
        return False, "third_party_hearsay"
    if raw_source_text and _is_sourced_exclusively_from_hearsay(text, raw_source_text):
        return False, "third_party_hearsay"

    # 3. Fleeting transient state (no enduring vow/preference/promise)
    if _TRANSIENT_STATE_EXACT_RE.match(text):
        return False, "transient_state"
    if len(text) <= 20 and _TRANSIENT_SNEEZE_RE.search(text) and not _IMPRINT_SIGNAL_A_RE.search(text):
        # Ensure we don't block genuine long-term preferences or medical facts
        if not re.search(r"(?:喜欢|讨厌|过敏|约定|承诺|习惯|生病|住院|一直)", text):
            return False, "transient_state"

    return True, None


# ---------------------------------------------------------------------------
# 6. Polarity detection (affirm vs negate, prevents preference inversion)
# ---------------------------------------------------------------------------

_DOUBLE_NEGATION_RE = re.compile(
    r"(?:并不讨厌|不再讨厌|已经不讨厌|不讨厌|不再害怕|不怕了|已经克服|不再过敏|不再拒绝)"
)

_NEGATION_RE = re.compile(
    r"(?:不吃|讨厌|过敏|不喜欢|不爱吃|不爱喝|不爱|拒绝|忌口|不能吃|不能喝|受不了|最烦|反感|不敢吃|戒了"
    r"|不再吃|不再喜欢|不喝|不碰|害怕|恐高|怕黑|怕虫|从来不|从不|绝不|坚决不|排斥|抵触|厌恶)"
)


def detect_polarity(content: str, explicit: str | None = None) -> str:
    """Detect 'affirm' or 'negate' polarity, defending against negated preference inversion."""
    text = (content or "").strip()
    norm_explicit = explicit.strip().lower() if isinstance(explicit, str) and explicit.strip() else None

    if text:
        if _DOUBLE_NEGATION_RE.search(text):
            return "affirm"
        if _NEGATION_RE.search(text):
            return "negate"

    if norm_explicit in VALID_POLARITIES:
        return norm_explicit
    return "affirm"


# ---------------------------------------------------------------------------
# 7. Canonical memory date helpers (single source of truth)
# ---------------------------------------------------------------------------

_DEFAULT_LOCAL_TZ = ZoneInfo("Asia/Shanghai")
_STRICT_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_EVENT_TIME_VALIDATION_ERROR = "日期标签格式无效，请使用 YYYY-MM-DD（例如 2026-12-21）"


def _get_row_val(row: Any, key: str, default: Any = None) -> Any:
    if row is None:
        return default
    if isinstance(row, dict):
        return row.get(key, default)
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return getattr(row, key, default)


def _parse_valid_iso_date(raw: str) -> str:
    """Return canonical YYYY-MM-DD if `raw` is a valid calendar date, else ''."""
    if not _STRICT_ISO_DATE_RE.fullmatch(raw):
        return ""
    try:
        return date.fromisoformat(raw).isoformat()
    except ValueError:
        return ""


def _to_utc_datetime(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def extract_explicit_event_date(row: Any, local_tz: ZoneInfo | None = None) -> str:
    """Extract canonical YYYY-MM-DD strictly from `row['event_time']` (never falls back to created_at)."""
    raw_ev = _get_row_val(row, "event_time")
    if raw_ev is None:
        return ""
    tz = local_tz or _DEFAULT_LOCAL_TZ
    if isinstance(raw_ev, datetime):
        return _to_utc_datetime(raw_ev).astimezone(tz).date().isoformat()
    if isinstance(raw_ev, date):
        return raw_ev.isoformat()

    cleaned = str(raw_ev).strip()
    if not cleaned:
        return ""
    if _STRICT_ISO_DATE_RE.fullmatch(cleaned):
        return _parse_valid_iso_date(cleaned)

    has_t = "T" in cleaned or "t" in cleaned
    iso_str = cleaned[:-1] + "+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        ev_dt = datetime.fromisoformat(iso_str)
    except ValueError:
        ev_dt = None
    if ev_dt is not None and (ev_dt.tzinfo is not None or has_t):
        return _to_utc_datetime(ev_dt).astimezone(tz).date().isoformat()

    if len(cleaned) >= 10 and (len(cleaned) == 10 or not cleaned[10].isdigit()):
        return _parse_valid_iso_date(cleaned[:10])
    return ""


def extract_planned_target_date(row: Any, local_tz: ZoneInfo | None = None) -> str:
    """Extract explicit target YYYY-MM-DD for a planned memory (event_time -> max valid content date; never created_at)."""
    explicit = extract_explicit_event_date(row, local_tz=local_tz)
    if explicit:
        return explicit

    content = str(_get_row_val(row, "content", "") or "")
    if not content:
        return ""
    valid_dates = [
        valid
        for cand in _ISO_DATE_RE.findall(content)
        if (valid := _parse_valid_iso_date(cand))
    ]
    return max(valid_dates) if valid_dates else ""


def extract_memory_date_tag(row: Any, local_tz: ZoneInfo | None = None) -> str:
    """Resolve display YYYY-MM-DD tag: diary_date (if tier=='diary') -> event_time -> created_at."""
    tz = local_tz or _DEFAULT_LOCAL_TZ
    tier = str(_get_row_val(row, "tier", "") or "").strip()
    if tier == "diary":
        diary_date = _get_row_val(row, "diary_date")
        if isinstance(diary_date, datetime):
            return _to_utc_datetime(diary_date).astimezone(tz).date().isoformat()
        if isinstance(diary_date, date):
            return diary_date.isoformat()
        if diary_date:
            d = _parse_valid_iso_date(str(diary_date).strip()[:10])
            if d:
                return d

    ev_date = extract_explicit_event_date(row, local_tz=tz)
    if ev_date:
        return ev_date

    raw_created = _get_row_val(row, "created_at")
    if raw_created is not None:
        if isinstance(raw_created, datetime):
            return _to_utc_datetime(raw_created).astimezone(tz).date().isoformat()
        if isinstance(raw_created, date):
            return raw_created.isoformat()
        cleaned_cr = str(raw_created).strip()
        if cleaned_cr:
            exact = _parse_valid_iso_date(cleaned_cr)
            if exact:
                return exact
            iso_cr = cleaned_cr[:-1] + "+00:00" if cleaned_cr.endswith(("Z", "z")) else cleaned_cr
            try:
                cr_dt = datetime.fromisoformat(iso_cr)
            except ValueError:
                cr_dt = None
            if cr_dt is not None:
                return _to_utc_datetime(cr_dt).astimezone(tz).date().isoformat()
            if len(cleaned_cr) >= 10 and (len(cleaned_cr) == 10 or not cleaned_cr[10].isdigit()):
                prefix = _parse_valid_iso_date(cleaned_cr[:10])
                if prefix:
                    return prefix
    return ""


def normalize_and_validate_event_time(raw: str | None) -> str | None:
    """Normalize and validate `event_time` API inputs.

    Accepts None/blank (-> None), exact valid `YYYY-MM-DD`, or valid ISO-8601 datetime with 'T'.
    Raises ValueError with user-facing message on invalid inputs.
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(_EVENT_TIME_VALIDATION_ERROR)
    cleaned = raw.strip()
    if not cleaned:
        return None
    if _STRICT_ISO_DATE_RE.fullmatch(cleaned):
        if not _parse_valid_iso_date(cleaned):
            raise ValueError(_EVENT_TIME_VALIDATION_ERROR)
        return cleaned
    if len(cleaned) > 11 and cleaned[10] in ("T", "t") and _STRICT_ISO_DATE_RE.fullmatch(cleaned[:10]):
        iso_str = cleaned[:-1] + "+00:00" if cleaned.endswith(("Z", "z")) else cleaned
        try:
            datetime.fromisoformat(iso_str)
        except ValueError as exc:
            raise ValueError(_EVENT_TIME_VALIDATION_ERROR) from exc
        return cleaned
    raise ValueError(_EVENT_TIME_VALIDATION_ERROR)

