"""WMO weather-code normalization, weather tags and compact weather text formatting.

Pure, dependency-free helpers shared by the weather service, the dressing rules and the
prompt composers. Nothing here performs I/O or touches the database.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

# ---------------------------------------------------------------------------
# Canonical condition vocabulary
# ---------------------------------------------------------------------------

CLEAR = "clear"
PARTLY_CLOUDY = "partly_cloudy"
OVERCAST = "overcast"
FOG = "fog"
RAIN = "rain"
SNOW = "snow"
THUNDERSTORM = "thunderstorm"
UNKNOWN = "unknown"

CONDITIONS: tuple[str, ...] = (
    CLEAR,
    PARTLY_CLOUDY,
    OVERCAST,
    FOG,
    RAIN,
    SNOW,
    THUNDERSTORM,
)

CONDITION_LABELS_ZH: dict[str, str] = {
    CLEAR: "晴",
    PARTLY_CLOUDY: "多云",
    OVERCAST: "阴",
    FOG: "雾",
    RAIN: "雨",
    SNOW: "雪",
    THUNDERSTORM: "雷雨",
    UNKNOWN: "未知",
}

# Condition -> WMO code used when the user manually overrides the weather (2A).
CONDITION_DEFAULT_WMO: dict[str, int] = {
    CLEAR: 0,
    PARTLY_CLOUDY: 2,
    OVERCAST: 3,
    FOG: 45,
    RAIN: 61,
    SNOW: 71,
    THUNDERSTORM: 95,
}

# WMO code -> canonical condition (exactly the groups listed in the product spec).
_WMO_GROUPS: tuple[tuple[frozenset[int], str], ...] = (
    (frozenset({0, 1}), CLEAR),
    (frozenset({2}), PARTLY_CLOUDY),
    (frozenset({3}), OVERCAST),
    (frozenset({45, 48}), FOG),
    (frozenset({51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82}), RAIN),
    (frozenset({71, 73, 75, 77, 85, 86}), SNOW),
    (frozenset({95, 96, 99}), THUNDERSTORM),
)
_WMO_TO_CONDITION: dict[int, str] = {
    code: condition for codes, condition in _WMO_GROUPS for code in codes
}

# Human-readable Chinese labels for every supported WMO code.
WMO_LABELS_ZH: dict[int, str] = {
    0: "晴",
    1: "晴间少云",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "雾凇",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "强毛毛雨",
    56: "冻毛毛雨",
    57: "强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "小阵雨",
    81: "阵雨",
    82: "强阵雨",
    85: "小阵雪",
    86: "强阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴冰雹",
    99: "强雷阵雨伴冰雹",
}

# Short labels used by the compact <=24-char weather line.
_CONDITION_SHORT_ZH: dict[str, str] = {
    CLEAR: "晴",
    PARTLY_CLOUDY: "多云",
    OVERCAST: "阴",
    FOG: "雾",
    RAIN: "小雨",
    SNOW: "小雪",
    THUNDERSTORM: "雷雨",
    UNKNOWN: "天气",
}


@dataclass(frozen=True, slots=True)
class WeatherCodeInfo:
    """Normalized view of a WMO weather code."""

    code: int | None
    condition: str
    label_zh: str

    @property
    def known(self) -> bool:
        return self.condition != UNKNOWN


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def _coerce_int(code: int | None) -> int | None:
    if isinstance(code, bool) or not isinstance(code, int):
        return None
    if not 0 <= code <= 99:
        return None
    return code


def normalize_wmo_code(code: int | None) -> WeatherCodeInfo:
    """Normalize a WMO integer code into a canonical condition + Chinese label."""
    if isinstance(code, bool) or not isinstance(code, int):
        return WeatherCodeInfo(code=None, condition=UNKNOWN, label_zh=CONDITION_LABELS_ZH[UNKNOWN])
    valid = _coerce_int(code)
    if valid is None:
        return WeatherCodeInfo(code=None, condition=UNKNOWN, label_zh=CONDITION_LABELS_ZH[UNKNOWN])
    condition = _WMO_TO_CONDITION.get(valid, UNKNOWN)
    label = WMO_LABELS_ZH.get(valid) or CONDITION_LABELS_ZH.get(condition, CONDITION_LABELS_ZH[UNKNOWN])
    return WeatherCodeInfo(code=valid, condition=condition, label_zh=label)


def condition_of_code(code: int | None) -> str:
    return normalize_wmo_code(code).condition


def condition_label_zh(condition: str | None) -> str:
    return CONDITION_LABELS_ZH.get(str(condition or ""), CONDITION_LABELS_ZH[UNKNOWN])


def is_precipitation(condition: str | None) -> bool:
    return str(condition or "") in (RAIN, SNOW, THUNDERSTORM)


# ---------------------------------------------------------------------------
# Structured weather tags + dressing score
# ---------------------------------------------------------------------------

# Ordered from coldest to hottest. Each band carries synonyms used both when reading
# wardrobe ``weather_tags`` and when writing derived tags.
_TEMPERATURE_BANDS: tuple[tuple[str, tuple[str, ...], float], ...] = (
    ("寒", ("寒", "严寒", "寒冷", "低温", "冰冻", "冰寒", "极寒"), 5.0),
    ("冷", ("冷", "微冷", "偏冷", "冷天"), 12.0),
    ("凉", ("凉", "凉爽", "微凉", "清凉", "偏凉"), 18.0),
    ("适中", ("适中", "舒适", "温暖", "温和", "暖和", "常温"), 25.0),
    ("热", ("热", "夏", "夏季", "暑", "炎热", "闷热", "偏热", "燥热", "暖热"), 30.0),
    ("酷热", ("酷热", "高温", "灼热", "烈日", "暴晒", "极热"), None),
)

_BAND_SEARCH_SYNONYMS: dict[str, frozenset[str]] = {
    band: frozenset(synonyms) for band, synonyms, _ in _TEMPERATURE_BANDS
}

# Which bands each band conflicts with (hard contradiction -> penalty).
_BAND_CONFLICTS: dict[str, frozenset[str]] = {
    "寒": frozenset({"凉", "热", "酷热"}),
    "冷": frozenset({"热", "酷热"}),
    "凉": frozenset({"酷热"}),
    "适中": frozenset(),
    "热": frozenset({"寒", "冷"}),
    "酷热": frozenset({"寒", "冷", "凉"}),
}

_RAIN_SYNONYMS: frozenset[str] = frozenset({"雨", "雨天", "下雨", "小雨", "中雨", "大雨", "阵雨", "雷雨", "梅雨", "雨具"})
_SNOW_SYNONYMS: frozenset[str] = frozenset({"雪", "雪天", "下雪", "小雪", "中雪", "大雪", "暴雪", "积雪"})
_RAIN_CONDITIONS: frozenset[str] = frozenset({RAIN, THUNDERSTORM})
_SNOW_CONDITIONS: frozenset[str] = frozenset({SNOW})

DAILY_RANGE_LARGE_C = 8.0
WIND_STRONG_KMH = 25.0


def _band_for_feels_like(feels_like_c: float) -> str:
    if feels_like_c < 5.0:
        return "寒"
    if feels_like_c < 12.0:
        return "冷"
    if feels_like_c < 18.0:
        return "凉"
    if feels_like_c < 25.0:
        return "适中"
    if feels_like_c < 30.0:
        return "热"
    return "酷热"


def derive_weather_tags(
    feels_like_c: float | None,
    weather_code: int | None,
    wind_kmh: float | None = None,
    daily_range_c: float | None = None,
) -> dict[str, Any]:
    """Derive structured weather tags from a raw observation.

    Returns ``{"bands", "conditions", "tags", "temperature_band", "daily_range"}`` where
    ``bands`` is the resolved temperature band (single label) and ``conditions`` lists
    ``"雨"`` / ``"雪"`` / ``"风"`` style flags.
    """
    temperature_band = ""
    if isinstance(feels_like_c, (int, float)) and not isinstance(feels_like_c, bool):
        temperature_band = _band_for_feels_like(float(feels_like_c))

    info = normalize_wmo_code(weather_code)
    conditions: list[str] = []
    if info.condition in _RAIN_CONDITIONS:
        conditions.append("雨")
    elif info.condition in _SNOW_CONDITIONS:
        conditions.append("雪")
    if isinstance(wind_kmh, (int, float)) and not isinstance(wind_kmh, bool) and float(wind_kmh) >= WIND_STRONG_KMH:
        conditions.append("风")

    tags: list[str] = []
    if temperature_band:
        tags.append(temperature_band)
    tags.extend(conditions)
    if (
        isinstance(daily_range_c, (int, float))
        and not isinstance(daily_range_c, bool)
        and float(daily_range_c) >= DAILY_RANGE_LARGE_C
    ):
        tags.append("温差大")

    return {
        "bands": [temperature_band] if temperature_band else [],
        "conditions": conditions,
        "tags": tags,
        "temperature_band": temperature_band,
        "daily_range": "温差大" if "温差大" in tags else "",
    }


def _item_tag_text(item_weather_tags: Any) -> list[str]:
    if item_weather_tags is None:
        return []
    if isinstance(item_weather_tags, str):
        raw = [part for part in item_weather_tags.replace("，", ",").replace("、", ",").split(",")]
    elif isinstance(item_weather_tags, (list, tuple, set, frozenset)):
        raw = [str(entry) for entry in item_weather_tags]
    else:
        return []
    return [token.strip() for token in raw if str(token or "").strip()]


def _matched_bands(tokens: set[str]) -> set[str]:
    """Which temperature bands a tag set explicitly claims.

    A token matches a band only when the tag literally declares it; overlapping synonyms
    (e.g. "冷" appearing in both the 寒 and 冷 synonym sets) resolve to the coldest exact
    hit so a plain "冷" item is never treated as a 寒-only garment.
    """
    matched: set[str] = set()
    for band, synonyms in _BAND_SEARCH_SYNONYMS.items():
        if tokens & synonyms:
            matched.add(band)
    if tokens & {"寒", "严寒", "极寒", "冰寒"}:
        matched.discard("冷")
    if tokens & {"冷"} and "寒" not in (tokens & {"寒", "严寒", "极寒", "冰寒"}):
        matched.discard("寒")
    return matched


def score_weather_tags_structured(item_weather_tags: Any, derived: Mapping[str, Any] | None) -> int:
    """Score how well an item's ``weather_tags`` fit the derived weather (range ``-2..+3``).

    Items without any weather tags are neutral (``0``) so legacy garments are never punished.
    """
    tokens = _item_tag_text(item_weather_tags)
    if not tokens or not isinstance(derived, Mapping):
        return 0
    token_set = set(tokens)
    if not token_set:
        return 0

    band = str(derived.get("temperature_band") or "")
    if not band:
        bands = derived.get("bands") or []
        band = str(bands[0]) if bands else ""
    conditions = {str(entry) for entry in (derived.get("conditions") or []) if str(entry or "").strip()}
    daily_range = str(derived.get("daily_range") or "")

    score = 0
    matched_bands = _matched_bands(token_set)

    if band:
        if band in matched_bands:
            score += 3
        elif matched_bands:
            # Any other declared band is at best weak support; conflicts are penalized below.
            conflicts = _BAND_CONFLICTS.get(band, frozenset())
            if matched_bands & conflicts:
                score -= 2
            else:
                score -= 1

    if "雨" in conditions:
        if token_set & _RAIN_SYNONYMS:
            score += 2
        elif token_set & _SNOW_SYNONYMS:
            score -= 1
    if "雪" in conditions:
        if token_set & _SNOW_SYNONYMS:
            score += 2
        elif token_set & _RAIN_SYNONYMS:
            score -= 1
    if "风" in conditions and "风" in token_set:
        score += 1
    if daily_range and daily_range in token_set:
        score += 1

    return max(-2, min(3, score))


# ---------------------------------------------------------------------------
# Compact formatting helpers
# ---------------------------------------------------------------------------

SHORT_LABEL_MAX_CHARS = 24


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _current(snapshot: Mapping[str, Any]) -> Mapping[str, Any]:
    """Read the canonical snapshot or an already flattened effective view."""
    current = snapshot.get("current")
    return current if isinstance(current, Mapping) else snapshot


def _short_label_for(current: Mapping[str, Any]) -> str:
    condition = normalize_wmo_code(current.get("weather_code")).condition
    if condition == UNKNOWN:
        condition = str(current.get("condition") or UNKNOWN)
    label = _CONDITION_SHORT_ZH.get(condition, _CONDITION_SHORT_ZH[UNKNOWN])
    # "夜间小雨" reads better than "小雨" while staying inside the 24-char budget.
    if current.get("is_day") is False and condition in (RAIN, SNOW):
        label = f"夜间{label}"
    return label


def format_short_weather_label(snapshot: Mapping[str, Any] | None) -> str:
    """One-line compact weather label (<= 24 chars), e.g. ``多云 18°C`` / ``夜间小雨 14°C``."""
    if not isinstance(snapshot, Mapping) or not snapshot:
        return ""
    label = str(snapshot.get("label") or "").strip()
    current = _current(snapshot)
    temperature = _num(current.get("temperature_c"))
    if not label:
        label = _short_label_for(current)
        if temperature is None:
            temperature = _num(current.get("feels_like_c"))
    if temperature is None or "°C" in label or "℃" in label:
        return label[:SHORT_LABEL_MAX_CHARS]
    suffix = f" {round(temperature)}°C"
    return label[:SHORT_LABEL_MAX_CHARS - len(suffix)].rstrip() + suffix


def format_live_weather_line(snapshot: Mapping[str, Any] | None) -> str:
    """Compact single-line live weather for the ``<live_state>`` block."""
    if not isinstance(snapshot, Mapping) or not snapshot:
        return ""
    parts: list[str] = []
    current = _current(snapshot)
    label = _short_label_for(current)
    temperature = _num(current.get("temperature_c"))
    feels_like = _num(current.get("feels_like_c"))
    head = label
    if temperature is not None:
        head += f" {round(temperature)}°C"
    if feels_like is not None:
        head += f"（体感 {round(feels_like)}°C）"
    parts.append(head)

    today = snapshot.get("today")
    if isinstance(today, Mapping):
        range_c = _num(today.get("range_c"))
        if range_c is not None and range_c >= DAILY_RANGE_LARGE_C:
            parts.append(f"今日温差 {round(range_c)}°C，早晚注意加衣")
        rain_prob = _num(today.get("next_2h_rain_probability_pct"))
        if rain_prob is not None and rain_prob >= 40.0:
            parts.append(f"未来 2 小时降水概率 {round(rain_prob)}%")
        else:
            peak_prob = _num(today.get("peak_rain_probability_pct"))
            if peak_prob is not None and peak_prob >= 40.0:
                parts.append(f"今日降水概率最高 {round(peak_prob)}%")

    location = snapshot.get("location")
    if isinstance(location, Mapping):
        name = str(location.get("name") or "").strip()
        if name:
            parts.append(name)

    line = "·".join(part for part in parts if part)
    if current.get("is_day") is False:
        line = f"{line}。当前为夜间，不描写当下阳光、烈日或晒太阳。" if line else (
            "当前为夜间，不描写当下阳光、烈日或晒太阳。"
        )
    return line


def format_schedule_weather_brief(snapshot: Mapping[str, Any] | None) -> str:
    """Morning/noon/evening/night feels-like + rain brief for the daily schedule prompt."""
    if not isinstance(snapshot, Mapping) or not snapshot:
        return ""
    today = snapshot.get("today")
    if not isinstance(today, Mapping) or not today:
        return ""
    slots = (
        ("晨", today.get("morning_feels_c")),
        ("午", today.get("noon_feels_c")),
        ("晚", today.get("evening_feels_c")),
        ("夜", today.get("night_feels_c")),
    )
    rendered: list[str] = []
    for name, value in slots:
        number = _num(value)
        if number is not None:
            rendered.append(f"{name}{round(number)}°C")
    if not rendered:
        return ""
    parts = ["/".join(rendered)]
    min_c = _num(today.get("min_c"))
    max_c = _num(today.get("max_c"))
    if min_c is not None and max_c is not None:
        parts.append(f"区间 {round(min_c)}~{round(max_c)}°C")
    peak = _num(today.get("peak_rain_probability_pct"))
    if peak is not None:
        parts.append(f"降水概率最高 {round(peak)}%")
    current = _current(snapshot)
    label = _short_label_for(current)
    return f"今日天气：{label}；" + "；".join(parts)


__all__ = [
    "CLEAR",
    "CONDITIONS",
    "CONDITION_DEFAULT_WMO",
    "CONDITION_LABELS_ZH",
    "DAILY_RANGE_LARGE_C",
    "FOG",
    "OVERCAST",
    "PARTLY_CLOUDY",
    "RAIN",
    "SNOW",
    "THUNDERSTORM",
    "UNKNOWN",
    "WIND_STRONG_KMH",
    "WMO_LABELS_ZH",
    "WeatherCodeInfo",
    "condition_label_zh",
    "condition_of_code",
    "derive_weather_tags",
    "format_live_weather_line",
    "format_schedule_weather_brief",
    "format_short_weather_label",
    "is_precipitation",
    "normalize_wmo_code",
    "score_weather_tags_structured",
]
