"""Zero-LLM, zero-network local Chinese calendar context (Gregorian, Lunar, 24 Solar Terms, Holidays, Anniversaries)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Iterable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.world import weather_codes, weather_service

logger = logging.getLogger(__name__)

# Standard 1900-2100 bit-packed Chinese lunar calendar table (201 entries).
# Base date: Gregorian 1900-01-31 == Lunar 1900-01-01.
# Bit layout per year:
#   - bits 0..3  (info & 0xF): leap month number (0 if none, 1..12 otherwise)
#   - bit 16     (info & 0x10000): leap month length (1 -> 30 days, 0 -> 29 days)
#   - bits 4..15 (info & (0x10000 >> m)): month m (1..12) length (1 -> 30 days, 0 -> 29 days)
_LUNAR_INFO: tuple[int, ...] = (
    0x04BD8, 0x04AE0, 0x0A570, 0x054D5, 0x0D260, 0x0D950, 0x16554, 0x056A0, 0x09AD0, 0x055D2,
    0x04AE0, 0x0A5B6, 0x0A4D0, 0x0D250, 0x1D255, 0x0B540, 0x0D6A0, 0x0ADA2, 0x095B0, 0x14977,
    0x04970, 0x0A4B0, 0x0B4B5, 0x06A50, 0x06D40, 0x1AB54, 0x02B60, 0x09570, 0x052F2, 0x04970,
    0x06566, 0x0D4A0, 0x0EA50, 0x06E95, 0x05AD0, 0x02B60, 0x186E3, 0x092E0, 0x1C8D7, 0x0C950,
    0x0D4A0, 0x1D8A6, 0x0B550, 0x056A0, 0x1A5B4, 0x025D0, 0x092D0, 0x0D2B2, 0x0A950, 0x0B557,
    0x06CA0, 0x0B550, 0x15355, 0x04DA0, 0x0A5B0, 0x14573, 0x052B0, 0x0A9A8, 0x0E950, 0x06AA0,
    0x0AEA6, 0x0AB50, 0x04B60, 0x0AAE4, 0x0A570, 0x05260, 0x0F263, 0x0D950, 0x05B57, 0x056A0,
    0x096D0, 0x04DD5, 0x04AD0, 0x0A4D0, 0x0D4D4, 0x0D250, 0x0D558, 0x0B540, 0x0B6A0, 0x195A6,
    0x095B0, 0x049B0, 0x0A974, 0x0A4B0, 0x0B27A, 0x06A50, 0x06D40, 0x0AF46, 0x0AB60, 0x09570,
    0x04AF5, 0x04970, 0x064B0, 0x074A3, 0x0EA50, 0x06B58, 0x05AC0, 0x0AB60, 0x096D5, 0x092E0,
    0x0C960, 0x0D954, 0x0D4A0, 0x0DA50, 0x07552, 0x056A0, 0x0ABB7, 0x025D0, 0x092D0, 0x0CAB5,
    0x0A950, 0x0B4A0, 0x0BAA4, 0x0AD50, 0x055D9, 0x04BA0, 0x0A5B0, 0x15176, 0x052B0, 0x0A930,
    0x07954, 0x06AA0, 0x0AD50, 0x05B52, 0x04B60, 0x0A6E6, 0x0A4E0, 0x0D260, 0x0EA65, 0x0D530,
    0x05AA0, 0x076A3, 0x096D0, 0x04AFB, 0x04AD0, 0x0A4D0, 0x1D0B6, 0x0D250, 0x0D520, 0x0DD45,
    0x0B5A0, 0x056D0, 0x055B2, 0x049B0, 0x0A577, 0x0A4B0, 0x0AA50, 0x1B255, 0x06D20, 0x0ADA0,
    0x14B63, 0x09370, 0x049F8, 0x04970, 0x064B0, 0x168A6, 0x0EA50, 0x06B20, 0x1A6C4, 0x0AAE0,
    0x092E0, 0x0D2E3, 0x0C960, 0x0D557, 0x0D4A0, 0x0DA50, 0x05D55, 0x056A0, 0x0A6D0, 0x055D4,
    0x052D0, 0x0A9B8, 0x0A950, 0x0B4A0, 0x0B6A6, 0x0AD50, 0x055A0, 0x0ABA4, 0x0A5B0, 0x052B0,
    0x0B273, 0x06930, 0x07337, 0x06AA0, 0x0AD50, 0x14B55, 0x04B60, 0x0A570, 0x054E4, 0x0D160,
    0x0E968, 0x0D520, 0x0DAA0, 0x16AA6, 0x056D0, 0x04AE0, 0x0A9D4, 0x0A2D0, 0x0D150, 0x0F252,
    0x0D520,
)

_LUNAR_BASE_DATE = date(1900, 1, 31)
_LUNAR_MIN_YEAR = 1900
_LUNAR_MAX_YEAR = 2100

_WEEKDAYS_CN: tuple[str, ...] = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

_LUNAR_MONTH_NAMES: tuple[str, ...] = (
    "",
    "正月",
    "二月",
    "三月",
    "四月",
    "五月",
    "六月",
    "七月",
    "八月",
    "九月",
    "十月",
    "冬月",
    "腊月",
)

_LUNAR_DAY_DIGITS: tuple[str, ...] = ("", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十")

# All 24 solar terms ordered chronologically within a Gregorian calendar year (ecliptic longitude in degrees).
_SOLAR_TERMS_SPEC: tuple[tuple[int, str], ...] = (
    (285, "小寒"),
    (300, "大寒"),
    (315, "立春"),
    (330, "雨水"),
    (345, "惊蛰"),
    (0, "春分"),
    (15, "清明"),
    (30, "谷雨"),
    (45, "立夏"),
    (60, "小满"),
    (75, "芒种"),
    (90, "夏至"),
    (105, "小暑"),
    (120, "大暑"),
    (135, "立秋"),
    (150, "处暑"),
    (165, "白露"),
    (180, "秋分"),
    (195, "寒露"),
    (210, "霜降"),
    (225, "立冬"),
    (240, "小雪"),
    (255, "大雪"),
    (270, "冬至"),
)

_GREGORIAN_FESTIVALS: dict[tuple[int, int], str] = {
    (1, 1): "元旦",
    (2, 14): "情人节",
    (3, 8): "妇女节",
    (4, 1): "愚人节",
    (5, 1): "劳动节",
    (5, 4): "青年节",
    (6, 1): "儿童节",
    (9, 10): "教师节",
    (10, 1): "国庆节",
    (12, 24): "平安夜",
    (12, 25): "圣诞节",
}

_LUNAR_FESTIVALS: dict[tuple[int, int], str] = {
    (1, 1): "春节",
    (1, 15): "元宵节",
    (2, 2): "龙抬头",
    (5, 5): "端午节",
    (7, 7): "七夕节",
    (7, 15): "中元节",
    (8, 15): "中秋节",
    (9, 9): "重阳节",
    (12, 8): "腊八节",
}

# Built-in statutory Chinese holiday dates (before holiday_overrides).
_STATUTORY_GREGORIAN_HOLIDAYS: set[tuple[int, int]] = {
    (1, 1),
    (5, 1),
    (10, 1),
    (10, 2),
    (10, 3),
}

_STATUTORY_LUNAR_HOLIDAYS: set[tuple[int, int]] = {
    (1, 1),
    (1, 2),
    (1, 3),
    (5, 5),
    (8, 15),
}

_J2000_UTC = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
_CST = timezone(timedelta(hours=8))
_MAX_TAG_LEN = 35
_DAY_TYPE_CN: dict[str, str] = {
    "holiday": "节假日",
    "weekend": "周末",
    "workday": "工作日",
}


@dataclass(frozen=True, slots=True)
class LunarDate:
    """Resolved Chinese lunar date."""

    year: int
    month: int
    day: int
    is_leap: bool

    @property
    def month_cn(self) -> str:
        prefix = "闰" if self.is_leap else ""
        return f"{prefix}{_LUNAR_MONTH_NAMES[self.month]}"

    @property
    def day_cn(self) -> str:
        return format_lunar_day(self.day)

    @property
    def text(self) -> str:
        return f"{self.month_cn}{self.day_cn}"


def format_lunar_day(day: int) -> str:
    """Format lunar day 1..30 into standard Chinese form (初一..三十)."""
    if day == 10:
        return "初十"
    if day == 20:
        return "二十"
    if day == 30:
        return "三十"
    if 1 <= day < 10:
        return f"初{_LUNAR_DAY_DIGITS[day]}"
    if 11 <= day < 20:
        return f"十{_LUNAR_DAY_DIGITS[day - 10]}"
    if 21 <= day < 30:
        return f"廿{_LUNAR_DAY_DIGITS[day - 20]}"
    raise ValueError(f"Lunar day out of range: {day}")


def get_local_now(tz_name: str = "Asia/Shanghai", now_utc: datetime | None = None) -> datetime:
    """Return timezone-aware local datetime for the configured IANA timezone."""
    try:
        tz: Any = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        logger.warning("Invalid timezone %r, falling back to Asia/Shanghai", tz_name)
        try:
            tz = ZoneInfo("Asia/Shanghai")
        except ZoneInfoNotFoundError:
            tz = _CST

    if now_utc is None:
        base = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        base = now_utc.replace(tzinfo=timezone.utc)
    else:
        base = now_utc.astimezone(timezone.utc)

    return base.astimezone(tz)


@lru_cache(maxsize=256)
def _lunar_year_months(lunar_year: int) -> tuple[tuple[int, bool, int], ...]:
    """Return ordered (month, is_leap, days) segments for a lunar year in 1900..2100."""
    info = _LUNAR_INFO[lunar_year - _LUNAR_MIN_YEAR]
    leap_m = info & 0xF
    months: list[tuple[int, bool, int]] = []
    for m in range(1, 13):
        days = 30 if (info & (0x10000 >> m)) else 29
        months.append((m, False, days))
        if m == leap_m:
            leap_days = 30 if (info & 0x10000) else 29
            months.append((m, True, leap_days))
    return tuple(months)


def solar_to_lunar(target_date: date) -> LunarDate | None:
    """Convert a Gregorian date (1900-01-31 .. 2101-01-28) to an exact LunarDate."""
    offset = (target_date - _LUNAR_BASE_DATE).days
    if offset < 0:
        logger.warning("Date %s precedes lunar table base %s", target_date, _LUNAR_BASE_DATE)
        return None

    for y in range(_LUNAR_MIN_YEAR, _LUNAR_MAX_YEAR + 1):
        months = _lunar_year_months(y)
        year_days = sum(days for _, _, days in months)
        if offset < year_days:
            for m, is_leap, mdays in months:
                if offset < mdays:
                    return LunarDate(year=y, month=m, day=offset + 1, is_leap=is_leap)
                offset -= mdays
        offset -= year_days

    logger.warning("Date %s exceeds lunar table upper bound", target_date)
    return None


def _sun_apparent_longitude(jde: float) -> float:
    """Compute apparent ecliptic longitude of the Sun in degrees (Meeus Ch. 25, <1' accuracy)."""
    t = (jde - 2451545.0) / 36525.0
    l0 = (280.46646 + 36000.76983 * t + 0.0003032 * t * t) % 360.0
    m_rad = math.radians((357.52911 + 35999.05029 * t - 0.0001537 * t * t) % 360.0)
    c = (
        (1.914602 - 0.004817 * t - 0.000014 * t * t) * math.sin(m_rad)
        + (0.019993 - 0.000101 * t) * math.sin(2.0 * m_rad)
        + 0.000289 * math.sin(3.0 * m_rad)
    )
    true_lon = l0 + c
    omega = math.radians(125.04 - 1934.136 * t)
    app_lon = true_lon - 0.00569 - 0.00478 * math.sin(omega)
    return app_lon % 360.0


def _approx_delta_t_seconds(year: int) -> float:
    """Approximate TT - UT1 (Delta-T) in seconds for 1900..2100."""
    if year >= 2005:
        t = year - 2000.0
        return 62.92 + 0.32217 * t + 0.005589 * t * t
    if year >= 1986:
        t = year - 2000.0
        return 63.86 + 0.3345 * t - 0.060374 * t * t
    return 30.0


@lru_cache(maxsize=128)
def get_year_solar_terms(year: int) -> dict[date, str]:
    """Compute all 24 solar terms for the given Gregorian year (dated in UTC+8 Beijing Time)."""
    results: dict[date, str] = {}
    delta_t_days = _approx_delta_t_seconds(year) / 86400.0
    year_anchor = datetime(year, 1, 6, 0, 0, 0, tzinfo=timezone.utc)

    for idx, (target_lon, name) in enumerate(_SOLAR_TERMS_SPEC):
        approx_dt = year_anchor + timedelta(days=idx * 15.2184)
        jde = 2451545.0 + (approx_dt - _J2000_UTC).total_seconds() / 86400.0
        for _ in range(10):
            lon = _sun_apparent_longitude(jde)
            diff = (target_lon - lon + 180.0) % 360.0 - 180.0
            jde += diff / 0.9856474
            if abs(diff) < 1e-6:
                break
        ut_dt = _J2000_UTC + timedelta(days=(jde - 2451545.0 - delta_t_days))
        cst_date = ut_dt.astimezone(_CST).date()
        results[cst_date] = name

    return results


def get_solar_term(target_date: date) -> str | None:
    """Return the Chinese solar term name if target_date falls on one, else None."""
    return get_year_solar_terms(target_date.year).get(target_date)


def _season_cn(month: int) -> str:
    if month in (3, 4, 5):
        return "春季"
    if month in (6, 7, 8):
        return "夏季"
    if month in (9, 10, 11):
        return "秋季"
    return "冬季"


def _resolve_holiday_override(
    local_date_str: str,
    holiday_overrides: dict[str, Any] | None,
) -> tuple[str | None, str | None]:
    """Resolve optional holiday override entry -> (day_type_override, optional_name)."""
    if not holiday_overrides or not isinstance(holiday_overrides, dict):
        return None, None

    # Format A: {"2026-10-04": "holiday"} or {"2026-10-04": {"day_type": "holiday", "name": "国庆调休"}}
    direct = holiday_overrides.get(local_date_str)
    if isinstance(direct, str) and direct in ("workday", "weekend", "holiday"):
        return direct, None
    if isinstance(direct, dict):
        dt_val = direct.get("day_type")
        if isinstance(dt_val, str) and dt_val in ("workday", "weekend", "holiday"):
            name_val = direct.get("name")
            return dt_val, str(name_val).strip() if name_val else None

    # Format B: {"holidays": ["2026-10-04"], "workdays": ["2026-10-10"]}
    holidays_list = holiday_overrides.get("holidays")
    if isinstance(holidays_list, list) and local_date_str in holidays_list:
        return "holiday", None
    workdays_list = holiday_overrides.get("workdays")
    if isinstance(workdays_list, list) and local_date_str in workdays_list:
        return "workday", None

    return None, None


def _match_important_dates_detailed(
    target_date: date,
    lunar: LunarDate | None,
    important_dates: Iterable[dict[str, Any]] | None,
) -> list[dict[str, str]]:
    """Match configured birthdays/anniversaries (supports solar/lunar, name/title, and note)."""
    if not important_dates:
        return []

    local_date_str = target_date.isoformat()
    matched: list[dict[str, str]] = []
    for item in important_dates:
        if not isinstance(item, dict):
            logger.debug("Skipped non-dict important_dates entry: %r", item)
            continue

        raw_title = item.get("title") if item.get("title") is not None else item.get("name")
        title = str(raw_title or "").strip()
        if not title:
            logger.debug("Skipped important_dates entry without title/name: %r", item)
            continue

        if "is_lunar" in item and isinstance(item["is_lunar"], bool):
            cal_kind = "lunar" if item["is_lunar"] else "solar"
        else:
            cal_kind = str(item.get("calendar") or "solar").strip().lower()

        month = item.get("month")
        day = item.get("day")

        # Also accept "date": "YYYY-MM-DD" or "MM-DD"
        if (month is None or day is None) and isinstance(item.get("date"), str):
            parts = item["date"].strip().split("-")
            try:
                if len(parts) == 3:
                    month, day = int(parts[1]), int(parts[2])
                elif len(parts) == 2:
                    month, day = int(parts[0]), int(parts[1])
            except ValueError:
                logger.debug("Skipped important_dates entry with invalid date=%r", item.get("date"))
                continue

        if (
            isinstance(month, bool)
            or isinstance(day, bool)
            or not isinstance(month, int)
            or not isinstance(day, int)
        ):
            logger.debug("Skipped important_dates entry with invalid month/day: %r", item)
            continue

        is_hit = False
        if cal_kind == "lunar":
            if lunar is not None and not lunar.is_leap and lunar.month == month and lunar.day == day:
                is_hit = True
        else:
            cal_kind = "solar"
            if target_date.month == month and target_date.day == day:
                is_hit = True

        if not is_hit:
            continue

        raw_kind = str(item.get("kind") or "").strip()
        kind = raw_kind or ("birthday" if "生日" in title else "anniversary")
        note = " ".join(str(item.get("note") or "").split()).strip()
        matched.append(
            {
                "title": title,
                "kind": kind,
                "note": note,
                "date": local_date_str,
                "calendar": cal_kind,
            }
        )

    return matched


def _match_important_dates(
    target_date: date,
    lunar: LunarDate | None,
    important_dates: Iterable[dict[str, Any]] | None,
) -> list[str]:
    """Match configured birthdays/anniversaries -> list of matched titles (backwards-compatible)."""
    return [item["title"] for item in _match_important_dates_detailed(target_date, lunar, important_dates)]


def _normalize_important_event_entries(cal_ctx: dict[str, Any] | None) -> list[dict[str, str]]:
    """Extract normalized `{title, kind, note, date}` entries from either `important_event_details` or `important_events`."""
    if not isinstance(cal_ctx, dict):
        return []

    raw_details = cal_ctx.get("important_event_details")
    raw_events = cal_ctx.get("important_events")
    fallback_date = str(cal_ctx.get("local_date") or cal_ctx.get("date") or "").strip()

    entries: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()

    def _add_entry(title: str, *, kind: str = "", note: str = "", date_str: str = "") -> None:
        clean_title = " ".join(title.split()).strip()
        if not clean_title:
            return
        clean_note = " ".join(note.split()).strip()
        key = (clean_title, clean_note)
        if key in seen_keys:
            return
        seen_keys.add(key)
        entries.append(
            {
                "title": clean_title,
                "kind": kind.strip() or ("birthday" if "生日" in clean_title else "anniversary"),
                "note": clean_note,
                "date": date_str.strip() or fallback_date,
            }
        )

    if isinstance(raw_details, list):
        for item in raw_details:
            if isinstance(item, dict):
                t = str(item.get("title") or item.get("name") or "").strip()
                _add_entry(
                    t,
                    kind=str(item.get("kind") or ""),
                    note=str(item.get("note") or ""),
                    date_str=str(item.get("date") or ""),
                )
            elif isinstance(item, str) and item.strip():
                _add_entry(item)

    if isinstance(raw_events, list):
        existing_titles = {e["title"] for e in entries}
        for item in raw_events:
            if isinstance(item, dict):
                t = str(item.get("title") or item.get("name") or "").strip()
                n = str(item.get("note") or "").strip()
                if t and (t not in existing_titles or n):
                    _add_entry(
                        t,
                        kind=str(item.get("kind") or ""),
                        note=n,
                        date_str=str(item.get("date") or ""),
                    )
                    existing_titles.add(t)
            elif isinstance(item, str) and item.strip():
                t = " ".join(item.split()).strip()
                if t and t not in existing_titles:
                    _add_entry(t)
                    existing_titles.add(t)

    return entries


def _format_important_event_brief(entry: dict[str, str]) -> str:
    title = str(entry.get("title") or "").strip()
    note = str(entry.get("note") or "").strip()
    if not title:
        return ""
    if note:
        return f"{title}（{note}）"
    return title


def build_calendar_summary(cal_ctx: dict[str, Any]) -> str:
    """Build an authoritative, human-readable Chinese calendar summary integrating day type, festivals, and notes."""
    if not isinstance(cal_ctx, dict):
        return ""

    date_str = str(cal_ctx.get("local_date") or cal_ctx.get("date") or "").strip()
    weekday_cn = str(cal_ctx.get("weekday_cn") or cal_ctx.get("weekday") or "").strip()
    lunar_text = str(cal_ctx.get("lunar_text") or "").strip()
    brief_tag = str(cal_ctx.get("brief_tag") or "").strip()
    raw_day_type = str(cal_ctx.get("day_type") or "").strip()
    day_type_label = str(cal_ctx.get("day_type_label") or "").strip() or _DAY_TYPE_CN.get(
        raw_day_type.lower(), raw_day_type
    )
    festival = str(cal_ctx.get("festival") or "").strip()
    solar_term = str(cal_ctx.get("solar_term") or "").strip()
    season = str(cal_ctx.get("season") or "").strip()
    event_entries = _normalize_important_event_entries(cal_ctx)

    head_parts = [p for p in (date_str, weekday_cn) if p]
    if lunar_text:
        head_parts.append(f"农历{lunar_text}" if not lunar_text.startswith("农历") else lunar_text)
    head = " ".join(head_parts) if head_parts else brief_tag

    segments: list[str] = [head] if head else []
    if day_type_label:
        segments.append(day_type_label)
    if festival and (not head or festival not in head):
        segments.append(festival)
    if (
        solar_term
        and solar_term != festival
        and not (festival and solar_term in festival)
        and (not head or solar_term not in head)
    ):
        segments.append(solar_term)
    if season and (not head or season not in head):
        segments.append(season)

    if event_entries:
        formatted_events = [
            ev for ev in (_format_important_event_brief(e) for e in event_entries) if ev
        ]
        if formatted_events:
            segments.append("重要日子：" + "；".join(formatted_events))

    return " · ".join(seg for seg in segments if seg).strip()


def format_live_important_events_line(
    cal_ctx: dict[str, Any] | None,
    *,
    max_chars: int = 120,
) -> str:
    """Render a concise single-line important dates / anniversaries note for <live_state> ('' if none)."""
    entries = _normalize_important_event_entries(cal_ctx)
    if not entries or max_chars <= 0:
        return ""

    formatted = [ev for ev in (_format_important_event_brief(e) for e in entries) if ev]
    if not formatted:
        return ""

    line = "今日特别日子：" + "；".join(formatted)
    line = " ".join(line.split()).strip()
    if len(line) <= max_chars:
        return line
    if max_chars == 1:
        return line[:1]
    return line[: max_chars - 1].rstrip("，、；：,. （(") + "…"


def _build_brief_tag(
    local_date_str: str,
    weekday_cn: str,
    lunar_text: str,
    solar_term: str | None,
    festival: str | None,
    important_events: list[str],
) -> str:
    """Build concise calendar brief tag strictly <= 35 characters."""
    highlight_parts: list[str] = []
    if festival:
        highlight_parts.append(festival)
    if solar_term and solar_term != festival and not (festival and solar_term in festival):
        highlight_parts.append(solar_term)
    if important_events and not highlight_parts:
        highlight_parts.append(important_events[0])

    highlight = " ".join(highlight_parts)

    candidates = [
        " ".join(p for p in (local_date_str, weekday_cn, lunar_text, highlight) if p),
        " ".join(p for p in (local_date_str, weekday_cn, highlight) if p),
        " ".join(p for p in (local_date_str, weekday_cn, lunar_text) if p),
        f"{local_date_str} {weekday_cn}",
    ]
    for cand in candidates:
        if len(cand) <= _MAX_TAG_LEN:
            return cand
    return candidates[-1][:_MAX_TAG_LEN]


def get_calendar_context(
    local_dt: datetime,
    important_dates: list[dict[str, Any]] | None = None,
    holiday_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute complete local calendar context with zero LLM and zero network calls."""
    target_date = local_dt.date() if isinstance(local_dt, datetime) else local_dt
    local_date_str = target_date.isoformat()
    weekday_cn = _WEEKDAYS_CN[target_date.weekday()]

    lunar = solar_to_lunar(target_date)
    lunar_text = lunar.text if lunar is not None else ""
    solar_term = get_solar_term(target_date)

    # Detect Chinese New Year's Eve (除夕): tomorrow is lunar 1-1 (non-leap)
    tomorrow_lunar = solar_to_lunar(target_date + timedelta(days=1))
    is_chuxi = (
        tomorrow_lunar is not None
        and not tomorrow_lunar.is_leap
        and tomorrow_lunar.month == 1
        and tomorrow_lunar.day == 1
    )

    lunar_festival: str | None = None
    if is_chuxi:
        lunar_festival = "除夕"
    elif lunar is not None and not lunar.is_leap:
        lunar_festival = _LUNAR_FESTIVALS.get((lunar.month, lunar.day))

    gregorian_festival = _GREGORIAN_FESTIVALS.get((target_date.month, target_date.day))
    solar_term_festival = "清明节" if solar_term == "清明" else None

    override_day_type, override_name = _resolve_holiday_override(local_date_str, holiday_overrides)

    festival = override_name or lunar_festival or solar_term_festival or gregorian_festival

    # Statutory holiday check
    is_statutory_holiday = (
        (target_date.month, target_date.day) in _STATUTORY_GREGORIAN_HOLIDAYS
        or is_chuxi
        or (lunar is not None and not lunar.is_leap and (lunar.month, lunar.day) in _STATUTORY_LUNAR_HOLIDAYS)
        or solar_term == "清明"
    )

    is_natural_weekend = target_date.weekday() >= 5
    if override_day_type is not None:
        day_type = override_day_type
    elif is_statutory_holiday:
        day_type = "holiday"
    elif is_natural_weekend:
        day_type = "weekend"
    else:
        day_type = "workday"

    day_type_label = _DAY_TYPE_CN.get(day_type, day_type)
    if override_day_type == "workday" and is_natural_weekend:
        day_type_label = "工作日（调休补班）"
    elif override_day_type == "holiday" and not is_natural_weekend and not is_statutory_holiday:
        day_type_label = "节假日（调休）"

    season = _season_cn(target_date.month)
    important_event_details = _match_important_dates_detailed(target_date, lunar, important_dates)
    important_events = [item["title"] for item in important_event_details]
    brief_tag = _build_brief_tag(
        local_date_str=local_date_str,
        weekday_cn=weekday_cn,
        lunar_text=lunar_text,
        solar_term=solar_term,
        festival=festival,
        important_events=important_events,
    )

    ctx: dict[str, Any] = {
        "local_date": local_date_str,
        "weekday_cn": weekday_cn,
        "day_type": day_type,
        "day_type_label": day_type_label,
        "lunar_text": lunar_text,
        "lunar_year": lunar.year if lunar else None,
        "lunar_month": lunar.month if lunar else None,
        "lunar_day": lunar.day if lunar else None,
        "lunar_is_leap": lunar.is_leap if lunar else False,
        "solar_term": solar_term,
        "festival": festival,
        "season": season,
        "important_events": important_events,
        "important_event_details": important_event_details,
        "brief_tag": brief_tag,
    }
    ctx["summary"] = build_calendar_summary(ctx)
    return ctx


def format_live_calendar_tag(cal_ctx: dict[str, Any], town_weather: str = "") -> str:
    """Merge calendar brief tag and optional town virtual weather strictly within <= 35 chars."""
    weather = " ".join(str(town_weather or "").split()).strip()
    brief = str(cal_ctx.get("brief_tag") or "").strip()

    if not weather:
        return brief[:_MAX_TAG_LEN]

    date_str = str(cal_ctx.get("local_date") or "").strip()
    weekday_cn = str(cal_ctx.get("weekday_cn") or "").strip()
    lunar_text = str(cal_ctx.get("lunar_text") or "").strip()
    festival = str(cal_ctx.get("festival") or "").strip()
    solar_term = str(cal_ctx.get("solar_term") or "").strip()
    highlight_parts: list[str] = []
    if festival:
        highlight_parts.append(festival)
    if solar_term and solar_term != festival and not (festival and solar_term in festival):
        highlight_parts.append(solar_term)
    combined_highlight = " ".join(highlight_parts)
    primary_highlight = festival or solar_term
    short_date = date_str[5:] if len(date_str) == 10 else date_str

    candidates = [
        f"{brief} · {weather}" if brief else weather,
        " ".join(p for p in (date_str, weekday_cn, combined_highlight) if p) + f" · {weather}",
        " ".join(p for p in (date_str, weekday_cn, primary_highlight) if p) + f" · {weather}",
        " ".join(p for p in (date_str, weekday_cn, lunar_text) if p) + f" · {weather}",
        " ".join(p for p in (date_str, weekday_cn) if p) + f" · {weather}",
        " ".join(p for p in (short_date, weekday_cn, combined_highlight) if p) + f" · {weather}",
        " ".join(p for p in (short_date, weekday_cn, primary_highlight) if p) + f" · {weather}",
        " ".join(p for p in (short_date, primary_highlight) if p) + f" · {weather}",
        " ".join(p for p in (short_date, weekday_cn) if p) + f" · {weather}",
    ]
    for cand in candidates:
        cand = cand.strip()
        if len(cand) <= _MAX_TAG_LEN:
            return cand

    # Preserve festival/solar_term even when weather string is unusually long
    if primary_highlight:
        prefix = " ".join(p for p in (short_date, primary_highlight) if p) + " · "
        if len(prefix) + 2 <= _MAX_TAG_LEN:
            rem = _MAX_TAG_LEN - len(prefix)
            return f"{prefix}{weather[: rem - 1].rstrip('，、；：,. ')}…"
    return candidates[-1][:_MAX_TAG_LEN]


class CalendarContextService:
    """Optional DB-backed facade reading timezone, important_dates, holiday_overrides, and town_weather_by_date/town_weather."""

    def __init__(self, db: Any, settings: Any) -> None:
        self.db = db
        self.settings = settings

    async def get_today_context(self, now_utc: datetime | None = None) -> dict[str, Any]:
        tz_name = str(await self.db.get_config("system_timezone", self.settings.system_timezone))
        important_dates = await self.db.get_config("important_dates", [])
        holiday_overrides = await self.db.get_config("holiday_overrides", {})
        local_dt = get_local_now(tz_name=tz_name, now_utc=now_utc)
        return get_calendar_context(
            local_dt=local_dt,
            important_dates=important_dates if isinstance(important_dates, list) else [],
            holiday_overrides=holiday_overrides if isinstance(holiday_overrides, dict) else {},
        )

    async def get_live_important_events_line(
        self,
        now_utc: datetime | None = None,
        *,
        max_chars: int = 120,
    ) -> str:
        ctx = await self.get_today_context(now_utc=now_utc)
        return format_live_important_events_line(ctx, max_chars=max_chars)

    async def get_live_calendar_and_weather(self, now_utc: datetime | None = None) -> tuple[str, str]:
        """Only virtual weather shares the calendar's 35-character budget."""
        view = await weather_service.get_effective_weather_view(self.db)
        if view["mode"] in ("real", "override") and view.get("snapshot"):
            ctx = await self.get_today_context(now_utc=now_utc)
            return format_live_calendar_tag(ctx), weather_codes.format_live_weather_line(view["snapshot"])
        return await self.get_live_tag(now_utc=now_utc), ""

    async def get_live_tag(self, now_utc: datetime | None = None) -> str:
        ctx = await self.get_today_context(now_utc=now_utc)
        local_date = str(ctx.get("local_date") or "").strip()
        town_weather = ""
        weather_by_date = await self.db.get_config("town_weather_by_date", {})
        if isinstance(weather_by_date, dict) and local_date:
            raw_today = weather_by_date.get(local_date)
            if isinstance(raw_today, dict):
                town_weather = str(raw_today.get("weather") or raw_today.get("text") or "").strip()
            elif raw_today is not None:
                town_weather = str(raw_today).strip()
        if not town_weather:
            weather_cfg = await self.db.get_config("town_weather", "")
            if isinstance(weather_cfg, dict):
                town_weather = str(weather_cfg.get("weather") or weather_cfg.get("text") or "").strip()
            elif weather_cfg is not None:
                town_weather = str(weather_cfg).strip()
        return format_live_calendar_tag(ctx, town_weather=town_weather)
