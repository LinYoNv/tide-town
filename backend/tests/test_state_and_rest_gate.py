"""Comprehensive unit & integration tests for calendar_context, state_service, and rest_gate (M2-02/06/07)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.world.calendar_context import (
    CalendarContextService,
    format_live_calendar_tag,
    get_calendar_context,
    get_local_now,
    get_solar_term,
    get_year_solar_terms,
    solar_to_lunar,
)
from app.world.rest_gate import RestGate, is_emergency_message
from app.world.state_service import (
    CARE_WARMTH_LABEL,
    MAX_CONDITIONS,
    MAX_MOOD_DELTA,
    MOOD_BASELINE,
    SELF_DEPRECATION_CARE_LABEL,
    StateService,
    classify_emotion_target,
)


async def _init_test_db(tmp_path: Path) -> tuple[Database, Settings]:
    settings = Settings(data_dir=tmp_path / "data")
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (id, name, persona_text, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("char_a", "林小满", "温柔细心的室友", now, now),
        )
        await conn.execute(
            """
            INSERT INTO characters (id, name, persona_text, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("char_b", "苏清禾", "冷静干练的室友", now, now),
        )
    return db, settings


async def _insert_timeline_msg(
    db: Database,
    *,
    channel: str = "phone",
    room_key: str = "phone:dm:char_a",
    sender_type: str = "user",
    sender_id: str = "user",
    visible_char_ids: list[str],
    content: str,
    recalled_at: str | None = None,
) -> int:
    now = utc_now_iso()
    async with db.write_transaction() as conn:
        seq = await db.next_timeline_seq(conn)
        await conn.execute(
            """
            INSERT INTO timeline_messages (
              seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json, recalled_at, created_at
            )
            VALUES (?, ?, ?, NULL, ?, ?, ?, ?, '[]', ?, ?)
            """,
            (
                seq,
                channel,
                room_key,
                sender_type,
                sender_id,
                json.dumps(visible_char_ids, ensure_ascii=False),
                content,
                recalled_at,
                now,
            ),
        )
    return seq


# =====================================================================
# 1. Calendar Context Tests (M2-02 zero-LLM local calendar)
# =====================================================================


def test_get_local_now_timezone_conversion() -> None:
    utc_dt = datetime(2026, 12, 21, 18, 30, 0, tzinfo=timezone.utc)
    shanghai_dt = get_local_now("Asia/Shanghai", now_utc=utc_dt)
    assert shanghai_dt.year == 2026
    assert shanghai_dt.month == 12
    assert shanghai_dt.day == 22
    assert shanghai_dt.hour == 2
    assert shanghai_dt.minute == 30

    # Naive datetime is treated as UTC
    naive_dt = datetime(2026, 2, 16, 17, 0, 0)
    shanghai_cny = get_local_now("Asia/Shanghai", now_utc=naive_dt)
    assert shanghai_cny.date().isoformat() == "2026-02-17"


def test_lunar_conversion_and_traditional_festivals() -> None:
    # 2026 Chinese New Year's Eve (除夕) & Spring Festival (春节)
    chuxi = get_calendar_context(datetime(2026, 2, 16, 20, 0))
    assert chuxi["lunar_text"] == "腊月廿九"
    assert chuxi["festival"] == "除夕"
    assert chuxi["day_type"] == "holiday"

    cny = get_calendar_context(datetime(2026, 2, 17, 9, 0))
    assert cny["lunar_text"] == "正月初一"
    assert cny["festival"] == "春节"
    assert cny["day_type"] == "holiday"
    assert cny["weekday_cn"] == "周二"

    # Lantern Festival (元宵节)
    lantern = get_calendar_context(datetime(2026, 3, 3, 19, 0))
    assert lantern["lunar_text"] == "正月十五"
    assert lantern["festival"] == "元宵节"

    # Dragon Boat Festival (端午节)
    duanwu = get_calendar_context(datetime(2026, 6, 19, 10, 0))
    assert duanwu["lunar_text"] == "五月初五"
    assert duanwu["festival"] == "端午节"
    assert duanwu["day_type"] == "holiday"

    # Qixi (七夕节)
    qixi = get_calendar_context(datetime(2026, 8, 19, 10, 0))
    assert qixi["lunar_text"] == "七月初七"
    assert qixi["festival"] == "七夕节"

    # Mid-Autumn Festival (中秋节)
    mid_autumn = get_calendar_context(datetime(2026, 9, 25, 20, 0))
    assert mid_autumn["lunar_text"] == "八月十五"
    assert mid_autumn["festival"] == "中秋节"
    assert mid_autumn["day_type"] == "holiday"

    # Double Ninth Festival (重阳节)
    chongyang = get_calendar_context(datetime(2026, 10, 18, 10, 0))
    assert chongyang["lunar_text"] == "九月初九"
    assert chongyang["festival"] == "重阳节"

    # Leap month accuracy check: 2025-07-25 is 闰六月初一
    leap_lunar = solar_to_lunar(datetime(2025, 7, 25).date())
    assert leap_lunar is not None
    assert (leap_lunar.year, leap_lunar.month, leap_lunar.day, leap_lunar.is_leap) == (2025, 6, 1, True)
    assert leap_lunar.text == "闰六月初一"

    # Real 腊月初三 (2027-01-10)
    layue3 = get_calendar_context(datetime(2027, 1, 10, 10, 0))
    assert layue3["lunar_text"] == "腊月初三"


def test_all_24_solar_terms_and_winter_solstice_2026() -> None:
    terms_2026 = get_year_solar_terms(2026)
    assert len(terms_2026) == 24
    expected_terms = {
        "小寒", "大寒", "立春", "雨水", "惊蛰", "春分",
        "清明", "谷雨", "立夏", "小满", "芒种", "夏至",
        "小暑", "大暑", "立秋", "处暑", "白露", "秋分",
        "寒露", "霜降", "立冬", "小雪", "大雪", "冬至",
    }
    assert set(terms_2026.values()) == expected_terms

    # Verify key 2026 dates against official Chinese observatory dates
    assert get_solar_term(datetime(2026, 2, 4).date()) == "立春"
    assert get_solar_term(datetime(2026, 4, 5).date()) == "清明"
    assert get_solar_term(datetime(2026, 6, 21).date()) == "夏至"
    assert get_solar_term(datetime(2026, 12, 22).date()) == "冬至"

    dongzhi = get_calendar_context(datetime(2026, 12, 22, 12, 0))
    assert dongzhi["local_date"] == "2026-12-22"
    assert dongzhi["weekday_cn"] == "周二"
    assert dongzhi["solar_term"] == "冬至"
    assert dongzhi["season"] == "冬季"
    assert dongzhi["lunar_text"] == "冬月十四"
    assert "冬至" in dongzhi["brief_tag"]
    assert len(dongzhi["brief_tag"]) <= 35


def test_workday_weekend_holiday_overrides_and_important_dates() -> None:
    # 2026-12-01 is Tuesday (workday)
    ctx_work = get_calendar_context(
        datetime(2026, 12, 1, 10, 0),
        important_dates=[
            {"name": "相识纪念日", "month": 12, "day": 1},
            {"name": "她的生日", "month": 5, "day": 20},
        ],
    )
    assert ctx_work["weekday_cn"] == "周二"
    assert ctx_work["day_type"] == "workday"
    assert ctx_work["important_events"] == ["相识纪念日"]

    # 2026-12-05 is Saturday (weekend), overridden to workday (调休补班)
    ctx_weekend = get_calendar_context(datetime(2026, 12, 5, 10, 0))
    assert ctx_weekend["day_type"] == "weekend"

    ctx_adjusted_work = get_calendar_context(
        datetime(2026, 12, 5, 10, 0),
        holiday_overrides={"2026-12-05": "workday"},
    )
    assert ctx_adjusted_work["day_type"] == "workday"

    # Format B override: extra holiday on a regular Wednesday
    ctx_adjusted_holiday = get_calendar_context(
        datetime(2026, 10, 7, 10, 0),
        holiday_overrides={"holidays": ["2026-10-07"], "workdays": ["2026-10-10"]},
    )
    assert ctx_adjusted_holiday["day_type"] == "holiday"


def test_format_live_calendar_tag_length_cap() -> None:
    dongzhi = get_calendar_context(datetime(2026, 12, 22, 12, 0))
    tag_short = format_live_calendar_tag(dongzhi, town_weather="微冷小雨")
    assert "微冷小雨" in tag_short
    assert "冬至" in tag_short
    assert len(tag_short) <= 35

    # Even with an unusually long weather description, hard cap <= 35 holds
    tag_long = format_live_calendar_tag(
        dongzhi,
        town_weather="傍晚微凉伴随断断续续的小雨与轻柔晚风",
    )
    assert len(tag_long) <= 35


@pytest.mark.asyncio
async def test_calendar_context_service_reads_system_config(tmp_path: Path) -> None:
    db, settings = await _init_test_db(tmp_path)
    try:
        await db.set_config("important_dates", [{"name": "冬至吃饺子纪念", "month": 12, "day": 22}])
        await db.set_config("holiday_overrides", {"2026-12-22": "holiday"})
        await db.set_config("town_weather", "晴朗微冷")

        svc = CalendarContextService(db, settings)
        utc_dt = datetime(2026, 12, 22, 4, 0, tzinfo=timezone.utc)
        ctx = await svc.get_today_context(now_utc=utc_dt)
        assert ctx["local_date"] == "2026-12-22"
        assert ctx["solar_term"] == "冬至"
        assert ctx["day_type"] == "holiday"
        assert ctx["important_events"] == ["冬至吃饺子纪念"]

        live_tag = await svc.get_live_tag(now_utc=utc_dt)
        assert "晴朗微冷" in live_tag
        assert len(live_tag) <= 35
    finally:
        await db.close()


# =====================================================================
# 2. Emotion Attribution, Anti-Whiplash & Decay Tests (M2-06)
# =====================================================================


def test_classify_emotion_target_matrix() -> None:
    assert classify_emotion_target("Traceback (most recent call last):\n  ValueError: bad").category == "code_or_error"
    assert classify_emotion_target("```python\nraise TypeError('oops')\n```").category == "code_or_error"
    assert classify_emotion_target("接口返回了 HTTP 500 报错怎么办").category == "code_or_error"

    assert classify_emotion_target("我老板真讨厌气死我了").category == "third_party_vent"
    assert classify_emotion_target("今天甲方太离谱了，真烦死人").category == "third_party_vent"
    assert classify_emotion_target("朋友说“你真烦，快闭嘴”，我听着都无语").category == "third_party_vent"

    assert classify_emotion_target("我好蠢，我太菜了真没用").category == "user_self_deprecation"
    assert classify_emotion_target("多喝热水早点休息，别着凉了").category == "user_care"
    assert classify_emotion_target("对不起，我错了，别生气了").category == "apology"
    assert classify_emotion_target("你真烦，快闭嘴别理我").category == "direct_to_char_negative"
    assert classify_emotion_target("喜欢你，有你真好，谢谢你").category == "direct_to_char_positive"
    assert classify_emotion_target("今天中午想吃番茄炒蛋").category == "neutral"

    # Mixed third-party + direct attack outside quotes must NOT be masked as third-party vent
    assert classify_emotion_target("我老板真烦，你也闭嘴别理我").category == "direct_to_char_negative"


@pytest.mark.asyncio
async def test_state_service_code_and_third_party_strict_zero_delta(tmp_path: Path) -> None:
    db, settings = await _init_test_db(tmp_path)
    try:
        svc = StateService(db, settings)
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

        # Auto-initializes baseline 6.0 / energy 80
        init_state = await svc.get_state("char_a")
        assert init_state["mood_joy"] == MOOD_BASELINE
        assert init_state["mood_anger"] == MOOD_BASELINE
        assert init_state["mood_sorrow"] == MOOD_BASELINE
        assert init_state["mood_fear"] == MOOD_BASELINE
        assert init_state["energy"] == 80

        # M2-06: Python Traceback / ValueError -> strictly 0.0 delta
        res_err = await svc.settle_interaction(
            "char_a",
            "Traceback (most recent call last):\n  File \"a.py\", line 12\nValueError: invalid literal",
            now=t0,
        )
        assert res_err["category"] == "code_or_error"
        assert res_err["deltas"]["mood_anger"] == 0.0
        assert res_err["deltas"]["mood_sorrow"] == 0.0
        assert res_err["deltas"]["mood_fear"] == 0.0
        assert res_err["deltas"]["mood_joy"] == 0.0

        # M2-06: Venting about boss -> strictly 0.0 delta
        res_vent = await svc.settle_interaction(
            "char_a",
            "我老板真讨厌气死我了",
            now=t0 + timedelta(minutes=1),
        )
        assert res_vent["category"] == "third_party_vent"
        assert res_vent["deltas"]["mood_anger"] == 0.0
        assert res_vent["deltas"]["mood_sorrow"] == 0.0
        assert res_vent["deltas"]["mood_fear"] == 0.0
        assert res_vent["deltas"]["mood_joy"] == 0.0

        # User self-deprecation -> zero harm + gentle care condition
        res_self = await svc.settle_interaction(
            "char_a",
            "我好蠢，真没用",
            now=t0 + timedelta(minutes=2),
        )
        assert res_self["category"] == "user_self_deprecation"
        assert res_self["deltas"]["mood_anger"] == 0.0
        assert res_self["deltas"]["mood_sorrow"] == 0.0
        assert res_self["deltas"]["mood_fear"] == 0.0
        assert any(c["label"] == SELF_DEPRECATION_CARE_LABEL for c in res_self["added_conditions"])
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_state_service_step_limit_apology_care_and_prompt_clipping(tmp_path: Path) -> None:
    db, settings = await _init_test_db(tmp_path)
    try:
        svc = StateService(db, settings)
        t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)

        # Direct negative criticism: strictly |delta| <= 1.5
        res_neg1 = await svc.settle_interaction("char_a", "你真烦，你闭嘴，讨厌你，别理我", now=t0)
        assert res_neg1["category"] == "direct_to_char_negative"
        for axis in ("mood_joy", "mood_anger", "mood_sorrow", "mood_fear"):
            assert abs(res_neg1["deltas"][axis]) <= MAX_MOOD_DELTA
        assert res_neg1["deltas"]["mood_anger"] > 0.0
        assert res_neg1["deltas"]["mood_sorrow"] > 0.0

        # Another negative turn to push anger & sorrow higher (still capped per turn)
        res_neg2 = await svc.settle_interaction("char_a", "你怎么这么笨，别理我", now=t0 + timedelta(minutes=2))
        for axis in ("mood_joy", "mood_anger", "mood_sorrow", "mood_fear"):
            assert abs(res_neg2["deltas"][axis]) <= MAX_MOOD_DELTA
        anger_before_apology = res_neg2["after"]["mood_anger"]
        sorrow_before_apology = res_neg2["after"]["mood_sorrow"]
        assert anger_before_apology > 7.5
        assert sorrow_before_apology > 7.0

        # Apology: prioritizes draining existing anger/sorrow (<= 1.5), restrained joy increase
        res_apo = await svc.settle_interaction("char_a", "对不起，我错了，别生气了", now=t0 + timedelta(minutes=5))
        assert res_apo["category"] == "apology"
        assert res_apo["deltas"]["mood_anger"] < -0.5
        assert res_apo["deltas"]["mood_sorrow"] < -0.4
        assert abs(res_apo["deltas"]["mood_anger"]) <= MAX_MOOD_DELTA
        assert abs(res_apo["deltas"]["mood_sorrow"]) <= MAX_MOOD_DELTA
        assert 0.0 <= res_apo["deltas"]["mood_joy"] <= 0.35

        # Lower energy slightly to verify care energy boost
        await db.execute_write("UPDATE character_states SET energy = 70 WHERE character_id = ?", ("char_a",))

        # Care message: accelerates negative recovery + energy boost + 4~6h warm condition
        t_care = t0 + timedelta(minutes=10)
        res_care = await svc.settle_interaction("char_a", "多喝热水早点休息，别着凉", now=t_care)
        assert res_care["category"] == "user_care"
        assert res_care["deltas"]["mood_anger"] < 0.0
        assert res_care["deltas"]["mood_sorrow"] < 0.0
        assert res_care["deltas"]["energy"] > 0
        assert res_care["after"]["energy"] == 75

        warm_conds = [c for c in res_care["added_conditions"] if c["label"] == CARE_WARMTH_LABEL]
        assert len(warm_conds) == 1
        exp_dt = datetime.fromisoformat(warm_conds[0]["expires_at"].replace("Z", "+00:00"))
        ttl_hours = (exp_dt - t_care).total_seconds() / 3600.0
        assert 4.0 <= ttl_hours <= 6.0

        # format_state_for_prompt: strictly NO raw numbers or physiological field names
        prompt_text = await svc.format_state_for_prompt("char_a", include_care_context=False, now=t_care + timedelta(minutes=1))
        assert CARE_WARMTH_LABEL in prompt_text
        assert not re.search(r"\d", prompt_text), f"Prompt state leaked digits: {prompt_text!r}"
        for forbidden in ("energy=", "mood_joy", "mood_anger", "mood_sorrow", "mood_fear", "饥饿", "健康值"):
            assert forbidden not in prompt_text
        assert "\n\n" not in prompt_text

        # With care context enabled: still zero raw numbers
        care_prompt_text = await svc.format_state_for_prompt("char_a", include_care_context=True, now=t_care + timedelta(minutes=1))
        assert not re.search(r"\d", care_prompt_text), f"Care prompt leaked digits: {care_prompt_text!r}"
        assert "精神状态" in care_prompt_text
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_state_service_half_life_decay_energy_conditions_and_epoch(tmp_path: Path) -> None:
    db, settings = await _init_test_db(tmp_path)
    try:
        svc = StateService(db, settings)
        t0 = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
        t0_iso = t0.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        await svc.get_state("char_a")
        await svc.get_state("char_b")

        # Seed char_a awake with elevated anger (8.0) and an expired + active condition
        conds = [
            {"label": "已过期标签", "expires_at": (t0 + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")},
            {"label": CARE_WARMTH_LABEL, "expires_at": (t0 + timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")},
        ]
        await db.execute_write(
            """
            UPDATE character_states
            SET mood_anger = 8.0, mood_joy = 4.0, energy = 80, sleep_state = 'awake',
                conditions_json = ?, mood_updated_at = ?, updated_at = ?
            WHERE character_id = 'char_a'
            """,
            (json.dumps(conds, ensure_ascii=False), t0_iso, t0_iso),
        )
        # Seed char_b asleep with lower energy (50) and sorrow (9.0)
        await db.execute_write(
            """
            UPDATE character_states
            SET mood_sorrow = 9.0, energy = 50, sleep_state = 'asleep',
                mood_updated_at = ?, updated_at = ?
            WHERE character_id = 'char_b'
            """,
            (t0_iso, t0_iso),
        )

        # Advance exactly 90 minutes (one half-life)
        t_90 = t0 + timedelta(minutes=90)
        count = await svc.decay_all_states(now=t_90)
        assert count == 2

        st_a = await svc.get_state("char_a")
        assert st_a["mood_anger"] == pytest.approx(7.0, abs=1e-3)
        assert st_a["mood_joy"] == pytest.approx(5.0, abs=1e-3)
        assert st_a["energy"] < 80
        assert [c["label"] for c in st_a["conditions"]] == [CARE_WARMTH_LABEL]

        st_b = await svc.get_state("char_b")
        assert st_b["mood_sorrow"] == pytest.approx(7.5, abs=1e-3)
        assert st_b["energy"] > 50

        # Advance another 90 minutes (total 180 min -> quarter of initial excess)
        t_180 = t_90 + timedelta(minutes=90)
        await svc.decay_all_states(now=t_180)
        st_a2 = await svc.get_state("char_a")
        assert st_a2["mood_anger"] == pytest.approx(6.5, abs=1e-3)

        # Verify conditions_json cap <= 16
        many_conds = [
            {"label": f"cond_{i}", "expires_at": (t_180 + timedelta(hours=10)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")}
            for i in range(22)
        ]
        await db.execute_write(
            "UPDATE character_states SET conditions_json = ? WHERE character_id = 'char_a'",
            (json.dumps(many_conds, ensure_ascii=False),),
        )
        await svc.settle_interaction("char_a", "多喝热水早点休息", now=t_180 + timedelta(minutes=1))
        st_capped = await svc.get_state("char_a")
        assert len(st_capped["conditions"]) <= MAX_CONDITIONS

        # Verify input_epoch monotonic bump
        assert await svc.get_input_epoch("char_a") == 0
        assert await svc.bump_input_epoch("char_a") == 1
        assert await svc.bump_input_epoch("char_a") == 2
        assert await svc.get_input_epoch("char_a") == 2
    finally:
        await db.close()


# =====================================================================
# 3. Sleep Gate (rest_gate) & Wakeup Unread Tests (M2-07)
# =====================================================================


def test_is_emergency_message_accuracy() -> None:
    assert is_emergency_message("出事了急事找你") is True
    assert is_emergency_message("我发烧了要去医院，帮帮我") is True
    assert is_emergency_message("救命，钥匙丢了回不去家") is True
    assert is_emergency_message("我刚才摔倒受伤流血了") is True

    # Ordinary late-night chat must NOT falsely wake
    assert is_emergency_message("今晚月亮挺圆") is False
    assert is_emergency_message("晚安，明天见") is False
    assert is_emergency_message("今天工作有点累，睡了吗") is False
    assert is_emergency_message("") is False


@pytest.mark.asyncio
async def test_rest_gate_full_lifecycle_and_character_isolation(tmp_path: Path) -> None:
    db, settings = await _init_test_db(tmp_path)
    try:
        gate = RestGate(db, settings)

        # Invalid sleep state rejected cleanly
        with pytest.raises(AppError) as exc_info:
            await gate.set_sleep_state("char_a", "hibernating")
        assert exc_info.value.code == "ERR_INVALID_SLEEP_STATE"

        # Put char_a to sleep while sleep_gate_enabled defaults to False -> replies immediately
        t_sleep = await gate.set_sleep_state("char_a", "asleep")
        assert t_sleep == {"prev_state": "awake", "new_state": "asleep", "woke_up": False}
        res_disabled = await gate.evaluate_phone_message("char_a", "今晚月亮挺圆")
        assert res_disabled == {"action": "reply_now", "reason": "awake_or_disabled"}

        # Enable sleep_gate_enabled -> ordinary message defers and does NOT advance cursor
        await db.set_config("sleep_gate_enabled", True)
        await gate.mark_wakeup_processed("char_a", 1)  # baseline cursor = 1

        # Insert seq 1 (already seen), seq 2 (char_a DM), seq 3 (char_b private DM - MUST NOT LEAK),
        # seq 4 (recalled char_a DM - MUST NOT APPEAR), seq 5 (group visible to both), seq 6 (character msg)
        s1 = await _insert_timeline_msg(db, visible_char_ids=["char_a"], content="睡前旧消息")
        assert s1 == 1
        s2 = await _insert_timeline_msg(db, visible_char_ids=["char_a"], content="今晚月亮挺圆")
        res_defer = await gate.evaluate_phone_message("char_a", "今晚月亮挺圆")
        assert res_defer["action"] == "defer_asleep"
        assert res_defer["reason"] == "character_asleep"
        assert "睡着" in res_defer["notice"]

        # Verify cursor was NOT advanced by evaluate_phone_message
        cur_row = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = 'char_a' AND scope_key = 'global'"
        )
        assert cur_row is not None and int(cur_row["last_seen_seq"]) == 1

        # Insert char_b private message (must remain strictly isolated from char_a)
        await _insert_timeline_msg(
            db,
            room_key="phone:dm:char_b",
            visible_char_ids=["char_b"],
            content="只给B看的秘密暗号蓝莓派",
        )
        # Insert recalled message for char_a (must be ignored)
        await _insert_timeline_msg(
            db,
            visible_char_ids=["char_a"],
            content="已撤回的消息",
            recalled_at=utc_now_iso(),
        )
        # Insert group message visible to both char_a and char_b
        s5 = await _insert_timeline_msg(
            db,
            room_key="phone:group",
            visible_char_ids=["char_a", "char_b"],
            content="明早一起吃早餐吧",
        )
        # Insert character message (sender_type='character', should not be in user unread)
        await _insert_timeline_msg(
            db,
            room_key="phone:group",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="好呀我也去",
        )

        # Wake up char_a manually and collect unread backlog
        t_wake = await gate.set_sleep_state("char_a", "awake")
        assert t_wake == {"prev_state": "asleep", "new_state": "awake", "woke_up": True}

        unread_a = await gate.collect_wakeup_unread("char_a")
        assert [m["seq"] for m in unread_a] == [s2, s5]
        assert [m["content"] for m in unread_a] == ["今晚月亮挺圆", "明早一起吃早餐吧"]
        assert all("蓝莓派" not in m["content"] for m in unread_a)

        # Mark wakeup processed -> cursor advances, unread becomes empty, cursor is monotonic
        await gate.mark_wakeup_processed("char_a", s5)
        assert await gate.collect_wakeup_unread("char_a") == []
        await gate.mark_wakeup_processed("char_a", 2)  # lower seq must not regress cursor
        cur_after = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = 'char_a' AND scope_key = 'global'"
        )
        assert int(cur_after["last_seen_seq"]) == s5

        # Put char_a back to sleep and test emergency keyword wakeup
        await gate.set_sleep_state("char_a", "asleep")
        res_emerg = await gate.evaluate_phone_message("char_a", "出事了急事找你")
        assert res_emerg == {"action": "wake_and_reply", "reason": "emergency_keyword"}

        st_after_emerg = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = 'char_a'")
        assert st_after_emerg is not None and st_after_emerg["sleep_state"] == "awake"

        # Disable sleep_gate_enabled while asleep -> immediately replies
        await gate.set_sleep_state("char_a", "asleep")
        await db.set_config("sleep_gate_enabled", False)
        res_off = await gate.evaluate_phone_message("char_a", "普通晚安消息")
        assert res_off == {"action": "reply_now", "reason": "awake_or_disabled"}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_rest_gate_wakeup_limit_32_and_cross_char_volume_isolation(tmp_path: Path) -> None:
    db, settings = await _init_test_db(tmp_path)
    try:
        gate = RestGate(db, settings)
        # Flood 40 private messages to char_b first
        for i in range(40):
            await _insert_timeline_msg(
                db,
                room_key="phone:dm:char_b",
                visible_char_ids=["char_b"],
                content=f"B私聊_{i}",
            )
        # Then send 36 private messages to char_a
        char_a_seqs: list[int] = []
        for i in range(36):
            seq = await _insert_timeline_msg(
                db,
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content=f"A私聊_{i}",
            )
            char_a_seqs.append(seq)

        unread_a = await gate.collect_wakeup_unread("char_a")
        assert len(unread_a) == 32
        assert [m["seq"] for m in unread_a] == char_a_seqs[:32]
        assert all(m["content"].startswith("A私聊_") for m in unread_a)

        # Process first batch, remaining 4 arrive next
        await gate.mark_wakeup_processed("char_a", unread_a[-1]["seq"])
        unread_a_rest = await gate.collect_wakeup_unread("char_a")
        assert [m["seq"] for m in unread_a_rest] == char_a_seqs[32:]
    finally:
        await db.close()
