"""Targeted v1.1.0 Wave-1 B1 tests for living-world immersion:

- A1: Local calendar important_dates (with note), authoritative summary, live important-events line,
      and ScheduleService._resolve_calendar_context never shadowing real calendar fields with fallback.
- A3: Unified anti-hallucination slot tags (unreceipted completed -> [已过原计划/未确认执行]),
      current/next detail_note & human companion names in build_prompt_schedule_context,
      real speaker names in on-demand backstage timeline, and diary persona/user_name/sampling/catch-up mood isolation.
- D1: Gift outfit persistence (item_source + wear_count), format_outfit_one_line first-wear & gift footers,
      [你送的礼物] planner annotations + warm/special-day preference hint, and chat_gift logs in diary evidence.
- D3: Bookmarked quotes -> diary guaranteed retention (strict cross-char isolation, zero fourth-wall break),
      yesterday diary + non-expired planned commitments + qualitative mood -> next-day planner,
      and baseline-gated format_mood_whisper in backstage theater.
- D5: Non-expired living-room fridge notes (fridge_notes_json, max 3) injected into schedule_planner.

All SQLite, migrations, CalendarContextService, wardrobe_store, ScheduleService, and BackstageService
run for real. Only external LLM completions use explicit `[STUB: LLM]`.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.memory.classifier import tokenize_zh
from app.world import wardrobe_store
from app.world.backstage_service import BackstageService
from app.world.calendar_context import (
    CalendarContextService,
    format_live_calendar_tag,
    format_live_important_events_line,
    get_calendar_context,
)
from app.world.schedule_service import ScheduleService, _format_slot_status_tag
from app.world.state_service import CARE_WARMTH_LABEL, StateService
from app.world.wardrobe_assets import format_outfit_one_line

TZ = ZoneInfo("Asia/Shanghai")


def _utc_iso(dt: datetime) -> str:
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class _StubLLM:
    """[STUB: LLM] Deterministic in-memory LLM stub recording all prompts."""

    def __init__(self, responses: list[str | dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        **_kwargs: Any,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "manifest": manifest,
                "character_id": character_id,
            }
        )
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        raw = self._responses[idx]
        content = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_b1_{len(self.calls)}",
            provider_id="stub_util",
            model_id="stub-fast",
        )


def _valid_planner_json(outfit_item_id: str | None = None) -> dict[str, Any]:
    slots: list[dict[str, Any]] = []
    for h in range(24):
        if h < 7 or h >= 23:
            slots.append(
                {
                    "hour": h,
                    "room_id": "home_char_a_bedroom",
                    "activity": "在卧室熟睡",
                    "detail_note": "",
                    "companion_with": [],
                }
            )
        else:
            slots.append(
                {
                    "hour": h,
                    "room_id": "home_living" if h % 2 == 0 else "cafe_window",
                    "activity": "在客厅听黑胶" if h % 2 == 0 else "在窗边看书",
                    "detail_note": "",
                    "companion_with": [],
                }
            )
    return {
        "town_weather": "晴朗微风",
        "daily_outfit": "米白针织开衫配浅灰长裙",
        "outfit_item_id": outfit_item_id,
        "slots": slots,
    }


async def _init_world_db(tmp_path: Path) -> tuple[Database, Settings]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="WorldImmersionPass!1")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (
                id, name, short_bio, persona_text, default_routine_json,
                sort_order, enabled, created_at, updated_at
            )
            VALUES (
                'char_a', '林晚', '爱泡乌龙茶的温和室友',
                '林晚说话轻声细语，喜欢在句尾带一点温柔停顿，爱收集海边明信片和老式胶片。',
                '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}',
                0, 1, ?, ?
            )
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO characters (
                id, name, short_bio, persona_text, default_routine_json,
                sort_order, enabled, created_at, updated_at
            )
            VALUES (
                'char_b', '苏晴', '爱画水彩的元气室友',
                '苏晴语气轻快活泼，总爱分享街角新开的甜品店和画册灵感。',
                '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}',
                1, 1, ?, ?
            )
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (
                character_id, room_id, activity_text, sleep_state,
                energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
                conditions_json, mood_updated_at, updated_at
            )
            VALUES ('char_a', 'home_living', '在客厅泡茶', 'awake', 80, 6.0, 6.0, 6.0, 6.0, '[]', ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (
                character_id, room_id, activity_text, sleep_state,
                energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
                conditions_json, mood_updated_at, updated_at
            )
            VALUES ('char_b', 'home_living', '在客厅整理画具', 'awake', 80, 6.0, 6.0, 6.0, 6.0, '[]', ?, ?)
            """,
            (now_iso, now_iso),
        )
    await db.set_config("system_timezone", "Asia/Shanghai")
    return db, settings


async def _insert_timeline_msg(
    db: Database,
    *,
    channel: str,
    room_key: str,
    room_id: str | None,
    sender_type: str,
    sender_id: str,
    visible_char_ids: list[str],
    content: str,
    created_at_utc: datetime,
) -> int:
    ts_iso = _utc_iso(created_at_utc)
    async with db.write_transaction() as conn:
        seq = await db.next_timeline_seq(conn)
        cur = await conn.execute(
            """
            INSERT INTO timeline_messages (
              seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json,
              is_proactive, recalled_at, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, '[]', 0, NULL, ?)
            """,
            (
                seq,
                channel,
                room_key,
                room_id,
                sender_type,
                sender_id,
                json.dumps(visible_char_ids, ensure_ascii=False),
                content,
                ts_iso,
            ),
        )
        return int(cur.lastrowid or 0)


# =====================================================================
# 1. A1: Calendar Context, Important Dates (+note) & No Fallback Shadow
# =====================================================================


@pytest.mark.asyncio
async def test_a1_calendar_context_important_dates_note_summary_and_live_line(tmp_path: Path) -> None:
    db, settings = await _init_world_db(tmp_path)
    try:
        # Solar & lunar important dates carrying notes (both title/is_lunar and legacy name/calendar forms)
        important_dates = [
            {
                "id": "d1",
                "title": "海边初遇纪念日",
                "month": 12,
                "day": 22,
                "is_lunar": False,
                "note": "一起去灯塔看冬日日落",
            },
            {
                "id": "d2",
                "name": "农历冬月十四小聚",
                "month": 11,
                "day": 14,
                "calendar": "lunar",
                "kind": "gathering",
                "note": "记得煮姜撞奶",
            },
            {
                "id": "d3",
                "title": "其他月份生日",
                "month": 5,
                "day": 20,
                "is_lunar": False,
                "note": "不应命中",
            },
        ]
        # 2026-12-22 is Winter Solstice (冬至) and lunar 冬月十四
        ctx = get_calendar_context(
            datetime(2026, 12, 22, 10, 0),
            important_dates=important_dates,
            holiday_overrides={"2026-12-22": "holiday"},
        )

        # Backwards compatibility: important_events stays list[str]
        assert ctx["important_events"] == ["海边初遇纪念日", "农历冬月十四小聚"]
        # Rich details carry title/kind/note/date
        details = ctx["important_event_details"]
        assert len(details) == 2
        assert details[0]["title"] == "海边初遇纪念日"
        assert details[0]["note"] == "一起去灯塔看冬日日落"
        assert details[0]["date"] == "2026-12-22"
        assert details[1]["kind"] == "gathering"
        assert details[1]["note"] == "记得煮姜撞奶"

        # Authoritative summary integrates day_type, solar_term, lunar, and notes
        summary = ctx["summary"]
        assert "冬至" in summary
        assert "节假日" in summary
        assert "海边初遇纪念日（一起去灯塔看冬日日落）" in summary
        assert "记得煮姜撞奶" in summary
        assert "不应命中" not in summary

        # Live important events helper renders clean single-line note (and "" on ordinary day)
        live_line = format_live_important_events_line(ctx)
        assert "\n" not in live_line
        assert "海边初遇纪念日（一起去灯塔看冬日日落）" in live_line
        assert "农历冬月十四小聚（记得煮姜撞奶）" in live_line

        ordinary_ctx = get_calendar_context(datetime(2026, 12, 23, 10, 0), important_dates=important_dates)
        assert ordinary_ctx["important_events"] == []
        assert ordinary_ctx["important_event_details"] == []
        assert format_live_important_events_line(ordinary_ctx) == ""

        # Live tag preserves <= 35 cap even with long weather + festival/solar term
        long_tag = format_live_calendar_tag(ctx, town_weather="傍晚寒风夹着细碎雪粒轻轻飘落")
        assert len(long_tag) <= 35
        assert "冬至" in long_tag

        # CalendarContextService end-to-end against real DB
        await db.set_config("important_dates", important_dates)
        await db.set_config("holiday_overrides", {"2026-12-22": "holiday"})
        cal_svc = CalendarContextService(db=db, settings=settings)
        utc_dt = datetime(2026, 12, 22, 2, 0, tzinfo=timezone.utc)
        svc_ctx = await cal_svc.get_today_context(now_utc=utc_dt)
        assert "一起去灯塔看冬日日落" in svc_ctx["summary"]
        assert svc_ctx["important_event_details"][0]["note"] == "一起去灯塔看冬日日落"
        svc_live_line = await cal_svc.get_live_important_events_line(now_utc=utc_dt)
        assert "一起去灯塔看冬日日落" in svc_live_line
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_a1_schedule_resolve_calendar_context_no_fallback_shadowing(tmp_path: Path) -> None:
    db, settings = await _init_world_db(tmp_path)
    try:
        # 1. Custom calendar_fn returning real festival/day_type/important_events WITHOUT "summary"
        def custom_no_summary_calendar(_dt: datetime) -> dict[str, Any]:
            return {
                "local_date": "2026-02-17",
                "weekday_cn": "周二",
                "day_type": "holiday",
                "lunar_text": "正月初一",
                "festival": "春节",
                "brief_tag": "2026-02-17 周二 正月初一 春节",
                "important_events": [{"title": "新年之约", "note": "一起看港口烟火"}],
            }

        svc_custom = ScheduleService(db=db, settings=settings, llm_client=None, calendar_fn=custom_no_summary_calendar)
        resolved = await svc_custom._resolve_calendar_context(datetime(2026, 2, 17, 9, 0, tzinfo=TZ))
        assert "春节" in resolved["summary"]
        assert "节假日" in resolved["summary"]
        assert "新年之约（一起看港口烟火）" in resolved["summary"]
        # Fallback's "工作日" must NOT overwrite the real holiday summary!
        assert "工作日" not in resolved["summary"]

        # 2. CalendarContextService instance & get_today_context bound method both read DB configs cleanly
        await db.set_config(
            "important_dates",
            [{"title": "小满之约", "month": 12, "day": 22, "is_lunar": False, "note": "煮桂花米酒"}],
        )
        await db.set_config("holiday_overrides", {"2026-12-22": "holiday"})
        cal_svc = CalendarContextService(db=db, settings=settings)

        for injected in (cal_svc, cal_svc.get_today_context, get_calendar_context):
            svc = ScheduleService(db=db, settings=settings, llm_client=None, calendar_fn=injected)
            res = await svc._resolve_calendar_context(datetime(2026, 12, 22, 10, 0, tzinfo=TZ))
            assert "冬至" in res["summary"]
            assert "节假日" in res["summary"]
            assert "小满之约（煮桂花米酒）" in res["summary"]

        # 3. Reverse case: crashing calendar_fn cleanly degrades to local fallback without raising
        def broken_calendar(_dt: datetime) -> dict[str, Any]:
            raise RuntimeError("upstream calendar failure")

        svc_broken = ScheduleService(db=db, settings=settings, llm_client=None, calendar_fn=broken_calendar)
        fb = await svc_broken._resolve_calendar_context(datetime(2026, 12, 1, 10, 0, tzinfo=TZ))
        assert fb["date"] == "2026-12-01"
        assert "2026-12-01" in fb["summary"]
    finally:
        await db.close()


# =====================================================================
# 2. A3: Schedule Anti-Hallucination, detail_note, Companions & Backstage Names
# =====================================================================


@pytest.mark.asyncio
async def test_a3_schedule_anti_hallucination_detail_note_companions_and_backstage_speakers(tmp_path: Path) -> None:
    # Direct unit checks on _format_slot_status_tag
    assert _format_slot_status_tag("completed", None) == "[已过原计划/未确认执行]"
    assert _format_slot_status_tag("completed", "   ") == "[已过原计划/未确认执行]"
    assert "已确认" not in _format_slot_status_tag("completed", None)
    assert _format_slot_status_tag("completed", "和你在窗边喝完了手冲") == "[已确认执行: 和你在窗边喝完了手冲]"
    assert _format_slot_status_tag("planned", None) == "[计划中/未确认执行]"
    assert _format_slot_status_tag("skipped", None) == "[已跳过]"

    db, settings = await _init_world_db(tmp_path)
    try:
        await db.set_config("user_persona", {"name": "阿星", "description": "一起住在小镇的伙伴"})
        target_date = "2026-12-01"
        now_dt = datetime(2026, 12, 1, 14, 20, tzinfo=TZ)
        now_iso = utc_now_iso()

        # Seed slots including:
        # - 09:00 completed WITHOUT execution_receipt (MUST be marked [已过原计划/未确认执行], NEVER 已确认!)
        # - 10:00 planned without receipt
        # - 14:00 current slot with detail_note (>40 chars) + companions [char_b, user, char_a]
        # - 15:00 next slot with detail_note + unresolved internal id [char_ghost_99]
        # - 16:00 later slot with detail_note (should NOT bloat prompt)
        long_note = "打算试试店里刚到的耶加雪菲手冲顺便把上周没画完的明信片草图收个尾再写几句寄语"
        async with db.write_transaction() as conn:
            for h in range(24):
                rid, act, note, comps, st, rcpt = ("home_living", "在家休息", "", "[]", "planned", None)
                if h == 9:
                    rid, act, st, rcpt = ("park_lake", "清晨去湖边晨跑", "completed", None)
                elif h == 10:
                    rid, act, st, rcpt = ("bookstore_reading", "翻看摄影杂志", "planned", None)
                elif h == 14:
                    rid, act, note, comps = (
                        "cafe_window",
                        "在窗边喝手冲咖啡",
                        long_note,
                        json.dumps(["char_b", "user", "char_a"]),
                    )
                elif h == 15:
                    rid, act, note, comps = (
                        "bookstore_reading",
                        "挑海边胶片画册",
                        "顺便买两卷新贴纸",
                        json.dumps(["char_ghost_99", "user"]),
                    )
                elif h == 16:
                    rid, act, note, comps = ("park_lake", "沿湖散步", "第三时段细节不应注入", "[]")
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', ?, ?, 0, 60, ?, ?, ?, ?, ?, ?, 'daily_gen', 0, ?)
                    """,
                    (target_date, h, rid, act, note, comps, st, rcpt, now_iso),
                )

        # Seed visible backstage message (char_b speaking) & invisible backstage message (only char_b)
        await _insert_timeline_msg(
            db,
            channel="backstage",
            room_key="backstage:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="晚晚，这盒草莓大福分你一半呀",
            created_at_utc=datetime(2026, 12, 1, 11, 30, tzinfo=TZ).astimezone(timezone.utc),
        )
        await _insert_timeline_msg(
            db,
            channel="backstage",
            room_key="backstage:home_char_b_bedroom",
            room_id="home_char_b_bedroom",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_b"],
            content="绝密秘密画册绝不能让林晚看到",
            created_at_utc=datetime(2026, 12, 1, 12, 0, tzinfo=TZ).astimezone(timezone.utc),
        )

        svc = ScheduleService(db=db, settings=settings, llm_client=None)
        ctx = await svc.build_prompt_schedule_context("char_a", "你今天上午干嘛去了？", now=now_dt)

        live_txt = ctx["live_schedule_text"]
        assert "\n\n" not in live_txt
        # Current slot includes truncated detail_note & human companion names (NO raw ids, NO self)
        assert "耶加雪菲" in live_txt
        assert "同行：苏晴、阿星" in live_txt
        assert "char_b" not in live_txt
        assert "char_a" not in live_txt
        assert "char_ghost_99" not in live_txt
        # Next slot includes its detail_note & resolved user name
        assert "顺便买两卷新贴纸" in live_txt
        assert "同行：阿星" in live_txt
        # Third slot (16:00) stays concise without detail_note bloat
        assert "第三时段细节不应注入" not in live_txt

        # On-demand timeline: unreceipted completed MUST be [已过原计划/未确认执行] and ZERO "已确认" anywhere!
        tl = ctx["on_demand_timeline_text"]
        assert "清晨去湖边晨跑 [已过原计划/未确认执行]" in tl
        assert "completed/已确认" not in tl
        assert "已确认" not in tl
        # Real speaker name present in backstage line, invisible backstage strictly excluded
        assert "苏晴：晚晚，这盒草莓大福分你一半呀" in tl
        assert "绝密秘密画册" not in tl

        # Positive control: adding an execution_receipt flips that slot to [completed/已确认执行: ...]
        await db.execute_write(
            "UPDATE schedule_slots SET execution_receipt = '真的在湖边跑了两圈' WHERE character_id = 'char_a' AND hour = 9"
        )
        ctx_confirmed = await svc.build_prompt_schedule_context("char_a", "你今天上午干嘛去了？", now=now_dt)
        assert "[completed/已确认执行: 真的在湖边跑了两圈]" in ctx_confirmed["on_demand_timeline_text"]
    finally:
        await db.close()


# =====================================================================
# 3. D1: Gift Outfit Echo (Persistence, Formatting, Planner, Diary)
# =====================================================================


@pytest.mark.asyncio
async def test_d1_gift_outfit_persistence_formatting_planner_and_diary(tmp_path: Path) -> None:
    db, settings = await _init_world_db(tmp_path)
    try:
        gift_item = await wardrobe_store.create_wardrobe_item(
            db,
            "char_a",
            name="樱粉针织毛衣裙",
            description="柔软蓬松的樱花粉中长针织毛衣裙配奶白围巾与浅驼短靴，袖口绣着一圈精致小雪花纹样非常显温柔",
            category="outdoor",
            seasons=["winter", "autumn"],
            source="gift",
        )
        normal_item = await wardrobe_store.create_wardrobe_item(
            db,
            "char_a",
            name="深灰羊毛大衣",
            description="利落的深灰双面呢大衣配黑色针织内搭",
            category="outdoor",
            seasons=["winter"],
            source="user",
        )

        # build_planner_wardrobe_brief marks gift item ONLY
        brief_text, _items = await wardrobe_store.build_planner_wardrobe_brief(
            db, "char_a", local_date="2026-12-22"
        )
        gift_line = next(ln for ln in brief_text.splitlines() if gift_item["id"] in ln)
        normal_line = next(ln for ln in brief_text.splitlines() if normal_item["id"] in ln)
        assert "[你送的礼物]" in gift_line
        assert "[你送的礼物]" not in normal_line

        # First wear: persists item_source='gift' & wear_count=1; one-line includes （你送的 · 首次上身） within <= 80 chars
        wear1 = await wardrobe_store.wear_outfit(
            db,
            "char_a",
            wardrobe_item_id=gift_item["id"],
            source="chat_gift",
            local_date="2026-12-22",
            hour=11,
        )
        cur1 = wear1["current_outfit"]
        assert cur1["item_source"] == "gift"
        assert cur1["wear_count"] == 1
        line1 = format_outfit_one_line(cur1, max_chars=80)
        assert len(line1) <= 80
        assert line1.endswith("（你送的 · 首次上身）")

        # Verify persisted JSON in character_states
        st_row = await db.fetchone(
            "SELECT current_outfit_json FROM character_states WHERE character_id = 'char_a'"
        )
        assert st_row is not None
        parsed_cs = wardrobe_store.parse_current_outfit_json(st_row["current_outfit_json"])
        assert parsed_cs is not None
        assert parsed_cs["item_source"] == "gift"
        assert parsed_cs["wear_count"] == 1

        # Second wear: wear_count=2 -> footer switches to （你送的） without 首次上身
        wear2 = await wardrobe_store.wear_outfit(
            db,
            "char_a",
            wardrobe_item_id=gift_item["id"],
            source="manual",
            local_date="2026-12-23",
            hour=9,
        )
        cur2 = wear2["current_outfit"]
        assert cur2["item_source"] == "gift"
        assert cur2["wear_count"] == 2
        line2 = format_outfit_one_line(cur2, max_chars=80)
        assert line2.endswith("（你送的）")
        assert "首次上身" not in line2

        # Non-gift item has zero gift footer
        wear_norm = await wardrobe_store.wear_outfit(
            db,
            "char_a",
            wardrobe_item_id=normal_item["id"],
            source="manual",
            local_date="2026-12-23",
            hour=14,
        )
        assert wear_norm["current_outfit"]["item_source"] == "user"
        assert "你送的" not in format_outfit_one_line(wear_norm["current_outfit"], max_chars=80)

        # Backwards compatibility: legacy current_outfit_json missing item_source/wear_count parses cleanly
        legacy_raw = json.dumps(
            {"local_date": "2026-12-01", "name": "旧款风衣", "description": "米色长风衣", "source": "daily_gen"},
            ensure_ascii=False,
        )
        parsed_legacy = wardrobe_store.parse_current_outfit_json(legacy_raw)
        assert parsed_legacy is not None
        assert parsed_legacy["item_source"] is None
        assert parsed_legacy["wear_count"] is None
        assert "你送的" not in format_outfit_one_line(parsed_legacy)

        # [STUB: LLM] ScheduleService injects gentle gift preference on festival/anniversary OR warm mood, NOT baseline workday
        stub_llm = _StubLLM([_valid_planner_json(gift_item["id"])])
        cal_svc = CalendarContextService(db=db, settings=settings)
        sched_svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm, calendar_fn=cal_svc)

        # Reverse case: ordinary workday (2026-12-02 Wed) + baseline mood 6.0 -> NO gift preference hint
        await sched_svc.generate_daily_schedule(
            "char_a", local_date="2026-12-02", now=datetime(2026, 12, 2, 8, 0, tzinfo=TZ)
        )
        prompt_baseline = stub_llm.calls[-1]["messages"][-1]["content"]
        assert "穿搭倾向（温和参考" not in prompt_baseline

        # Positive case A: warm mood (mood_joy=7.6) on ordinary workday -> gift hint injected!
        await db.execute_write("UPDATE character_states SET mood_joy = 7.6 WHERE character_id = 'char_a'")
        await sched_svc.generate_daily_schedule(
            "char_a", local_date="2026-12-03", now=datetime(2026, 12, 3, 8, 0, tzinfo=TZ)
        )
        prompt_warm = stub_llm.calls[-1]["messages"][-1]["content"]
        assert "穿搭倾向（温和参考" in prompt_warm
        assert "[你送的礼物]" in prompt_warm

        # Positive case B: baseline mood (6.0) + anniversary/festival (2026-12-25 Christmas) -> gift hint injected!
        await db.execute_write("UPDATE character_states SET mood_joy = 6.0 WHERE character_id = 'char_a'")
        await sched_svc.generate_daily_schedule(
            "char_a", local_date="2026-12-25", now=datetime(2026, 12, 25, 8, 0, tzinfo=TZ)
        )
        prompt_festival = stub_llm.calls[-1]["messages"][-1]["content"]
        assert "穿搭倾向（温和参考" in prompt_festival
        assert "圣诞节" in prompt_festival

        # Positive case C: baseline mood + active CARE_WARMTH_LABEL condition -> warm hint injected!
        warm_conds = json.dumps(
            [{"label": CARE_WARMTH_LABEL, "expires_at": _utc_iso(datetime(2026, 12, 4, 15, 0, tzinfo=TZ))}],
            ensure_ascii=False,
        )
        await db.execute_write(
            "UPDATE character_states SET mood_joy = 6.0, conditions_json = ? WHERE character_id = 'char_a'",
            (warm_conds,),
        )
        await sched_svc.generate_daily_schedule(
            "char_a", local_date="2026-12-04", now=datetime(2026, 12, 4, 10, 0, tzinfo=TZ)
        )
        prompt_care_warm = stub_llm.calls[-1]["messages"][-1]["content"]
        assert "穿搭倾向（温和参考" in prompt_care_warm

        # Diary evidence includes today's chat_gift outfit log under [已确认发生]
        await db.set_config("user_persona", {"name": "阿星", "description": ""})
        bs_svc = BackstageService(db=db, settings=settings, llm_client=None)
        ev = await bs_svc._collect_diary_evidence(
            "char_a",
            "2026-12-22",
            TZ,
            datetime(2026, 12, 22, 22, 30, tzinfo=TZ).astimezone(timezone.utc),
        )
        assert any(
            "[已确认发生]" in line and "阿星送的新衣服" in line and "樱粉针织毛衣裙" in line
            for line in ev["confirmed_lines"]
        )
    finally:
        await db.close()


# =====================================================================
# 4. A3 & D3: Diary Persona, User Name, Sampling, Bookmarks Isolation & Catch-up Mood
# =====================================================================


@pytest.mark.asyncio
async def test_a3_d3_diary_persona_sampling_bookmarks_isolation_and_catchup_mood(tmp_path: Path) -> None:
    db, settings = await _init_world_db(tmp_path)
    try:
        today = "2026-12-22"
        yesterday = "2026-12-21"
        now_iso = utc_now_iso()

        await db.set_config("user_persona", {"name": "阿星", "description": "温柔细心的邻居"})
        await db.set_config(
            "important_dates",
            [{"title": "海边初遇纪念日", "month": 12, "day": 22, "is_lunar": False, "note": "带两杯热可可"}],
        )
        # Seed a core card entry for char_a
        await db.execute_write(
            """
            INSERT INTO character_core_cards (character_id, label, kind, content, priority, enabled, updated_at)
            VALUES ('char_a', '专属称呼', 'address', '私下里喜欢把阿星唤作星君', 90, 1, ?)
            """,
            (now_iso,),
        )

        # Insert 36 confirmed messages across the whole day (08:00..23:30) for char_a
        msg_ids: list[int] = []
        base_morning = datetime(2026, 12, 22, 8, 0, tzinfo=TZ)
        for i in range(36):
            msg_dt = base_morning + timedelta(minutes=i * 25)
            mid = await _insert_timeline_msg(
                db,
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                sender_type="user" if i % 2 == 0 else "character",
                sender_id="user" if i % 2 == 0 else "char_a",
                visible_char_ids=["char_a"],
                content=f"第{i:02d}段聊天内容_时刻锚点_{msg_dt.strftime('%H%M')}",
                created_at_utc=msg_dt.astimezone(timezone.utc),
            )
            msg_ids.append(mid)

        # Insert a private message visible ONLY to char_b and bookmark it (MUST NOT leak to char_a!)
        secret_b_msg_id = await _insert_timeline_msg(
            db,
            channel="phone",
            room_key="phone:dm:char_b",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_b"],
            content="苏晴专属秘密金句：银杏叶夹在第三本速写本里",
            created_at_utc=datetime(2026, 12, 22, 14, 0, tzinfo=TZ).astimezone(timezone.utc),
        )

        # Bookmark 2 early char_a messages (#3 and #7) plus char_b's private message
        async with db.write_transaction() as conn:
            for offset_s, mid, note in (
                (10, msg_ids[3], "特别温暖"),
                (20, msg_ids[7], "用户收藏金句"),
                (30, secret_b_msg_id, "苏晴秘密"),
            ):
                await conn.execute(
                    "INSERT INTO message_bookmarks (message_id, note, created_at) VALUES (?, ?, ?)",
                    (mid, note, _utc_iso(base_morning + timedelta(hours=10, seconds=offset_s))),
                )

        stub_llm = _StubLLM(
            [
                "冬至夜里回想今天和阿星聊了好多，上午那几句轻轻的叮嘱让我一直记在心上，临睡前的走心闲聊更是把一整天都捂得暖暖的。",
                "昨天安静翻了会儿旧明信片，回忆起当时的对话觉得踏实又安稳，晚安。",
            ]
        )
        state_svc = StateService(db=db, settings=settings)
        bs_svc = BackstageService(db=db, settings=settings, llm_client=stub_llm, state_service=state_svc)

        # 1. Same-day bedtime diary
        res_today = await bs_svc.generate_daily_diary(
            "char_a",
            local_date=today,
            now=datetime(2026, 12, 22, 23, 40, tzinfo=TZ),
        )
        assert res_today["created"] is True
        assert res_today["degraded"] is False

        sys_p = stub_llm.calls[0]["system_prompt"]
        usr_p = stub_llm.calls[0]["messages"][-1]["content"]

        # Persona summary, core card brief, real user name (NOT 你(用户)), and calendar/anniversary + note
        assert "海边明信片" in usr_p
        assert "星君" in usr_p
        assert "阿星" in usr_p and "阿星" in sys_p
        assert "你(用户)" not in usr_p
        assert "海边初遇纪念日（带两杯热可可）" in usr_p
        assert "冬至" in usr_p

        # Confirmed sampling: <= 24 lines, BOTH early bookmarks guaranteed kept, latest late-night talks kept!
        assert res_today["evidence_counts"]["confirmed"] == 24
        assert "第03段聊天内容" in usr_p
        assert "第07段聊天内容" in usr_p
        assert "今天印象格外深的一瞬" in usr_p
        assert "第35段聊天内容" in usr_p
        assert "第34段聊天内容" in usr_p
        # Zero fourth-wall break!
        for forbidden in ("书签", "收藏", "bookmark", "用户点了"):
            assert forbidden not in usr_p.lower()
            assert forbidden not in sys_p.lower()
        # Cross-character bookmark isolation!
        assert "苏晴专属秘密金句" not in usr_p
        assert secret_b_msg_id not in res_today["source_msg_ids"]

        # 2. Next-day catch-up for yesterday MUST NOT inject today's live character_states mood!
        live_conds = json.dumps(
            [{"label": "今天刚踩进水坑浑身湿透", "expires_at": _utc_iso(datetime(2026, 12, 23, 18, 0, tzinfo=TZ))}],
            ensure_ascii=False,
        )
        await db.execute_write(
            """
            UPDATE character_states
            SET mood_sorrow = 9.2, mood_anger = 8.5, conditions_json = ?
            WHERE character_id = 'char_a'
            """,
            (live_conds,),
        )
        await _insert_timeline_msg(
            db,
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="昨天晚上早点睡哦",
            created_at_utc=datetime(2026, 12, 21, 21, 0, tzinfo=TZ).astimezone(timezone.utc),
        )

        res_catchup = await bs_svc.generate_daily_diary(
            "char_a",
            local_date=yesterday,
            now=datetime(2026, 12, 22, 9, 0, tzinfo=TZ),
        )
        assert res_catchup["created"] is True
        catchup_prompt = stub_llm.calls[1]["messages"][-1]["content"]
        assert "踩进水坑" not in catchup_prompt
        assert "低落" not in catchup_prompt
        assert "委屈" not in catchup_prompt
        assert "闷气" not in catchup_prompt
        assert "次日回溯补记" in catchup_prompt
    finally:
        await db.close()


# =====================================================================
# 5. D3: Backstage Theater Mood Whisper (Deviated Only)
# =====================================================================


@pytest.mark.asyncio
async def test_d3_backstage_theater_mood_whisper_only_when_deviated(tmp_path: Path) -> None:
    db, settings = await _init_world_db(tmp_path)
    try:
        # char_a clearly deviated (mood_sorrow=8.4 -> "眼底泛着一点轻浅的委屈"); char_b at exact baseline (6.0)
        await db.execute_write(
            "UPDATE character_states SET mood_sorrow = 8.4, mood_joy = 5.5 WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE character_states SET mood_joy = 6.0, mood_anger = 6.0, mood_sorrow = 6.0, mood_fear = 6.0, conditions_json = '[]' WHERE character_id = 'char_b'"
        )

        stub_llm = _StubLLM(
            [
                {
                    "turns": [
                        {"speaker_id": "char_b", "content": "晚晚，你看起来好像有点心事，要不要一起吃块桂花糕？"},
                        {"speaker_id": "char_a", "content": "嗯……谢谢苏晴，喝口热茶就好多了。"},
                    ]
                }
            ]
        )
        bs_svc = BackstageService(db=db, settings=settings, llm_client=stub_llm)
        res = await bs_svc.maybe_run_backstage_theater(now=datetime(2026, 12, 1, 15, 0, tzinfo=TZ))
        assert res["triggered"] is True
        assert len(stub_llm.calls) == 1

        prompt = stub_llm.calls[0]["messages"][-1]["content"]
        char_a_line = next(ln for ln in prompt.splitlines() if "id=char_a" in ln)
        char_b_line = next(ln for ln in prompt.splitlines() if "id=char_b" in ln)
        assert "眼底泛着一点轻浅的委屈" in char_a_line
        assert "情绪氛围=" not in char_b_line
        # Zero raw numbers leaked into mood whisper
        assert "8.4" not in char_a_line
    finally:
        await db.close()


# =====================================================================
# 6. D3 & D5: Planner Continuity (Yesterday Diary + Active Plans + Mood) & Fridge Notes
# =====================================================================


@pytest.mark.asyncio
async def test_d3_d5_schedule_planner_continuity_and_fridge_notes_expiry(tmp_path: Path) -> None:
    db, settings = await _init_world_db(tmp_path)
    try:
        target_date = "2026-12-18"
        yesterday_date = "2026-12-17"
        now_dt = datetime(2026, 12, 18, 7, 30, tzinfo=TZ)
        now_utc = now_dt.astimezone(timezone.utc)
        now_iso = _utc_iso(now_utc)

        # 1. Seed yesterday's diary (> 90 chars -> must be truncated <= 80 chars)
        long_diary = (
            "昨天傍晚在灯塔栈道吹着海风聊了很久，约定好这周挑一个晴朗的上午再去老唱片店淘几张爵士黑胶，"
            "回家路上买了烤栗子分着吃，整个人都轻盈了起来，希望明天也能延续这份好心情。"
        )
        await db.execute_write(
            """
            INSERT INTO memories (
              character_id, tier, atom_type, durability, imprint_level,
              diary_date, subject, polarity, content, tokenized_content,
              topics_json, importance, salience, status, created_at, updated_at
            )
            VALUES ('char_a', 'diary', 'episodic', 'normal', 'normal', ?, '林晚', 'affirm', ?, ?, '["每日日记"]', 0.6, 0.6, 'active', ?, ?)
            """,
            (yesterday_date, long_diary, tokenize_zh(long_diary), now_iso, now_iso),
        )

        # 2. Seed planned memories: 2 active valid + 1 expired + 1 belonging to char_b (isolation)
        planned_rows = [
            ("char_a", "和阿星周末一起去潮汐书店挑摄影集", 0.9, None),
            ("char_a", "傍晚去面包坊买刚出炉的海盐可颂", 0.8, _utc_iso(now_utc + timedelta(hours=24))),
            ("char_a", "已过期的上周旧约定绝不能出现", 0.95, _utc_iso(now_utc - timedelta(hours=2))),
            ("char_b", "苏晴自己的秘密画展约定不能串台", 0.99, None),
        ]
        for cid, content, imp, valid_to in planned_rows:
            await db.execute_write(
                """
                INSERT INTO memories (
                  character_id, tier, atom_type, durability, imprint_level,
                  subject, polarity, content, tokenized_content,
                  topics_json, importance, salience, valid_to, status, created_at, updated_at
                )
                VALUES (?, 'atom', 'planned', 'short', 'normal', '', 'affirm', ?, ?, '["约定"]', ?, ?, ?, 'active', ?, ?)
                """,
                (cid, content, tokenize_zh(content), imp, imp, valid_to, now_iso, now_iso),
            )

        # 3. Seed qualitative warm mood for char_a (mood_joy=7.8 -> whisper without raw digits)
        await db.execute_write(
            "UPDATE character_states SET mood_joy = 7.8 WHERE character_id = 'char_a'"
        )

        # 4. Seed fridge_notes_json with 1 expired + 4 active (only first 3 active should enter prompt)
        fridge_payload = [
            {
                "id": "fn_expired",
                "text": "已过期便签：上周三的快递提醒",
                "ttl_hours": 24,
                "created_at": _utc_iso(now_utc - timedelta(hours=30)),
                "expires_at": _utc_iso(now_utc - timedelta(hours=6)),
            },
            {
                "id": "fn_1",
                "text": "冰箱第二层冰着刚切好的蜜瓜，午后记得吃",
                "ttl_hours": 24,
                "created_at": _utc_iso(now_utc - timedelta(hours=2)),
                "expires_at": _utc_iso(now_utc + timedelta(hours=22)),
            },
            {
                "id": "fn_2",
                "text": "今晚七点我早点回家，一起煮寿喜锅",
                "ttl_hours": 24,
                "created_at": _utc_iso(now_utc - timedelta(hours=1)),
                "expires_at": _utc_iso(now_utc + timedelta(hours=23)),
            },
            {
                "id": "fn_3",
                "text": "阳台多肉浇过水啦，这周不用再浇",
                "ttl_hours": 48,
                "created_at": _utc_iso(now_utc - timedelta(minutes=30)),
                "expires_at": _utc_iso(now_utc + timedelta(hours=47)),
            },
            {
                "id": "fn_4_overflow",
                "text": "第四条超出上限便签不应挤进排班",
                "ttl_hours": 48,
                "created_at": _utc_iso(now_utc - timedelta(minutes=10)),
                "expires_at": _utc_iso(now_utc + timedelta(hours=48)),
            },
        ]
        await db.set_config("fridge_notes_json", fridge_payload)

        stub_llm = _StubLLM([_valid_planner_json()])
        sched_svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)
        await sched_svc.generate_daily_schedule("char_a", local_date=target_date, now=now_dt)

        assert len(stub_llm.calls) == 1
        prompt = stub_llm.calls[0]["messages"][-1]["content"]

        # D3 continuity assertions
        assert "昨日余韵与心愿参考" in prompt
        diary_line = next(ln for ln in prompt.splitlines() if ln.startswith("- 昨日日记摘录："))
        diary_excerpt = diary_line.split("：", 1)[1]
        assert len(diary_excerpt) <= 80
        assert "灯塔栈道" in diary_excerpt

        assert "和阿星周末一起去潮汐书店挑摄影集" in prompt
        assert "傍晚去面包坊买刚出炉的海盐可颂" in prompt
        assert "已过期的上周旧约定绝不能出现" not in prompt
        assert "苏晴自己的秘密画展约定不能串台" not in prompt

        assert "眉眼间漾着明朗的欢喜" in prompt
        assert "7.8" not in prompt
        assert "mood_joy" not in prompt

        # D5 fridge notes assertions (expired & >3rd filtered)
        assert "客厅冰箱上的便签" in prompt
        assert "冰箱第二层冰着刚切好的蜜瓜" in prompt
        assert "一起煮寿喜锅" in prompt
        assert "阳台多肉浇过水啦" in prompt
        assert "已过期便签：上周三的快递提醒" not in prompt
        assert "第四条超出上限便签不应挤进排班" not in prompt

        # Anti-hallucination constraints remain intact
        assert "严禁提前虚构已完成结果" in prompt
        assert "仅作今日情绪延续与灵感参考" in prompt
        assert re.search(r"mood_(?:joy|anger|sorrow|fear)", prompt) is None
    finally:
        await db.close()


# =====================================================================
# 7. P2: Planned Memories Validity Filter (valid_from & valid_to) Before Limit
# =====================================================================


@pytest.mark.asyncio
async def test_p2_planned_memories_filter_expired_and_future_before_limit(tmp_path: Path) -> None:
    db, settings = await _init_world_db(tmp_path)
    try:
        target_date = "2026-12-18"
        now_dt = datetime(2026, 12, 18, 8, 0, tzinfo=TZ)
        now_utc = now_dt.astimezone(timezone.utc)
        now_iso = _utc_iso(now_utc)

        # Seed 12 high-importance EXPIRED planned memories (0.99 down to 0.88) — previously LIMIT 10 cut off valid plans!
        for i in range(12):
            content = f"过期高优约定_{i:02d}_不应进入排班"
            valid_to = (
                "2026-12-17"
                if i % 2 == 0
                else _utc_iso(now_utc - timedelta(hours=i + 1))
            )
            await db.execute_write(
                """
                INSERT INTO memories (
                  character_id, tier, atom_type, durability, imprint_level,
                  subject, polarity, content, tokenized_content,
                  topics_json, importance, salience, valid_from, valid_to, status, created_at, updated_at
                )
                VALUES ('char_a', 'atom', 'planned', 'short', 'normal', '', 'affirm', ?, ?, '["约定"]', ?, ?, NULL, ?, 'active', ?, ?)
                """,
                (content, tokenize_zh(content), 0.99 - i * 0.008, 0.9, valid_to, now_iso, now_iso),
            )

        # Seed 3 high-importance NOT-YET-VALID future planned memories (valid_from > now / target_date)
        future_plans = [
            ("未来尚未生效约定_日期", "2026-12-25", "2026-12-28", 0.97),
            ("未来尚未生效约定_时间戳", _utc_iso(now_utc + timedelta(hours=6)), _utc_iso(now_utc + timedelta(days=2)), 0.96),
            ("刚好到期边界约定_等于now", None, now_iso, 0.95),
        ]
        for content, vf, vt, imp in future_plans:
            await db.execute_write(
                """
                INSERT INTO memories (
                  character_id, tier, atom_type, durability, imprint_level,
                  subject, polarity, content, tokenized_content,
                  topics_json, importance, salience, valid_from, valid_to, status, created_at, updated_at
                )
                VALUES ('char_a', 'atom', 'planned', 'short', 'normal', '', 'affirm', ?, ?, '["约定"]', ?, ?, ?, ?, 'active', ?, ?)
                """,
                (content, tokenize_zh(content), imp, imp, vf, vt, now_iso, now_iso),
            )

        # Seed 2 LOWER-importance currently valid planned memories (0.42 & 0.35) — MUST both surface!
        valid_plans = [
            (
                "有效低优约定一：下午去旧书市集淘黑胶",
                _utc_iso(now_utc - timedelta(hours=2)),
                _utc_iso(now_utc + timedelta(hours=12)),
                0.42,
            ),
            (
                "有效低优约定二：傍晚一起在港口长椅看海鸥",
                "2026-12-18",
                "2026-12-18",
                0.35,
            ),
        ]
        for content, vf, vt, imp in valid_plans:
            await db.execute_write(
                """
                INSERT INTO memories (
                  character_id, tier, atom_type, durability, imprint_level,
                  subject, polarity, content, tokenized_content,
                  topics_json, importance, salience, valid_from, valid_to, status, created_at, updated_at
                )
                VALUES ('char_a', 'atom', 'planned', 'short', 'normal', '', 'affirm', ?, ?, '["约定"]', ?, ?, ?, ?, 'active', ?, ?)
                """,
                (content, tokenize_zh(content), imp, imp, vf, vt, now_iso, now_iso),
            )

        stub_llm = _StubLLM([_valid_planner_json()])
        sched_svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm)
        continuity = await sched_svc._load_planner_continuity_context("char_a", target_date, now_utc)
        assert continuity["active_plans"] == [
            "（2026-12-18）有效低优约定一：下午去旧书市集淘黑胶",
            "（2026-12-18）有效低优约定二：傍晚一起在港口长椅看海鸥",
        ]

        await sched_svc.generate_daily_schedule("char_a", local_date=target_date, now=now_dt)
        assert len(stub_llm.calls) == 1
        prompt = stub_llm.calls[0]["messages"][-1]["content"]
        assert "（2026-12-18）有效低优约定一：下午去旧书市集淘黑胶" in prompt
        assert "（2026-12-18）有效低优约定二：傍晚一起在港口长椅看海鸥" in prompt
        assert "过期高优约定_" not in prompt
        assert "未来尚未生效约定_" not in prompt
        assert "刚好到期边界约定_等于now" not in prompt
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_planned_memories_filter_past_event_time_and_render_date_tag(tmp_path: Path) -> None:
    """Past-dated planned memories (event_time < target_date, valid_to NULL) must NOT repeat in daily planner."""
    db, settings = await _init_world_db(tmp_path)
    try:
        target_date = "2026-12-21"
        now_dt = datetime(2026, 12, 21, 0, 30, tzinfo=TZ)
        now_utc = now_dt.astimezone(timezone.utc)
        now_iso = _utc_iso(now_utc)

        # Past-dated pinned planned memory (simulating 12-16 promise with valid_to=NULL)
        past_plan = "2026-12-16晚饭后回房间过夜"
        await db.execute_write(
            """
            INSERT INTO memories (
              character_id, tier, atom_type, durability, imprint_level,
              subject, polarity, content, tokenized_content,
              topics_json, importance, salience, event_time, valid_from, valid_to, status, created_at, updated_at
            )
            VALUES ('char_a', 'atom', 'planned', 'pinned', 'imprint', '', 'affirm', ?, ?, '["约定"]', 0.95, 0.95, '2026-12-16', NULL, NULL, 'active', ?, ?)
            """,
            (past_plan, tokenize_zh(past_plan), now_iso, now_iso),
        )

        # Today-dated planned memory (lower importance, must still be included with date tag)
        today_plan = "晚上一起在客厅看电影"
        await db.execute_write(
            """
            INSERT INTO memories (
              character_id, tier, atom_type, durability, imprint_level,
              subject, polarity, content, tokenized_content,
              topics_json, importance, salience, event_time, valid_from, valid_to, status, created_at, updated_at
            )
            VALUES ('char_a', 'atom', 'planned', 'short', 'normal', '', 'affirm', ?, ?, '["约定"]', 0.70, 0.70, '2026-12-21', NULL, NULL, 'active', ?, ?)
            """,
            (today_plan, tokenize_zh(today_plan), now_iso, now_iso),
        )

        sched_svc = ScheduleService(db=db, settings=settings, llm_client=_StubLLM([_valid_planner_json()]))
        continuity = await sched_svc._load_planner_continuity_context("char_a", target_date, now_utc)
        assert continuity["active_plans"] == ["（2026-12-21）晚上一起在客厅看电影"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_planned_memories_open_ended_legacy_content_and_future_date_rules(tmp_path: Path) -> None:
    """Verify planner continuity rules: open-ended plans survive past created_at, legacy content dates expire, and future plans do not steal today's slots unless valid_from overrides."""
    db, settings = await _init_world_db(tmp_path)
    try:
        target_date = "2026-12-21"
        now_dt = datetime(2026, 12, 21, 8, 0, tzinfo=TZ)
        now_utc = now_dt.astimezone(timezone.utc)
        now_iso = _utc_iso(now_utc)
        old_created = "2026-12-16T10:50:00Z"  # 2026-12-16 18:50 Asia/Shanghai

        async def _insert_plan(
            content: str,
            *,
            importance: float,
            event_time: str | None = None,
            valid_from: str | None = None,
            valid_to: str | None = None,
            created_at: str = now_iso,
        ) -> None:
            await db.execute_write(
                """
                INSERT INTO memories (
                  character_id, tier, atom_type, durability, imprint_level,
                  subject, polarity, content, tokenized_content,
                  topics_json, importance, salience, event_time, valid_from, valid_to, status, created_at, updated_at
                )
                VALUES ('char_a', 'atom', 'planned', 'short', 'normal', '', 'affirm', ?, ?, '["约定"]', ?, ?, ?, ?, ?, 'active', ?, ?)
                """,
                (content, tokenize_zh(content), importance, importance, event_time, valid_from, valid_to, created_at, created_at),
            )

        # 1. Legacy past plan (event_time=None, date embedded in content) -> MUST be skipped
        await _insert_plan("2026-12-16晚饭后回房间过夜", importance=0.99, event_time=None, created_at=old_created)

        # 2. Explicit past plan -> MUST be skipped
        await _insert_plan("去港口老书摊挑明信片", importance=0.985, event_time="2026-12-16", created_at=old_created)

        # 3. Future plan (event_time=2026-12-25, valid_from=None, high importance) -> MUST NOT steal today's 2 slots
        await _insert_plan("圣诞夜去港口看烟花", importance=0.98, event_time="2026-12-25", valid_from=None, created_at=old_created)

        # 4. Open-ended plan created 5 days ago (event_time=None, no date in content) -> MUST survive & show created_at date tag
        await _insert_plan("下次有空一起去海边看日落", importance=0.72, event_time=None, created_at=old_created)

        # 5. Today's active plan -> MUST fill the 2nd slot
        await _insert_plan("今晚在客厅一起煮热红酒", importance=0.65, event_time="2026-12-21", created_at=now_iso)

        sched_svc = ScheduleService(db=db, settings=settings, llm_client=_StubLLM([_valid_planner_json()]))
        continuity = await sched_svc._load_planner_continuity_context("char_a", target_date, now_utc)
        assert continuity["active_plans"] == [
            "（2026-12-16）下次有空一起去海边看日落",
            "（2026-12-21）今晚在客厅一起煮热红酒",
        ]

        # 6. Future plan with explicit valid_from='2026-12-20' MUST honor valid_from override and be included
        await _insert_plan(
            "提前准备圣诞树装饰",
            importance=0.995,
            event_time="2026-12-25",
            valid_from="2026-12-20",
            created_at=old_created,
        )
        continuity_with_vf = await sched_svc._load_planner_continuity_context("char_a", target_date, now_utc)
        assert continuity_with_vf["active_plans"] == [
            "（2026-12-25）提前准备圣诞树装饰",
            "（2026-12-16）下次有空一起去海边看日落",
        ]
    finally:
        await db.close()
