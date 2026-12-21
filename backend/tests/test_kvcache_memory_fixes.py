"""Unit & integration tests for Wave 1B fixes:
- P0-2 Hysteresis stepped-anchor sliding window (KV-cache prefix stability across 48->60->64->65)
  + TimelineService search_messages / get_phone_channel_summaries / toggle_bookmark / list_bookmarks
- Midnight-stable `MM-DD HH:MM` timestamps + zero assistant history prefix (anti-echo)
- TurnOrchestrator conservative echoed-prefix stripping (logged, never empties) + concurrent post-turn hooks
- AirCoordinator identical-route `(provider_id, provider_key_id, model_id)` dedup + 6.0s timeout
- MemorySummarizer multi-character Chinese name translation (zero `char_*` leak) + no-vector 2-gram Jaccard dedup
- MemoryRetriever `utility_default` strong-query rewrite + short-query FTS5 previous-turn context expansion

Note: External LLM / TTS endpoints are stubbed (`[STUB]`); all SQLite, TimelineService,
PromptComposer, TurnOrchestrator, AirCoordinator, MemorySummarizer, and MemoryRetriever
logic executes against real local SQLite databases.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.chat.air_coordinator import AirCoordinator, DEFAULT_JUDGE_TIMEOUT_S
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator, strip_echoed_system_prefix
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMClient, LLMResult
from app.llm.decision_client import DecisionClient
from app.llm.wire_inspector import WireInspector
from app.memory.classifier import tokenize_zh
from app.memory.retriever import MemoryRetriever
from app.memory.summarizer import MemorySummarizer
from app.prompt.composer import PromptComposer, _format_local_hhmm
from app.prompt.templates import split_system_like_aether_8320

SH_TZ = ZoneInfo("Asia/Shanghai")


async def _init_db(
    tmp_path: Path,
) -> tuple[Database, Settings]:
    cfg = Settings(data_dir=tmp_path / "data", admin_password="Wave1BTestPassword!2026")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)

    now = utc_now_iso()
    await db.set_config("system_timezone", "Asia/Shanghai")
    await db.set_config("user_persona", {"name": "林阳", "description": "住在海边小镇的插画师。"})

    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT OR IGNORE INTO characters
              (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES
              ('char_a', '林小雨', '["小雨"]', '温柔细心的室友', '你是林小雨，温柔细心，陪着{{user}}住在海边小镇。', 0, 1, ?, ?),
              ('char_beta_02', '苏晚晴', '["晚晴"]', '冷静幽默的咖啡师', '你是苏晚晴，冷静幽默，喜欢手冲咖啡。', 1, 1, ?, ?)
            """,
            (now, now, now, now),
        )
        await conn.execute(
            """
            INSERT OR IGNORE INTO character_states
              (character_id, room_id, activity_text, mood_updated_at, updated_at)
            VALUES
              ('char_a', 'home_living', '在客厅看书', ?, ?),
              ('char_beta_02', 'cafe_window', '在咖啡馆冲咖啡', ?, ?)
            """,
            (now, now, now, now),
        )
    return db, cfg


async def _seed_alternating_turns(
    timeline: TimelineService,
    *,
    character_id: str,
    count: int,
    start_index: int = 1,
    room_key: str = "phone:dm:char_a",
    channel: str = "phone",
    content_prefix: str = "消息内容",
) -> list[dict[str, Any]]:
    created: list[dict[str, Any]] = []
    for i in range(start_index, start_index + count):
        is_user = (i % 2) == 1
        msg = await timeline.append_message(
            channel=channel,
            room_key=room_key,
            sender_type="user" if is_user else "character",
            sender_id="user" if is_user else character_id,
            visible_char_ids=[character_id],
            content=f"{content_prefix}_{i:03d}",
        )
        created.append(msg)
    return created


# ===========================================================================
# 1. P0-2 Hysteresis stepped-anchor sliding window + fallback + new APIs
# ===========================================================================


@pytest.mark.asyncio
async def test_anchor_window_prefix_locked_48_to_64_and_steps_on_user_boundary(tmp_path: Path) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, cfg)
        composer = PromptComposer(db, cfg, timeline_service=timeline)

        # Seed initial 48 messages (24 turns = default max_turns=24 -> target 48, [40, 64])
        seeded_48 = await _seed_alternating_turns(timeline, character_id="char_a", count=48, start_index=1)
        hist_48 = await timeline.get_visible_history_for_character("char_a")
        assert len(hist_48) == 48
        first_seq_48 = hist_48[0]["seq"]
        assert first_seq_48 == seeded_48[0]["seq"]
        assert hist_48[0]["sender_type"] == "user"

        composed_48 = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            now_utc=datetime(2026, 5, 11, 15, 0, tzinfo=timezone.utc),
        )
        input0_at_48 = composed_48.messages[0]

        # Grow from 48 -> 50 -> 54 -> 60 -> 64 messages: input[0] MUST stay 100% byte-identical!
        next_idx = 49
        for target_total in (50, 54, 60, 64):
            add_n = target_total - (next_idx - 1)
            await _seed_alternating_turns(timeline, character_id="char_a", count=add_n, start_index=next_idx)
            next_idx += add_n

            hist = await timeline.get_visible_history_for_character("char_a")
            assert len(hist) == target_total
            assert hist[0]["seq"] == first_seq_48, f"input[0] shifted prematurely at total={target_total}"

            composed = await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
                now_utc=datetime(2026, 5, 11, 15, 5, tzinfo=timezone.utc),
            )
            assert composed.messages[0] == input0_at_48, (
                f"KV cache prefix broken at total={target_total}: {composed.messages[0]!r} != {input0_at_48!r}"
            )

        # Message #65 exceeds hard_max (64) -> triggers single forward step (~20 msgs) aligned to user!
        await _seed_alternating_turns(timeline, character_id="char_a", count=1, start_index=65)
        hist_65 = await timeline.get_visible_history_for_character("char_a")
        assert 40 <= len(hist_65) <= 46, f"Expected stepped window in [40, 46], got {len(hist_65)}"
        assert hist_65[0]["seq"] > first_seq_48
        assert hist_65[0]["sender_type"] == "user", "Stepped window MUST align strictly to user turn boundary"

        composed_65 = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            now_utc=datetime(2026, 5, 11, 15, 10, tzinfo=timezone.utc),
        )
        assert composed_65.messages[0]["role"] == "user"
        stepped_anchor_seq = hist_65[0]["seq"]

        # Verify persistence in character_window_anchors across a brand-new TimelineService instance
        anchor_row = await db.fetchone(
            "SELECT anchor_seq FROM character_window_anchors WHERE character_id = 'char_a'"
        )
        assert anchor_row is not None
        assert int(anchor_row["anchor_seq"]) == stepped_anchor_seq

        fresh_timeline = TimelineService(db, cfg)
        await _seed_alternating_turns(fresh_timeline, character_id="char_a", count=10, start_index=66)
        hist_75 = await fresh_timeline.get_visible_history_for_character("char_a")
        assert hist_75[0]["seq"] == stepped_anchor_seq, "Persisted anchor_seq must stay locked during next growth phase"
        assert len(hist_75) == len(hist_65) + 10
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_anchor_window_char_budget_hysteresis_and_user_alignment(tmp_path: Path) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, cfg)
        # Seed 10 messages of 100 chars each = 1000 chars total, with max_chars=1000 (hard_max_chars=1250)
        await _seed_alternating_turns(
            timeline,
            character_id="char_a",
            count=10,
            start_index=1,
            content_prefix="A" * 96,
        )
        h10 = await timeline.get_visible_history_for_character("char_a", max_turns=24, max_chars=1000)
        assert len(h10) == 10
        first_seq = h10[0]["seq"]

        # Add 2 more messages (total ~1200 chars <= 1250 = max_chars * 1.25): stays pure-append!
        await _seed_alternating_turns(
            timeline,
            character_id="char_a",
            count=2,
            start_index=11,
            content_prefix="B" * 96,
        )
        h12 = await timeline.get_visible_history_for_character("char_a", max_turns=24, max_chars=1000)
        assert len(h12) == 12
        assert h12[0]["seq"] == first_seq

        # Add 2 more messages (total ~1400 chars > 1250): triggers forward step back under max_chars, aligned to user!
        await _seed_alternating_turns(
            timeline,
            character_id="char_a",
            count=2,
            start_index=13,
            content_prefix="C" * 96,
        )
        h14 = await timeline.get_visible_history_for_character("char_a", max_turns=24, max_chars=1000)
        assert h14[0]["seq"] > first_seq
        assert h14[0]["sender_type"] == "user"
        assert sum(len(m["content"]) for m in h14) <= 1000
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_anchor_window_falls_back_gracefully_when_v5_table_missing(tmp_path: Path) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        # Explicitly drop table if migrations already created it, to simulate pre-v5 legacy test DB.
        await db.execute_write("DROP TABLE IF EXISTS character_window_anchors")
        timeline = TimelineService(db, cfg)

        await _seed_alternating_turns(timeline, character_id="char_a", count=50, start_index=1)
        h50 = await timeline.get_visible_history_for_character("char_a")
        assert len(h50) == 50
        first_seq = h50[0]["seq"]

        await _seed_alternating_turns(timeline, character_id="char_a", count=10, start_index=51)
        h60 = await timeline.get_visible_history_for_character("char_a")
        assert len(h60) == 60
        assert h60[0]["seq"] == first_seq

        # Exceed hard_max -> steps cleanly via in-memory dict fallback without OperationalError
        await _seed_alternating_turns(timeline, character_id="char_a", count=5, start_index=61)
        h65 = await timeline.get_visible_history_for_character("char_a")
        assert 40 <= len(h65) <= 46
        assert h65[0]["sender_type"] == "user"
        assert timeline._fallback_window_anchors["char_a"] == h65[0]["seq"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_timeline_search_phone_summaries_and_bookmarks(tmp_path: Path) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, cfg)

        m_a1 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="今晚去海边看 100%_星光 吧",
        )
        m_a2 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="好呀，我带一条米色围巾。",
        )
        m_recalled = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="这条消息会被撤回，不应出现在摘要或搜索里",
        )
        await timeline.recall_message(m_recalled["id"], recall_pair=False)

        await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="character",
            sender_id="char_beta_02",
            visible_char_ids=["char_a", "char_beta_02"],
            content="群聊最新消息：咖啡豆烤好啦！",
        )

        # 1. Literal LIKE wildcard escaping & character isolation in search_messages
        hits_pct = await timeline.search_messages("100%_星光", character_id="char_a")
        assert [h["id"] for h in hits_pct] == [m_a1["id"]]
        assert hits_pct[0]["sender_name"] == "林阳"
        # Strict isolation: char_beta_02 must NOT see char_a's DM hit
        assert await timeline.search_messages("100%_星光", character_id="char_beta_02") == []
        # Recalled message must NOT be searchable
        assert await timeline.search_messages("不应出现在摘要", character_id="char_a") == []

        # 2. Phone channel summaries cover each enabled DM + group and skip recalled latest message
        summaries = await timeline.get_phone_channel_summaries()
        by_rk = {s["room_key"]: s for s in summaries}
        assert set(by_rk.keys()) == {"phone:dm:char_a", "phone:dm:char_beta_02", "phone:group"}
        assert by_rk["phone:dm:char_a"]["message_id"] == m_a2["id"]
        assert by_rk["phone:dm:char_a"]["sender_name"] == "林小雨"
        assert "米色围巾" in by_rk["phone:dm:char_a"]["content"]
        assert by_rk["phone:dm:char_beta_02"]["has_messages"] is False
        assert by_rk["phone:group"]["sender_name"] == "苏晚晴"
        assert "咖啡豆" in by_rk["phone:group"]["content"]

        # 3. Bookmark toggle / upsert / list / delete + recalled rejection
        bm_on = await timeline.toggle_bookmark(m_a2["id"], note="温暖的约定")
        assert bm_on["bookmarked"] is True
        assert bm_on["bookmark"]["note"] == "温暖的约定"

        bm_upd = await timeline.toggle_bookmark(m_a2["id"], note="更新后的备注", bookmarked=True)
        assert bm_upd["bookmarked"] is True
        assert bm_upd["bookmark"]["note"] == "更新后的备注"

        bm_list = await timeline.list_bookmarks(character_id="char_a")
        assert len(bm_list) == 1
        assert bm_list[0]["message_id"] == m_a2["id"]
        assert bm_list[0]["sender_name"] == "林小雨"
        assert bm_list[0]["note"] == "更新后的备注"

        with pytest.raises(AppError) as rec_exc:
            await timeline.toggle_bookmark(m_recalled["id"], bookmarked=True)
        assert rec_exc.value.code == "ERR_MESSAGE_RECALLED"

        bm_off = await timeline.toggle_bookmark(m_a2["id"])
        assert bm_off["bookmarked"] is False
        assert await timeline.list_bookmarks() == []
    finally:
        await db.close()


# ===========================================================================
# 2. Midnight-stable `MM-DD HH:MM` timestamps + zero assistant history prefix
# ===========================================================================


@pytest.mark.asyncio
async def test_composer_midnight_stable_timestamps_and_no_assistant_prefix(tmp_path: Path) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        # Pure helper check across midnight boundary (same format regardless of reference_local_date!)
        t_2330_utc = "2026-05-11T15:30:00Z"  # 2026-05-11 23:30 CST
        t_0030_utc = "2026-05-11T16:30:00Z"  # 2026-05-12 00:30 CST
        day1 = datetime(2026, 5, 11, 23, 55, tzinfo=SH_TZ).date()
        day2 = datetime(2026, 5, 12, 0, 5, tzinfo=SH_TZ).date()
        assert _format_local_hhmm(t_2330_utc, SH_TZ, reference_local_date=day1) == "05-11 23:30"
        assert _format_local_hhmm(t_2330_utc, SH_TZ, reference_local_date=day2) == "05-11 23:30"
        assert _format_local_hhmm(t_0030_utc, SH_TZ, reference_local_date=day2) == "05-12 00:30"

        composer = PromptComposer(db, cfg)
        hist = [
            {
                "id": 1,
                "channel": "phone",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a", "char_beta_02"],
                "content": "晚上好呀，你们睡了吗？",
                "created_at": "2026-05-11T15:20:00Z",  # 05-11 23:20 CST
            },
            {
                "id": 2,
                "channel": "phone",
                "sender_type": "character",
                "sender_id": "char_a",
                "sender_name": "林小雨",
                "visible_char_ids": ["char_a", "char_beta_02"],
                "content": "还没睡呢，在阳台吹吹风。",
                "created_at": "2026-05-11T15:21:00Z",  # 05-11 23:21 CST
            },
            {
                "id": 3,
                "channel": "phone",
                "sender_type": "character",
                "sender_id": "char_beta_02",
                "sender_name": "苏晚晴",
                "visible_char_ids": ["char_a", "char_beta_02"],
                "content": "我也刚忙完。",
                "created_at": "2026-05-11T15:22:00Z",  # 05-11 23:22 CST
            },
            {
                "id": 4,
                "channel": "phone",
                "sender_type": "character",
                "sender_id": "char_a",
                "sender_name": "林小雨",
                "visible_char_ids": ["char_a", "char_beta_02"],
                "content": "[23:23 · 手机消息] 旧版残留前缀测试",
                "created_at": "2026-05-11T15:23:00Z",  # 05-11 23:23 CST
            },
        ]

        before_midnight = datetime(2026, 5, 11, 23, 55, tzinfo=SH_TZ).astimezone(timezone.utc)
        after_midnight = datetime(2026, 5, 12, 0, 5, tzinfo=SH_TZ).astimezone(timezone.utc)

        c_before = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:group",
            history_messages=hist,
            now_utc=before_midnight,
        )
        c_after = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:group",
            history_messages=hist,
            now_utc=after_midnight,
        )

        # Static prefix AND full history messages array are 100% byte-identical across 00:00!
        s_before, _ = split_system_like_aether_8320(c_before.system_prompt)
        s_after, _ = split_system_like_aether_8320(c_after.system_prompt)
        assert s_before == s_after
        assert c_before.messages == c_after.messages

        # User & peer messages carry MM-DD HH:MM + channel/peer label
        assert c_before.messages[0] == {
            "role": "user",
            "content": "[05-11 23:20 · 手机消息] 晚上好呀，你们睡了吗？",
        }
        assert c_before.messages[2] == {
            "role": "user",
            "content": "[05-11 23:22 · 手机消息 · 苏晚晴] 我也刚忙完。",
        }
        # Self assistant message MUST NOT be wrapped with [MM-DD HH:MM · 手机消息]
        assert c_before.messages[1] == {
            "role": "assistant",
            "content": "还没睡呢，在阳台吹吹风。",
        }
        # Legacy self message with existing bracket prefix MUST NOT be double-wrapped
        assert c_before.messages[3] == {
            "role": "assistant",
            "content": "[23:23 · 手机消息] 旧版残留前缀测试",
        }
    finally:
        await db.close()


# ===========================================================================
# 3. TurnOrchestrator: echoed prefix strip + concurrent non-blocking hooks
# ===========================================================================


@pytest.mark.asyncio
async def test_turn_orchestrator_strips_echoed_prefix_with_log_and_never_empties(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Pure unit checks
    assert strip_echoed_system_prefix("[14:32 · 手机消息] 嗯好呀") == ("嗯好呀", "[14:32 · 手机消息] ")
    assert strip_echoed_system_prefix("[05-11 22:15 · 手机消息] 晚安哦") == ("晚安哦", "[05-11 22:15 · 手机消息] ")
    assert strip_echoed_system_prefix("[05-11 22:15 · 主角的家·客厅当面] 过来坐") == (
        "过来坐",
        "[05-11 22:15 · 主角的家·客厅当面] ",
    )
    # Never strip to empty!
    assert strip_echoed_system_prefix("[14:32 · 手机消息]") == ("[14:32 · 手机消息]", None)
    assert strip_echoed_system_prefix("[14:32 · 手机消息]   ") == ("[14:32 · 手机消息]   ", None)
    # Preserve TTS tags and [SILENT]
    assert strip_echoed_system_prefix("[whispering] 晚安呀") == ("[whispering] 晚安呀", None)
    assert strip_echoed_system_prefix("[SILENT]") == ("[SILENT]", None)

    # Full TurnOrchestrator persistence check with [STUB] LLM client
    db, cfg = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, cfg)
        composer = PromptComposer(db, cfg, timeline_service=timeline)

        class _EchoStubLLM:
            """[STUB] Streaming LLM emitting an echoed phone timestamp prefix."""

            async def stream_chat(self, **_kwargs: Any) -> AsyncIterator[dict[str, Any]]:
                yield {"type": "content_delta", "delta": "[05-11 22:15 · 手机消息] ", "trace_id": "tr_stub_echo"}
                yield {"type": "content_delta", "delta": "刚洗完澡，正想给你发消息呢！", "trace_id": "tr_stub_echo"}
                yield {"type": "done", "trace_id": "tr_stub_echo"}

        orch = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_EchoStubLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
        )
        await db.set_config("user_room_id", "home_my_bedroom")

        with caplog.at_level(logging.INFO, logger="app.chat.turn_orchestrator"):
            events = [
                e
                async for e in orch.send_turn(
                    channel="phone",
                    room_key="phone:dm:char_a",
                    visible_char_ids=["char_a"],
                    content="你在干嘛呀？",
                )
            ]

        done_evt = next(e for e in events if e["type"] == "character_done")
        assert done_evt["content"] == "刚洗完澡，正想给你发消息呢！"
        assert done_evt["message"]["content"] == "刚洗完澡，正想给你发消息呢！"

        saved = await timeline.get_message(done_evt["message_id"])
        assert saved is not None
        assert saved["content"] == "刚洗完澡，正想给你发消息呢！"
        assert any("Stripped echoed system timestamp/channel prefix" in rec.message for rec in caplog.records)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_post_turn_hooks_run_concurrently_without_blocking_tts_or_summarizer(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, cfg)
        composer = PromptComposer(db, cfg, timeline_service=timeline)

        # Ensure batch_size=1 so memory_summarizer hook actually triggers
        await db.set_config("summary_batch_size", 1)
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="帮我记一下这件事",
        )
        reply_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="好呀，我记下来啦！",
        )

        timings: dict[str, float] = {}
        t0 = time.monotonic()

        class _SlowScheduleStub:
            """[STUB] Simulates a slow/hanging schedule_revisor hook."""

            async def revise_from_interaction(self, *_args: Any, **_kwargs: Any) -> None:
                await asyncio.sleep(2.0)
                timings["schedule_done"] = time.monotonic() - t0

        class _FailingMoodStub:
            """[STUB] Simulates a failing mood hook."""

            async def settle_interaction(self, *_args: Any, **_kwargs: Any) -> None:
                raise RuntimeError("simulated mood db hiccup")

        class _FastTTSStub:
            """[STUB] Fast auto-TTS service that must NOT be delayed by slow schedule_revisor."""

            def should_auto_voice(self, **_kwargs: Any) -> bool:
                return True

            async def synthesize(self, **_kwargs: Any) -> dict[str, Any]:
                await asyncio.sleep(0.03)
                timings["tts_done"] = time.monotonic() - t0
                return {"asset_id": "aud_fast_1", "audio_url": "/api/audio/aud_fast_1"}

        class _FastSummarizerStub:
            """[STUB] Fast summarizer that must NOT be delayed by slow schedule_revisor."""

            async def summarize_character_batch(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                await asyncio.sleep(0.03)
                timings["summary_done"] = time.monotonic() - t0
                return {"ok": True}

        class _FastRetrieverStub:
            async def reinforce_memories(self, *_args: Any, **_kwargs: Any) -> int:
                await asyncio.sleep(0.02)
                timings["reinforce_done"] = time.monotonic() - t0
                return 1

        orch = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=None,
            prompt_composer=composer,
            timeline_service=timeline,
            state_service=_FailingMoodStub(),
            schedule_service=_SlowScheduleStub(),
            memory_retriever=_FastRetrieverStub(),
            memory_summarizer=_FastSummarizerStub(),
            tts_service=_FastTTSStub(),
        )
        # Tight hook timeout so slow 2.0s schedule_revisor times out cleanly without hanging test
        orch.post_turn_hook_timeout_s = 0.25
        orch.post_turn_summary_timeout_s = 0.50

        with caplog.at_level(logging.WARNING, logger="app.chat.turn_orchestrator"):
            orch._schedule_post_turn(
                char_id="char_a",
                room_key="phone:dm:char_a",
                user_text="帮我记一下这件事",
                trigger_message_id=1,
                reply_message_id=reply_msg["id"],
                expected_epoch=0,
                manifest={"recalled_memory_ids": [101], "should_curate": False},
                channel="phone",
                reply_content="好呀，我记下来啦！",
            )
            await orch.flush_post_turn_tasks(timeout=2.0)

        assert "tts_done" in timings and timings["tts_done"] < 0.18
        assert "summary_done" in timings and timings["summary_done"] < 0.18
        assert "reinforce_done" in timings and timings["reinforce_done"] < 0.18
        assert "schedule_done" not in timings  # timed out cleanly at 0.25s
        assert any("schedule_revisor" in rec.message and "timed out" in rec.message for rec in caplog.records)
        assert any("mood" in rec.message and "failed" in rec.message for rec in caplog.records)
    finally:
        await db.close()


# ===========================================================================
# 4. AirCoordinator: identical-route single-call dedup + 6.0s default timeout
# ===========================================================================


@pytest.mark.asyncio
async def test_air_judge_deduplicates_identical_route_and_relaxes_timeout(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert DEFAULT_JUDGE_TIMEOUT_S == 6.0

    db, cfg = await _init_db(tmp_path)
    try:
        secrets = SecretManager(cfg.secret_path)
        wire = WireInspector(db=db, settings=cfg)
        timeline = TimelineService(db, cfg)
        composer = PromptComposer(db, cfg, timeline_service=timeline)

        # Seed a few turns so we can also assert Level 4 decision never perturbs KV-cache prefix
        await _seed_alternating_turns(
            timeline,
            character_id="char_a",
            count=4,
            start_index=1,
            room_key="room:home_living",
            channel="in_person",
        )
        kv_now = datetime(2026, 5, 11, 15, 0, tzinfo=timezone.utc)
        composed_before = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_key="room:home_living",
            now_utc=kv_now,
        )

        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES
                  ('prov_fast', 'FastDecisionJudge', 'decision_systemone', 'http://judge-dedup.test/v1', ?, 0, '["mini-judge"]', 1, ?, ?),
                  ('prov_chat_main', 'MainChatGuard', 'openai_chat', 'http://chat-main-guard.test/v1', ?, 0, '["rp-main-guard"]', 1, ?, ?)
                """,
                (
                    secrets.encrypt("sk-judge-default"),
                    now,
                    now,
                    secrets.encrypt("sk-chat-guard"),
                    now,
                    now,
                ),
            )
            await conn.execute(
                """
                INSERT INTO provider_keys (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('key_1', 'prov_fast', 'Key 1', ?, '["mini-judge"]', 0, 1, ?, ?),
                  ('key_2', 'prov_fast', 'Key 2', ?, '["mini-judge"]', 1, 1, ?, ?)
                """,
                (secrets.encrypt("sk-k1"), now, now, secrets.encrypt("sk-k2"), now, now),
            )
            # Configure chat_main & utility_default on openai_chat to prove Level 4 never touches them.
            await conn.execute(
                """
                UPDATE model_routes
                SET provider_id = 'prov_chat_main', provider_key_id = NULL, model_id = 'rp-main-guard', updated_at = ?
                WHERE purpose IN ('chat_main', 'utility_default')
                """,
                (now,),
            )
            # Both air_judge_a and air_judge_b point to the EXACT SAME (prov_fast, key_1, mini-judge)
            await conn.execute(
                """
                UPDATE model_routes
                SET provider_id = 'prov_fast', provider_key_id = 'key_1', model_id = 'mini-judge', updated_at = ?
                WHERE purpose IN ('air_judge_a', 'air_judge_b')
                """,
                (now,),
            )

        # [STUB] httpx.MockTransport verifies strictly 1 decision request (not 2!) and 0 chat_main calls
        decision_http_calls: list[httpx.Request] = []
        chat_http_calls: list[httpx.Request] = []

        def _mock_decision_handler(request: httpx.Request) -> httpx.Response:
            decision_http_calls.append(request)
            assert request.url.path == "/v1/systemone"
            assert request.headers.get("authorization") == "Bearer sk-k1"
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["model"] == "mini-judge"
            assert {"primary_speaker", "speak_0", "speak_1", "allow_followup"} <= set(payload["questions"])
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "primary_speaker": {
                            "type": "choice",
                            "choice": "c0",
                            "probabilities": {"c0": 0.91, "c1": 0.09},
                            "confidence": 0.91,
                        },
                        "speak_0": {"type": "noul", "noul": 0.92, "confidence": 0.92},
                        "speak_1": {"type": "noul", "noul": 0.18, "confidence": 0.82},
                        "allow_followup": {"type": "noul", "noul": 0.15, "confidence": 0.85},
                        "address_all": {"type": "noul", "noul": 0.10, "confidence": 0.90},
                    },
                    "usage": {"input_tokens": 64, "output_tokens": 0},
                },
            )

        def _mock_chat_handler(request: httpx.Request) -> httpx.Response:
            chat_http_calls.append(request)
            return httpx.Response(500, json={"error": {"message": "chat_main must not be called by AirCoordinator"}})

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(_mock_decision_handler)) as mock_decision_http,
            httpx.AsyncClient(transport=httpx.MockTransport(_mock_chat_handler)) as mock_chat_http,
        ):
            llm_client_with_mock = LLMClient(
                db=db,
                secrets=secrets,
                wire_inspector=wire,
                settings=cfg,
                http_client=mock_chat_http,
            )
            decision_client_with_mock = DecisionClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                wire_inspector=wire,
                http_client=mock_decision_http,
            )
            coord_mock = AirCoordinator(
                db=db,
                settings=cfg,
                llm_client=llm_client_with_mock,
                decision_client=decision_client_with_mock,
                timeline_service=timeline,
            )
            assert coord_mock.judge_timeout_s == 6.0

            with caplog.at_level(logging.INFO, logger="app.chat.air_coordinator"):
                decision = await coord_mock.decide_speakers(
                    "room:home_living",
                    "今天的风好舒服呀",
                    ["char_a", "char_beta_02"],
                )
            assert decision.targets == ["char_a"]
            assert decision.followup is False
            assert decision.level == "level4_judge"
            assert len(decision_http_calls) == 1, f"Expected single deduplicated decision call, got {len(decision_http_calls)}"
            assert len(chat_http_calls) == 0, f"Expected zero chat_main/LLMClient calls, got {len(chat_http_calls)}"
            assert any("deduplicating to single call" in rec.message for rec in caplog.records)

            # KV-cache prefix stability: Level 4 decision must not alter system/history prompt prefix
            composed_after = await composer.build(
                character_id="char_a",
                channel="in_person",
                room_key="room:home_living",
                now_utc=kv_now,
            )
            assert composed_after.messages == composed_before.messages

            # Distinct provider_key_id (key_1 vs key_2) MUST NOT be falsely deduplicated!
            await db.execute_write(
                "UPDATE model_routes SET provider_key_id = 'key_2' WHERE purpose = 'air_judge_b'"
            )
            selected = await coord_mock._select_judge_purposes()
            assert selected == ["air_judge_a", "air_judge_b"]

            # Legacy openai_chat routes on air_judge_a/b are ignored -> safe rule fallback with 0 chat_main calls
            await db.execute_write(
                """
                UPDATE model_routes
                SET provider_id = 'prov_chat_main', provider_key_id = NULL, model_id = 'rp-main-guard'
                WHERE purpose IN ('air_judge_a', 'air_judge_b')
                """
            )
            assert await coord_mock._select_judge_purposes() == []
            fallback_dec = await coord_mock.decide_speakers(
                "room:home_living",
                "今天的风好舒服呀",
                ["char_a", "char_beta_02"],
            )
            assert fallback_dec.level == "fallback_recent"
            assert fallback_dec.fallback_used is True
            assert len(decision_http_calls) == 1
            assert len(chat_http_calls) == 0
    finally:
        await db.close()


# ===========================================================================
# 5. MemorySummarizer: zero `char_*` leak + no-vector 2-gram Jaccard dedup
# ===========================================================================


@pytest.mark.asyncio
async def test_summarizer_translates_all_char_ids_and_dedups_without_embedding(tmp_path: Path) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, cfg)
        # Retriever with NO embedding configured -> emb is None!
        retriever = MemoryRetriever(db=db, settings=cfg, llm_client=None)

        # Multi-character conversation involving char_a (林小雨) and char_beta_02 (苏晚晴)
        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_beta_02"],
            content="今天下午一起喝手冲咖啡吧！",
        )
        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_beta_02",
            visible_char_ids=["char_a", "char_beta_02"],
            content="我刚磨好了耶加雪菲豆子，马上来。",
        )
        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_beta_02"],
            content="那我去拿点心盘子！",
        )

        class _ScriptedSummarizerLLM:
            """[STUB] Captures exact transcript fed to summarizer and returns scripted JSON."""

            def __init__(self, responses: list[str]) -> None:
                self._responses = list(responses)
                self.calls: list[dict[str, Any]] = []

            async def complete(self, **kwargs: Any) -> LLMResult:
                self.calls.append(kwargs)
                return LLMResult(
                    content=self._responses.pop(0),
                    thought_content="",
                    raw_reasoning="",
                    trace_id=f"tr_sum_{len(self.calls)}",
                )

        # Batch 1 intentionally includes a stray `char_beta_02` in LLM output to verify defense-in-depth too!
        batch1_json = json.dumps(
            {
                "summary": "今天下午和林阳、苏晚晴在客厅一起喝耶加雪菲手冲咖啡聊天，氛围很轻松愉快。",
                "self_experience": "闻着苏晚晴冲好的耶加雪菲香气，和大家在客厅慢慢聊天吃点心，觉得这一刻特别温暖安心。",
                "key_facts": [
                    {
                        "subject": "char_beta_02",
                        "polarity": "affirm",
                        "content": "char_beta_02 擅长冲耶加雪菲手冲咖啡",
                        "atom_type": "factual",
                        "importance": 0.75,
                        "mention_policy": "direct",
                        "topics": ["char_beta_02", "咖啡"],
                    }
                ],
                "entities_relations": [
                    {"source": "char_beta_02", "relation": "冲泡", "target": "耶加雪菲咖啡", "weight": 1.2}
                ],
            },
            ensure_ascii=False,
        )
        # Batch 2 repeats near-identical episodic & self_experience (2-gram Jaccard >= 0.72) + 1 genuinely new fact
        # + 1 opposite-polarity fact (must NOT be falsely deduped!)
        batch2_json = json.dumps(
            {
                "summary": "下午和林阳、苏晚晴在客厅一起喝耶加雪菲手冲咖啡聊天，氛围很轻松愉快。",
                "self_experience": "闻着苏晚晴冲好的耶加雪菲香气，和大家在客厅慢慢聊天吃点心，觉得特别温暖安心。",
                "key_facts": [
                    {
                        "subject": "林阳",
                        "polarity": "affirm",
                        "content": "林阳计划周末去海边书店买新画集",
                        "atom_type": "planned",
                        "importance": 0.8,
                        "mention_policy": "direct",
                        "topics": ["书店", "画集"],
                    },
                    {
                        "subject": "苏晚晴",
                        "polarity": "negate",
                        "content": "苏晚晴并不擅长冲耶加雪菲手冲咖啡",
                        "atom_type": "factual",
                        "importance": 0.6,
                        "mention_policy": "direct",
                        "topics": ["咖啡"],
                    },
                ],
                "entities_relations": [],
            },
            ensure_ascii=False,
        )

        llm = _ScriptedSummarizerLLM([batch1_json, batch2_json])
        summarizer = MemorySummarizer(db=db, settings=cfg, llm_client=llm, retriever=retriever)

        res1 = await summarizer.summarize_character_batch("char_a", force=True)
        assert res1["ok"] is True
        assert res1["created_count"] == 3  # 1 atom + 1 episodic + 1 self_experience

        # Verify transcript fed to LLM used real Chinese name "苏晚晴", ZERO "char_beta_02"
        prompt_text = llm.calls[0]["messages"][0]["content"]
        assert "苏晚晴: 我刚磨好了耶加雪菲豆子" in prompt_text
        assert "char_beta_02" not in prompt_text

        # Verify ZERO `char_*` pollution in memories & memory_graph_edges
        mems1 = await db.fetchall("SELECT * FROM memories WHERE character_id = 'char_a'")
        edges1 = await db.fetchall("SELECT * FROM memory_graph_edges WHERE character_id = 'char_a'")
        for row in mems1:
            assert "char_beta_02" not in str(row["subject"])
            assert "char_beta_02" not in str(row["content"])
            assert "char_beta_02" not in str(row["topics_json"])
        assert any("苏晚晴" in str(r["content"]) for r in mems1)
        assert len(edges1) == 1
        assert edges1[0]["source_entity"] == "苏晚晴"

        # Seed a new turn and run Batch 2 -> near-duplicate episodic & self_experience MUST be skipped!
        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="周末去海边书店买画集吧",
        )
        res2 = await summarizer.summarize_character_batch("char_a", force=True)
        assert res2["ok"] is True
        # Only the 2 new distinct atoms should be created; duplicate episodic & self_experience skipped!
        assert res2["created_count"] == 2

        mems2 = await db.fetchall("SELECT tier, polarity, content FROM memories WHERE character_id = 'char_a'")
        assert len([r for r in mems2 if r["tier"] == "episodic"]) == 1
        assert len([r for r in mems2 if r["tier"] == "self_experience"]) == 1
        assert any("海边书店" in str(r["content"]) for r in mems2)
        assert any(r["polarity"] == "negate" and "耶加雪菲" in str(r["content"]) for r in mems2)
    finally:
        await db.close()


# ===========================================================================
# 6. MemoryRetriever: `utility_default` rewrite + short-query FTS5 expansion
# ===========================================================================


@pytest.mark.asyncio
async def test_retriever_utility_default_rewrite_and_short_query_fts5_context(tmp_path: Path) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, cfg)
        now = utc_now_iso()

        # Use punctuation-separated terms so FTS5 tokenization works identically with or without jieba.
        # Keep atom_type='factual', tier='atom' so open_loop_followup cannot accidentally pull it.
        hokkaido_content = "去年冬天约好一起去 北海道，小樽 看 初雪 和 八音盒"
        await db.execute_write(
            """
            INSERT INTO memories (
              character_id, tier, atom_type, durability, imprint_level, diary_date,
              subject, polarity, content, evidence_excerpt, tokenized_content,
              topics_json, importance, salience, reinforcement_count, mention_policy,
              event_time, status, created_at, updated_at
            )
            VALUES ('char_a', 'atom', 'factual', 'durable', 'normal', NULL,
                    '林阳', 'affirm', ?, NULL, ?, '["北海道","初雪"]', 0.85, 0.85, 0, 'direct',
                    NULL, 'active', ?, ?)
            """,
            (hokkaido_content, tokenize_zh(hokkaido_content), now, now),
        )
        secret_other = "只有苏晚晴知道的秘密：地下酒窖，蓝宝石 钥匙"
        await db.execute_write(
            """
            INSERT INTO memories (
              character_id, tier, atom_type, durability, imprint_level, diary_date,
              subject, polarity, content, evidence_excerpt, tokenized_content,
              topics_json, importance, salience, reinforcement_count, mention_policy,
              event_time, status, created_at, updated_at
            )
            VALUES ('char_beta_02', 'atom', 'factual', 'durable', 'normal', NULL,
                    '林阳', 'affirm', ?, NULL, ?, '["蓝宝石"]', 0.9, 0.9, 0, 'direct',
                    NULL, 'active', ?, ?)
            """,
            (secret_other, tokenize_zh(secret_other), now, now),
        )

        # 1. Verify `_maybe_rewrite_strong_query` uses purpose="utility_default" (NOT memory_summarizer)
        rewrite_calls: list[dict[str, Any]] = []

        class _RewriteStubLLM:
            """[STUB] Fast utility_default query rewriter."""

            async def complete(self, **kwargs: Any) -> LLMResult:
                rewrite_calls.append(kwargs)
                return LLMResult(
                    content="北海道 初雪 小樽",
                    thought_content="",
                    raw_reasoning="",
                    trace_id="tr_rw_1",
                )

        retriever = MemoryRetriever(db=db, settings=cfg, llm_client=_RewriteStubLLM())
        res_rw = await retriever.recall("char_a", "你还记得我们说好的那个冰雪旅行吗")
        assert res_rw.degraded_to_fts is True
        assert len(rewrite_calls) == 1
        assert rewrite_calls[0]["purpose"] == "utility_default"
        assert float(rewrite_calls[0]["params"]["timeout_s"]) <= 3.0
        assert "北海道" in res_rw.relevant_memories_text

        # 2. Short query (<=8 chars) in FTS5 degradation:
        # Negative control first: without any prior turn, short query "那个呢？" has 0 FTS hits!
        retriever_no_llm = MemoryRetriever(db=db, settings=cfg, llm_client=None)
        res_before = await retriever_no_llm.recall("char_a", "那个呢？")
        assert res_before.route_layer == "standard_recall"
        assert res_before.degraded_to_fts is True
        assert res_before.recalled_ids == []

        # Seed a private turn for char_beta_02 (must NEVER bleed into char_a's expansion)
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_beta_02",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_beta_02"],
            content="蓝宝石 钥匙藏在地下酒窖",
        )
        # Seed previous turn for char_a mentioning 北海道
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="突然好想去 北海道 看 初雪",
        )
        # Seed current short follow-up turn (<=8 chars, no direct FTS keywords!)
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="那个呢？",
        )

        res_short = await retriever_no_llm.recall("char_a", "那个呢？")
        assert res_short.route_layer == "standard_recall"
        assert res_short.degraded_to_fts is True
        assert "北海道" in res_short.relevant_memories_text
        assert "蓝宝石" not in res_short.relevant_memories_text
    finally:
        await db.close()
