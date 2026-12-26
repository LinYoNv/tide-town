"""Targeted v1.2.0 tests for Wave 1 B2:
- StreamingMoveTagSplitter & parse_move_tags / strip_move_tags_for_display
- CharacterTransitService fast summon speed & global RoomArrivalEvent listeners (walk + direct)
- ScheduleService.apply_immediate_chat_move (0-LLM fast summon, guards, minute>=45 continuation, peer detach)
- Gate 1 colloquial summon keywords & phone cross-room precision
- schedule_revisor disable_thinking=True, utility_default fallback, Chinese room resolution, cross-boundary race fix
- MapService.add_user_move_listener & follow_user_to_room_if_promised

All SQLite, MoveTagSplitter, TransitService, MapService, and ScheduleService logic runs for real.
Only external LLM calls use explicit ``[STUB: LLM]`` doubles.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from app.chat.move_tag import (
    MoveParseResult,
    MoveTagIntent,
    StreamingMoveTagSplitter,
    parse_move_tags,
    strip_move_tags_for_display,
)
from app.chat.voice_tag import StreamingVoiceTagSplitter
from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.world import schedule_service as schedule_service_mod
from app.world.map_service import MapService
from app.world.schedule_service import (
    ScheduleService,
    _match_reply_schedule_revision_trigger,
    _match_schedule_revision_trigger,
    apply_immediate_chat_move,
    follow_user_to_room_if_promised,
    get_active_slot_for_time,
    has_future_schedule_time_cue,
    needs_schedule_revision,
)
from app.world.transit_service import CharacterTransitService, RoomArrivalEvent

TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "V120MoveSummonPass!2026"


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))

    def clear(self) -> None:
        self.events.clear()

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]


class _StubLLM:
    """[STUB: LLM] Deterministic external LLM double recording full call kwargs."""

    def __init__(self, responses: list[dict[str, Any] | str | Exception]) -> None:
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
        disable_thinking: bool | None = None,
        **extra: Any,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "manifest": manifest,
                "character_id": character_id,
                "disable_thinking": disable_thinking,
                "extra": dict(extra),
            }
        )
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        nxt = self._responses[idx]
        if isinstance(nxt, Exception):
            raise nxt
        content = nxt if isinstance(nxt, str) else json.dumps(nxt, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_tr_{len(self.calls)}",
            provider_id="stub_prov",
            model_id="stub_model",
        )


async def _wait_until(predicate: Any, *, timeout: float = 2.0, interval: float = 0.02) -> None:
    deadline = time.monotonic() + timeout
    while True:
        res = predicate()
        if asyncio.iscoroutine(res):
            res = await res
        if res:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"Condition not met within {timeout:.2f}s")
        await asyncio.sleep(interval)


async def _setup_world(
    tmp_path: Path,
    *,
    subdir: str = "v120_data",
    walk_seconds_per_hop: float = 0.0,
) -> tuple[Settings, Database, _RecordingWSHub]:
    settings = Settings(
        data_dir=tmp_path / subdir,
        admin_password=TEST_PASSWORD,
        walk_seconds_per_hop=walk_seconds_per_hop,
    )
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
            VALUES
              ('char_a', '林晚', '温柔的室友', '你是林晚，语气温柔自然。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?),
              ('char_b', '苏禾', '元气画手室友', '你是苏禾，开朗细致。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?),
              ('char_c', '夏栀', '安静的书店常客', '你是夏栀，淡定随和。',
               '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 2, 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              sleep_state, input_epoch, mood_updated_at, updated_at
            )
            VALUES
              ('char_a', 'cafe_window', '在咖啡馆窗边看书', 'planned', 'awake', 1, ?, ?),
              ('char_b', 'cafe_window', '在咖啡馆画草图', 'planned', 'awake', 1, ?, ?),
              ('char_c', 'home_char_a_bedroom', '在卧室听歌', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
        )
    await db.set_config("user_room_id", "home_living")
    return settings, db, _RecordingWSHub()


async def _seed_24h_schedule(
    db: Database,
    character_id: str,
    local_date: str,
    *,
    overrides: dict[int, tuple[str, str, str, int, str, list[str]]] | None = None,
) -> None:
    now_iso = utc_now_iso()
    ov = overrides or {}
    bedroom = "home_char_a_bedroom" if character_id == "char_a" else "home_char_b_bedroom"
    async with db.write_transaction() as conn:
        for h in range(24):
            if h in ov:
                rid, act, status, locked, source, comps = ov[h]
            elif h < 7 or h >= 23:
                rid, act, status, locked, source, comps = bedroom, "在卧室安睡", "planned", 0, "daily_gen", []
            else:
                rid, act, status, locked, source, comps = "cafe_window", f"{h:02d}点在咖啡馆看书", "planned", 0, "daily_gen", []
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 0, 60, ?, ?, '', ?, ?, NULL, ?, ?, ?)
                """,
                (
                    character_id,
                    local_date,
                    h,
                    rid,
                    act,
                    json.dumps(comps, ensure_ascii=False),
                    status,
                    source,
                    locked,
                    now_iso,
                ),
            )


# ---------------------------------------------------------------------------
# 1. StreamingMoveTagSplitter + parse_move_tags + strip_move_tags_for_display
# ---------------------------------------------------------------------------


def test_streaming_move_tag_splitter_arbitrary_chunks_voice_coexistence_and_no_false_positives(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cases = [
        ('好呀，我这就过来！<move room="user" />', "好呀，我这就过来！", "user", '<move room="user" />'),
        ("马上到啦！ <move to='home_living'/>", "马上到啦！", "home_living", "<move to='home_living'/>"),
        ('这就下来！\n<MOVE  ROOM = "home_kitchen"  />\n', "这就下来！", "home_kitchen", '<MOVE  ROOM = "home_kitchen"  />'),
        ('我先回客厅等你<move room="home_living"></move>', "我先回客厅等你", "home_living", '<move room="home_living"></move>'),
        ('第一段\n\n<move room="客厅" />\n\n第二段', "第一段\n\n第二段", "客厅", '<move room="客厅" />'),
        ('走啦<move room="主角的家 · 客厅" />', "走啦", "主角的家 · 客厅", '<move room="主角的家 · 客厅" />'),
    ]

    for full_text, expected_display, expected_room, expected_raw_tag in cases:
        # Full-string parse
        full_res = parse_move_tags(full_text)
        assert isinstance(full_res, MoveParseResult)
        assert full_res.display_text == expected_display
        assert full_res.move == MoveTagIntent(target_room=expected_room, raw_tag=expected_raw_tag)
        assert strip_move_tags_for_display(full_text) == expected_display

        # 1-char-at-a-time streaming: MUST NOT leak a single tag character
        sp = StreamingMoveTagSplitter()
        emitted_parts: list[str] = []
        for ch in full_text:
            emitted_parts.append(sp.feed(ch))
        res_1char = sp.finalize()
        streamed = "".join(emitted_parts) + sp.trailing_visible
        assert "<move" not in streamed.lower()
        assert "</move" not in streamed.lower()
        assert expected_room not in streamed or expected_room in expected_display
        assert res_1char == full_res
        # Compatibility alias finish() returns same MoveParseResult
        assert sp.finish() == full_res

    # Specific nasty split boundaries: "<m" + "ove room=\"user\"/>" and "</m" + "ove>"
    sp_split = StreamingMoveTagSplitter()
    c1 = sp_split.feed("这就来<m")
    c2 = sp_split.feed('ove room="user"')
    c3 = sp_split.feed("></m")
    c4 = sp_split.feed("ove>好不好")
    assert c1 == "这就来"
    assert c2 == ""
    assert c3 == ""
    assert c4 == "好不好"
    r_split = sp_split.finalize()
    assert r_split.display_text == "这就来好不好"
    assert r_split.move == MoveTagIntent(target_room="user", raw_tag='<move room="user"></move>')

    # Chained with StreamingVoiceTagSplitter (move after voice & move inside voice)
    mixed = '<voice sec="6">好呀，我这就过来！<move room="user" /></voice> 在门口等你哦'
    move_sp = StreamingMoveTagSplitter()
    voice_sp = StreamingVoiceTagSplitter()
    vis_chunks: list[str] = []
    for ch in mixed:
        vis_chunks.append(voice_sp.feed(move_sp.feed(ch)))
    move_res = move_sp.finalize()
    if move_sp.trailing_visible:
        vis_chunks.append(voice_sp.feed(move_sp.trailing_visible))
    voice_res = voice_sp.finish()
    assert move_res.move == MoveTagIntent(target_room="user", raw_tag='<move room="user" />')
    assert voice_res.voice is not None
    assert voice_res.voice.text == "好呀，我这就过来！"
    assert "<move" not in voice_res.voice.text
    assert voice_res.display_text == "在门口等你哦"
    assert "".join(vis_chunks).strip() == "在门口等你哦"

    # Non-<move> XML tags & ordinary '<' MUST pass through untouched
    preserved_samples = [
        "1 < 2 < 3 而且 a < b",
        "<div>保留标签</div>",
        "<movement>不要吞掉</movement>",
        '<voice sec="5">语音标签必须透传</voice>',
        "末尾悬空符号 <m",
    ]
    for sample in preserved_samples:
        sp_p = StreamingMoveTagSplitter()
        out = "".join(sp_p.feed(ch) for ch in sample)
        res_p = sp_p.finalize()
        assert out + sp_p.trailing_visible == sample
        assert res_p.display_text == sample
        assert res_p.raw_visible_text == sample
        assert res_p.move is None

    # Malformed empty <move /> and truncated EOF <move ...> are hidden AND logged
    with caplog.at_level(logging.INFO, logger="app.chat.move_tag"):
        caplog.clear()
        res_empty = parse_move_tags('等我一下<move room="" />')
        assert res_empty.display_text == "等我一下"
        assert res_empty.move is None
        assert any("without valid room/to attribute" in rec.message for rec in caplog.records)

        caplog.clear()
        res_trunc = parse_move_tags('这就去啦<move room="user"')
        assert res_trunc.display_text == "这就去啦"
        assert res_trunc.move is None
        assert any("truncated incomplete <move> tag" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 2. Transit Fast Summon Speed & Global RoomArrivalEvent Dispatch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transit_fast_summon_speed_and_global_arrival_listeners(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _settings, db, ws_hub = await _setup_world(tmp_path, subdir="transit_fast", walk_seconds_per_hop=5.0)
    transit_prod = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0, max_hops=5)
    transit_fast = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.06, max_hops=5)
    transit_off = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.0, max_hops=5)
    try:
        # 1) Production 5.0s/hop: regular schedule keeps 5s/hop, summon sources use min(5, 2)=2s/hop capped at 6s
        w_sched = await transit_prod.start_walk(
            "char_a", "cafe_window", "home_char_a_bedroom", source="schedule"
        )
        assert w_sched is not None
        assert w_sched["hops"] == 4
        assert w_sched["duration_ms"] == 20_000
        await transit_prod.cancel_walk("char_a", broadcast=False)

        async def _set_char_room(cid: str, rid: str) -> None:
            async with db.write_transaction() as conn:
                await conn.execute(
                    "UPDATE character_states SET room_id = ? WHERE character_id = ?",
                    (rid, cid),
                )

        for summon_src in ("move_tag", "user_interaction", "invite", "follow_user"):
            # 1-hop same floor: 2.0s
            await _set_char_room("char_a", "home_living")
            w1 = await transit_prod.start_walk(
                "char_a", "home_living", "home_kitchen", source=summon_src
            )
            assert w1 is not None and w1["hops"] == 1 and w1["duration_ms"] == 2_000
            await transit_prod.cancel_walk("char_a", broadcast=False)

            # 4-hop cross-building: min(4 * 2.0, 6.0) = 6.0s cap!
            await _set_char_room("char_a", "cafe_window")
            w4 = await transit_prod.start_walk(
                "char_a", "cafe_window", "home_char_a_bedroom", source=summon_src
            )
            assert w4 is not None and w4["hops"] == 4 and w4["duration_ms"] == 6_000
            await transit_prod.cancel_walk("char_a", broadcast=False)

        # Explicit overrides win over defaults
        w_ov = await transit_prod.start_walk(
            "char_a",
            "cafe_window",
            "home_char_a_bedroom",
            source="schedule",
            seconds_per_hop_override=1.5,
            max_duration_sec=3.0,
        )
        assert w_ov is not None and w_ov["duration_ms"] == 3_000
        await transit_prod.cancel_walk("char_a", broadcast=False)

        # Disabled walking still returns None even for summon sources
        assert (
            await transit_off.start_walk("char_a", "cafe_window", "home_living", source="move_tag")
            is None
        )

        # 2) Global arrival listeners: timed arrival, early arrival, direct arrival, exception isolation & unregister
        received: list[RoomArrivalEvent] = []

        async def _bad_listener(_evt: RoomArrivalEvent) -> None:
            raise RuntimeError("listener boom")

        async def _good_listener(evt: RoomArrivalEvent) -> None:
            received.append(evt)

        unreg_bad = transit_fast.add_arrival_listener(_bad_listener)
        unreg_good = transit_fast.add_arrival_listener(_good_listener)
        # Dedup check: re-adding must not double-deliver
        transit_fast.add_arrival_listener(_good_listener)

        with caplog.at_level(logging.WARNING, logger="app.world.transit_service"):
            caplog.clear()
            await _set_char_room("char_a", "home_living")
            walk_ok = await transit_fast.start_walk(
                "char_a", "home_living", "home_kitchen", source="move_tag"
            )
            assert walk_ok is not None
            await _wait_until(lambda: len(received) == 1)
            evt1 = received[0]
            assert evt1.character_id == "char_a"
            assert evt1.from_room_id == "home_living"
            assert evt1.to_room_id == "home_kitchen"
            assert evt1.source == "move_tag"
            assert evt1.walk_id == walk_ok["walk_id"]
            assert evt1.early_arrival is False
            assert evt1.arrived_at > 0
            assert any(
                "arrival listener" in rec.message and "err_type=RuntimeError" in rec.message
                for rec in caplog.records
            )
            assert all("listener boom" not in rec.message for rec in caplog.records)

        # Early arrival sets early_arrival=True
        unreg_bad()
        w_early = await transit_fast.start_walk(
            "char_b", "cafe_window", "home_living", source="user_interaction"
        )
        assert w_early is not None
        await transit_fast.arrive_immediately("char_b")
        assert len(received) == 2
        assert received[1].character_id == "char_b"
        assert received[1].to_room_id == "home_living"
        assert received[1].early_arrival is True

        # Direct arrival (non-walk path) dispatches & skips same-room no-op
        direct_evt = RoomArrivalEvent(
            character_id="char_a",
            from_room_id="home_kitchen",
            to_room_id="home_living",
            source="move_tag",
            walk_id=None,
            early_arrival=False,
            arrived_at=time.time(),
        )
        await transit_fast.emit_direct_arrival(direct_evt)
        assert len(received) == 3 and received[2] == direct_evt

        await transit_fast.emit_direct_arrival(
            RoomArrivalEvent("char_a", "home_living", "home_living", "move_tag", None, False, time.time())
        )
        assert len(received) == 3  # same-room no-op ignored

        unreg_good()
        await transit_fast.emit_direct_arrival(direct_evt)
        assert len(received) == 3  # unregistered
    finally:
        await transit_prod.stop()
        await transit_fast.stop()
        await transit_off.stop()
        await db.close()


# ---------------------------------------------------------------------------
# 3. apply_immediate_chat_move (0-LLM fast summon, minute>=45, guards, direct arrival)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_apply_immediate_chat_move_guards_continuation_fast_walk_and_direct_arrival(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="imm_move", walk_seconds_per_hop=5.0)
    transit_walk = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0)
    transit_direct = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.0)
    try:
        target_date = "2026-12-20"
        # char_a has a locked current slot at 14:00 (should be overridden by live chat summon)
        # and an unlocked 15:00 slot; char_b is a companion in cafe_window at hour 14
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={
                14: ("cafe_window", "和苏禾在咖啡馆看书", "in_progress", 1, "manual", ["char_b"]),
                15: ("park_lake", "湖边散步", "planned", 0, "daily_gen", []),
            },
        )
        await _seed_24h_schedule(
            db,
            "char_b",
            target_date,
            overrides={
                14: ("cafe_window", "和林晚在咖啡馆画草图", "in_progress", 0, "daily_gen", ["char_a"]),
            },
        )

        # Seed a real user timeline message so immediate chat moves carry an authorized trigger_message_id
        now_iso_msg = utc_now_iso()
        async with db.write_transaction() as conn:
            cur_msg = await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, room_key, channel, sender_type, sender_id, content,
                  visible_char_ids_json, is_proactive, created_at
                )
                VALUES (1, 'phone:dm:char_a', 'phone', 'user', 'user', '快来客厅', '["char_a"]', 0, ?)
                """,
                (now_iso_msg,),
            )
            trigger_msg_id = int(cur_msg.lastrowid)

        # Case A: minute >= 45 (14:50), raw_target_room="user" -> resolves to home_living,
        # overrides locked 14:45..15:00, extends unlocked 15:00..15:30, starts fast walk <= 6s, detaches char_b
        res_a = await apply_immediate_chat_move(
            db,
            "char_a",
            "user",
            user_room_id="home_living",
            channel="phone",
            trigger_message_id=trigger_msg_id,
            reply_message_id=None,
            user_text="快来客厅",
            reply_text="好呀，我这就过来！",
            ws_hub=ws_hub,
            transit_service=transit_walk,
            settings=settings,
            now=datetime(2026, 12, 20, 14, 50, tzinfo=TZ),
        )
        assert res_a["moved"] is True
        assert res_a["target_room_id"] == "home_living"
        assert res_a["transit"] is not None
        assert res_a["transit"]["source"] == "move_tag"
        assert res_a["transit"]["duration_ms"] <= 6_000

        # Verify 14:45..15:00 AND 15:00..15:30 updated, while 15:30..16:00 kept park_lake
        slot_1450 = await get_active_slot_for_time(db, "char_a", target_date, 14, 50)
        slot_1510 = await get_active_slot_for_time(db, "char_a", target_date, 15, 10)
        slot_1540 = await get_active_slot_for_time(db, "char_a", target_date, 15, 40)
        assert slot_1450 is not None and slot_1450["room_id"] == "home_living"
        assert json.loads(slot_1450["companion_with_json"]) == ["user"]
        assert slot_1510 is not None and slot_1510["room_id"] == "home_living"
        assert slot_1540 is not None and slot_1540["room_id"] == "park_lake"

        # Verify schedule_revisions written with exact reason
        rev_rows = await db.fetchall(
            "SELECT trigger_type, reason, hour, start_minute, duration_minutes FROM schedule_revisions WHERE character_id = 'char_a' ORDER BY id ASC"
        )
        assert len(rev_rows) == 2
        assert all(r["trigger_type"] == "user_interaction" for r in rev_rows)
        assert all(r["reason"] == "聊天中决定立刻动身前往目标房间" for r in rev_rows)

        # Verify peer char_b was detached from char_a at 14:45..15:00
        slot_b_1450 = await get_active_slot_for_time(db, "char_b", target_date, 14, 50)
        assert slot_b_1450 is not None
        assert "char_a" not in json.loads(slot_b_1450["companion_with_json"])

        await transit_walk.cancel_walk("char_a", broadcast=False)

        # Case B: next-hour locked_by_user=1 MUST NOT be overwritten during minute>=45 continuation
        await db.execute_write(
            "UPDATE character_states SET room_id = 'cafe_window' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE schedule_slots SET locked_by_user = 1, room_id = 'bookstore_terrace' "
            "WHERE character_id = 'char_a' AND local_date = ? AND hour = 15",
            (target_date,),
        )
        res_b = await apply_immediate_chat_move(
            db,
            "char_a",
            "客厅",  # exact Chinese room name resolution
            user_room_id="home_living",
            channel="phone",
            trigger_message_id=trigger_msg_id,
            ws_hub=ws_hub,
            transit_service=transit_walk,
            settings=settings,
            now=datetime(2026, 12, 20, 14, 50, tzinfo=TZ),
        )
        assert res_b["moved"] is True and res_b["target_room_id"] == "home_living"
        slot_1510_locked = await get_active_slot_for_time(db, "char_a", target_date, 15, 10)
        assert slot_1510_locked is not None and slot_1510_locked["room_id"] == "bookstore_terrace"
        await transit_walk.cancel_walk("char_a", broadcast=False)

        # Case C: asleep character MUST be blocked with INFO log
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom', sleep_state = 'asleep' WHERE character_id = 'char_a'"
        )
        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            caplog.clear()
            res_asleep = await apply_immediate_chat_move(
                db,
                "char_a",
                "user",
                user_room_id="home_living",
                channel="phone",
                trigger_message_id=trigger_msg_id,
                ws_hub=ws_hub,
                transit_service=transit_walk,
                settings=settings,
                now=datetime(2026, 12, 20, 14, 20, tzinfo=TZ),
            )
        assert res_asleep["moved"] is False
        assert res_asleep["skipped_reason"] == "character_asleep"
        assert any("character_asleep" in rec.message for rec in caplog.records)

        # Case D: same-room in-person joint invitation blocked; solo errand allowed & emits direct arrival
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        res_joint = await apply_immediate_chat_move(
            db,
            "char_a",
            "home_kitchen",
            user_room_id="home_living",
            channel="in_person",
            trigger_message_id=trigger_msg_id,
            user_text="我们一起去厨房做宵夜吧",
            reply_text="好呀！",
            ws_hub=ws_hub,
            transit_service=transit_direct,
            settings=settings,
            now=datetime(2026, 12, 20, 14, 20, tzinfo=TZ),
        )
        assert res_joint["moved"] is False
        assert res_joint["skipped_reason"] == "in_person_companion_no_unilateral_departure"

        direct_arrivals: list[RoomArrivalEvent] = []
        transit_direct.add_arrival_listener(lambda evt: direct_arrivals.append(evt))
        res_solo = await apply_immediate_chat_move(
            db,
            "char_a",
            "home_kitchen",
            user_room_id="home_living",
            channel="in_person",
            trigger_message_id=trigger_msg_id,
            user_text="好渴呀",
            reply_text="我先去厨房给你倒杯温水",
            ws_hub=ws_hub,
            transit_service=transit_direct,
            settings=settings,
            now=datetime(2026, 12, 20, 14, 20, tzinfo=TZ),
        )
        assert res_solo["moved"] is True
        assert res_solo["transit"] is None
        assert len(direct_arrivals) == 1
        assert direct_arrivals[0].character_id == "char_a"
        assert direct_arrivals[0].from_room_id == "home_living"
        assert direct_arrivals[0].to_room_id == "home_kitchen"
        assert direct_arrivals[0].source == "move_tag"
        assert direct_arrivals[0].walk_id is None
        assert direct_arrivals[0].early_arrival is False
    finally:
        await transit_walk.stop()
        await transit_direct.stop()
        await db.close()


# ---------------------------------------------------------------------------
# 4. Gate 1 Colloquial Summon Lexicon & Phone Cross-Room Precision
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gate1_colloquial_summons_and_phone_cross_room_precision(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    rooms = ("客厅", "厨房", "林晚的卧室")

    for user_phrase in (
        "快来",
        "快过来",
        "过来",
        "过来一下",
        "过来吧",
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
        "下来",
        "上来",
        "快下来",
        "快上来",
        "下来吧",
        "上来吧",
    ):
        assert needs_schedule_revision(user_phrase, rooms) is True, f"User summon must pass Gate 1: {user_phrase!r}"

    for reply_phrase in (
        "我来了",
        "来啦！",
        "这就去",
        "这就过来",
        "我下来了",
        "我上来了",
        "已经走过来了",
        "我在路上啦",
        "好，我过去了",
        "马上到",
        "这就到",
        "我现在去你那边",
        "好呀，来你那边",
    ):
        assert _match_reply_schedule_revision_trigger(reply_phrase, rooms) is not None, (
            f"Reply summon must pass Gate 1: {reply_phrase!r}"
        )
        assert needs_schedule_revision("嗯嗯", rooms, reply_content=reply_phrase) is True

    # Reverse false-positive guards
    assert _match_schedule_revision_trigger("坐下来聊会儿吧", rooms) is None
    assert _match_reply_schedule_revision_trigger("好呀，我记下来啦！", rooms) is None
    assert _match_reply_schedule_revision_trigger("早安，醒来啦！", rooms) is None
    assert _match_reply_schedule_revision_trigger("这事都过去了", rooms) is None
    assert _match_reply_schedule_revision_trigger("（坐下来在客厅看画册）", rooms) is None

    # Phone cross-room '下楼' / '上楼' passes Gate 1, whereas same-room in-person '下楼吧' stays blocked
    assert needs_schedule_revision("下楼", rooms, channel="phone", is_cross_room=True) is True
    assert needs_schedule_revision("上楼", rooms, channel="phone", is_cross_room=True) is True
    assert needs_schedule_revision("下楼吧，小星好像在弄吃的了", rooms) is False

    settings, db, ws_hub = await _setup_world(tmp_path, subdir="gate1_phone")
    try:
        target_date = "2026-12-20"
        await _seed_24h_schedule(db, "char_a", target_date)
        fixed_now = datetime(2026, 12, 20, 14, 10, tzinfo=TZ)

        # char_a is at cafe_window, user is at home_living -> cross-room phone "下楼" passes Gate 1!
        # [STUB: LLM]
        stub_ok = _StubLLM([{"should_revise": False, "revisions": []}])
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_ok, ws_hub=ws_hub)
        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            caplog.clear()
            res_phone = await svc.revise_from_interaction(
                "char_a",
                "下楼",
                reply_content="嗯",
                channel="phone",
                now=fixed_now,
            )
        assert res_phone["skipped_reason"] == "no_revision_needed"
        assert len(stub_ok.calls) == 1
        assert any("source=user_phone_cross_room" in rec.message and "phone_summon:下楼" in rec.message for rec in caplog.records)

        # Pure chitchat skips Gate 1 AND logs user_preview / reply_preview
        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            caplog.clear()
            res_skip = await svc.revise_from_interaction(
                "char_a",
                "今天天空好蓝啊",
                reply_content="是呀很舒服",
                channel="phone",
                now=fixed_now,
            )
        assert res_skip["skipped_reason"] == "no_schedule_intent"
        assert len(stub_ok.calls) == 1  # still 1, 0 new LLM calls
        assert any(
            "user_preview='今天天空好蓝啊'" in rec.message and "reply_preview='是呀很舒服'" in rec.message
            for rec in caplog.records
        )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. schedule_revisor: disable_thinking, utility_default fallback, Chinese room, boundary race
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schedule_revisor_disable_thinking_fallback_chinese_room_and_boundary_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="revisor_fixes")
    try:
        target_date = "2026-12-20"
        await _seed_24h_schedule(db, "char_a", target_date)
        fixed_now = datetime(2026, 12, 20, 14, 10, tzinfo=TZ)

        # 5a) disable_thinking=True + schedule_revisor fails -> auto-fallback once to utility_default + Chinese room mapping
        # [STUB: LLM]
        stub_fb = _StubLLM(
            [
                TimeoutError("schedule_revisor timed out"),
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "now",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "客厅",  # Chinese room name instead of room_id!
                            "activity": "下楼去客厅陪用户",
                            "companion_with": ["user"],
                            "reason": "手机招呼立刻过来",
                        }
                    ],
                },
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_fb, ws_hub=ws_hub)
        res_fb = await svc.revise_from_interaction(
            "char_a",
            "快来",
            reply_content="急什么嘛这就下来",
            channel="phone",
            now=fixed_now,
        )
        assert res_fb["revised"] is True
        assert [c["purpose"] for c in stub_fb.calls] == ["schedule_revisor", "utility_default"]
        assert all(c["disable_thinking"] is True for c in stub_fb.calls)
        assert "目标 room_id 必须填用户当前所在房间 ID" in stub_fb.calls[0]["system_prompt"]
        assert "急什么嘛这就下来" in stub_fb.calls[0]["system_prompt"]
        assert res_fb["applied"][0]["room_id"] == "home_living"
        st = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st is not None and st["room_id"] == "home_living"

        # 5b) Ambiguous duplicate Chinese room name in active world -> MUST refuse and log warning
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, floor_id, name, description, room_x, room_y, sort_order, enabled, created_at)
                VALUES
                  ('dup_lounge_1', 'home', '1f', '休息室', '测试休息室1', 20, 20, 90, 1, ?),
                  ('dup_lounge_2', 'cafe', '1f', '休息室', '测试休息室2', 20, 20, 91, 1, ?)
                """,
                (now_iso, now_iso),
            )
        # [STUB: LLM]
        stub_ambig = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "now",
                            "room_id": "休息室",
                            "activity": "去休息室",
                            "companion_with": [],
                        }
                    ],
                }
            ]
        )
        svc_ambig = ScheduleService(db=db, settings=settings, llm_client=stub_ambig, ws_hub=ws_hub)
        with caplog.at_level(logging.WARNING, logger="app.world.schedule_service"):
            caplog.clear()
            res_ambig = await svc_ambig.revise_from_interaction(
                "char_a",
                "快来休息室",
                channel="phone",
                now=fixed_now,
            )
        assert res_ambig["revised"] is False
        assert res_ambig["skipped"][0]["reason"] == "invalid_room"
        assert res_ambig["skipped"][0]["detail"] == "ambiguous_room_name"
        assert any("Ambiguous room name" in rec.message for rec in caplog.records)

        # 5c) Cross 15-minute boundary race: pre-LLM 14:14:56 -> commit 14:15:02
        await db.execute_write("UPDATE character_states SET room_id = 'cafe_window' WHERE character_id = 'char_a'")
        times_15m = [
            datetime(2026, 12, 20, 14, 14, 56, tzinfo=TZ),
            datetime(2026, 12, 20, 14, 15, 2, tzinfo=TZ),
        ]
        idx_15m = {"i": 0}

        def _clock_15m(_tz: Any, _now: datetime | None = None) -> datetime:
            if _now is not None:
                return _now
            val = times_15m[min(idx_15m["i"], len(times_15m) - 1)]
            idx_15m["i"] += 1
            return val

        monkeypatch.setattr(schedule_service_mod, "_resolve_local_dt", _clock_15m)
        # [STUB: LLM]
        stub_15m = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "now",
                            "start_minute": 0,
                            "duration_minutes": 15,
                            "room_id": "home_kitchen",
                            "activity": "去厨房热牛奶",
                            "companion_with": [],
                        }
                    ],
                }
            ]
        )
        svc_15m = ScheduleService(db=db, settings=settings, llm_client=stub_15m, ws_hub=ws_hub)
        res_15m = await svc_15m.revise_from_interaction(
            "char_a",
            "快来",
            reply_content="我来了",
            channel="phone",
            now=None,  # live runtime path exercising guard_dt re-sample
        )
        assert res_15m["revised"] is True
        assert res_15m["applied"][0]["hour"] == 14
        assert res_15m["applied"][0]["start_minute"] == 15
        assert res_15m["moved"] is not None
        assert res_15m["moved"]["to_room_id"] == "home_kitchen"
        st_15m = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_15m is not None and st_15m["room_id"] == "home_kitchen"

        # 5d) Cross hour boundary race: pre-LLM 14:59:55 -> commit 15:00:03
        await db.execute_write("UPDATE character_states SET room_id = 'cafe_window' WHERE character_id = 'char_a'")
        times_hr = [
            datetime(2026, 12, 20, 14, 59, 55, tzinfo=TZ),
            datetime(2026, 12, 20, 15, 0, 3, tzinfo=TZ),
        ]
        idx_hr = {"i": 0}

        def _clock_hr(_tz: Any, _now: datetime | None = None) -> datetime:
            if _now is not None:
                return _now
            val = times_hr[min(idx_hr["i"], len(times_hr) - 1)]
            idx_hr["i"] += 1
            return val

        monkeypatch.setattr(schedule_service_mod, "_resolve_local_dt", _clock_hr)
        # [STUB: LLM]
        stub_hr = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "now",
                            "start_minute": 45,
                            "duration_minutes": 15,
                            "room_id": "home_living",
                            "activity": "去客厅陪用户",
                            "companion_with": ["user"],
                        }
                    ],
                }
            ]
        )
        svc_hr = ScheduleService(db=db, settings=settings, llm_client=stub_hr, ws_hub=ws_hub)
        res_hr = await svc_hr.revise_from_interaction(
            "char_a",
            "快来客厅",
            reply_content="这就过来！",
            channel="phone",
            now=None,
        )
        assert res_hr["revised"] is True
        assert res_hr["applied"][0]["hour"] == 15
        assert res_hr["applied"][0]["start_minute"] == 0
        assert res_hr["applied"][0]["duration_minutes"] == 30
        assert res_hr["moved"] is not None
        assert res_hr["moved"]["to_room_id"] == "home_living"
        st_hr = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_hr is not None and st_hr["room_id"] == "home_living"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. MapService User Move Listener & follow_user_to_room_if_promised
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_map_service_user_move_listener_and_follow_user_if_promised(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="follow_user", walk_seconds_per_hop=5.0)
    transit_walk = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0)
    transit_direct = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.0)
    try:
        target_date = "2026-12-20"
        fixed_now = datetime(2026, 12, 20, 14, 40, tzinfo=TZ)
        fresh_iso = utc_now_iso()
        stale_iso = (datetime.now(timezone.utc) - timedelta(minutes=25)).strftime("%Y-%m-%dT%H:%M:%SZ")

        # User + all 3 characters start in home_char_a_bedroom
        await db.set_config("user_room_id", "home_char_a_bedroom")
        await db.execute_write(
            """
            UPDATE character_states SET room_id = 'home_char_a_bedroom', sleep_state = 'awake'
            WHERE character_id IN ('char_a', 'char_c')
            """
        )
        await db.execute_write(
            """
            UPDATE character_states SET room_id = 'home_char_a_bedroom', sleep_state = 'asleep'
            WHERE character_id = 'char_b'
            """
        )

        # char_a (awake): fresh promised slot at 15:00 (20 min ahead <= 30m) in home_living with user -> MUST FOLLOW
        # char_b (asleep): fresh promised slot at 15:00 -> MUST NOT FOLLOW
        # char_c (awake): stale promised slot updated 25m ago (> 15m) -> MUST NOT FOLLOW
        for cid in ("char_a", "char_b", "char_c"):
            await _seed_24h_schedule(
                db,
                cid,
                target_date,
                overrides={
                    14: ("home_char_a_bedroom", "在卧室聊天", "in_progress", 0, "daily_gen", ["user"]),
                    15: ("home_living", "和用户一起去客厅看电影", "modified", 0, "user_interaction", ["user"]),
                },
            )
        await db.execute_write(
            "UPDATE schedule_slots SET updated_at = ? WHERE character_id IN ('char_a', 'char_b') AND local_date = ? AND hour = 15",
            (fresh_iso, target_date),
        )
        await db.execute_write(
            "UPDATE schedule_slots SET updated_at = ? WHERE character_id = 'char_c' AND local_date = ? AND hour = 15",
            (stale_iso, target_date),
        )

        map_svc = MapService(db=db, settings=settings, ws_hub=ws_hub, transit_service=transit_walk)
        listener_calls: list[tuple[str | None, str]] = []
        followed_batches: list[list[dict[str, Any]]] = []

        async def _boom_listener(_old: str | None, _new: str) -> None:
            raise RuntimeError("user move listener exploded")

        async def _follow_listener(old_rid: str | None, new_rid: str) -> None:
            listener_calls.append((old_rid, new_rid))
            res = await follow_user_to_room_if_promised(
                db,
                old_rid,
                new_rid,
                ws_hub=ws_hub,
                transit_service=transit_walk,
                settings=settings,
                now=fixed_now,
            )
            followed_batches.append(res)

        map_svc.add_user_move_listener(_boom_listener)
        unreg_follow = map_svc.add_user_move_listener(_follow_listener)

        with caplog.at_level(logging.WARNING, logger="app.world.map_service"):
            caplog.clear()
            move_resp = await map_svc.move_user("home_living")

        assert move_resp["user_room_id"] == "home_living"
        assert any("user move listener exploded" in rec.message for rec in caplog.records)
        assert listener_calls == [("home_char_a_bedroom", "home_living")]
        assert len(followed_batches) == 1
        assert len(followed_batches[0]) == 1

        followed_a = followed_batches[0][0]
        assert followed_a["character_id"] == "char_a"
        assert followed_a["from_room_id"] == "home_char_a_bedroom"
        assert followed_a["to_room_id"] == "home_living"
        assert followed_a["transit"] is not None
        assert followed_a["transit"]["source"] == "follow_user"
        assert followed_a["transit"]["duration_ms"] <= 6_000

        # char_a's current 14:30..15:00 slot was advanced to home_living
        slot_a_1440 = await get_active_slot_for_time(db, "char_a", target_date, 14, 40)
        assert slot_a_1440 is not None and slot_a_1440["room_id"] == "home_living"

        # char_b (asleep) and char_c (stale) stayed put
        assert transit_walk.get_transit("char_b") is None
        assert transit_walk.get_transit("char_c") is None
        slot_b_1440 = await get_active_slot_for_time(db, "char_b", target_date, 14, 40)
        slot_c_1440 = await get_active_slot_for_time(db, "char_c", target_date, 14, 40)
        assert slot_b_1440 is not None and slot_b_1440["room_id"] == "home_char_a_bedroom"
        assert slot_c_1440 is not None and slot_c_1440["room_id"] == "home_char_a_bedroom"

        # Moving user to the SAME room must NOT re-trigger listeners
        await map_svc.move_user("home_living")
        assert len(listener_calls) == 1
        unreg_follow()

        # Direct-arrival path (walk disabled) also dispatches RoomArrivalEvent(source="follow_user")
        await transit_walk.cancel_walk("char_a", broadcast=False)
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE schedule_slots SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a' AND local_date = ? AND hour = 14",
            (target_date,),
        )
        direct_events: list[RoomArrivalEvent] = []
        transit_direct.add_arrival_listener(lambda e: direct_events.append(e))
        followed_direct = await follow_user_to_room_if_promised(
            db,
            "home_char_a_bedroom",
            "home_living",
            ws_hub=ws_hub,
            transit_service=transit_direct,
            settings=settings,
            now=fixed_now,
        )
        assert len(followed_direct) == 1
        assert followed_direct[0]["transit"] is None
        assert len(direct_events) == 1
        assert direct_events[0].character_id == "char_a"
        assert direct_events[0].to_room_id == "home_living"
        assert direct_events[0].source == "follow_user"
        assert direct_events[0].walk_id is None
    finally:
        await transit_walk.stop()
        await transit_direct.stop()
        await db.close()


# ---------------------------------------------------------------------------
# 7. Codex Cross-Review Regression Suite (P1-04/05, P2-01/02/03/04/07)
# ---------------------------------------------------------------------------


def test_p2_01_streaming_move_tag_unicode_ws_and_oversized_chunk_invariance(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """P2-01: Incremental and full parsing produce 100% identical results across chunk splits."""

    def _run_chunked(text: str, chunk_size: int) -> tuple[MoveParseResult, str]:
        sp = StreamingMoveTagSplitter()
        out: list[str] = []
        for idx in range(0, len(text), chunk_size):
            out.append(sp.feed(text[idx : idx + chunk_size]))
        res = sp.finalize()
        return res, "".join(out) + sp.trailing_visible

    unicode_cases = [
        ('OK<move\u3000room="user" />', "OK", "user", '<move\u3000room="user" />'),
        ('OK<move\xa0room="home_living" />走啦', "OK走啦", "home_living", '<move\xa0room="home_living" />'),
        ('这就去啦<move\u3000room="user"', "这就去啦", None, None),
    ]
    for sample, exp_display, exp_room, exp_raw in unicode_cases:
        full_res = parse_move_tags(sample)
        assert full_res.display_text == exp_display
        if exp_room is None:
            assert full_res.move is None
        else:
            assert full_res.move == MoveTagIntent(target_room=exp_room, raw_tag=exp_raw or "")

        # Verify 1-char, 2-char, 3-char, and every single split point match parse_move_tags 100%
        for step in (1, 2, 3):
            chunk_res, streamed = _run_chunked(sample, step)
            assert chunk_res == full_res
            assert "<move" not in streamed.lower()
            assert "</move" not in streamed.lower()
        for split_at in range(1, len(sample)):
            sp = StreamingMoveTagSplitter()
            s_out = sp.feed(sample[:split_at]) + sp.feed(sample[split_at:])
            res_2 = sp.finalize()
            assert res_2 == full_res
            assert "<move" not in (s_out + sp.trailing_visible).lower()

    # Oversized malformed <move ...> / </move ...> tags MUST enter bounded discard state consistently
    oversized_cases = [
        ("A<move" + " " * 200 + 'room="user" />B', "AB", None),
        ("A<move" + "\u3000" * 170 + 'room="user" />B', "AB", None),
        ("前文<move" + " " * 165 + "\n后续正文", "前文\n后续正文", None),
        ("前文<move" + " " * 165 + "未闭合到达EOF", "前文", None),
        ('前文<move room="home_living">   </move' + " " * 30 + ">后文", "前文   后文", "home_living"),
    ]
    with caplog.at_level(logging.WARNING, logger="app.chat.move_tag"):
        for sample, exp_display, exp_room in oversized_cases:
            caplog.clear()
            full_res = parse_move_tags(sample)
            assert full_res.display_text == exp_display
            assert (full_res.move.target_room if full_res.move else None) == exp_room
            assert any("Discarding oversized malformed" in rec.message for rec in caplog.records)

            for step in (1, 2, 7, 31):
                chunk_res, streamed = _run_chunked(sample, step)
                assert chunk_res == full_res, f"Chunk size {step} diverged for oversized case {sample[:30]!r}"
                assert "<move" not in streamed.lower()
                assert "</move" not in streamed.lower()

    # Chained with StreamingVoiceTagSplitter: unicode whitespace & oversized tag exiting on '<' before <voice>
    voice_chain_cases = [
        ('<voice sec="5">这就来<move\u3000room="user" /></voice> 等我哦', "这就来", "等我哦", "user"),
        ('前文<move' + " " * 165 + '<voice sec="4">你好呀</voice>尾句', "你好呀", "前文尾句", None),
    ]
    for sample, exp_voice, exp_disp, exp_room in voice_chain_cases:
        def _chain(text: str, step: int) -> tuple[MoveParseResult, Any]:
            msp = StreamingMoveTagSplitter()
            vsp = StreamingVoiceTagSplitter()
            for idx in range(0, len(text), step):
                vsp.feed(msp.feed(text[idx : idx + step]))
            m_res = msp.finalize()
            if msp.trailing_visible:
                vsp.feed(msp.trailing_visible)
            v_res = vsp.finish()
            return m_res, v_res

        m_full, v_full = _chain(sample, len(sample))
        m_1ch, v_1ch = _chain(sample, 1)
        assert m_1ch == m_full
        assert v_1ch == v_full
        assert (m_full.move.target_room if m_full.move else None) == exp_room
        assert v_full.voice is not None and v_full.voice.text == exp_voice
        assert "<move" not in v_full.voice.text.lower()
        assert v_full.display_text == exp_disp


@pytest.mark.asyncio
async def test_p1_05_and_p1_04_immediate_move_preserves_future_locked_subslot_and_auth_guard(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """P1-04 & P1-05: Missing trigger_message_id is rejected by default; future same-hour locked sub-slot survives."""
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="p1_05_lock_guard", walk_seconds_per_hop=5.0)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0)
    try:
        target_date = "2026-12-20"
        await _seed_24h_schedule(db, "char_a", target_date)
        await _seed_24h_schedule(db, "char_b", target_date)
        await _seed_24h_schedule(db, "char_c", target_date)

        # Replace hour 14 with mixed sub-slots:
        #   char_a: 14:00-14:30 unlocked cafe_window with char_b | 14:30-15:00 LOCKED bookstore_terrace with user & char_c
        #   char_b: 14:00-14:30 unlocked cafe_window with char_a | 14:30-15:00 cafe_window solo
        #   char_c: 14:00-14:30 home_char_b_bedroom              | 14:30-15:00 LOCKED bookstore_terrace with user & char_a
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                "DELETE FROM schedule_slots WHERE character_id IN ('char_a', 'char_b', 'char_c') AND local_date = ? AND hour = 14",
                (target_date,),
            )
            await conn.executemany(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, 14, ?, ?, ?, ?, '', ?, ?, NULL, ?, ?, ?)
                """,
                [
                    ("char_a", target_date, 0, 30, "cafe_window", "和苏禾喝咖啡", '["char_b"]', "in_progress", "daily_gen", 0, now_iso),
                    ("char_a", target_date, 30, 30, "bookstore_terrace", "约好和用户一起逛书店", '["user", "char_c"]', "planned", "manual", 1, now_iso),
                    ("char_b", target_date, 0, 30, "cafe_window", "和林晚画草图", '["char_a"]', "in_progress", "daily_gen", 0, now_iso),
                    ("char_b", target_date, 30, 30, "cafe_window", "独自画草图", "[]", "planned", "daily_gen", 0, now_iso),
                    ("char_c", target_date, 0, 30, "home_char_b_bedroom", "在卧室听歌", "[]", "in_progress", "daily_gen", 0, now_iso),
                    ("char_c", target_date, 30, 30, "bookstore_terrace", "和林晚一起等用户逛书店", '["user", "char_a"]', "planned", "manual", 1, now_iso),
                ],
            )
            cur_msg = await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, room_key, channel, sender_type, sender_id, content,
                  visible_char_ids_json, is_proactive, created_at
                )
                VALUES (1, 'phone:dm:char_a', 'phone', 'user', 'user', '现在先来客厅一下', '["char_a"]', 0, ?)
                """,
                (now_iso,),
            )
            trig_id = int(cur_msg.lastrowid)

        # 1) P1-04 guard: missing trigger_message_id without allow_untriggered=True MUST be rejected
        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            caplog.clear()
            res_unauth = await apply_immediate_chat_move(
                db,
                "char_a",
                "user",
                user_room_id="home_living",
                channel="phone",
                trigger_message_id=None,
                ws_hub=ws_hub,
                transit_service=transit,
                settings=settings,
                now=datetime(2026, 12, 20, 14, 5, tzinfo=TZ),
            )
        assert res_unauth["moved"] is False
        assert res_unauth["skipped_reason"] == "missing_trigger_message"
        assert transit.get_transit("char_a") is None
        assert any("missing_trigger_message" in rec.message for rec in caplog.records)
        slot_1405_before = await get_active_slot_for_time(db, "char_a", target_date, 14, 5)
        assert slot_1405_before is not None and slot_1405_before["room_id"] == "cafe_window"

        # 2) P1-05: Authorized summon at 14:05 clips rewrite to 14:00-14:30 and preserves 14:30-15:00 locked slot + peer
        res_ok = await apply_immediate_chat_move(
            db,
            "char_a",
            "user",
            user_room_id="home_living",
            channel="phone",
            trigger_message_id=trig_id,
            user_text="现在先来客厅一下",
            reply_text="好呀，我这就过来",
            ws_hub=ws_hub,
            transit_service=transit,
            settings=settings,
            now=datetime(2026, 12, 20, 14, 5, tzinfo=TZ),
        )
        assert res_ok["moved"] is True
        assert res_ok["target_room_id"] == "home_living"
        assert len(res_ok["applied"]) == 1
        assert res_ok["applied"][0]["start_minute"] == 0
        assert res_ok["applied"][0]["duration_minutes"] == 30

        slot_a_1405 = await get_active_slot_for_time(db, "char_a", target_date, 14, 5)
        slot_a_1435 = await get_active_slot_for_time(db, "char_a", target_date, 14, 35)
        assert slot_a_1405 is not None and slot_a_1405["room_id"] == "home_living"
        assert int(slot_a_1405["duration_minutes"]) == 30
        assert slot_a_1435 is not None
        assert slot_a_1435["room_id"] == "bookstore_terrace"
        assert int(slot_a_1435["locked_by_user"]) == 1
        assert slot_a_1435["activity"] == "约好和用户一起逛书店"
        assert json.loads(slot_a_1435["companion_with_json"]) == ["user", "char_c"]

        # char_b at 14:00-14:30 was detached, while char_c at 14:30-15:00 kept char_a intact!
        slot_b_1405 = await get_active_slot_for_time(db, "char_b", target_date, 14, 5)
        slot_c_1435 = await get_active_slot_for_time(db, "char_c", target_date, 14, 35)
        assert slot_b_1405 is not None and "char_a" not in json.loads(slot_b_1405["companion_with_json"])
        assert slot_c_1435 is not None and "char_a" in json.loads(slot_c_1435["companion_with_json"])

        await transit.cancel_walk("char_a", broadcast=False)

        # 3) Explicit allow_untriggered=True permits internal calls while still protecting 14:30-15:00
        res_allow = await apply_immediate_chat_move(
            db,
            "char_a",
            "home_kitchen",
            user_room_id="home_living",
            channel="phone",
            trigger_message_id=None,
            allow_untriggered=True,
            ws_hub=ws_hub,
            transit_service=transit,
            settings=settings,
            now=datetime(2026, 12, 20, 14, 20, tzinfo=TZ),
        )
        assert res_allow["moved"] is True
        assert res_allow["applied"][0]["start_minute"] == 15
        assert res_allow["applied"][0]["duration_minutes"] == 15
        slot_a_1435_after = await get_active_slot_for_time(db, "char_a", target_date, 14, 35)
        assert slot_a_1435_after is not None and slot_a_1435_after["room_id"] == "bookstore_terrace"
        assert int(slot_a_1435_after["locked_by_user"]) == 1
    finally:
        await transit.stop()
        await db.close()


def test_p2_02_shared_future_schedule_time_cue_classifier() -> None:
    """P2-02: Shared future-time classifier recognizes future cues without false positives on immediate summons."""
    # Positive future appointment cues
    assert has_future_schedule_time_cue("现在过来，15分钟后一起去书店") is True
    for phrase in (
        "10分钟后去公园",
        "半小时后去咖啡馆",
        "两小时后一起吃晚饭",
        "过会儿一起看电影",
        "稍后去书店",
        "待会一起去买菜",
        "等下一起去客厅",
        "晚上去散步吧",
        "明天去书店",
        "下午一起喝咖啡",
        "3点在咖啡馆见",
        "三点半一起出发",
        "今天14:30书店见",
        "14：30一起去公园",
    ):
        assert has_future_schedule_time_cue(phrase) is True, f"Expected future cue for {phrase!r}"

    # Reply-side future cue detection
    assert has_future_schedule_time_cue("快来客厅", "这就来，晚上8点再一起去咖啡馆！") is True

    # Negative immediate-only summons MUST return False
    assert has_future_schedule_time_cue("现在过来") is False
    for immediate_phrase in (
        "快来",
        "马上来",
        "立刻过来",
        "现在就过来客厅",
        "快点下来找我",
        "快一点过来",
    ):
        assert has_future_schedule_time_cue(immediate_phrase) is False, f"Unexpected future cue for {immediate_phrase!r}"

    assert has_future_schedule_time_cue("快来客厅", "好呀，我这就下楼来客厅陪你待一会儿") is False
    assert has_future_schedule_time_cue("", "") is False


@pytest.mark.asyncio
async def test_p2_03_revisor_commit_time_past_guard_and_raised_refusal_no_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """P2-03: Commit-time guard blocks expired explicit scheduled slots; raised moderation refusal skips fallback."""
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="p2_03_revisor")
    try:
        target_date = "2026-12-20"
        await _seed_24h_schedule(db, "char_a", target_date)

        # 1) Cross-hour boundary (14:59:55 -> 15:00:03): explicit scheduled 14:45-15:00 MUST be blocked
        times_hr = [
            datetime(2026, 12, 20, 14, 59, 55, tzinfo=TZ),
            datetime(2026, 12, 20, 15, 0, 3, tzinfo=TZ),
        ]
        idx_hr = {"i": 0}

        def _clock_hr(_tz: Any, _now: datetime | None = None) -> datetime:
            if _now is not None:
                return _now
            val = times_hr[min(idx_hr["i"], len(times_hr) - 1)]
            idx_hr["i"] += 1
            return val

        monkeypatch.setattr(schedule_service_mod, "_resolve_local_dt", _clock_hr)
        # [STUB: LLM]
        stub_sched_past = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "scheduled",
                            "start_minute": 45,
                            "duration_minutes": 15,
                            "room_id": "home_living",
                            "activity": "14:45去客厅",
                            "companion_with": ["user"],
                        }
                    ],
                }
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_sched_past, ws_hub=ws_hub)
        res_past = await svc.revise_from_interaction(
            "char_a",
            "14:45去客厅见",
            reply_content="好呀",
            channel="phone",
            now=None,
        )
        assert res_past["revised"] is False
        assert len(res_past["applied"]) == 0
        assert len(res_past["skipped"]) == 1
        assert res_past["skipped"][0]["reason"] == "past_slot"
        slot_1445 = await get_active_slot_for_time(db, "char_a", target_date, 14, 45)
        assert slot_1445 is not None and slot_1445["room_id"] == "cafe_window"

        # 2) Same-hour cross-15m boundary (14:14:55 -> 14:15:03):
        #    scheduled 14:00-14:15 blocked as past_slot; scheduled 14:00-14:30 clipped to 14:15-14:30
        times_q = [
            datetime(2026, 12, 20, 14, 14, 55, tzinfo=TZ),
            datetime(2026, 12, 20, 14, 15, 3, tzinfo=TZ),
        ]
        idx_q = {"i": 0}

        def _clock_q(_tz: Any, _now: datetime | None = None) -> datetime:
            if _now is not None:
                return _now
            val = times_q[min(idx_q["i"], len(times_q) - 1)]
            idx_q["i"] += 1
            return val

        monkeypatch.setattr(schedule_service_mod, "_resolve_local_dt", _clock_q)
        # [STUB: LLM]
        stub_q = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 15,
                            "room_id": "home_kitchen",
                            "activity": "已结束的14:00安排",
                            "companion_with": [],
                        },
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 30,
                            "room_id": "home_living",
                            "activity": "14:00-14:30跨刻度安排",
                            "companion_with": ["user"],
                        },
                    ],
                }
            ]
        )
        svc_q = ScheduleService(db=db, settings=settings, llm_client=stub_q, ws_hub=ws_hub)
        res_q = await svc_q.revise_from_interaction(
            "char_a",
            "待会儿去客厅",
            reply_content="好的",
            channel="phone",
            now=None,
        )
        assert res_q["revised"] is True
        assert any(s["reason"] == "past_slot" and s["start_minute"] == 0 for s in res_q["skipped"])
        assert len(res_q["applied"]) == 1
        assert res_q["applied"][0]["start_minute"] == 15
        assert res_q["applied"][0]["duration_minutes"] == 15

        # 3) Raised moderation refusal exception (both plain RuntimeError and structured AppError) MUST NOT invoke utility_default
        fixed_now = datetime(2026, 12, 20, 14, 10, tzinfo=TZ)
        for refusal_exc in (
            RuntimeError("内容审核未通过，该请求违反安全政策"),
            AppError("ERR_UPSTREAM_HTTP", "Request rejected by content_filter", status_code=400),
        ):
            # [STUB: LLM]
            stub_refusal = _StubLLM([refusal_exc, {"should_revise": True, "revisions": []}])
            svc_ref = ScheduleService(db=db, settings=settings, llm_client=stub_refusal, ws_hub=ws_hub)
            with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
                caplog.clear()
                res_ref = await svc_ref.revise_from_interaction(
                    "char_a",
                    "下午3点去书店吧",
                    reply_content="好呀",
                    channel="phone",
                    now=fixed_now,
                )
            assert res_ref["revised"] is False
            assert res_ref["skipped_reason"] == "llm_error"
            assert [c["purpose"] for c in stub_refusal.calls] == ["schedule_revisor"]
            assert any("skipping utility_default fallback due to non-retryable moderation refusal" in rec.message for rec in caplog.records)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p2_04_same_destination_slow_walk_accelerates_smoothly_without_duplicate_arrival(
    tmp_path: Path,
) -> None:
    """P2-04: Slow walk promoted smoothly on fast summon (and follow_user) with strictly 1 RoomArrivalEvent."""
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="p2_04_accel", walk_seconds_per_hop=5.0)
    transit_prod = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0, max_hops=5)
    transit_real = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.5, max_hops=5)
    try:
        # Part A: Production 5s/hop slow walk (4 hops = 20s) promoted by move_tag -> remaining <= 6s, same walk_id
        ws_hub.clear()
        slow_w = await transit_prod.start_walk(
            "char_a", "cafe_window", "home_char_a_bedroom", target_activity="慢悠悠回房", source="schedule"
        )
        assert slow_w is not None and slow_w["duration_ms"] == 20_000 and slow_w["source"] == "schedule"
        await asyncio.sleep(0.05)

        fast_w = await transit_prod.start_walk(
            "char_a", "cafe_window", "home_char_a_bedroom", target_activity="快步过来陪用户", source="move_tag"
        )
        assert fast_w is not None
        assert fast_w["walk_id"] == slow_w["walk_id"]
        assert fast_w["source"] == "move_tag"
        assert fast_w["duration_ms"] == 6_000
        assert fast_w["remaining_ms"] <= 6_000
        assert fast_w["remaining_ms"] < slow_w["remaining_ms"]
        walking_evts = ws_hub.by_type("character.walking")
        assert len(walking_evts) == 2
        assert walking_evts[1]["source"] == "move_tag"
        assert walking_evts[1]["remaining_ms"] <= 6_000
        await transit_prod.cancel_walk("char_a", broadcast=False)

        # Part B: Real timed completion after acceleration -> merged callbacks & strictly 1 RoomArrivalEvent
        arrivals: list[RoomArrivalEvent] = []
        cb_calls: list[str] = []
        transit_real.add_arrival_listener(lambda evt: arrivals.append(evt))

        t0 = time.monotonic()
        w1 = await transit_real.start_walk(
            "char_a",
            "cafe_window",
            "home_living",
            target_activity="按日程回客厅",
            source="schedule",
            on_arrived=lambda _evt: cb_calls.append("old_cb"),
        )
        assert w1 is not None and w1["duration_ms"] >= 1_500  # 3 hops * 0.5s = 1500ms
        await asyncio.sleep(0.04)

        w2 = await transit_real.start_walk(
            "char_a",
            "cafe_window",
            "home_living",
            target_activity="被召唤快步到客厅",
            source="move_tag",
            on_arrived=lambda _evt: cb_calls.append("new_cb"),
            seconds_per_hop_override=0.04,
            max_duration_sec=0.10,
        )
        assert w2 is not None
        assert w2["walk_id"] == w1["walk_id"]
        assert w2["source"] == "move_tag"
        assert w2["remaining_ms"] <= 100

        await _wait_until(lambda: len(arrivals) == 1, timeout=1.0)
        elapsed_real = time.monotonic() - t0
        assert elapsed_real < 0.7  # Completed far faster than original 1.5s slow walk!
        # Wait slightly longer to prove old cancelled timer never fires a duplicate event
        await asyncio.sleep(0.15)
        assert len(arrivals) == 1
        assert arrivals[0].character_id == "char_a"
        assert arrivals[0].to_room_id == "home_living"
        assert arrivals[0].source == "move_tag"
        assert cb_calls == ["old_cb", "new_cb"]
        st = await db.fetchone("SELECT room_id, activity_text FROM character_states WHERE character_id = 'char_a'")
        assert st is not None and st["room_id"] == "home_living" and st["activity_text"] == "被召唤快步到客厅"

        # Part C: follow_user_to_room_if_promised MUST promote an existing slow walk to target instead of skipping
        target_date = "2026-12-20"
        fixed_now = datetime(2026, 12, 20, 14, 40, tzinfo=TZ)
        fresh_iso = utc_now_iso()
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={
                14: ("home_char_a_bedroom", "在卧室聊天", "in_progress", 0, "daily_gen", ["user"]),
                15: ("home_living", "和用户一起去客厅看电影", "modified", 0, "user_interaction", ["user"]),
            },
        )
        await db.execute_write(
            "UPDATE schedule_slots SET updated_at = ? WHERE character_id = 'char_a' AND local_date = ? AND hour = 15",
            (fresh_iso, target_date),
        )
        slow_follow = await transit_prod.start_walk(
            "char_a", "home_char_a_bedroom", "home_living", source="schedule"
        )
        assert slow_follow is not None and slow_follow["duration_ms"] == 10_000
        followed = await follow_user_to_room_if_promised(
            db,
            "home_char_a_bedroom",
            "home_living",
            ws_hub=ws_hub,
            transit_service=transit_prod,
            settings=settings,
            now=fixed_now,
        )
        assert len(followed) == 1
        assert followed[0]["transit"] is not None
        assert followed[0]["transit"]["source"] == "follow_user"
        assert followed[0]["transit"]["remaining_ms"] <= 4_000
        assert followed[0]["transit"]["walk_id"] == slow_follow["walk_id"]
    finally:
        await transit_prod.stop()
        await transit_real.stop()
        await db.close()


@pytest.mark.asyncio
async def test_p2_07_arrival_timestamp_sampled_at_commit_before_broadcast_and_slow_callbacks(
    tmp_path: Path,
) -> None:
    """P2-07: RoomArrivalEvent.arrived_at is captured at DB commit before slow broadcasts & on_arrived callbacks."""
    settings, db, _ws = await _setup_world(tmp_path, subdir="p2_07_ts", walk_seconds_per_hop=0.04)

    class _SlowWSHub:
        def __init__(self) -> None:
            self.moved_broadcast_start: float | None = None
            self.moved_broadcast_end: float | None = None

        async def broadcast(self, event_type: str, _payload: dict[str, Any]) -> None:
            if event_type == "character.moved":
                self.moved_broadcast_start = time.time()
                await asyncio.sleep(0.05)
                self.moved_broadcast_end = time.time()

    slow_ws = _SlowWSHub()
    transit_walk = CharacterTransitService(db=db, ws_hub=slow_ws, seconds_per_hop=0.04)
    transit_direct = CharacterTransitService(db=db, ws_hub=slow_ws, seconds_per_hop=0.0)
    try:
        # 1) Walk arrival path (_commit_arrival)
        walk_arrivals: list[RoomArrivalEvent] = []
        cb_times: dict[str, float] = {}

        async def _slow_on_arrived(_evt: dict[str, Any]) -> None:
            cb_times["start"] = time.time()
            await asyncio.sleep(0.06)
            cb_times["end"] = time.time()

        transit_walk.add_arrival_listener(lambda evt: walk_arrivals.append(evt))
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
            )
        w = await transit_walk.start_walk(
            "char_a",
            "home_living",
            "home_kitchen",
            source="move_tag",
            on_arrived=_slow_on_arrived,
        )
        assert w is not None
        await _wait_until(lambda: len(walk_arrivals) == 1, timeout=2.0)

        assert slow_ws.moved_broadcast_start is not None
        assert "start" in cb_times and "end" in cb_times
        assert walk_arrivals[0].arrived_at <= slow_ws.moved_broadcast_start
        assert walk_arrivals[0].arrived_at < cb_times["start"] < cb_times["end"]

        # 2) Direct arrival path (_dispatch_sync_move_or_walk)
        slow_ws_direct = _SlowWSHub()
        direct_arrivals: list[RoomArrivalEvent] = []
        direct_cb_times: dict[str, float] = {}

        async def _slow_direct_cb(_evt: dict[str, Any]) -> None:
            direct_cb_times["start"] = time.time()
            await asyncio.sleep(0.05)
            direct_cb_times["end"] = time.time()

        transit_direct.add_arrival_listener(lambda evt: direct_arrivals.append(evt))
        svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=slow_ws_direct, transit_service=transit_direct)
        await svc._dispatch_sync_move_or_walk(
            "char_a",
            {
                "room_changed": True,
                "deferred_walk": False,
                "old_room_id": "home_kitchen",
                "new_room_id": "home_living",
                "new_activity_text": "回到客厅",
                "new_sleep_state": "awake",
                "activity_basis": "planned",
            },
            source="move_tag",
            on_arrived=_slow_direct_cb,
        )
        assert len(direct_arrivals) == 1
        assert slow_ws_direct.moved_broadcast_start is not None
        assert direct_arrivals[0].arrived_at <= slow_ws_direct.moved_broadcast_start
        assert direct_arrivals[0].arrived_at < direct_cb_times["start"] < direct_cb_times["end"]
    finally:
        await transit_walk.stop()
        await transit_direct.stop()
        await db.close()
