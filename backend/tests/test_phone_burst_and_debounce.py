"""Comprehensive unit & integration tests for:
- `burst_tag.py` (`split_burst_bubbles`, `StreamingBurstSplitter`, `compute_burst_delay_seconds`)
- Upgraded phone multi-message debounce (ordinary text merging, 0ms closing bypass, anti-starvation cap)
- Phone 1~3 short-bubble burst delivery (independent persistence, metadata, interrupt safety,
  single post-turn hooks, single <voice> synthesis, fallback reset, in_person/casual-off guards)
- Whole-group recall on `start_regenerate` for burst bubbles
- Anti-repetition & anti-polite-question hints for followup relays and serial multi-speaker turns

All SQLite, TimelineService, PromptComposer, BurstSplitter, and TurnOrchestrator logic runs for real.
Only external LLM and TTS synthesis gateways use explicit `[STUB]` doubles.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from app.chat import turn_orchestrator as turn_orchestrator_mod
from app.chat.air_coordinator import AirDecision
from app.chat.burst_tag import (
    BURST_SEPARATOR,
    MAX_BURST_BUBBLES,
    StreamingBurstSplitter,
    compute_burst_delay_seconds,
    split_burst_bubbles,
)
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import (
    _FOLLOWUP_STYLE_HINTS,
    _SERIAL_NEXT_SPEAKER_DEDUP_HINT,
    TurnOrchestrator,
    is_suspense_opener,
)
from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.prompt.composer import PromptComposer

TEST_PASSWORD = "BurstDebounceTest!2026"


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]


class _StubStreamingLLM:
    """[STUB: LLM] Deterministic streaming LLM double supporting scripted chunk/event sequences."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.reply_queue: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
        **extra: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        call_record = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": list(messages),
            "manifest": manifest,
            "character_id": character_id,
        }
        self.calls.append(call_record)
        spec: dict[str, Any] = {"content": "好的呀"}
        if self.reply_queue:
            matched_idx = next(
                (
                    i
                    for i, item in enumerate(self.reply_queue)
                    if item.get("for_character_id") == character_id
                ),
                None,
            )
            if matched_idx is not None:
                spec = self.reply_queue.pop(matched_idx)
            else:
                fallback_idx = next(
                    (i for i, item in enumerate(self.reply_queue) if not item.get("for_character_id")),
                    0,
                )
                spec = self.reply_queue.pop(fallback_idx)

        async def _gen() -> AsyncIterator[dict[str, Any]]:
            trace_id = str(spec.get("trace_id") or f"stub_tr_{len(self.calls)}")
            if "events_fn" in spec and callable(spec["events_fn"]):
                async for evt in spec["events_fn"]():
                    yield dict(evt)
                return
            if "events" in spec:
                for evt in spec["events"]:
                    yield dict(evt)
                return

            thought = spec.get("thought")
            if thought:
                yield {"type": "thought_delta", "delta": str(thought), "trace_id": trace_id}

            chunks = spec.get("chunks")
            if chunks is None:
                chunks = [str(spec.get("content", ""))]
            chunk_delay = float(spec.get("chunk_delay", 0.0))
            for ch in chunks:
                if chunk_delay > 0:
                    await asyncio.sleep(chunk_delay)
                yield {"type": "content_delta", "delta": str(ch), "trace_id": trace_id}

            done_evt: dict[str, Any] = {"type": "done", "trace_id": trace_id}
            if "done_content_override" in spec:
                done_evt["content"] = spec["done_content_override"]
            yield done_evt

        return _gen()


class _RecordingStateService:
    def __init__(self) -> None:
        self.settle_calls: list[tuple[str, str]] = []

    async def settle_interaction(self, character_id: str, user_text: str, **kwargs: Any) -> dict[str, Any]:
        self.settle_calls.append((character_id, user_text))
        return {"ok": True}


class _RecordingScheduleService:
    def __init__(self) -> None:
        self.move_calls: list[dict[str, Any]] = []
        self.revise_calls: list[dict[str, Any]] = []

    async def apply_immediate_chat_move(self, **kwargs: Any) -> dict[str, Any]:
        self.move_calls.append(dict(kwargs))
        return {
            "moved": True,
            "target_room_id": kwargs.get("raw_target_room"),
            "from_room_id": "cafe_window",
            "transit": None,
        }

    async def revise_from_interaction(self, character_id: str, user_text: str, **kwargs: Any) -> dict[str, Any]:
        self.revise_calls.append({"character_id": character_id, "user_text": user_text, **kwargs})
        return {"revised": False, "skipped_reason": "test_stub"}


class _RecordingTTSService:
    """[STUB: TTS] Deterministic TTS service double counting exact synthesize invocations."""

    def __init__(self) -> None:
        self.synth_calls: list[dict[str, Any]] = []

    async def get_public_config(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "has_api_key": True,
            "llm_voice_enabled": True,
            "llm_voice_cooldown_turns": 0,
            "llm_voice_max_seconds": 60,
            "llm_voice_max_chars": 360,
            "allow_default_voice_fallback": True,
        }

    async def synthesize(
        self,
        *,
        message_id: int,
        character_id: str,
        text: str,
        target_duration_sec: float | None = None,
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        self.synth_calls.append(
            {
                "message_id": int(message_id),
                "character_id": character_id,
                "text": text,
                "target_duration_sec": target_duration_sec,
                "max_chars": max_chars,
            }
        )
        return {
            "asset_id": f"aud_{len(self.synth_calls)}",
            "audio_url": f"/api/audio/aud_{len(self.synth_calls)}",
            "duration_ms": 2100,
        }


class _FixedAirCoordinator:
    """Minimal deterministic air coordinator for serial multi-speaker prompt verification."""

    def __init__(self, targets: list[str]) -> None:
        self._targets = list(targets)

    def reset_bot_chain(self, room_key: str) -> None:
        pass

    async def decide_speakers(self, **kwargs: Any) -> AirDecision:
        return AirDecision(
            targets=list(self._targets),
            reason="test_fixed",
            level="rule",
            followup=False,
        )

    async def build_shared_blackboard(self, room_key: str, present_characters: list[str]) -> Any:
        return None

    async def evaluate_followup_speaker(self, **kwargs: Any) -> str | None:
        return None


async def _drain_post_turn_tasks(orch: TurnOrchestrator, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while orch._post_turn_tasks:
        pending = list(orch._post_turn_tasks)
        remaining = max(0.05, deadline - time.monotonic())
        await asyncio.wait(pending, timeout=remaining)
        if time.monotonic() >= deadline and orch._post_turn_tasks:
            raise AssertionError("Timed out waiting for post-turn tasks to finish")


async def _collect(gen: AsyncIterator[dict[str, Any]]) -> list[dict[str, Any]]:
    return [evt async for evt in gen]


async def _setup_env(
    tmp_path: Path,
    *,
    burst_delay_fn: Any = None,
    state_service: Any = None,
    schedule_service: Any = None,
    tts_service: Any = None,
    air_coordinator: Any = None,
) -> tuple[Database, TimelineService, PromptComposer, _StubStreamingLLM, _RecordingWSHub, TurnOrchestrator]:
    settings = Settings(
        data_dir=tmp_path / "burst_data",
        admin_password=TEST_PASSWORD,
        walk_seconds_per_hop=0.0,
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
              id, name, short_bio, persona_text, tts_voice_id,
              sort_order, enabled, created_at, updated_at
            )
            VALUES
              ('char_a', '林晚', '室友甲', '你是林晚，说话自然直率。', 'voice_a', 0, 1, ?, ?),
              ('char_b', '苏禾', '室友乙', '你是苏禾，活泼嘴快。', 'voice_b', 1, 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              sleep_state, input_epoch, mood_updated_at, updated_at
            )
            VALUES
              ('char_a', 'cafe_window', '喝冰美式', 'planned', 'awake', 1, ?, ?),
              ('char_b', 'home_living', '窝沙发刷手机', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso),
        )
    await db.set_config("user_room_id", "home_living")
    await db.set_config("phone_casual_mode", True)

    timeline = TimelineService(db, settings)
    composer = PromptComposer(db, settings, timeline)
    llm = _StubStreamingLLM()
    ws_hub = _RecordingWSHub()
    orch = TurnOrchestrator(
        db=db,
        settings=settings,
        llm_client=llm,
        prompt_composer=composer,
        timeline_service=timeline,
        state_service=state_service,
        schedule_service=schedule_service,
        air_coordinator=air_coordinator,
        ws_hub=ws_hub,
        tts_service=tts_service,
        burst_delay_fn=burst_delay_fn if burst_delay_fn is not None else (lambda _: 0.0),
    )
    return db, timeline, composer, llm, ws_hub, orch


# ---------------------------------------------------------------------------
# 1. Pure unit tests for burst_tag.py
# ---------------------------------------------------------------------------
def test_split_burst_bubbles_basic_and_capping() -> None:
    assert BURST_SEPARATOR == "|||"
    assert MAX_BURST_BUBBLES == 3

    assert split_burst_bubbles("") == []
    assert split_burst_bubbles("   \n\t  ") == []
    assert split_burst_bubbles("|||  |||  ") == []
    assert split_burst_bubbles("我刚回屋") == ["我刚回屋"]
    assert split_burst_bubbles("  我刚回屋  |||  膜到了  ") == ["我刚回屋", "膜到了"]
    assert split_burst_bubbles("第一句\n|||\n第二句 ||| 第三句") == ["第一句", "第二句", "第三句"]
    # Empty segments ignored
    assert split_burst_bubbles("|||第一句|||   |||第二句|||") == ["第一句", "第二句"]
    # 4+ bubbles merge into 3rd with "\n" (never drop text, never exceed 3)
    assert split_burst_bubbles("一|||二|||三|||四|||五") == ["一", "二", "三\n四\n五"]
    # Single & double pipes preserved intact
    assert split_burst_bubbles("价格 a|b||c 没问题") == ["价格 a|b||c 没问题"]


def test_streaming_burst_splitter_chunk_boundaries_and_reset() -> None:
    # Cross-chunk split: "||" + "|"
    sp = StreamingBurstSplitter()
    assert sp.feed("我刚回屋||") == "我刚回屋"
    assert sp.saw_separator is False
    assert sp.feed("|膜到了") == ""
    assert sp.saw_separator is True
    assert sp.feed("|||待会见") == ""
    res = sp.finalize()
    assert res.saw_separator is True
    assert res.trailing_first_bubble == ""
    assert res.bubbles == ["我刚回屋", "膜到了", "待会见"]

    # Cross-chunk split: "|" + "||"
    sp2 = StreamingBurstSplitter()
    assert sp2.feed("第一段|") == "第一段"
    assert sp2.feed("||第二段") == ""
    res2 = sp2.finalize()
    assert res2.bubbles == ["第一段", "第二段"]
    assert res2.trailing_first_bubble == ""

    # 1-char-at-a-time streaming: bubble #1 emits immediately with zero leaked `|`
    raw = "刚到家|||外卖到了|||快来吃|||别凉了"
    sp3 = StreamingBurstSplitter()
    emitted_parts: list[str] = []
    for ch in raw:
        out = sp3.feed(ch)
        if out:
            emitted_parts.append(out)
    assert "".join(emitted_parts) == "刚到家"
    res3 = sp3.finalize()
    assert res3.trailing_first_bubble == ""
    assert res3.bubbles == ["刚到家", "外卖到了", "快来吃\n别凉了"]

    # Literal trailing `|` / `||` without separator is flushed at finalize (zero char loss)
    sp4 = StreamingBurstSplitter()
    assert sp4.feed("a|b|") == "a|b"
    res4 = sp4.finalize()
    assert res4.saw_separator is False
    assert res4.trailing_first_bubble == "|"
    assert res4.bubbles == ["a|b|"]

    sp5 = StreamingBurstSplitter()
    assert sp5.feed("保留||") == "保留"
    res5 = sp5.finalize()
    assert res5.saw_separator is False
    assert res5.trailing_first_bubble == "||"
    assert res5.bubbles == ["保留||"]

    # reset() completely clears prior state for upstream model fallback
    sp6 = StreamingBurstSplitter()
    assert sp6.feed("旧回复|||旧二") == "旧回复"
    assert sp6.saw_separator is True
    sp6.reset()
    assert sp6.saw_separator is False
    assert sp6.feed("新回复") == "新回复"
    assert sp6.feed("|||新二") == ""
    res6 = sp6.finalize()
    assert res6.bubbles == ["新回复", "新二"]


def test_compute_burst_delay_seconds_deterministic_bounds() -> None:
    d_empty = compute_burst_delay_seconds("")
    d_short = compute_burst_delay_seconds("膜到了")
    d_mid = compute_burst_delay_seconds("我刚到家准备点外卖")
    d_long = compute_burst_delay_seconds("这是一条非常长非常长非常长非常长非常长的消息用来测试上限截断效果")
    assert d_empty == pytest.approx(0.7)
    assert 0.7 < d_short < d_mid < d_long
    assert d_long == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# 2. Upgraded phone debounce tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_phone_debounce_merges_ordinary_short_messages(tmp_path: Path) -> None:
    # Legacy exported helper remains backward-compatible
    assert is_suspense_opener("跟你说个事") is True
    assert is_suspense_opener("我") is False
    assert is_suspense_opener("膜到了") is False
    assert is_suspense_opener("晚安") is False

    db, timeline, _composer, llm, _ws, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", True)
        await db.set_config("phone_debounce_ms", 200)
        llm.reply_queue.append({"content": "哈哈快贴上别进灰"})

        t1 = asyncio.create_task(
            _collect(
                orch.send_turn(
                    channel="phone",
                    room_key="phone:dm:char_a",
                    visible_char_ids=["char_a"],
                    content="我",
                )
            )
        )
        await asyncio.sleep(0.05)
        t2 = asyncio.create_task(
            _collect(
                orch.send_turn(
                    channel="phone",
                    room_key="phone:dm:char_a",
                    visible_char_ids=["char_a"],
                    content="膜到了",
                )
            )
        )
        ev1, ev2 = await asyncio.gather(t1, t2)

        assert any(e["type"] == "superseded" and e["reason"] == "debounced_merged" for e in ev1)
        assert not any(e["type"] == "character_done" for e in ev1)
        assert any(e["type"] == "character_done" for e in ev2)
        assert len(llm.calls) == 1

        prompt_dump = json.dumps(llm.calls[0]["messages"], ensure_ascii=False)
        assert "我" in prompt_dump
        assert "膜到了" in prompt_dump

        msgs = await timeline.list_messages(room_key="phone:dm:char_a")
        ai_msgs = [m for m in msgs if m["sender_type"] == "character"]
        assert len(ai_msgs) == 1
        assert ai_msgs[0]["content"] == "哈哈快贴上别进灰"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_phone_debounce_closing_bypasses_and_disabled_immediate(tmp_path: Path) -> None:
    db, _timeline, _composer, llm, _ws, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", True)
        await db.set_config("phone_debounce_ms", 600)

        # Complete closing fires at 0ms despite 600ms debounce window
        llm.reply_queue.append({"content": "晚安好梦"})
        t0 = time.monotonic()
        ev_gn = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="晚安",
            )
        )
        elapsed_gn = time.monotonic() - t0
        assert elapsed_gn < 0.25, f"Closing phrase should bypass 600ms debounce (took {elapsed_gn:.3f}s)"
        assert len([e for e in ev_gn if e["type"] == "character_done"]) == 1

        # phone_debounce_enabled=False fires ordinary text at 0ms
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "收到"})
        t1 = time.monotonic()
        ev_off = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="在吗",
            )
        )
        elapsed_off = time.monotonic() - t1
        assert elapsed_off < 0.25, f"Disabled debounce should bypass wait (took {elapsed_off:.3f}s)"
        assert len([e for e in ev_off if e["type"] == "character_done"]) == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_phone_debounce_anti_starvation_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(turn_orchestrator_mod, "PHONE_DEBOUNCE_MAX_TOTAL_MS", 320)
    db, _timeline, _composer, llm, _ws, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", True)
        await db.set_config("phone_debounce_ms", 700)
        llm.reply_queue.append({"content": "一次看完了！"})

        t0 = time.monotonic()
        tasks: list[asyncio.Task[list[dict[str, Any]]]] = []
        # Send 4 rapid messages 60ms apart (all arrive by ~180ms < 320ms cap);
        # uncapped would wait 180ms + 700ms = 880ms+, while 320ms cap dispatches around ~320ms.
        for idx in range(4):
            tasks.append(
                asyncio.create_task(
                    _collect(
                        orch.send_turn(
                            channel="phone",
                            room_key="phone:dm:char_a",
                            visible_char_ids=["char_a"],
                            content=f"连发第{idx + 1}条",
                        )
                    )
                )
            )
            if idx < 3:
                await asyncio.sleep(0.060)

        results = await asyncio.gather(*tasks)
        total_elapsed = time.monotonic() - t0
        assert total_elapsed < 0.75, f"Anti-starvation cap did not bound wait (took {total_elapsed:.3f}s)"
        done_events = [e for res in results for e in res if e["type"] == "character_done"]
        assert len(done_events) == 1
        assert len(llm.calls) == 1
        # Chain timer cleared after dispatch
        assert "phone:dm:char_a" not in orch._phone_debounce_chain_started_at

        # Next fresh turn gets a brand-new debounce window (capped at min(700, 320) = 320ms)
        llm.reply_queue.append({"content": "新一轮回复"})
        t_next = time.monotonic()
        ev_next = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="新一轮消息",
            )
        )
        next_elapsed = time.monotonic() - t_next
        assert next_elapsed >= 0.25, f"Fresh turn should observe new capped debounce window (took {next_elapsed:.3f}s)"
        assert len([e for e in ev_next if e["type"] == "character_done"]) == 1
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Phone multi-bubble burst end-to-end tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_phone_burst_splits_persists_and_runs_post_hooks_once(tmp_path: Path) -> None:
    state_svc = _RecordingStateService()
    sched_svc = _RecordingScheduleService()
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(
        tmp_path,
        burst_delay_fn=lambda _: 0.0,
        state_service=state_svc,
        schedule_service=sched_svc,
    )
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append(
            {
                "thought": "先告诉对方我刚回屋，再说准备过去",
                "chunks": [
                    "我刚回屋|",
                    "||膜到了|||",
                    "这就过来 <move room='home_living' /> |||",
                    "顺路带杯奶茶",
                ],
            }
        )

        events = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="你回来没，过来客厅吧",
            )
        )
        await _drain_post_turn_tasks(orch)

        # Verify streamed deltas for bubble #1 never leaked `|`
        starts = [e for e in events if e["type"] == "character_start"]
        dones = [e for e in events if e["type"] == "character_done"]
        assert len(starts) == 3
        assert len(dones) == 3
        first_draft_id = starts[0]["draft_id"]
        first_deltas = "".join(
            e["delta"] for e in events if e["type"] == "content_delta" and e["draft_id"] == first_draft_id
        )
        assert first_deltas == "我刚回屋"
        assert "|" not in first_deltas

        # Verify 3 distinct draft_ids
        assert len({s["draft_id"] for s in starts}) == 3
        assert [d["draft_id"] for d in dones] == [s["draft_id"] for s in starts]

        # Verify DB persistence: 3 separate messages sharing burst_group_id, capped from 4 -> 3
        msgs = await timeline.list_messages(room_key="phone:dm:char_a")
        ai_msgs = [m for m in msgs if m["sender_type"] == "character"]
        assert len(ai_msgs) == 3
        assert [m["content"] for m in ai_msgs] == ["我刚回屋", "膜到了", "这就过来\n顺路带杯奶茶"]

        group_ids = {m["metadata"]["burst_group_id"] for m in ai_msgs}
        assert len(group_ids) == 1
        burst_group_id = next(iter(group_ids))
        assert burst_group_id.startswith("burst_")
        assert [m["metadata"]["burst_index"] for m in ai_msgs] == [0, 1, 2]
        assert [m["metadata"]["burst_total"] for m in ai_msgs] == [3, 3, 3]

        # Thought content preserved ONLY on bubble #0 (not duplicated on #1 / #2)
        assert ai_msgs[0]["thought_content"] == "先告诉对方我刚回屋，再说准备过去"
        assert ai_msgs[1]["thought_content"] is None
        assert ai_msgs[2]["thought_content"] is None

        # WS broadcasts emitted 3 message.new frames in order
        ws_new = ws_hub.by_type("message.new")
        assert len(ws_new) == 3
        assert [w["message"]["content"] for w in ws_new] == ["我刚回屋", "膜到了", "这就过来\n顺路带杯奶茶"]

        # Read cursors updated to the last bubble's seq
        last_seq = int(ai_msgs[-1]["seq"])
        room_cur = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = 'char_a' AND scope_key = 'phone:dm:char_a'"
        )
        global_cur = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = 'char_a' AND scope_key = 'global'"
        )
        assert room_cur is not None and int(room_cur["last_seen_seq"]) == last_seq
        assert global_cur is not None and int(global_cur["last_seen_seq"]) == last_seq

        # Post-turn hooks & immediate <move> strictly executed ONCE for the whole burst group
        assert len(sched_svc.move_calls) == 1
        assert sched_svc.move_calls[0]["reply_message_id"] == int(ai_msgs[-1]["id"])
        assert "我刚回屋" in sched_svc.move_calls[0]["reply_text"]
        assert "顺路带杯奶茶" in sched_svc.move_calls[0]["reply_text"]
        assert len(state_svc.settle_calls) == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_phone_burst_mid_delay_interrupt_preserves_sent_bubbles(tmp_path: Path) -> None:
    bubble2_started = asyncio.Event()

    def _slow_delay(_text: str) -> float:
        bubble2_started.set()
        return 2.0

    db, timeline, _composer, llm, _ws, orch = await _setup_env(
        tmp_path,
        burst_delay_fn=_slow_delay,
    )
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "第一条已发出|||第二条不该发出|||第三条不该发出"})
        llm.reply_queue.append({"content": "好的听你的！"})

        t1 = asyncio.create_task(
            _collect(
                orch.send_turn(
                    channel="phone",
                    room_key="phone:dm:char_a",
                    visible_char_ids=["char_a"],
                    content="给我说三件事",
                )
            )
        )
        await asyncio.wait_for(bubble2_started.wait(), timeout=2.0)
        await asyncio.sleep(0.03)

        # User interrupts during typing delay before bubble #2
        t2 = asyncio.create_task(
            _collect(
                orch.send_turn(
                    channel="phone",
                    room_key="phone:dm:char_a",
                    visible_char_ids=["char_a"],
                    content="等等先别说了",
                )
            )
        )
        ev1, ev2 = await asyncio.gather(t1, t2)
        await _drain_post_turn_tasks(orch)

        # Turn 1 emitted bubble #1 done + bubble #2 start, then cancelled cleanly with superseded
        ev1_dones = [e for e in ev1 if e["type"] == "character_done"]
        assert len(ev1_dones) == 1
        assert ev1_dones[0]["content"] == "第一条已发出"
        assert any(e["type"] == "superseded" for e in ev1)

        # Turn 2 completed normally
        ev2_dones = [e for e in ev2 if e["type"] == "character_done"]
        assert len(ev2_dones) == 1
        assert ev2_dones[0]["content"] == "好的听你的！"

        # DB preserved bubble #1 (never recalled!), dropped unsent #2/#3, and saved turn 2's reply
        msgs = await timeline.list_messages(room_key="phone:dm:char_a")
        ai_contents = [m["content"] for m in msgs if m["sender_type"] == "character"]
        assert ai_contents == ["第一条已发出", "好的听你的！"]
        assert "phone:dm:char_a" not in orch._room_runs
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_phone_burst_voice_attaches_once_and_voice_only_no_split(tmp_path: Path) -> None:
    tts = _RecordingTTSService()
    db, timeline, _composer, llm, _ws, orch = await _setup_env(
        tmp_path,
        burst_delay_fn=lambda _: 0.0,
        tts_service=tts,
    )
    try:
        await db.set_config("phone_debounce_enabled", False)

        # Case A: <voice> in bubble #2 -> synthesizes ONCE bound to bubble #2
        llm.reply_queue.append({"content": "刚下班|||听我跟你说<voice>今天超开心</voice>"})
        ev_a = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="下班了吗",
            )
        )
        await _drain_post_turn_tasks(orch)
        dones_a = [e for e in ev_a if e["type"] == "character_done"]
        assert [d["content"] for d in dones_a] == ["刚下班", "听我跟你说"]
        assert not dones_a[0]["message"].get("audio_generating")
        assert dones_a[1]["message"].get("audio_generating") is True
        assert len(tts.synth_calls) == 1
        assert tts.synth_calls[0]["message_id"] == int(dones_a[1]["message_id"])
        assert tts.synth_calls[0]["text"] == "今天超开心"

        # Case B: <voice> in bubble #1 -> synthesizes ONCE bound to bubble #1
        tts.synth_calls.clear()
        llm.reply_queue.append({"content": "先听这段<voice>给你唱一句</voice>|||后面还有事"})
        ev_b = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="还有呢",
            )
        )
        await _drain_post_turn_tasks(orch)
        dones_b = [e for e in ev_b if e["type"] == "character_done"]
        assert [d["content"] for d in dones_b] == ["先听这段", "后面还有事"]
        assert dones_b[0]["message"].get("audio_generating") is True
        assert not dones_b[1]["message"].get("audio_generating")
        assert len(tts.synth_calls) == 1
        assert tts.synth_calls[0]["message_id"] == int(dones_b[0]["message_id"])

        # Case C: voice_only reply containing `|||` must NEVER split
        tts.synth_calls.clear()
        llm.reply_queue.append({"content": "<voice>纯语音第一句|||纯语音第二句</voice>"})
        ev_c = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="发段语音给我听",
            )
        )
        await _drain_post_turn_tasks(orch)
        dones_c = [e for e in ev_c if e["type"] == "character_done"]
        assert len(dones_c) == 1
        assert len(tts.synth_calls) == 1
        assert not (dones_c[0]["message"].get("metadata") or {}).get("burst_group_id")

        all_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert len(all_ai) == 5  # 2 + 2 + 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_phone_burst_fallback_reset_restarts_splitter(tmp_path: Path) -> None:
    db, timeline, _composer, llm, _ws, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append(
            {
                "events": [
                    {"type": "content_delta", "delta": "旧模型第一句|||旧二", "trace_id": "tr_old"},
                    {
                        "type": "reset",
                        "meta": {
                            "fallback_used": True,
                            "from_model": "primary",
                            "to_model": "backup",
                            "reason": "timeout",
                        },
                    },
                    {"type": "content_delta", "delta": "备用第一句|", "trace_id": "tr_new"},
                    {"type": "content_delta", "delta": "||备用第二句", "trace_id": "tr_new"},
                    {"type": "done", "trace_id": "tr_new", "fallback_used": True},
                ]
            }
        )
        ev = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="在干嘛",
            )
        )
        dones = [e for e in ev if e["type"] == "character_done"]
        assert [d["content"] for d in dones] == ["备用第一句", "备用第二句"]
        ai_msgs = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [m["content"] for m in ai_msgs] == ["备用第一句", "备用第二句"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_in_person_and_casual_mode_disabled_never_split(tmp_path: Path) -> None:
    db, timeline, _composer, llm, _ws, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)

        # 1. in_person room never splits even when phone_casual_mode=True
        await db.set_config("phone_casual_mode", True)
        llm.reply_queue.append({"content": "（笑着抬头）第一句|||第二句"})
        ev_ip = await _collect(
            orch.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=["char_b"],
                content="你好呀",
            )
        )
        dones_ip = [e for e in ev_ip if e["type"] == "character_done"]
        assert len(dones_ip) == 1
        assert dones_ip[0]["content"] == "（笑着抬头）第一句|||第二句"
        assert not (dones_ip[0]["message"].get("metadata") or {}).get("burst_group_id")

        # 2. phone with phone_casual_mode=False never splits
        await db.set_config("phone_casual_mode", False)
        llm.reply_queue.append({"content": "（打字）传统风格|||不拆条"})
        ev_off = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="测一下关闭模式",
            )
        )
        dones_off = [e for e in ev_off if e["type"] == "character_done"]
        assert len(dones_off) == 1
        assert dones_off[0]["content"] == "（打字）传统风格|||不拆条"
        assert not (dones_off[0]["message"].get("metadata") or {}).get("burst_group_id")

        phone_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert len(phone_ai) == 1
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Whole-group recall on start_regenerate
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_regenerate_burst_recalls_entire_group_cleanly(tmp_path: Path) -> None:
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "旧气泡1|||旧气泡2|||旧气泡3"})
        await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="今晚吃啥",
            )
        )

        before_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert len(before_ai) == 3
        old_ids = [int(m["id"]) for m in before_ai]

        # Regenerate targeting the MIDDLE bubble (index=1) -> must recall ALL 3 siblings!
        llm.reply_queue.append({"content": "重说气泡1|||重说气泡2"})
        run, queue = await orch.start_regenerate(old_ids[1])
        regen_events = await _collect(orch.iter_run_events(run, queue))

        regen_notice = next(e for e in regen_events if e["type"] == "regenerating")
        assert regen_notice["recalled_ids"] == old_ids

        ws_recalled = ws_hub.by_type("message.recalled")
        assert len(ws_recalled) == 1
        assert ws_recalled[0]["recalled_ids"] == old_ids

        # Verify zero orphan old bubbles remain active in DB
        after_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [m["content"] for m in after_ai] == ["重说气泡1", "重说气泡2"]
        assert set(int(m["id"]) for m in after_ai).isdisjoint(set(old_ids))
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. Followup & serial multi-speaker anti-repetition / anti-polite-question hints
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_followup_and_serial_second_speaker_dedup_hints(tmp_path: Path) -> None:
    # Verify all followup style hints include anti-repetition, anti-polite-question, and [SILENT] fallback
    for style in ("banter", "add_on", "answer"):
        hint = _FOLLOWUP_STYLE_HINTS[style]
        assert "不要复述或改写" in hint
        assert "礼貌反问" in hint
        assert "[SILENT]" in hint

    air = _FixedAirCoordinator(["char_a", "char_b"])
    db, _timeline, composer, llm, _ws, orch = await _setup_env(
        tmp_path,
        air_coordinator=air,
    )
    try:
        # Put both characters in home_living for an in-person serial turn
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living' WHERE character_id IN ('char_a', 'char_b')"
        )
        await db.set_config("multi_char_reply_mode", "serial")

        baseline_b = await composer.build(
            character_id="char_b",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )

        llm.reply_queue.append({"content": "（挑眉）今天买到超甜的草莓！"})
        llm.reply_queue.append({"content": "（顺手拿了一颗）确实甜，比上周那盒好多了。"})
        await _collect(
            orch.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=["char_a", "char_b"],
                content="我买水果回来啦",
            )
        )

        assert len(llm.calls) == 2
        call_a, call_b = llm.calls[0], llm.calls[1]
        assert call_a["character_id"] == "char_a"
        assert call_b["character_id"] == "char_b"

        def _all_text(call: dict[str, Any]) -> str:
            return call["system_prompt"] + "\n" + json.dumps(call["messages"], ensure_ascii=False)

        # Speaker #1 must NOT receive the serial dedup hint
        assert _SERIAL_NEXT_SPEAKER_DEDUP_HINT not in _all_text(call_a)
        # Speaker #2 MUST receive the serial dedup hint inside dynamic_tail (<current_state>)
        assert _SERIAL_NEXT_SPEAKER_DEDUP_HINT in call_b["system_prompt"]
        assert "<current_state>" in call_b["system_prompt"]
        # KV-cache invariant: speaker #2 static_prefix (before <live_state>) is byte-identical to baseline
        assert "<live_state>" in baseline_b.system_prompt
        assert "<live_state>" in call_b["system_prompt"]
        assert (
            call_b["system_prompt"].split("<live_state>", 1)[0]
            == baseline_b.system_prompt.split("<live_state>", 1)[0]
        )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Codex review regression tests (#8, #4, #3, #1)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_codex8_phone_casual_mode_single_source_from_manifest(tmp_path: Path) -> None:
    db, timeline, composer, llm, _ws, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)
        orig_build = composer.build
        flip_to: list[bool] = [False]

        async def _racing_build(**kwargs: Any) -> Any:
            composed = await orig_build(**kwargs)
            # Simulate user toggling DB config mid-turn right after prompt was composed
            await db.set_config("phone_casual_mode", flip_to[0])
            return composed

        composer.build = _racing_build  # type: ignore[method-assign]

        # Case 1: prompt composed with phone_casual_mode=True, DB flips to False mid-turn -> MUST STILL split
        await db.set_config("phone_casual_mode", True)
        flip_to[0] = False
        llm.reply_queue.append({"content": "按本轮manifest拆一|||按本轮manifest拆二"})
        ev1 = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="测试竞态一",
            )
        )
        dones1 = [e for e in ev1 if e["type"] == "character_done"]
        assert [d["content"] for d in dones1] == ["按本轮manifest拆一", "按本轮manifest拆二"]

        # Case 2: prompt composed with phone_casual_mode=False, DB flips to True mid-turn -> MUST NOT split
        await db.set_config("phone_casual_mode", False)
        flip_to[0] = True
        llm.reply_queue.append({"content": "传统不拆一|||传统不拆二"})
        ev2 = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="测试竞态二",
            )
        )
        dones2 = [e for e in ev2 if e["type"] == "character_done"]
        assert [d["content"] for d in dones2] == ["传统不拆一|||传统不拆二"]

        all_ai = [m["content"] for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert all_ai == ["按本轮manifest拆一", "按本轮manifest拆二", "传统不拆一|||传统不拆二"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_codex4_burst_cancel_during_content_delta_broadcast_skips_persist(tmp_path: Path) -> None:
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(
        tmp_path,
        burst_delay_fn=lambda _: 0.0,
    )
    try:
        await db.set_config("phone_debounce_enabled", False)
        orig_broadcast = ws_hub.broadcast

        async def _cancel_on_second_delta(event_type: str, payload: dict[str, Any]) -> None:
            await orig_broadcast(event_type, payload)
            if event_type == "chat.delta" and payload.get("delta") == "绝不该落库的第二条":
                # Simulate cancellation arriving while awaiting WS broadcast of bubble #2 content_delta
                for r in list(orch._room_runs.get("phone:dm:char_a", [])):
                    r.cancel_reason = "stopped_by_user"
                    r.stopped = True
                    r.cancel_event.set()

        ws_hub.broadcast = _cancel_on_second_delta  # type: ignore[method-assign]

        llm.reply_queue.append({"content": "已落库的第一条|||绝不该落库的第二条|||第三条"})
        events = await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="测试落库前二次取消",
            )
        )
        await _drain_post_turn_tasks(orch)

        dones = [e for e in events if e["type"] == "character_done"]
        assert [d["content"] for d in dones] == ["已落库的第一条"]
        assert any(e["type"] == "stopped" for e in events)

        # Bubble #2 MUST NOT exist in DB or in WS message.new broadcasts
        ai_msgs = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [m["content"] for m in ai_msgs] == ["已落库的第一条"]
        ws_new = ws_hub.by_type("message.new")
        assert [w["message"]["content"] for w in ws_new] == ["已落库的第一条"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_codex3_regenerate_during_active_burst_leaves_zero_orphans(tmp_path: Path) -> None:
    bubble2_waiting = asyncio.Event()
    use_slow_delay = [True]

    def _controlled_delay(_text: str) -> float:
        if use_slow_delay[0]:
            bubble2_waiting.set()
            return 2.0
        return 0.0

    db, timeline, _composer, llm, _ws, orch = await _setup_env(
        tmp_path,
        burst_delay_fn=_controlled_delay,
    )
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "旧拆条1|||旧拆条2|||旧拆条3"})
        llm.reply_queue.append({"content": "新重说1|||新重说2"})

        send_task = asyncio.create_task(
            _collect(
                orch.send_turn(
                    channel="phone",
                    room_key="phone:dm:char_a",
                    visible_char_ids=["char_a"],
                    content="发一段连发给我",
                )
            )
        )
        await asyncio.wait_for(bubble2_waiting.wait(), timeout=2.0)

        # Bubble #0 is already persisted while old burst run is still pausing before bubble #1
        mid_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [m["content"] for m in mid_ai] == ["旧拆条1"]
        first_msg_id = int(mid_ai[0]["id"])
        old_group_id = mid_ai[0]["metadata"]["burst_group_id"]

        # Trigger regenerate while old burst run is still alive
        use_slow_delay[0] = False
        regen_run, regen_queue = await orch.start_regenerate(first_msg_id)
        regen_events = await _collect(orch.iter_run_events(regen_run, regen_queue))
        send_events = await send_task
        await _drain_post_turn_tasks(orch)

        assert any(e["type"] == "stopped" for e in send_events)
        regen_dones = [e for e in regen_events if e["type"] == "character_done"]
        assert [d["content"] for d in regen_dones] == ["新重说1", "新重说2"]

        # Zero orphan bubbles from the interrupted old burst run remain in DB
        final_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [m["content"] for m in final_ai] == ["新重说1", "新重说2"]
        assert all((m.get("metadata") or {}).get("burst_group_id") != old_group_id for m in final_ai)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_codex1_regenerate_error_and_stop_atomically_restore_burst_group(tmp_path: Path) -> None:
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(
        tmp_path,
        burst_delay_fn=lambda _: 0.0,
    )
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "原气泡1|||原气泡2|||原气泡3"})
        await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="给我三条短句",
            )
        )

        orig_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [m["content"] for m in orig_ai] == ["原气泡1", "原气泡2", "原气泡3"]
        orig_ids = [int(m["id"]) for m in orig_ai]

        # Sub-case A: Regenerate fails with upstream error -> DB atomically restores ALL 3 bubbles + broadcasts message.restored
        ws_hub.events.clear()
        st_before_err = await db.fetchone("SELECT input_epoch FROM character_states WHERE character_id = 'char_a'")
        epoch_before_err = int(st_before_err["input_epoch"])

        llm.reply_queue.append(
            {
                "events": [
                    {"type": "error", "code": "ERR_LLM_UPSTREAM", "message": "upstream 502"},
                ]
            }
        )
        run_err, q_err = await orch.start_regenerate(orig_ids[1])
        ev_err = await _collect(orch.iter_run_events(run_err, q_err))

        assert any(e["type"] == "error" and e["code"] == "ERR_LLM_UPSTREAM" for e in ev_err)
        restored_sse_a = [e for e in ev_err if e["type"] == "restored"]
        assert len(restored_sse_a) == 1
        assert restored_sse_a[0]["message_ids"] == orig_ids
        assert [m["content"] for m in restored_sse_a[0]["messages"]] == ["原气泡1", "原气泡2", "原气泡3"]

        ws_restored_a = ws_hub.by_type("message.restored")
        assert len(ws_restored_a) == 1
        assert ws_restored_a[0]["message_ids"] == orig_ids

        # Reload from DB (simulating page refresh) -> all 3 bubbles intact with recalled_at IS NULL
        after_err_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [int(m["id"]) for m in after_err_ai] == orig_ids
        assert [m["content"] for m in after_err_ai] == ["原气泡1", "原气泡2", "原气泡3"]
        st_after_err = await db.fetchone("SELECT input_epoch FROM character_states WHERE character_id = 'char_a'")
        assert int(st_after_err["input_epoch"]) > epoch_before_err

        # Sub-case B: Regenerate stopped by user before any replacement persists -> DB restores ALL 3 bubbles BEFORE done
        ws_hub.events.clear()
        stream_started = asyncio.Event()
        never_release = asyncio.Event()

        async def _blocking_stream() -> AsyncIterator[dict[str, Any]]:
            yield {"type": "content_delta", "delta": "半截草稿", "trace_id": "tr_stop"}
            stream_started.set()
            await never_release.wait()
            yield {"type": "done", "trace_id": "tr_stop"}

        llm.reply_queue.append({"events_fn": _blocking_stream})
        run_stop, q_stop = await orch.start_regenerate(orig_ids[0])
        collect_stop_task = asyncio.create_task(_collect(orch.iter_run_events(run_stop, q_stop)))
        await asyncio.wait_for(stream_started.wait(), timeout=2.0)

        await orch.stop_room_generation("phone:dm:char_a")
        ev_stop = await collect_stop_task

        types_stop = [e["type"] for e in ev_stop]
        assert "restored" in types_stop
        assert "done" in types_stop
        assert types_stop.index("restored") < types_stop.index("done")
        restored_sse_b = next(e for e in ev_stop if e["type"] == "restored")
        assert restored_sse_b["message_ids"] == orig_ids
        assert len(ws_hub.by_type("message.restored")) == 1

        after_stop_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [int(m["id"]) for m in after_stop_ai] == orig_ids

        # Sub-case C: Regenerate persists replacement bubble #1, then stopped during bubble #2 delay -> MUST NOT restore old bubbles
        ws_hub.events.clear()
        sub_c_delay_hit = asyncio.Event()

        def _delay_for_c(_text: str) -> float:
            sub_c_delay_hit.set()
            return 2.0

        orch._burst_delay_fn = _delay_for_c
        llm.reply_queue.append({"content": "已落库新气泡1|||被停止的新气泡2"})
        run_partial, q_partial = await orch.start_regenerate(orig_ids[2])
        collect_partial_task = asyncio.create_task(_collect(orch.iter_run_events(run_partial, q_partial)))
        await asyncio.wait_for(sub_c_delay_hit.wait(), timeout=2.0)

        await orch.stop_room_generation("phone:dm:char_a")
        ev_partial = await collect_partial_task

        assert not any(e["type"] == "restored" for e in ev_partial)
        assert ws_hub.by_type("message.restored") == []
        final_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [m["content"] for m in final_ai] == ["已落库新气泡1"]
        assert set(int(m["id"]) for m in final_ai).isdisjoint(set(orig_ids))
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. Codex Round-2 regression tests (P1-1, P1-2, P1-3, P2-1, P2-4)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_codex_r2_p1_1_restore_survives_hard_cancel_and_never_deadlocks_room(tmp_path: Path) -> None:
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "强杀前气泡1|||强杀前气泡2|||强杀前气泡3"})
        await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="准备三条",
            )
        )
        orig_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        orig_ids = [int(m["id"]) for m in orig_ai]
        assert len(orig_ids) == 3

        # Gate inside _restore_recalled_messages_for_run to simulate SQLite write-lock wait during hard cancel
        restore_entered = asyncio.Event()
        release_restore = asyncio.Event()
        orig_restore = orch._restore_recalled_messages_for_run

        async def _slow_restore(**kwargs: Any) -> list[dict[str, Any]]:
            restore_entered.set()
            await release_restore.wait()
            return await orig_restore(**kwargs)

        orch._restore_recalled_messages_for_run = _slow_restore  # type: ignore[method-assign]

        llm.reply_queue.append(
            {"events": [{"type": "error", "code": "ERR_LLM_UPSTREAM", "message": "upstream 502"}]}
        )
        run, q = await orch.start_regenerate(orig_ids[0])
        collect_task = asyncio.create_task(_collect(orch.iter_run_events(run, q)))
        await asyncio.wait_for(restore_entered.wait(), timeout=2.0)

        # Hit the background task with repeated hard task.cancel() (as stop_room_generation timeout does)
        assert run.task is not None
        run.task.cancel()
        await asyncio.sleep(0.02)
        run.task.cancel()
        await asyncio.sleep(0.02)

        # Release simulated SQLite write lock -> shielded restore + _finish_room_turn + _finalize_run MUST complete
        release_restore.set()
        await asyncio.wait_for(run.done_event.wait(), timeout=2.0)
        await asyncio.wait_for(collect_task, timeout=2.0)
        orch._restore_recalled_messages_for_run = orig_restore  # type: ignore[method-assign]

        assert "phone:dm:char_a" not in orch._room_turns
        assert "phone:dm:char_a" not in orch._room_runs
        restored_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [int(m["id"]) for m in restored_ai] == orig_ids
        assert any(w["message_ids"] == orig_ids for w in ws_hub.by_type("message.restored"))

        # Subsequent send_turn in the same room MUST NOT deadlock
        llm.reply_queue.append({"content": "房间完全通畅"})
        next_ev = await asyncio.wait_for(
            _collect(
                orch.send_turn(
                    channel="phone",
                    room_key="phone:dm:char_a",
                    visible_char_ids=["char_a"],
                    content="还在吗",
                )
            ),
            timeout=2.0,
        )
        assert any(e["type"] == "character_done" and e["content"] == "房间完全通畅" for e in next_ev)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_codex_r2_p1_2_overlapping_regenerate_hands_off_ownership_and_rejects_recalled(tmp_path: Path) -> None:
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "重叠1|||重叠2|||重叠3"})
        await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="发三条测试重叠重说",
            )
        )
        orig_ids = [
            int(m["id"])
            for m in await timeline.list_messages(room_key="phone:dm:char_a")
            if m["sender_type"] == "character"
        ]
        assert len(orig_ids) == 3

        # Regen A blocks inside LLM stream (0 replacements persisted)
        a_started = asyncio.Event()
        never_release = asyncio.Event()

        async def _blocking_a() -> AsyncIterator[dict[str, Any]]:
            yield {"type": "content_delta", "delta": "A半截", "trace_id": "tr_a"}
            a_started.set()
            await never_release.wait()
            yield {"type": "done", "trace_id": "tr_a"}

        llm.reply_queue.append({"events_fn": _blocking_a})
        # Regen B supersedes A and then fails with upstream error
        llm.reply_queue.append(
            {"events": [{"type": "error", "code": "ERR_LLM_UPSTREAM", "message": "B failed"}]}
        )

        run_a, q_a = await orch.start_regenerate(orig_ids[0])
        collect_a = asyncio.create_task(_collect(orch.iter_run_events(run_a, q_a)))
        await asyncio.wait_for(a_started.wait(), timeout=2.0)

        # While A is live, all 3 original bubbles are currently recalled
        assert [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"] == []

        ws_hub.events.clear()
        run_b, q_b = await orch.start_regenerate(orig_ids[1])
        ev_b = await _collect(orch.iter_run_events(run_b, q_b))
        await collect_a

        # B must have inherited full [orig_0, orig_1, orig_2] after A restored them on drain,
        # and B's failure must atomically restore all 3 bubbles with B's run_id!
        regen_b = next(e for e in ev_b if e["type"] == "regenerating")
        assert regen_b["recalled_ids"] == orig_ids
        restored_b = next(e for e in ev_b if e["type"] == "restored")
        assert restored_b["run_id"] == run_b.run_id
        assert restored_b["message_ids"] == orig_ids

        after_b = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [int(m["id"]) for m in after_b] == orig_ids
        assert [m["content"] for m in after_b] == ["重叠1", "重叠2", "重叠3"]

        # Regenerating a genuinely recalled message must fail with 404 ERR_MESSAGE_NOT_FOUND
        await timeline.recall_message(orig_ids[0], recall_pair=False)
        with pytest.raises(AppError) as exc_info:
            await orch.start_regenerate(orig_ids[0])
        assert exc_info.value.code == "ERR_MESSAGE_NOT_FOUND"
        assert exc_info.value.status_code == 404
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_codex_r2_p1_3_atomic_batch_recall_and_setup_failure_compensation(tmp_path: Path) -> None:
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "原子1|||原子2|||原子3"})
        await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="测试原子撤回",
            )
        )
        orig_ids = [
            int(m["id"])
            for m in await timeline.list_messages(room_key="phone:dm:char_a")
            if m["sender_type"] == "character"
        ]
        assert len(orig_ids) == 3

        # Verify batch recall uses a SINGLE write transaction, and if setup fails right after recall
        # (before _bg task is launched), compensation restores ALL 3 bubbles atomically.
        ws_hub.events.clear()
        orig_fetchone = db.fetchone
        orig_write_tx = db.write_transaction
        recall_tx_count = 0
        in_atomic_recall = False
        orig_atomic_recall = orch._atomic_recall_messages_for_regenerate

        async def _counted_atomic_recall(**kwargs: Any) -> dict[str, Any]:
            nonlocal in_atomic_recall
            in_atomic_recall = True
            try:
                return await orig_atomic_recall(**kwargs)
            finally:
                in_atomic_recall = False

        def _counting_write_tx() -> Any:
            nonlocal recall_tx_count
            if in_atomic_recall:
                recall_tx_count += 1
            return orig_write_tx()

        async def _fail_prev_user_lookup(sql: str, *args: Any, **kwargs: Any) -> Any:
            if "sender_type = 'user'" in sql and "seq < ?" in sql:
                raise RuntimeError("boom_after_atomic_recall")
            return await orig_fetchone(sql, *args, **kwargs)

        orch._atomic_recall_messages_for_regenerate = _counted_atomic_recall  # type: ignore[method-assign]
        db.write_transaction = _counting_write_tx  # type: ignore[method-assign]
        db.fetchone = _fail_prev_user_lookup  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="boom_after_atomic_recall"):
                await orch.start_regenerate(orig_ids[1])
        finally:
            orch._atomic_recall_messages_for_regenerate = orig_atomic_recall  # type: ignore[method-assign]
            db.write_transaction = orig_write_tx  # type: ignore[method-assign]
            db.fetchone = orig_fetchone  # type: ignore[method-assign]

        assert recall_tx_count == 1
        # Compensation restored all 3 bubbles and left no leaked run/turn
        after_fail = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [int(m["id"]) for m in after_fail] == orig_ids
        assert "phone:dm:char_a" not in orch._room_runs
        assert "phone:dm:char_a" not in orch._room_turns
        assert any(w["message_ids"] == orig_ids for w in ws_hub.by_type("message.restored"))
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_codex_r2_p2_1_post_persist_error_never_resurrects_old_burst_group(tmp_path: Path) -> None:
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "旧1|||旧2|||旧3"})
        await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="发三条旧消息",
            )
        )
        orig_ids = [
            int(m["id"])
            for m in await timeline.list_messages(room_key="phone:dm:char_a")
            if m["sender_type"] == "character"
        ]
        assert len(orig_ids) == 3

        # Inject failure AFTER append_message commits, BEFORE character_done is emitted
        ws_hub.events.clear()
        orig_update_cursor = timeline.update_read_cursor

        async def _boom_after_persist(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("boom_in_post_persist_cursor")

        timeline.update_read_cursor = _boom_after_persist  # type: ignore[method-assign]
        try:
            llm.reply_queue.append({"content": "新落库的单条替代回复"})
            run, q = await orch.start_regenerate(orig_ids[0])
            ev = await _collect(orch.iter_run_events(run, q))
        finally:
            timeline.update_read_cursor = orig_update_cursor  # type: ignore[method-assign]

        # run.replacement_persisted was set immediately upon append_message -> MUST NOT restore old bubbles
        assert run.replacement_persisted is True
        assert any(e["type"] == "error" for e in ev)
        assert not any(e["type"] == "restored" for e in ev)
        assert ws_hub.by_type("message.restored") == []

        final_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [m["content"] for m in final_ai] == ["新落库的单条替代回复"]
        assert set(int(m["id"]) for m in final_ai).isdisjoint(set(orig_ids))
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_codex_r2_p2_4_silent_regenerate_atomically_restores_with_run_id(tmp_path: Path) -> None:
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "静默前1|||静默前2|||静默前3"})
        await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="先说三句",
            )
        )
        orig_ids = [
            int(m["id"])
            for m in await timeline.list_messages(room_key="phone:dm:char_a")
            if m["sender_type"] == "character"
        ]
        assert len(orig_ids) == 3

        ws_hub.events.clear()
        llm.reply_queue.append({"content": "[SILENT]"})
        run, q = await orch.start_regenerate(orig_ids[1])
        ev = await _collect(orch.iter_run_events(run, q))

        types = [e["type"] for e in ev]
        assert "restored" in types
        assert "done" in types
        assert types.index("restored") < types.index("done")
        restored_evt = next(e for e in ev if e["type"] == "restored")
        assert restored_evt["run_id"] == run.run_id
        assert restored_evt["message_ids"] == orig_ids
        assert [m["content"] for m in restored_evt["messages"]] == ["静默前1", "静默前2", "静默前3"]

        ws_restored = ws_hub.by_type("message.restored")
        assert len(ws_restored) == 1
        assert ws_restored[0]["run_id"] == run.run_id
        assert ws_restored[0]["message_ids"] == orig_ids

        # Reloading from DB confirms original 3 bubbles remain intact
        after_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [int(m["id"]) for m in after_ai] == orig_ids
        assert [m["content"] for m in after_ai] == ["静默前1", "静默前2", "静默前3"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 8. Codex Round-3 regression tests (R3-P1-1, R3-P1-2, R3-P1-4, pre-start cancel)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_codex_r3_p1_1_concurrent_start_regenerate_admission_serializes_cleanly(tmp_path: Path) -> None:
    db, timeline, _composer, llm, _ws, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "原1|||原2|||原3"})
        await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="测并发重生成",
            )
        )
        orig_ids = [
            int(m["id"])
            for m in await timeline.list_messages(room_key="phone:dm:char_a")
            if m["sender_type"] == "character"
        ]
        assert len(orig_ids) == 3

        # Gate inside _drain_room_runs_for_regenerate so two concurrent start_regenerate calls
        # arrive before run A is registered, proving per-room admission lock strictly serializes them.
        first_in_drain = asyncio.Event()
        release_first_drain = asyncio.Event()
        drain_entries: list[int] = []
        orig_drain = orch._drain_room_runs_for_regenerate

        async def _gated_drain(room_key: str) -> None:
            idx = len(drain_entries)
            drain_entries.append(idx)
            if idx == 0:
                first_in_drain.set()
                await release_first_drain.wait()
            else:
                # By the time caller #2 enters drain, caller #1 MUST already have registered its run!
                assert len(orch._room_runs.get(room_key, [])) >= 1
            await orig_drain(room_key)

        orch._drain_room_runs_for_regenerate = _gated_drain  # type: ignore[method-assign]
        llm.reply_queue.append({"chunks": ["新回复1", "|||", "新回复2"], "chunk_delay": 0.04})
        llm.reply_queue.append({"chunks": ["新回复1", "|||", "新回复2"], "chunk_delay": 0.04})

        t_a = asyncio.create_task(orch.start_regenerate(orig_ids[0]))
        await asyncio.wait_for(first_in_drain.wait(), timeout=2.0)

        # Launch concurrent caller B while A is still paused inside admission (before run A exists)
        t_b = asyncio.create_task(orch.start_regenerate(orig_ids[1]))
        await asyncio.sleep(0.02)
        # B MUST still be blocked at admission_lock (not entered _drain yet)
        assert drain_entries == [0]

        release_first_drain.set()
        (run_a, q_a), (run_b, q_b) = await asyncio.gather(t_a, t_b)
        assert drain_entries == [0, 1]

        await asyncio.gather(
            _collect(orch.iter_run_events(run_a, q_a)),
            _collect(orch.iter_run_events(run_b, q_b)),
        )
        await _drain_post_turn_tasks(orch)

        # Exactly ONE winning replacement burst group persists; zero old bubbles coexist
        final_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [m["content"] for m in final_ai] == ["新回复1", "新回复2"]
        assert set(int(m["id"]) for m in final_ai).isdisjoint(set(orig_ids))
        assert "phone:dm:char_a" not in orch._room_runs
        assert "phone:dm:char_a" not in orch._room_turns
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_codex_r3_p1_2_cancel_at_atomic_recall_commit_boundary_compensates(tmp_path: Path) -> None:
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "提交边界1|||提交边界2|||提交边界3"})
        await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="测试提交边界取消",
            )
        )
        orig_ids = [
            int(m["id"])
            for m in await timeline.list_messages(room_key="phone:dm:char_a")
            if m["sender_type"] == "character"
        ]
        assert len(orig_ids) == 3

        # Link a real generated_images row to bubble #0 to verify full compensation including image links
        now_iso = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO generated_images (id, character_id, message_id, kind, backend_type, prompt, created_at)
            VALUES ('img_commit_guard', 'char_a', ?, 'chat_scene', 'stub', 'test prompt', ?)
            """,
            (orig_ids[0], now_iso),
        )

        ws_hub.events.clear()
        orig_atomic_recall = orch._atomic_recall_messages_for_regenerate
        caller_holder: list[asyncio.Task[Any]] = []

        async def _cancel_right_after_commit(**kwargs: Any) -> dict[str, Any]:
            # Let SQLite COMMIT complete first, then cancel caller before returning to start_regenerate
            res = await orig_atomic_recall(**kwargs)
            if caller_holder:
                caller_holder[0].cancel()
            await asyncio.sleep(0)
            return res

        orch._atomic_recall_messages_for_regenerate = _cancel_right_after_commit  # type: ignore[method-assign]
        try:
            caller_task = asyncio.create_task(orch.start_regenerate(orig_ids[1]))
            caller_holder.append(caller_task)
            with pytest.raises(asyncio.CancelledError):
                await caller_task
        finally:
            orch._atomic_recall_messages_for_regenerate = orig_atomic_recall  # type: ignore[method-assign]

        # All 3 bubbles AND generated_images.message_id MUST be compensated/restored intact
        after_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [int(m["id"]) for m in after_ai] == orig_ids
        img_row = await db.fetchone("SELECT message_id FROM generated_images WHERE id = 'img_commit_guard'")
        assert img_row is not None and int(img_row["message_id"]) == orig_ids[0]
        assert "phone:dm:char_a" not in orch._room_runs
        assert "phone:dm:char_a" not in orch._room_turns
        assert any(w["message_ids"] == orig_ids for w in ws_hub.by_type("message.restored"))
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_codex_r3_p1_4_parallel_regenerate_hard_cancel_settles_append_without_coexistence(
    tmp_path: Path,
) -> None:
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(tmp_path)
    try:
        # Put both characters in home_living and enable parallel multi-character replies
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_living' WHERE character_id IN ('char_a', 'char_b')"
        )
        await db.set_config("multi_char_reply_mode", "parallel")

        # Seed initial user message + 2 old replies
        llm.reply_queue.append({"content": "旧A回复"})
        llm.reply_queue.append({"content": "旧B回复"})
        ev_init = await _collect(
            orch.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=["char_a", "char_b"],
                content="大家一起聊聊天",
            )
        )
        user_msg_id = next(int(e["message_id"]) for e in ev_init if e["type"] == "user_saved")
        old_ai = [m for m in await timeline.list_messages(room_key="room:home_living") if m["sender_type"] == "character"]
        old_ai_ids = {int(m["id"]) for m in old_ai}
        assert len(old_ai_ids) == 2

        # During parallel regenerate:
        # - char_a finishes streaming and pauses inside append_message (simulating in-flight shielded DB commit)
        # - char_b emits content_delta -> WS broadcast triggers hard run.task.cancel() while char_a's append is in flight
        char_a_appending = asyncio.Event()
        release_char_a_append = asyncio.Event()
        char_b_delta_seen = asyncio.Event()
        orig_append = timeline.append_message
        orig_broadcast = ws_hub.broadcast
        regen_run_holder: list[Any] = []

        async def _gated_append(**kwargs: Any) -> dict[str, Any]:
            if kwargs.get("sender_id") == "char_a" and kwargs.get("content") == "并行新A落库":
                char_a_appending.set()
                await release_char_a_append.wait()
            return await orig_append(**kwargs)

        async def _cancel_on_b_delta(event_type: str, payload: dict[str, Any]) -> None:
            await orig_broadcast(event_type, payload)
            if event_type == "chat.delta" and payload.get("character_id") == "char_b":
                char_b_delta_seen.set()
                await asyncio.wait_for(char_a_appending.wait(), timeout=2.0)
                if regen_run_holder and regen_run_holder[0].task is not None:
                    # Cancel main regenerate task RIGHT inside WS broadcast while char_a's append is still blocked;
                    # release char_a's append 30ms later so resp_gen.aclose() MUST wait for it to settle!
                    asyncio.get_running_loop().call_later(0.03, release_char_a_append.set)
                    regen_run_holder[0].task.cancel()
                    await asyncio.sleep(0)

        async def _stream_b_slow() -> AsyncIterator[dict[str, Any]]:
            await asyncio.wait_for(char_a_appending.wait(), timeout=2.0)
            yield {"type": "content_delta", "delta": "并行B半截", "trace_id": "tr_b"}
            await asyncio.sleep(5.0)
            yield {"type": "done", "trace_id": "tr_b"}

        ws_hub.events.clear()
        timeline.append_message = _gated_append  # type: ignore[method-assign]
        ws_hub.broadcast = _cancel_on_b_delta  # type: ignore[method-assign]
        llm.reply_queue.append({"for_character_id": "char_a", "content": "并行新A落库"})
        llm.reply_queue.append({"for_character_id": "char_b", "events_fn": _stream_b_slow})
        try:
            run, q = await orch.start_regenerate(user_msg_id)
            regen_run_holder.append(run)
            ev_regen = await asyncio.wait_for(_collect(orch.iter_run_events(run, q)), timeout=3.0)
            await asyncio.wait_for(run.done_event.wait(), timeout=2.0)
        finally:
            release_char_a_append.set()
            timeline.append_message = orig_append  # type: ignore[method-assign]
            ws_hub.broadcast = orig_broadcast  # type: ignore[method-assign]

        assert char_b_delta_seen.is_set()
        assert run.replacement_persisted is True
        # resp_gen.aclose() settled char_a's shielded append -> MUST NOT resurrect old replies!
        assert not any(e["type"] == "restored" for e in ev_regen)
        assert ws_hub.by_type("message.restored") == []

        final_ai = [m for m in await timeline.list_messages(room_key="room:home_living") if m["sender_type"] == "character"]
        assert [m["content"] for m in final_ai] == ["并行新A落库"]
        assert {int(m["id"]) for m in final_ai}.isdisjoint(old_ai_ids)
        assert "room:home_living" not in orch._room_runs
        assert "room:home_living" not in orch._room_turns
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_codex_r3_prestart_task_cancel_cleans_turn_and_restores_recalled(tmp_path: Path) -> None:
    db, timeline, _composer, llm, ws_hub, orch = await _setup_env(tmp_path)
    try:
        await db.set_config("phone_debounce_enabled", False)
        llm.reply_queue.append({"content": "预启动1|||预启动2|||预启动3"})
        await _collect(
            orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="测试预启动取消",
            )
        )
        orig_ids = [
            int(m["id"])
            for m in await timeline.list_messages(room_key="phone:dm:char_a")
            if m["sender_type"] == "character"
        ]
        assert len(orig_ids) == 3

        ws_hub.events.clear()
        llm.reply_queue.append({"content": "绝不该执行的新回复"})
        run, q = await orch.start_regenerate(orig_ids[1])
        # Immediately cancel _bg task BEFORE the event loop executes its very first line!
        assert run.task is not None
        run.task.cancel()

        ev = await asyncio.wait_for(_collect(orch.iter_run_events(run, q)), timeout=2.0)
        await asyncio.wait_for(run.done_event.wait(), timeout=2.0)

        assert "phone:dm:char_a" not in orch._room_turns
        assert "phone:dm:char_a" not in orch._room_runs
        assert run.done_event.is_set()
        assert len(llm.calls) == 1  # Only initial send_turn called LLM; pre-start cancelled regen never ran

        restored_sse = [e for e in ev if e["type"] == "restored"]
        assert len(restored_sse) == 1
        assert restored_sse[0]["run_id"] == run.run_id
        assert restored_sse[0]["message_ids"] == orig_ids

        ws_restored = ws_hub.by_type("message.restored")
        assert len(ws_restored) == 1
        assert ws_restored[0]["run_id"] == run.run_id
        assert ws_restored[0]["message_ids"] == orig_ids

        after_ai = [m for m in await timeline.list_messages(room_key="phone:dm:char_a") if m["sender_type"] == "character"]
        assert [int(m["id"]) for m in after_ai] == orig_ids
        assert [m["content"] for m in after_ai] == ["预启动1", "预启动2", "预启动3"]
    finally:
        await db.close()
