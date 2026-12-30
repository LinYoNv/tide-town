"""Targeted v1.5.0 tests for semantic joint room moves (`together=True` / `move_with_user=True`)
and the 3 manual room-switch follow fixes:
1. Streaming `<move room="..." together="true" />` attribute parsing (aliases, closing tag, malformed logs)
2. Static `_STATIC_MOVE_TOOL_SPEC` & `post_turn_decision` immediate joint-move guidance
3. `MapService.move_user` source/companion metadata payload & backward compatibility
4. Path A (`apply_immediate_chat_move(together=True)`) atomic joint move, stale walk cancel, bystander safety,
   future locked sub-slot clipping, minute>=45 carry-over, `map_service=None` fallback, and `encounter_service`
   ignoring `joint_move`
5. Safety guards: third-room `user_moved_elsewhere` (never pull user back), user-already-at-target race close,
   asleep block, trigger/reply recall block, non-in_person fallback
6. Path B (`schedule_revisor` `move_with_user=True` vs Fence 5 `move_with_user=False`/omitted & third-room guard)
7. Manual follow fixes: 75-minute default `promise_window_minutes` (with >75m reverse guard) & post-write async
   race catch-up in `revise_from_interaction` (with phone future-schedule reverse guard)

All SQLite, MoveTagSplitter, MapService, CharacterTransitService, RoomEncounterService, ScheduleService,
PromptComposer, and PostTurnDecision code runs for real. Only external LLM/Decision endpoints use explicit
`[STUB]` doubles.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from app.chat.move_tag import (
    MoveTagIntent,
    StreamingMoveTagSplitter,
    parse_move_tags,
)
from app.chat.post_turn_decision import evaluate_post_turn_decisions
from app.chat.voice_tag import StreamingVoiceTagSplitter
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.llm.decision_client import DecisionAnswer, DecisionResult
from app.prompt.composer import MOVE_TOOL_STATIC_SPEC, _STATIC_MOVE_TOOL_SPEC
from app.world.encounter_service import IGNORED_ARRIVAL_SOURCES, RoomEncounterService
from app.world.map_service import MapService
from app.world.schedule_service import (
    ScheduleService,
    apply_immediate_chat_move,
    follow_user_to_room_if_promised,
    get_active_slot_for_time,
)
from app.world.transit_service import CharacterTransitService, RoomArrivalEvent

TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "V150JointMovePass!2026"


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
    """[STUB: LLM] Deterministic external LLM double with optional pre-return async hook."""

    def __init__(
        self,
        responses: list[dict[str, Any] | str],
        *,
        on_call: Any = None,
    ) -> None:
        self._responses = list(responses)
        self._on_call = on_call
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
        call_info = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": list(messages),
            "manifest": manifest,
            "character_id": character_id,
            "disable_thinking": disable_thinking,
            "extra": dict(extra),
        }
        self.calls.append(call_info)
        if callable(self._on_call):
            hook_res = self._on_call(call_info)
            if asyncio.iscoroutine(hook_res):
                await hook_res
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        nxt = self._responses[idx]
        content = nxt if isinstance(nxt, str) else json.dumps(nxt, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_jm_{len(self.calls)}",
            provider_id="stub_prov",
            model_id="stub_model",
        )


class _StubDecisionClient:
    """[STUB: DecisionClient] Records decision questions and returns deterministic verdicts."""

    def __init__(self, answers_factory: Any) -> None:
        self._answers_factory = answers_factory
        self.calls: list[dict[str, Any]] = []

    async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
        return True

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
        timeout_s: float | None = None,
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        task: str | None = None,
        **_kwargs: Any,
    ) -> DecisionResult:
        rec = {
            "purpose": purpose,
            "state": state,
            "questions": dict(questions),
            "manifest": dict(manifest or {}),
            "character_id": character_id,
            "task": task,
        }
        self.calls.append(rec)
        answers = self._answers_factory(questions, rec)
        return DecisionResult(
            answers=answers,
            model_id="stub-decision",
            provider_id="stub-dec-prov",
            protocol="decision_gemini",
            trace_id=f"stub_dec_{len(self.calls)}",
        )


class _StubEncounterOrchestrator:
    """[STUB: TurnOrchestrator] Records room encounter turn dispatches."""

    def __init__(self) -> None:
        self.calls: list[Any] = []

    def is_room_busy(self, _room_key: str) -> bool:
        return False

    def cancel_room_encounters(self, _room_id_or_key: str, *, reason: str = "user_left_room") -> int:
        return 0

    async def run_room_encounter_turn(self, ctx: Any, **_kwargs: Any) -> dict[str, Any]:
        self.calls.append(ctx)
        return {"status": "triggered", "speakers": [ctx.character_id]}


async def _setup_world(
    tmp_path: Path,
    *,
    subdir: str,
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
              ('char_a', '林晚', '温柔室友', '你是林晚，语气温柔自然。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?),
              ('char_b', '苏禾', '元气画手', '你是苏禾，开朗细致。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?)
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
              ('char_a', 'home_char_a_bedroom', '在卧室聊天', 'planned', 'awake', 1, ?, ?),
              ('char_b', 'home_char_a_bedroom', '在卧室画草图', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso),
        )
    await db.set_config("user_room_id", "home_char_a_bedroom")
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
                rid, act, status, locked, source, comps = (
                    "home_char_a_bedroom",
                    f"{h:02d}点在卧室休息",
                    "planned",
                    0,
                    "daily_gen",
                    [],
                )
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


async def _insert_message(
    db: Database,
    *,
    sender_type: str,
    sender_id: str,
    content: str,
    visible_char_ids: list[str],
    channel: str = "in_person",
    room_key: str = "room:home_char_a_bedroom",
    room_id: str | None = "home_char_a_bedroom",
    recalled_at: str | None = None,
) -> int:
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        seq = await db.next_timeline_seq(conn)
        cur = await conn.execute(
            """
            INSERT INTO timeline_messages (
              seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json,
              is_proactive, recalled_at, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, '[]', 0, ?, ?)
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
                recalled_at,
                now_iso,
            ),
        )
        return int(cur.lastrowid or 0)


# ---------------------------------------------------------------------------
# 1. Streaming <move together="true" /> Parsing & Backward Compatibility
# ---------------------------------------------------------------------------


def test_streaming_move_tag_together_attribute_variants_and_closing_tag(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cases = [
        (
            '呀，抱稳一点嘛～<move room="home_living" together="true" />',
            "呀，抱稳一点嘛～",
            "home_living",
            True,
            '<move room="home_living" together="true" />',
        ),
        (
            "走吧一起去厨房！<move with_user='1' to='home_kitchen' />",
            "走吧一起去厨房！",
            "home_kitchen",
            True,
            "<move with_user='1' to='home_kitchen' />",
        ),
        (
            '好呀<move room="home_living" joint="YES" />',
            "好呀",
            "home_living",
            True,
            '<move room="home_living" joint="YES" />',
        ),
        (
            '嗯嗯<move escort=true room="home_living" />',
            "嗯嗯",
            "home_living",
            True,
            '<move escort=true room="home_living" />',
        ),
        (
            '牵好手哦<move room="home_living" together="true"></move>',
            "牵好手哦",
            "home_living",
            True,
            '<move room="home_living" together="true"></move>',
        ),
        (
            '走啦<move room="home_living" together="yes">  </move>',
            "走啦",
            "home_living",
            True,
            '<move room="home_living" together="yes">  </move>',
        ),
        (
            '我先独自过去<move room="home_kitchen" together="false" />',
            "我先独自过去",
            "home_kitchen",
            False,
            '<move room="home_kitchen" together="false" />',
        ),
        (
            '我先去拿水<move room="home_kitchen" with_user="0" />',
            "我先去拿水",
            "home_kitchen",
            False,
            '<move room="home_kitchen" with_user="0" />',
        ),
        (
            '我这就来<move room="user" joint="no" />',
            "我这就来",
            "user",
            False,
            '<move room="user" joint="no" />',
        ),
        (
            '这就来找你<move room="user" />',
            "这就来找你",
            "user",
            False,
            '<move room="user" />',
        ),
    ]

    for full_text, exp_disp, exp_room, exp_together, exp_raw in cases:
        res_full = parse_move_tags(full_text)
        assert res_full.display_text == exp_disp
        assert res_full.move == MoveTagIntent(
            target_room=exp_room,
            raw_tag=exp_raw,
            together=exp_together,
        )

        # 1-char-at-a-time streaming invariance & zero tag leak
        sp = StreamingMoveTagSplitter()
        emitted = "".join(sp.feed(ch) for ch in full_text)
        res_1ch = sp.finalize()
        streamed = emitted + sp.trailing_visible
        assert "<move" not in streamed.lower()
        assert "</move" not in streamed.lower()
        assert "together=" not in streamed.lower()
        assert res_1ch == res_full

    # Backward compatibility: default together=False matches 2-arg MoveTagIntent constructor
    assert MoveTagIntent(target_room="user", raw_tag='<move room="user" />').together is False
    assert parse_move_tags('来啦<move room="user" />').move == MoveTagIntent(
        target_room="user", raw_tag='<move room="user" />'
    )

    # Unrecognized together value degrades to False WITH structured INFO log
    with caplog.at_level(logging.INFO, logger="app.chat.move_tag"):
        caplog.clear()
        res_bad = parse_move_tags('走吧<move room="home_living" together="maybe" />')
        assert res_bad.display_text == "走吧"
        assert res_bad.move is not None
        assert res_bad.move.target_room == "home_living"
        assert res_bad.move.together is False
        assert any("unrecognized boolean value" in rec.message for rec in caplog.records)

    # Coexistence upstream of StreamingVoiceTagSplitter
    mixed = '<voice sec="5">抱稳一点哦！<move room="home_living" together="true" /></voice>（轻轻搂住你的脖子）'
    msp = StreamingMoveTagSplitter()
    vsp = StreamingVoiceTagSplitter()
    for ch in mixed:
        vsp.feed(msp.feed(ch))
    m_res = msp.finalize()
    if msp.trailing_visible:
        vsp.feed(msp.trailing_visible)
    v_res = vsp.finish()
    assert m_res.move is not None
    assert m_res.move.target_room == "home_living"
    assert m_res.move.together is True
    assert v_res.voice is not None and v_res.voice.text == "抱稳一点哦！"
    assert v_res.display_text == "（轻轻搂住你的脖子）"


# ---------------------------------------------------------------------------
# 2. Static Move Tool Spec & Post-Turn Decision Joint-Move Guidance
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_static_move_tool_spec_and_post_turn_decision_joint_move_guidance() -> None:
    assert _STATIC_MOVE_TOOL_SPEC == MOVE_TOOL_STATIC_SPEC
    assert '<move room="目标房间ID" />' in _STATIC_MOVE_TOOL_SPEC
    assert '<move room="user" />' in _STATIC_MOVE_TOOL_SPEC
    assert '<move room="目标房间ID" together="true" />' in _STATIC_MOVE_TOOL_SPEC
    assert "拒绝" in _STATIC_MOVE_TOOL_SPEC
    assert "睡觉" in _STATIC_MOVE_TOOL_SPEC

    # Verify post_turn_decision schedule questions guide immediate classification for same-room joint moves
    for pending_ids in (None, ["char_a"]):
        dc = _StubDecisionClient(
            lambda _qs, _rec: {
                "sched_rev_0": DecisionAnswer(type="noul", noul=0.92),
                "sched_timing_0": DecisionAnswer(type="choice", choice="immediate"),
                "sched_outfit_0": DecisionAnswer(type="noul", noul=0.05),
            }
        )
        bundle = await evaluate_post_turn_decisions(
            dc,
            room_key="room:home_char_a_bedroom",
            channel="in_person",
            user_text="我一把抱起你，带你去客厅沙发看电影",
            reply_items=[
                {
                    "character_id": "char_a",
                    "character_name": "林晚",
                    "content": "呀，突然就抱起来啦，那抱稳一点哦。",
                }
            ],
            recent_messages=[],
            target_char_ids=["char_a"],
            char_names={"char_a": "林晚"},
            schedule_candidate_char_ids=["char_a"],
            pending_promise_char_ids=pending_ids,
        )
        assert bundle is not None
        verdict = bundle.schedule_by_char["char_a"]
        assert verdict.should_revise_schedule is True
        assert verdict.revision_timing == "immediate"
        qs = dc.calls[0]["questions"]
        assert "当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝" in qs["sched_rev_0"].instructions
        assert "immediate" in qs["sched_timing_0"].instructions
        assert "当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝" in qs["sched_timing_0"].criteria["immediate"]


# ---------------------------------------------------------------------------
# 3. MapService.move_user Metadata & Backward Compatibility
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_map_service_move_user_metadata_payload_and_backward_compat(
    tmp_path: Path,
) -> None:
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="map_meta")
    map_svc = MapService(db=db, settings=settings, ws_hub=ws_hub)
    try:
        # Default call (legacy signature) -> source="manual", no empty companion/reason fields
        await map_svc.move_user("home_living")
        evts = ws_hub.by_type("user.moved")
        assert len(evts) == 1
        assert evts[0]["source"] == "manual"
        assert evts[0]["from_room_id"] == "home_char_a_bedroom"
        assert evts[0]["to_room_id"] == "home_living"
        assert "companion_char_ids" not in evts[0]
        assert "companion_names" not in evts[0]
        assert "reason" not in evts[0]

        # Joint-move call -> full metadata forwarded
        ws_hub.clear()
        await map_svc.move_user(
            "home_kitchen",
            source="joint_move",
            companion_char_ids=["char_a"],
            companion_names=["林晚"],
            reason="与用户一同前往厨房",
        )
        evts2 = ws_hub.by_type("user.moved")
        assert len(evts2) == 1
        assert evts2[0]["source"] == "joint_move"
        assert evts2[0]["from_room_id"] == "home_living"
        assert evts2[0]["to_room_id"] == "home_kitchen"
        assert evts2[0]["companion_char_ids"] == ["char_a"]
        assert evts2[0]["companion_names"] == ["林晚"]
        assert evts2[0]["reason"] == "与用户一同前往厨房"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Path A: Atomic Joint Move, Stale Walk Cancel, Bystander Safety, Encounter Ignore
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_path_a_atomic_joint_move_cancels_stale_walk_preserves_bystander_and_ignores_encounter(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert "joint_move" in IGNORED_ARRIVAL_SOURCES

    settings, db, ws_hub = await _setup_world(tmp_path, subdir="path_a", walk_seconds_per_hop=5.0)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0)
    map_svc = MapService(db=db, settings=settings, ws_hub=ws_hub, transit_service=transit)
    sched_svc = ScheduleService(
        db=db,
        settings=settings,
        llm_client=None,
        ws_hub=ws_hub,
        transit_service=transit,
        map_service=map_svc,
    )
    orch = _StubEncounterOrchestrator()
    encounter = RoomEncounterService(
        db=db,
        schedule_service=sched_svc,
        map_service=map_svc,
        turn_orchestrator=orch,
        debounce_seconds=0.02,
    )
    transit.add_arrival_listener(encounter.on_room_arrival)

    async def _on_user_moved(old_rid: str | None, new_rid: str) -> None:
        encounter.notify_user_moved(old_rid, new_rid)
        await sched_svc.follow_user_to_room_if_promised(
            old_rid,
            new_rid,
            ws_hub=ws_hub,
            transit_service=transit,
        )

    map_svc.add_user_move_listener(_on_user_moved)

    try:
        target_date = "2026-12-29"
        await _seed_24h_schedule(db, "char_a", target_date)
        await _seed_24h_schedule(db, "char_b", target_date)

        # Configure hour 14:
        # char_a: 14:00-14:45 unlocked bedroom with char_b | 14:45-15:00 LOCKED bookstore_terrace
        # char_b: 14:00-15:00 bedroom with char_a (bystander who did NOT promise to go to living room)
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                "DELETE FROM schedule_slots WHERE character_id IN ('char_a', 'char_b') AND local_date = ? AND hour = 14",
                (target_date,),
            )
            await conn.executemany(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, 14, ?, ?, ?, ?, '', ?, 'in_progress', NULL, ?, ?, ?)
                """,
                [
                    ("char_a", target_date, 0, 45, "home_char_a_bedroom", "和苏禾聊天", '["char_b"]', "daily_gen", 0, now_iso),
                    ("char_a", target_date, 45, 15, "bookstore_terrace", "用户锁定的书店安排", '["user"]', "manual", 1, now_iso),
                    ("char_b", target_date, 0, 60, "home_char_a_bedroom", "和林晚在卧室画草图", '["char_a"]', "daily_gen", 0, now_iso),
                ],
            )

        trig_id = await _insert_message(
            db,
            sender_type="user",
            sender_id="user",
            content="我把你打横抱起来，一起去客厅看电视吧",
            visible_char_ids=["char_a", "char_b"],
        )
        rep_id = await _insert_message(
            db,
            sender_type="character",
            sender_id="char_a",
            content="呀，抱稳一点嘛～",
            visible_char_ids=["char_a", "char_b"],
        )

        # Start a stale slow walk for char_a before joint move to verify it gets cancelled cleanly
        stale_walk = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_window", source="schedule")
        assert stale_walk is not None and transit.get_transit("char_a") is not None
        ws_hub.clear()

        with caplog.at_level(logging.INFO, logger="app.world.encounter_service"):
            caplog.clear()
            res = await sched_svc.apply_immediate_chat_move(
                "char_a",
                "home_living",
                user_room_id="home_char_a_bedroom",
                channel="in_person",
                trigger_message_id=trig_id,
                reply_message_id=rep_id,
                user_text="我把你打横抱起来，一起去客厅看电视吧",
                reply_text="呀，抱稳一点嘛～",
                together=True,
                now=datetime(2026, 12, 29, 14, 20, tzinfo=TZ),
            )
            await asyncio.sleep(0.08)

        assert res["moved"] is True
        assert res["joint_move"] is True
        assert res["user_moved"] is True
        assert res["from_room_id"] == "home_char_a_bedroom"
        assert res["target_room_id"] == "home_living"
        assert res["transit"] is None

        # Stale walk cancelled & character placed immediately (no walk animation delay!)
        assert transit.get_transit("char_a") is None
        assert len(ws_hub.by_type("character.walk_cancelled")) == 1

        st_a = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        st_b = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_b'")
        user_room = await db.get_config("user_room_id")
        assert st_a is not None and st_a["room_id"] == "home_living"
        assert user_room == "home_living"
        # Bystander char_b MUST stay in bedroom, and char_a was detached from char_b's companion list
        assert st_b is not None and st_b["room_id"] == "home_char_a_bedroom"
        slot_b_1420 = await get_active_slot_for_time(db, "char_b", target_date, 14, 20)
        assert slot_b_1420 is not None
        assert "char_a" not in json.loads(slot_b_1420["companion_with_json"])

        # Current slot updated to home_living [15..45), future locked slot [45..60) preserved!
        slot_a_1420 = await get_active_slot_for_time(db, "char_a", target_date, 14, 20)
        slot_a_1450 = await get_active_slot_for_time(db, "char_a", target_date, 14, 50)
        assert slot_a_1420 is not None and slot_a_1420["room_id"] == "home_living"
        assert "user" in json.loads(slot_a_1420["companion_with_json"])
        assert slot_a_1450 is not None and slot_a_1450["room_id"] == "bookstore_terrace"
        assert int(slot_a_1450["locked_by_user"]) == 1

        # WS broadcasts: user.moved + schedule.updated + character.moved all carry source="joint_move"
        user_evts = ws_hub.by_type("user.moved")
        sched_evts = [e for e in ws_hub.by_type("schedule.updated") if e.get("character_id") == "char_a"]
        char_evts = ws_hub.by_type("character.moved")
        assert len(user_evts) == 1
        assert user_evts[0]["source"] == "joint_move"
        assert user_evts[0]["companion_char_ids"] == ["char_a"]
        assert user_evts[0]["companion_names"] == ["林晚"]
        assert len(sched_evts) == 1 and sched_evts[0]["source"] == "joint_move"
        assert len(char_evts) == 1 and char_evts[0]["source"] == "joint_move"

        # EncounterService MUST ignore source="joint_move" -> 0 redundant encounter greetings
        assert len(orch.calls) == 0
        assert any("ignored_source=joint_move" in rec.message for rec in caplog.records)

        # Verify minute >= 45 next-hour [0..30) carry-over AND map_service=None fallback
        ws_hub.clear()
        await db.set_config("user_room_id", "home_living")
        res_carry = await apply_immediate_chat_move(
            db,
            "char_a",
            "home_kitchen",
            user_room_id="home_living",
            channel="in_person",
            trigger_message_id=trig_id,
            reply_message_id=rep_id,
            ws_hub=ws_hub,
            transit_service=None,
            settings=settings,
            now=datetime(2026, 12, 29, 14, 50, tzinfo=TZ),
            together=True,
            map_service=None,
        )
        assert res_carry["moved"] is True
        assert res_carry["joint_move"] is True
        assert res_carry["user_moved"] is True
        assert await db.get_config("user_room_id") == "home_kitchen"
        slot_a_1510 = await get_active_slot_for_time(db, "char_a", target_date, 15, 10)
        assert slot_a_1510 is not None and slot_a_1510["room_id"] == "home_kitchen"
        fb_user_evts = ws_hub.by_type("user.moved")
        assert len(fb_user_evts) == 1 and fb_user_evts[0]["source"] == "joint_move"
    finally:
        await encounter.shutdown()
        await transit.stop()
        await db.close()


# ---------------------------------------------------------------------------
# 5. Joint-Move Safety Guards (Third Room, Already At Target, Asleep, Recall, Phone)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_joint_move_safety_guards_third_room_user_already_at_target_asleep_and_recalled(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="guards", walk_seconds_per_hop=5.0)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0)
    map_svc = MapService(db=db, settings=settings, ws_hub=ws_hub, transit_service=transit)
    sched_svc = ScheduleService(
        db=db,
        settings=settings,
        llm_client=None,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    sched_svc.set_map_service(map_svc)
    assert sched_svc.map_service is map_svc

    try:
        target_date = "2026-12-29"
        fixed_now = datetime(2026, 12, 29, 14, 20, tzinfo=TZ)
        await _seed_24h_schedule(db, "char_a", target_date)

        trig_id = await _insert_message(
            db,
            sender_type="user",
            sender_id="user",
            content="我牵你去客厅吧",
            visible_char_ids=["char_a"],
        )
        rep_id = await _insert_message(
            db,
            sender_type="character",
            sender_id="char_a",
            content="好呀！",
            visible_char_ids=["char_a"],
        )

        # 5a. Third-room guard: user moved to home_kitchen while char_a tries joint move bedroom -> home_living
        await db.set_config("user_room_id", "home_kitchen")
        ws_hub.clear()
        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            caplog.clear()
            res_third = await sched_svc.apply_immediate_chat_move(
                "char_a",
                "home_living",
                user_room_id="home_char_a_bedroom",
                channel="in_person",
                trigger_message_id=trig_id,
                reply_message_id=rep_id,
                together=True,
                now=fixed_now,
            )
        assert res_third["moved"] is False
        assert res_third["joint_move"] is False
        assert res_third["user_moved"] is False
        assert res_third["skipped_reason"] == "user_moved_elsewhere"
        assert any("user_moved_elsewhere" in rec.message for rec in caplog.records)
        assert await db.get_config("user_room_id") == "home_kitchen"
        st_a = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_a is not None and st_a["room_id"] == "home_char_a_bedroom"
        assert ws_hub.by_type("user.moved") == []

        # 5b. Asleep character guard
        await db.set_config("user_room_id", "home_char_a_bedroom")
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = 'char_a'"
        )
        res_asleep = await sched_svc.apply_immediate_chat_move(
            "char_a",
            "home_living",
            user_room_id="home_char_a_bedroom",
            channel="in_person",
            trigger_message_id=trig_id,
            reply_message_id=rep_id,
            together=True,
            now=fixed_now,
        )
        assert res_asleep["moved"] is False
        assert res_asleep["skipped_reason"] == "character_asleep"
        assert await db.get_config("user_room_id") == "home_char_a_bedroom"
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake' WHERE character_id = 'char_a'"
        )

        # 5c. Recalled trigger / reply guard
        recalled_trig = await _insert_message(
            db,
            sender_type="user",
            sender_id="user",
            content="撤回的带走消息",
            visible_char_ids=["char_a"],
            recalled_at=utc_now_iso(),
        )
        res_recalled_trig = await sched_svc.apply_immediate_chat_move(
            "char_a",
            "home_living",
            user_room_id="home_char_a_bedroom",
            channel="in_person",
            trigger_message_id=recalled_trig,
            reply_message_id=rep_id,
            together=True,
            now=fixed_now,
        )
        assert res_recalled_trig["moved"] is False
        assert res_recalled_trig["skipped_reason"] == "trigger_message_recalled"

        recalled_rep = await _insert_message(
            db,
            sender_type="character",
            sender_id="char_a",
            content="撤回的回复",
            visible_char_ids=["char_a"],
            recalled_at=utc_now_iso(),
        )
        res_recalled_rep = await sched_svc.apply_immediate_chat_move(
            "char_a",
            "home_living",
            user_room_id="home_char_a_bedroom",
            channel="in_person",
            trigger_message_id=trig_id,
            reply_message_id=recalled_rep,
            together=True,
            now=fixed_now,
        )
        assert res_recalled_rep["moved"] is False
        assert res_recalled_rep["skipped_reason"] == "reply_message_recalled"
        assert await db.get_config("user_room_id") == "home_char_a_bedroom"

        # 5d. User already switched to target room -> advance character immediately WITHOUT re-moving user
        await db.set_config("user_room_id", "home_living")
        ws_hub.clear()
        res_already = await sched_svc.apply_immediate_chat_move(
            "char_a",
            "home_living",
            user_room_id="home_living",
            channel="in_person",
            trigger_message_id=trig_id,
            reply_message_id=rep_id,
            together=True,
            now=fixed_now,
        )
        assert res_already["moved"] is True
        assert res_already["joint_move"] is True
        assert res_already["user_moved"] is False
        assert ws_hub.by_type("user.moved") == []
        assert len(ws_hub.by_type("character.moved")) == 1
        assert ws_hub.by_type("character.moved")[0]["source"] == "joint_move"
        st_a2 = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_a2 is not None and st_a2["room_id"] == "home_living"

        # 5e. Phone channel ignores together=True and executes solo move (user stays put)
        await db.execute_write(
            "UPDATE character_states SET room_id = 'cafe_window' WHERE character_id = 'char_a'"
        )
        await db.set_config("user_room_id", "home_living")
        ws_hub.clear()
        res_phone = await sched_svc.apply_immediate_chat_move(
            "char_a",
            "home_kitchen",
            user_room_id="home_living",
            channel="phone",
            trigger_message_id=trig_id,
            reply_message_id=rep_id,
            together=True,
            now=fixed_now,
        )
        assert res_phone["moved"] is True
        assert res_phone["joint_move"] is False
        assert res_phone["user_moved"] is False
        assert await db.get_config("user_room_id") == "home_living"
        assert ws_hub.by_type("user.moved") == []
    finally:
        await transit.stop()
        await db.close()


# ---------------------------------------------------------------------------
# 6. Path B: schedule_revisor `move_with_user=True` vs Fence 5 & Third-Room Guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_path_b_revisor_move_with_user_true_vs_fence5_false_and_third_room(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="path_b", walk_seconds_per_hop=5.0)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0)
    map_svc = MapService(db=db, settings=settings, ws_hub=ws_hub, transit_service=transit)
    try:
        target_date = "2026-12-29"
        fixed_now = datetime(2026, 12, 29, 14, 20, tzinfo=TZ)
        await _seed_24h_schedule(db, "char_a", target_date)
        await _seed_24h_schedule(db, "char_b", target_date)

        # 6a. move_with_user=False / omitted -> Fence 5 STILL blocks unilateral departure!
        stub_false = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "now",
                            "start_minute": 15,
                            "duration_minutes": 45,
                            "room_id": "home_living",
                            "activity": "和用户一起去客厅看电影",
                            "companion_with": ["user"],
                            "move_with_user": False,
                            "reason": "口头提议去客厅",
                        }
                    ],
                }
            ]
        )
        svc_false = ScheduleService(
            db=db,
            settings=settings,
            llm_client=stub_false,
            ws_hub=ws_hub,
            transit_service=transit,
            map_service=map_svc,
        )
        res_f5 = await svc_false.revise_from_interaction(
            "char_a",
            "等会儿一起去客厅看电影好不好",
            reply_content="再赖一会儿嘛，不抱我不去",
            channel="in_person",
            current_room_id="home_char_a_bedroom",
            now=fixed_now,
        )
        assert res_f5["revised"] is False
        assert res_f5["joint_move"] is False
        assert res_f5["skipped_reason"] == "all_revisions_blocked"
        assert res_f5["skipped"][0]["reason"] == "in_person_companion_no_unilateral_departure"
        assert await db.get_config("user_room_id") == "home_char_a_bedroom"
        assert "move_with_user" in stub_false.calls[0]["system_prompt"]

        # 6b. move_with_user=True -> triggers atomic _execute_joint_room_move!
        ws_hub.clear()
        stub_true = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "now",
                            "start_minute": 15,
                            "duration_minutes": 45,
                            "room_id": "home_living",
                            "activity": "被用户抱着去客厅看电影",
                            "detail_note": "窝在沙发里一起看片",
                            "companion_with": ["user"],
                            "move_with_user": True,
                            "reason": "用户已将林晚抱起一同前往客厅",
                        }
                    ],
                }
            ]
        )
        svc_true = ScheduleService(
            db=db,
            settings=settings,
            llm_client=stub_true,
            ws_hub=ws_hub,
            transit_service=transit,
            map_service=map_svc,
        )
        res_jm = await svc_true.revise_from_interaction(
            "char_a",
            "我直接把你打横抱起，走向客厅沙发",
            reply_content="呀！快放我到沙发上呀～",
            channel="in_person",
            current_room_id="home_char_a_bedroom",
            now=fixed_now,
        )
        assert res_jm["revised"] is True
        assert res_jm["joint_move"] is True
        assert res_jm["user_moved"] is True
        assert res_jm["skipped"] == []
        assert res_jm["transit"] is None

        st_a = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        st_b = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_b'")
        assert st_a is not None and st_a["room_id"] == "home_living"
        assert await db.get_config("user_room_id") == "home_living"
        assert st_b is not None and st_b["room_id"] == "home_char_a_bedroom"
        assert any(e["source"] == "joint_move" for e in ws_hub.by_type("user.moved"))
        assert any(e["source"] == "joint_move" for e in ws_hub.by_type("schedule.updated"))
        assert any(e["source"] == "joint_move" for e in ws_hub.by_type("character.moved"))

        # 6c. move_with_user=True while user switches to a THIRD room mid-LLM -> aborted cleanly
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        await db.set_config("user_room_id", "home_char_a_bedroom")

        async def _switch_user_to_third(_call: dict[str, Any]) -> None:
            await db.set_config("user_room_id", "home_kitchen")

        stub_third = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 14,
                            "timing": "now",
                            "start_minute": 15,
                            "duration_minutes": 45,
                            "room_id": "home_living",
                            "activity": "和用户一起去客厅",
                            "companion_with": ["user"],
                            "move_with_user": True,
                            "reason": "同行前往客厅",
                        }
                    ],
                }
            ],
            on_call=_switch_user_to_third,
        )
        svc_third = ScheduleService(
            db=db,
            settings=settings,
            llm_client=stub_third,
            ws_hub=ws_hub,
            transit_service=transit,
            map_service=map_svc,
        )
        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            caplog.clear()
            res_third = await svc_third.revise_from_interaction(
                "char_a",
                "我拉着你一起去客厅吧",
                reply_content="好呀走吧",
                channel="in_person",
                current_room_id="home_char_a_bedroom",
                now=fixed_now,
            )
        assert res_third["revised"] is False
        assert res_third["joint_move"] is False
        assert res_third["user_moved"] is False
        assert res_third["skipped"][0]["reason"] == "user_moved_elsewhere"
        assert await db.get_config("user_room_id") == "home_kitchen"
        assert any("user_moved_elsewhere" in rec.message for rec in caplog.records)
    finally:
        await transit.stop()
        await db.close()


# ---------------------------------------------------------------------------
# 7. Manual Follow Fixes: 75-Min Default Window & Revisor Post-Write Catch-Up
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_manual_follow_75min_window_and_revisor_post_write_async_race_catchup(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="follow_fixes", walk_seconds_per_hop=0.0)
    map_svc = MapService(db=db, settings=settings, ws_hub=ws_hub)
    try:
        target_date = "2026-12-29"
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={
                14: ("home_char_a_bedroom", "在卧室聊天", "in_progress", 0, "daily_gen", ["user"]),
                15: ("home_living", "和用户一起去客厅看电影", "modified", 0, "user_interaction", ["user"]),
            },
        )
        await _seed_24h_schedule(
            db,
            "char_b",
            target_date,
            overrides={
                14: ("home_char_a_bedroom", "在卧室画画", "in_progress", 0, "daily_gen", []),
                16: ("home_living", "和用户一起去客厅吃下午茶", "modified", 0, "user_interaction", ["user"]),
            },
        )
        fresh_iso = utc_now_iso()
        await db.execute_write(
            "UPDATE schedule_slots SET updated_at = ? WHERE local_date = ? AND hour IN (15, 16)",
            (fresh_iso, target_date),
        )

        # 7a. Default 75-minute window at 14:05:
        # - char_a's 15:00 slot (55m away <= 75m) MUST follow!
        # - char_b's 16:00 slot (115m away > 75m) MUST NOT follow!
        followed = await follow_user_to_room_if_promised(
            db,
            "home_char_a_bedroom",
            "home_living",
            ws_hub=ws_hub,
            settings=settings,
            now=datetime(2026, 12, 29, 14, 5, tzinfo=TZ),
        )
        assert [item["character_id"] for item in followed] == ["char_a"]
        st_a = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        st_b = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_b'")
        assert st_a is not None and st_a["room_id"] == "home_living"
        assert st_b is not None and st_b["room_id"] == "home_char_a_bedroom"

        # 7b. Async 2-5s race catch-up in revise_from_interaction:
        # User clicks home_living DURING the LLM call (before future slot is written), so initial
        # on_user_moved listener sees nothing; once revise_from_interaction writes the 15:00 slot,
        # post-write catch-up detects DB user_room_id == home_living and advances char_a!
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        await db.execute_write("DELETE FROM schedule_slots WHERE character_id = 'char_a'")
        await _seed_24h_schedule(db, "char_a", target_date)
        await db.set_config("user_room_id", "home_char_a_bedroom")

        early_listener_followed: list[list[dict[str, Any]]] = []
        race_now = datetime(2026, 12, 29, 14, 15, tzinfo=TZ)

        async def _on_user_moved_during_llm(old_rid: str | None, new_rid: str) -> None:
            res_early = await svc_race.follow_user_to_room_if_promised(
                old_rid, new_rid, now=race_now
            )
            early_listener_followed.append(res_early)

        async def _user_clicks_living_during_llm(_call: dict[str, Any]) -> None:
            await map_svc.move_user("home_living")

        stub_race = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 15,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "home_living",
                            "activity": "和用户一起去客厅看电影",
                            "companion_with": ["user"],
                            "move_with_user": False,
                            "reason": "约好一起去客厅",
                        }
                    ],
                }
            ],
            on_call=_user_clicks_living_during_llm,
        )
        svc_race = ScheduleService(
            db=db,
            settings=settings,
            llm_client=stub_race,
            ws_hub=ws_hub,
            map_service=map_svc,
        )
        unreg = map_svc.add_user_move_listener(_on_user_moved_during_llm)
        try:
            with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
                caplog.clear()
                res_race = await svc_race.revise_from_interaction(
                    "char_a",
                    "我们待会儿去客厅看电影吧",
                    reply_content="好呀，我收拾一下就一起去客厅",
                    channel="in_person",
                    current_room_id="home_char_a_bedroom",
                    now=race_now,
                )
        finally:
            unreg()

        # Confirm the race actually happened: initial move_user listener returned empty []
        assert early_listener_followed == [[]]
        assert res_race["revised"] is True
        # Post-write catch-up closed the race and moved char_a to home_living!
        st_a_after = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_a_after is not None and st_a_after["room_id"] == "home_living"
        assert any("post-write catch-up" in rec.message for rec in caplog.records)

        # 7c. Reverse guard: phone future schedule to user's room MUST NOT prematurely drag character now!
        await db.execute_write(
            "UPDATE character_states SET room_id = 'cafe_window' WHERE character_id = 'char_a'"
        )
        await db.execute_write("DELETE FROM schedule_slots WHERE character_id = 'char_a'")
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={14: ("cafe_window", "在咖啡馆看书", "in_progress", 0, "daily_gen", [])},
        )
        await db.set_config("user_room_id", "home_living")
        stub_phone_future = _StubLLM(
            [
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 15,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "home_living",
                            "activity": "15点回客厅陪用户",
                            "companion_with": ["user"],
                            "reason": "约好15点回客厅",
                        }
                    ],
                }
            ]
        )
        svc_phone = ScheduleService(
            db=db,
            settings=settings,
            llm_client=stub_phone_future,
            ws_hub=ws_hub,
            map_service=map_svc,
        )
        res_phone_fut = await svc_phone.revise_from_interaction(
            "char_a",
            "你下午3点回客厅找我吧",
            reply_content="好呀，3点回去找你",
            channel="phone",
            now=race_now,
        )
        assert res_phone_fut["revised"] is True
        st_a_phone = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_a_phone is not None and st_a_phone["room_id"] == "cafe_window"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 8. Atomic CAS Guard on move_user & Post-Commit Async Gap in _execute_joint_room_move
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_map_service_move_user_expected_from_room_id_cas_guard(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="move_user_cas")
    map_svc = MapService(db=db, settings=settings, ws_hub=ws_hub)
    listener_calls: list[tuple[str | None, str]] = []

    async def _listener(old_rid: str | None, new_rid: str) -> None:
        listener_calls.append((old_rid, new_rid))

    map_svc.add_user_move_listener(_listener)
    try:
        # User starts in cafe_window
        await db.set_config("user_room_id", "cafe_window")
        map_svc._last_user_enter = ("cafe_window", 1234.5)
        ws_hub.clear()

        # 8a. Expected home_kitchen but DB already changed to cafe_window -> abort cleanly
        with caplog.at_level(logging.INFO, logger="app.world.map_service"):
            caplog.clear()
            res_mismatch = await map_svc.move_user(
                "home_living",
                source="joint_move",
                companion_char_ids=["char_a"],
                companion_names=["林晚"],
                reason="与用户一同前往客厅",
                expected_from_room_id="home_kitchen",
            )
        assert res_mismatch == {
            "user_room_id": "cafe_window",
            "moved": False,
            "skipped_reason": "user_moved_elsewhere",
            "room": None,
            "place": None,
        }
        assert await db.get_config("user_room_id") == "cafe_window"
        assert map_svc._last_user_enter == ("cafe_window", 1234.5)
        assert ws_hub.by_type("user.moved") == []
        assert listener_calls == []
        assert any(
            "move_user aborted by expected_from_room_id CAS mismatch" in rec.message
            for rec in caplog.records
        )

        # 8b. Expected home_kitchen but DB is already at target home_living -> already_in_target_room
        await db.set_config("user_room_id", "home_living")
        map_svc._last_user_enter = ("home_living", 2345.5)
        ws_hub.clear()
        res_already = await map_svc.move_user(
            "home_living",
            source="joint_move",
            expected_from_room_id="home_kitchen",
        )
        assert res_already == {
            "user_room_id": "home_living",
            "moved": False,
            "skipped_reason": "already_in_target_room",
            "room": None,
            "place": None,
        }
        assert await db.get_config("user_room_id") == "home_living"
        assert map_svc._last_user_enter == ("home_living", 2345.5)
        assert ws_hub.by_type("user.moved") == []
        assert listener_calls == []

        # 8c. Matching expected_from_room_id -> succeeds and updates user_room_id + broadcasts
        ws_hub.clear()
        res_ok = await map_svc.move_user(
            "home_kitchen",
            source="joint_move",
            expected_from_room_id="home_living",
        )
        assert res_ok["moved"] is True
        assert res_ok["user_room_id"] == "home_kitchen"
        assert res_ok["room"] is not None and res_ok["place"] is not None
        assert await db.get_config("user_room_id") == "home_kitchen"
        assert len(ws_hub.by_type("user.moved")) == 1
        assert listener_calls == [("home_living", "home_kitchen")]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_joint_move_post_tx_async_gap_cas_preserves_third_room(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, ws_hub = await _setup_world(tmp_path, subdir="joint_move_cas_gap", walk_seconds_per_hop=5.0)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0)
    map_svc = MapService(db=db, settings=settings, ws_hub=ws_hub, transit_service=transit)
    sched_svc = ScheduleService(
        db=db,
        settings=settings,
        llm_client=None,
        ws_hub=ws_hub,
        transit_service=transit,
        map_service=map_svc,
    )
    try:
        target_date = "2026-12-29"
        fixed_now = datetime(2026, 12, 29, 14, 20, tzinfo=TZ)
        await _seed_24h_schedule(db, "char_a", target_date)
        trig_id = await _insert_message(
            db,
            sender_type="user",
            sender_id="user",
            content="我牵你一起去客厅吧",
            visible_char_ids=["char_a"],
        )
        rep_id = await _insert_message(
            db,
            sender_type="character",
            sender_id="char_a",
            content="好呀，一起走吧",
            visible_char_ids=["char_a"],
        )

        # Start a stale walk so cancel_walk runs right AFTER _execute_joint_room_move's DB tx commits
        # and right BEFORE map_service.move_user() is called.
        stale_walk = await transit.start_walk(
            "char_a", "home_char_a_bedroom", "bookstore_terrace", source="schedule"
        )
        assert stale_walk is not None
        orig_cancel_walk = transit.cancel_walk
        race_fired = False

        async def _cancel_walk_with_user_third_room_switch(
            character_id: str,
            *,
            reason: str = "superseded",
            expected_walk_id: str | None = None,
        ) -> bool:
            nonlocal race_fired
            cancelled = await orig_cancel_walk(
                character_id,
                reason=reason,
                expected_walk_id=expected_walk_id,
            )
            if not race_fired:
                race_fired = True
                await map_svc.move_user("cafe_window")
            return cancelled

        transit.cancel_walk = _cancel_walk_with_user_third_room_switch  # type: ignore[method-assign]
        ws_hub.clear()

        with caplog.at_level(logging.INFO, logger="app.world"):
            caplog.clear()
            res = await sched_svc.apply_immediate_chat_move(
                "char_a",
                "home_living",
                user_room_id="home_char_a_bedroom",
                channel="in_person",
                trigger_message_id=trig_id,
                reply_message_id=rep_id,
                together=True,
                now=fixed_now,
            )

        assert race_fired is True
        assert await db.get_config("user_room_id") == "cafe_window"
        assert res["user_moved"] is False
        assert res["joint_move"] is False
        assert res["skipped_reason"] == "user_moved_elsewhere"
        joint_user_evts = [
            e for e in ws_hub.by_type("user.moved") if e.get("source") == "joint_move"
        ]
        assert joint_user_evts == []
        assert any(
            "expected_from_room_id CAS mismatch" in rec.message for rec in caplog.records
        )

        # Verify map_service=None DB fallback path also enforces atomic CAS in the same async gap
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        await db.set_config("user_room_id", "home_char_a_bedroom")
        stale_walk2 = await transit.start_walk(
            "char_a", "home_char_a_bedroom", "bookstore_terrace", source="schedule"
        )
        assert stale_walk2 is not None
        race_fired = False
        ws_hub.clear()

        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            caplog.clear()
            res_fb = await apply_immediate_chat_move(
                db,
                "char_a",
                "home_living",
                user_room_id="home_char_a_bedroom",
                channel="in_person",
                trigger_message_id=trig_id,
                reply_message_id=rep_id,
                ws_hub=ws_hub,
                transit_service=transit,
                settings=settings,
                now=fixed_now,
                together=True,
                map_service=None,
            )

        assert race_fired is True
        assert await db.get_config("user_room_id") == "cafe_window"
        assert res_fb["user_moved"] is False
        assert res_fb["joint_move"] is False
        assert res_fb["skipped_reason"] == "user_moved_elsewhere"
        joint_user_evts_fb = [
            e for e in ws_hub.by_type("user.moved") if e.get("source") == "joint_move"
        ]
        assert joint_user_evts_fb == []
        assert any("fallback user move aborted by CAS mismatch" in rec.message for rec in caplog.records)

        # Verify legacy map_service stub without expected_from_room_id kwarg still works
        class _LegacyMapStub:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def move_user(self, room_id: str) -> dict[str, Any]:
                self.calls.append(room_id)
                await db.set_config("user_room_id", room_id)
                return {"user_room_id": room_id}

        legacy_stub = _LegacyMapStub()
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        await db.set_config("user_room_id", "home_char_a_bedroom")
        transit.cancel_walk = orig_cancel_walk  # type: ignore[method-assign]
        res_legacy = await apply_immediate_chat_move(
            db,
            "char_a",
            "home_living",
            user_room_id="home_char_a_bedroom",
            channel="in_person",
            trigger_message_id=trig_id,
            reply_message_id=rep_id,
            ws_hub=ws_hub,
            transit_service=transit,
            settings=settings,
            now=fixed_now,
            together=True,
            map_service=legacy_stub,
        )
        assert legacy_stub.calls == ["home_living"]
        assert res_legacy["user_moved"] is True
        assert res_legacy["joint_move"] is True
        assert res_legacy["skipped_reason"] is None
    finally:
        await transit.stop()
        await db.close()
