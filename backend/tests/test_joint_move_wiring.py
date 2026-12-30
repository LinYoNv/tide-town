"""End-to-end wiring and integration tests for v1.5.0 joint move (`together=True` + `map_service`).

Verifies real FastAPI `create_app` / `lifespan` wiring, `TurnOrchestrator` streaming `<move ... together="true" />`
handling, backward-compatible `_accepts_kwarg` dispatch to `apply_immediate_chat_move`, redundant
`schedule_revisor` skipping (and future-cue preservation), and multi-character in-person room loops
after a peer completes a `joint_move` with the user.

Only external LLM responses use explicit `[STUB: LLM]` doubles; SQLite, migrations, TimelineService,
PromptComposer, MapService, ScheduleService, TurnOrchestrator, and FastAPI lifespan all run for real.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from fastapi.testclient import TestClient

from app.chat.air_coordinator import AirDecision, FollowupDecision
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.main import create_app
from app.prompt.composer import PromptComposer
from app.world.map_service import MapService
from app.world.schedule_service import ScheduleService
from app.world.transit_service import CharacterTransitService

TEST_PASSWORD = "V150JointMoveWire!2026"


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any], **_kwargs: Any) -> int:
        self.events.append((event_type, dict(payload)))
        return 1

    def events_of(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]


@dataclass
class _StubLLMResult:
    content: str
    trace_id: str = "stub_trace_001"
    thought_content: str | None = None
    raw_reasoning: str | None = None


class _StubLLMClient:
    """[STUB: LLM] Deterministic streaming + completion double for external model calls."""

    def __init__(self) -> None:
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []
        self._stream_handler: Any = None

    def set_stream_handler(self, fn: Any) -> None:
        self._stream_handler = fn

    async def stream_chat(
        self,
        *,
        purpose: str = "chat_main",
        system_prompt: str = "",
        messages: list[dict[str, Any]] | None = None,
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
        **_extra: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        call_info = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": list(messages or []),
            "manifest": dict(manifest or {}),
            "character_id": character_id,
        }
        self.stream_calls.append(call_info)

        async def _gen() -> AsyncIterator[dict[str, Any]]:
            if callable(self._stream_handler):
                chunks = self._stream_handler(call_info, cancel_event)
                if hasattr(chunks, "__aiter__"):
                    async for item in chunks:
                        yield item
                    return
                for item in chunks:
                    yield item
                return
            yield {"type": "content_delta", "delta": "嗯嗯，我知道啦。", "trace_id": "stub_stream"}
            yield {"type": "done", "trace_id": "stub_stream"}

        return _gen()

    async def complete(
        self,
        *,
        purpose: str = "utility_default",
        system_prompt: str = "",
        messages: list[dict[str, Any]] | None = None,
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        **_extra: Any,
    ) -> _StubLLMResult:
        self.complete_calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": list(messages or []),
                "manifest": dict(manifest or {}),
                "character_id": character_id,
            }
        )
        return _StubLLMResult(content="{}", trace_id=f"stub_{purpose}_{len(self.complete_calls)}")


async def _init_wiring_env(tmp_path: Path, *, subdir: str = "joint_wire") -> dict[str, Any]:
    settings = Settings(
        data_dir=tmp_path / subdir,
        admin_password=TEST_PASSWORD,
        walk_seconds_per_hop=0.0,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    await db.set_config("system_timezone", "Asia/Shanghai")
    await db.set_config("user_persona", {"name": "旅人", "description": "潮汐小镇居民"})
    await db.set_config("user_room_id", "home_char_a_bedroom")
    await db.set_config("multi_char_reply_mode", "serial")

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (
              id, name, aliases_json, short_bio, persona_text, default_routine_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES
              ('char_a', '林晚', '["晚晚"]', '温柔的室友', '你是林晚，语气温柔自然。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?),
              ('char_b', '苏禾', '["小禾"]', '元气画手室友', '你是苏禾，开朗随和。',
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
              ('char_a', 'home_char_a_bedroom', '在卧室整理画册', 'planned', 'awake', 1, ?, ?),
              ('char_b', 'home_char_a_bedroom', '在卧室窗边听歌', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso),
        )

    ws_hub = _RecordingWSHub()
    llm_client = _StubLLMClient()
    timeline_service = TimelineService(db=db, settings=settings)
    transit_service = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.0)
    map_service = MapService(db=db, settings=settings, ws_hub=ws_hub, transit_service=transit_service)
    schedule_service = ScheduleService(
        db=db,
        settings=settings,
        llm_client=llm_client,
        ws_hub=ws_hub,
        transit_service=transit_service,
    )
    set_sched_map = getattr(schedule_service, "set_map_service", None)
    if callable(set_sched_map):
        set_sched_map(map_service)
    else:
        setattr(schedule_service, "map_service", map_service)

    prompt_composer = PromptComposer(
        db=db,
        settings=settings,
        timeline_service=timeline_service,
        schedule_service=schedule_service,
        transit_service=transit_service,
        map_service=map_service,
    )
    orchestrator = TurnOrchestrator(
        db=db,
        settings=settings,
        llm_client=llm_client,
        prompt_composer=prompt_composer,
        timeline_service=timeline_service,
        schedule_service=schedule_service,
        ws_hub=ws_hub,
        transit_service=transit_service,
        map_service=map_service,
    )
    return {
        "settings": settings,
        "db": db,
        "ws_hub": ws_hub,
        "llm_client": llm_client,
        "timeline_service": timeline_service,
        "transit_service": transit_service,
        "map_service": map_service,
        "schedule_service": schedule_service,
        "prompt_composer": prompt_composer,
        "orchestrator": orchestrator,
    }


async def _teardown_wiring_env(env: dict[str, Any]) -> None:
    await env["orchestrator"].flush_post_turn_tasks(timeout=2.0)
    await env["transit_service"].stop()
    await env["db"].close()


# ---------------------------------------------------------------------------
# 1. FastAPI create_app / lifespan wiring: map_service & _on_user_moved
# ---------------------------------------------------------------------------


def test_create_app_lifespan_wires_map_service_into_schedule_and_orchestrator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    settings = Settings(
        data_dir=tmp_path / "lifespan_joint_wire",
        admin_password=TEST_PASSWORD,
        walk_seconds_per_hop=0.0,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200

        container = app.state.container
        assert container.map_service is not None
        assert container.schedule_service is not None
        assert container.turn_orchestrator is not None

        # Lifespan MUST wire the exact shared MapService instance into both services.
        assert container.schedule_service.map_service is container.map_service
        assert container.turn_orchestrator.map_service is container.map_service

        # TurnOrchestrator.set_map_service updates the bound instance cleanly.
        sentinel_map = object()
        container.turn_orchestrator.set_map_service(sentinel_map)
        assert container.turn_orchestrator.map_service is sentinel_map
        container.turn_orchestrator.set_map_service(container.map_service)
        assert container.turn_orchestrator.map_service is container.map_service

        # Verify _on_user_moved listener invokes follow_user_to_room_if_promised without
        # hardcoding an explicit promise_window_minutes (so ScheduleService's default applies).
        follow_calls: list[dict[str, Any]] = []
        orig_follow = container.schedule_service.follow_user_to_room_if_promised

        async def _spy_follow(
            old_room_id: str | None,
            new_room_id: str,
            **kwargs: Any,
        ) -> list[dict[str, Any]]:
            follow_calls.append(
                {
                    "old_room_id": old_room_id,
                    "new_room_id": new_room_id,
                    "kwargs": dict(kwargs),
                }
            )
            return []

        container.schedule_service.follow_user_to_room_if_promised = _spy_follow
        try:
            portal = client.portal
            assert portal is not None
            portal.call(container.db.set_config, "user_room_id", "home_char_a_bedroom")
            portal.call(container.map_service.move_user, "home_living")
        finally:
            container.schedule_service.follow_user_to_room_if_promised = orig_follow

        assert len(follow_calls) == 1
        assert follow_calls[0]["old_room_id"] == "home_char_a_bedroom"
        assert follow_calls[0]["new_room_id"] == "home_living"
        assert follow_calls[0]["kwargs"]["ws_hub"] is container.ws_hub
        assert follow_calls[0]["kwargs"]["transit_service"] is container.transit_service
        assert "promise_window_minutes" not in follow_calls[0]["kwargs"]


# ---------------------------------------------------------------------------
# 2. Streaming <move room="home_living" together="true" /> wiring
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_turn_orchestrator_streaming_joint_move_strips_tag_passes_together_and_skips_revisor(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = await _init_wiring_env(tmp_path, subdir="stream_joint_move")
    try:
        db: Database = env["db"]
        llm: _StubLLMClient = env["llm_client"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        schedule_service: ScheduleService = env["schedule_service"]
        map_service: MapService = env["map_service"]

        move_calls: list[dict[str, Any]] = []
        revisor_calls: list[dict[str, Any]] = []

        async def _spy_apply_move(
            character_id: str,
            raw_target_room: str,
            *,
            user_room_id: str | None = None,
            channel: str | None = None,
            trigger_message_id: int | None = None,
            reply_message_id: int | None = None,
            user_text: str = "",
            reply_text: str = "",
            ws_hub: Any = None,
            transit_service: Any = None,
            together: bool = False,
            map_service: Any = None,
        ) -> dict[str, Any]:
            move_calls.append(
                {
                    "character_id": character_id,
                    "raw_target_room": raw_target_room,
                    "user_room_id": user_room_id,
                    "channel": channel,
                    "trigger_message_id": trigger_message_id,
                    "reply_message_id": reply_message_id,
                    "user_text": user_text,
                    "reply_text": reply_text,
                    "together": together,
                    "map_service": map_service,
                }
            )
            return {
                "moved": True,
                "joint_move": True,
                "user_moved": True,
                "from_room_id": "home_char_a_bedroom",
                "target_room_id": "home_living",
                "applied": [{"room_id": "home_living", "room_name": "客厅"}],
                "skipped_reason": None,
                "transit": None,
                "moved_event": None,
            }

        async def _spy_revise(*args: Any, **kwargs: Any) -> dict[str, Any]:
            revisor_calls.append({"args": args, "kwargs": dict(kwargs)})
            return {"revised": False, "skipped_reason": "spy"}

        schedule_service.apply_immediate_chat_move = _spy_apply_move  # type: ignore[method-assign]
        schedule_service.revise_from_interaction = _spy_revise  # type: ignore[method-assign]

        # Split `<move room="home_living" together="true" />` across multiple stream chunks
        llm.set_stream_handler(
            lambda _info, _cancel: [
                {"type": "content_delta", "delta": "好呀，我们一起去客厅吧！\n<m", "trace_id": "tr_jm_1"},
                {"type": "content_delta", "delta": 'ove room="home_living" ', "trace_id": "tr_jm_1"},
                {"type": "content_delta", "delta": 'together="true" />', "trace_id": "tr_jm_1"},
                {"type": "done", "trace_id": "tr_jm_1"},
            ]
        )

        with caplog.at_level(logging.INFO, logger="app.chat.turn_orchestrator"):
            caplog.clear()
            run, queue = await orchestrator.start_send_turn(
                channel="in_person",
                room_key="room:home_char_a_bedroom",
                room_id="home_char_a_bedroom",
                visible_char_ids=["char_a"],
                content="（牵起你的手）走，我们一起去客厅看电影",
            )
            sse_events: list[dict[str, Any]] = []
            async for evt in orchestrator.iter_run_events(run, queue):
                sse_events.append(evt)
            await orchestrator.flush_post_turn_tasks(timeout=2.0)

        # 1) Streamed deltas & persisted reply MUST strip `<move ... together="true" />` cleanly
        streamed_text = "".join(
            str(e.get("delta") or "") for e in sse_events if e.get("type") == "content_delta"
        )
        assert streamed_text.strip() == "好呀，我们一起去客厅吧！"
        assert "<move" not in streamed_text.lower()
        assert "together=" not in streamed_text.lower()

        saved_row = await db.fetchone(
            """
            SELECT content FROM timeline_messages
            WHERE room_key = 'room:home_char_a_bedroom' AND sender_type = 'character'
            ORDER BY seq DESC LIMIT 1
            """
        )
        assert saved_row is not None
        assert saved_row["content"] == "好呀，我们一起去客厅吧！"

        # 2) apply_immediate_chat_move MUST receive together=True and map_service
        assert len(move_calls) == 1
        call = move_calls[0]
        assert call["character_id"] == "char_a"
        assert call["raw_target_room"] == "home_living"
        assert call["channel"] == "in_person"
        assert call["user_room_id"] == "home_char_a_bedroom"
        assert call["together"] is True
        assert call["map_service"] is map_service

        # 3) Structured log MUST explicitly record together=True and user_moved=True
        assert any(
            "Immediate <move> tag applied" in rec.message
            and "together=True" in rec.message
            and "user_moved=True" in rec.message
            for rec in caplog.records
        )

        # 4) Redundant schedule_revisor MUST be skipped when no future time / promise cue exists
        assert len(revisor_calls) == 0
    finally:
        await _teardown_wiring_env(env)


# ---------------------------------------------------------------------------
# 3. joint_move=True skip-revisor semantics & future-cue preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_joint_move_flag_skips_revisor_alone_and_keeps_revisor_with_future_cue(
    tmp_path: Path,
) -> None:
    env = await _init_wiring_env(tmp_path, subdir="joint_move_revisor")
    try:
        llm: _StubLLMClient = env["llm_client"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        schedule_service: ScheduleService = env["schedule_service"]

        revisor_calls: list[dict[str, Any]] = []

        async def _spy_apply_joint_only(
            character_id: str,
            raw_target_room: str,
            *,
            together: bool = False,
            map_service: Any = None,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            assert together is True
            assert map_service is env["map_service"]
            # Even if `moved` were False, `joint_move=True` MUST mark immediate_move_applied=True.
            return {
                "moved": False,
                "joint_move": True,
                "user_moved": True,
                "from_room_id": "home_char_a_bedroom",
                "target_room_id": raw_target_room,
                "applied": [],
                "skipped_reason": None,
                "transit": None,
            }

        async def _spy_revise(*args: Any, **kwargs: Any) -> dict[str, Any]:
            revisor_calls.append({"args": args, "kwargs": dict(kwargs)})
            return {"revised": False, "skipped_reason": "spy"}

        schedule_service.apply_immediate_chat_move = _spy_apply_joint_only  # type: ignore[method-assign]
        schedule_service.revise_from_interaction = _spy_revise  # type: ignore[method-assign]

        # 3a) No future cue -> schedule_revisor skipped via joint_move=True
        llm.set_stream_handler(
            lambda _info, _c: [
                {"type": "content_delta", "delta": '走吧去客厅~<move room="home_living" together="true" />'},
                {"type": "done"},
            ]
        )
        run1, q1 = await orchestrator.start_send_turn(
            channel="in_person",
            room_key="room:home_char_a_bedroom",
            room_id="home_char_a_bedroom",
            visible_char_ids=["char_a"],
            content="（拉着你的手）现在一起去客厅",
        )
        async for _ in orchestrator.iter_run_events(run1, q1):
            pass
        await orchestrator.flush_post_turn_tasks(timeout=2.0)
        assert len(revisor_calls) == 0

        # 3b) Explicit future time cue -> schedule_revisor MUST still run alongside joint_move=True
        llm.set_stream_handler(
            lambda _info, _c: [
                {
                    "type": "content_delta",
                    "delta": '好呀先去客厅，晚上8点再一起去咖啡馆！<move room="home_living" together="true" />',
                },
                {"type": "done"},
            ]
        )
        run2, q2 = await orchestrator.start_send_turn(
            channel="in_person",
            room_key="room:home_char_a_bedroom",
            room_id="home_char_a_bedroom",
            visible_char_ids=["char_a"],
            content="先一起去客厅，晚上8点再去咖啡馆",
        )
        async for _ in orchestrator.iter_run_events(run2, q2):
            pass
        await orchestrator.flush_post_turn_tasks(timeout=2.0)
        assert len(revisor_calls) == 1
    finally:
        await _teardown_wiring_env(env)


# ---------------------------------------------------------------------------
# 4. Backward compatibility when apply_immediate_chat_move omits new kwargs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_turn_orchestrator_defensive_accepts_kwarg_for_legacy_apply_move_signature(
    tmp_path: Path,
) -> None:
    env = await _init_wiring_env(tmp_path, subdir="legacy_apply_sig")
    try:
        llm: _StubLLMClient = env["llm_client"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        schedule_service: ScheduleService = env["schedule_service"]

        legacy_calls: list[dict[str, Any]] = []

        async def _legacy_apply_move(
            character_id: str,
            raw_target_room: str,
            *,
            user_room_id: str | None = None,
            channel: str | None = None,
            trigger_message_id: int | None = None,
            reply_message_id: int | None = None,
            user_text: str = "",
            reply_text: str = "",
            ws_hub: Any = None,
            transit_service: Any = None,
        ) -> dict[str, Any]:
            # Deliberately does NOT accept `together` or `map_service`
            legacy_calls.append(
                {
                    "character_id": character_id,
                    "raw_target_room": raw_target_room,
                    "channel": channel,
                }
            )
            return {
                "moved": True,
                "from_room_id": "home_char_a_bedroom",
                "target_room_id": raw_target_room,
                "applied": [],
                "skipped_reason": None,
                "transit": None,
            }

        schedule_service.apply_immediate_chat_move = _legacy_apply_move  # type: ignore[method-assign]
        llm.set_stream_handler(
            lambda _info, _c: [
                {"type": "content_delta", "delta": '一起走吧！<move room="home_living" together="true" />'},
                {"type": "done"},
            ]
        )

        run, queue = await orchestrator.start_send_turn(
            channel="in_person",
            room_key="room:home_char_a_bedroom",
            room_id="home_char_a_bedroom",
            visible_char_ids=["char_a"],
            content="我们去客厅吧",
        )
        async for _ in orchestrator.iter_run_events(run, queue):
            pass
        await orchestrator.flush_post_turn_tasks(timeout=2.0)

        assert len(legacy_calls) == 1
        assert legacy_calls[0]["raw_target_room"] == "home_living"
    finally:
        await _teardown_wiring_env(env)


# ---------------------------------------------------------------------------
# 5. Multi-character in-person continuous reply loop after joint_move
# ---------------------------------------------------------------------------


class _FakeMultiCharAirCoordinator:
    """Deterministic AirCoordinator test double to drive serial initial + followup paths."""

    def __init__(self, targets: list[str], *, followup_next: str | None = None) -> None:
        self._targets = list(targets)
        self._followup_next = followup_next
        self.followup_decide_calls: int = 0
        self.blackboard_calls: int = 0

    def reset_bot_chain(self, _room_key: str) -> None:
        pass

    async def decide_speakers(self, **_kwargs: Any) -> AirDecision:
        return AirDecision(
            targets=list(self._targets),
            level=1,
            reason="test_multi_char",
            followup=bool(self._followup_next),
        )

    async def build_shared_blackboard(self, _room_key: str, _char_ids: list[str]) -> Any:
        self.blackboard_calls += 1
        return None

    async def load_relay_config(self) -> dict[str, Any]:
        return {
            "max_bot_chain": 2,
            "allow_banter": True,
            "per_char_cap": 2,
            "followup_mode": "rule",
        }

    async def resolve_profiles(self, char_ids: list[str], **_kwargs: Any) -> list[Any]:
        @dataclass
        class _Prof:
            id: str
            name: str

        return [_Prof(id=cid, name=cid) for cid in char_ids]

    async def collect_initial_followup_queue(self, **_kwargs: Any) -> list[str]:
        return []

    def get_cached_blackboard(self, _room_key: str) -> None:
        return None

    def record_followup_hop(self, _room_key: str, _hop: int) -> None:
        pass

    async def decide_followup_speaker(self, **_kwargs: Any) -> FollowupDecision:
        self.followup_decide_calls += 1
        if self.followup_decide_calls == 1 and self._followup_next:
            return FollowupDecision(
                next_char_id=self._followup_next,
                style="add_on",
                path="rule",
                reason="test_followup",
                latency_ms=1,
            )
        return FollowupDecision(
            next_char_id=None,
            style="add_on",
            path="rule",
            reason="done",
            latency_ms=1,
        )


@pytest.mark.asyncio
async def test_multi_char_in_person_serial_and_followup_after_joint_move_stay_clean_and_logged(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Part A: Initial serial targets [char_a, char_b]; char_a performs joint_move with user ->
    # char_b finishes cleanly with transition context & no old-room crash, and followup relay is skipped.
    env = await _init_wiring_env(tmp_path, subdir="multi_char_serial_jm")
    try:
        db: Database = env["db"]
        llm: _StubLLMClient = env["llm_client"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        schedule_service: ScheduleService = env["schedule_service"]
        map_service: MapService = env["map_service"]

        fake_air = _FakeMultiCharAirCoordinator(targets=["char_a", "char_b"], followup_next="char_a")
        orchestrator.air_coordinator = fake_air

        async def _real_effect_joint_move(
            character_id: str,
            raw_target_room: str,
            *,
            together: bool = False,
            map_service: Any = None,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            if together and character_id == "char_a":
                await db.execute_write(
                    "UPDATE character_states SET room_id = ? WHERE character_id = ?",
                    (raw_target_room, character_id),
                )
                if map_service is not None:
                    await map_service.move_user(raw_target_room)
                return {
                    "moved": True,
                    "joint_move": True,
                    "user_moved": True,
                    "from_room_id": "home_char_a_bedroom",
                    "target_room_id": raw_target_room,
                    "applied": [{"room_id": raw_target_room, "room_name": "客厅"}],
                    "skipped_reason": None,
                    "transit": None,
                }
            return {
                "moved": False,
                "joint_move": False,
                "user_moved": False,
                "from_room_id": "home_char_a_bedroom",
                "target_room_id": raw_target_room,
                "applied": [],
                "skipped_reason": "noop",
                "transit": None,
            }

        schedule_service.apply_immediate_chat_move = _real_effect_joint_move  # type: ignore[method-assign]

        def _stream_serial(info: dict[str, Any], _c: Any) -> list[dict[str, Any]]:
            if info["character_id"] == "char_a":
                return [
                    {"type": "content_delta", "delta": '好呀走吧！<move room="home_living" together="true" />'},
                    {"type": "done"},
                ]
            return [
                {"type": "content_delta", "delta": "你们先去客厅吧，我整理完马上来~"},
                {"type": "done"},
            ]

        llm.set_stream_handler(_stream_serial)

        with caplog.at_level(logging.INFO, logger="app.chat.turn_orchestrator"):
            caplog.clear()
            run, queue = await orchestrator.start_send_turn(
                channel="in_person",
                room_key="room:home_char_a_bedroom",
                room_id="home_char_a_bedroom",
                visible_char_ids=["char_a", "char_b"],
                content="（牵起林晚）我们先去客厅看电影啦",
            )
            evts: list[dict[str, Any]] = []
            async for evt in orchestrator.iter_run_events(run, queue):
                evts.append(evt)
            await orchestrator.flush_post_turn_tasks(timeout=2.0)

        # No error events emitted; both initial speakers persisted cleanly
        assert not [e for e in evts if e.get("type") == "error"]
        char_msgs = await db.fetchall(
            """
            SELECT sender_id, content FROM timeline_messages
            WHERE room_key = 'room:home_char_a_bedroom' AND sender_type = 'character'
            ORDER BY seq ASC
            """
        )
        assert [(r["sender_id"], r["content"]) for r in char_msgs] == [
            ("char_a", "好呀走吧！"),
            ("char_b", "你们先去客厅吧，我整理完马上来~"),
        ]
        # User and char_a are now in home_living; char_b remained cleanly in bedroom
        assert await db.get_config("user_room_id") == "home_living"
        st_a = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        st_b = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_b'")
        assert st_a is not None and st_a["room_id"] == "home_living"
        assert st_b is not None and st_b["room_id"] == "home_char_a_bedroom"

        # char_b's prompt received the truthful joint-move transition note (with substituted user name)
        char_b_calls = [c for c in llm.stream_calls if c["character_id"] == "char_b"]
        assert len(char_b_calls) == 1
        assert "已与旅人一同动身前往「客厅」" in char_b_calls[0]["system_prompt"]

        # Followup relay MUST be skipped in the old room after joint_move
        assert fake_air.followup_decide_calls == 0
        assert any("after prior joint_move by char=char_a" in rec.message for rec in caplog.records)
        assert any("Skipping in-person followup relay" in rec.message for rec in caplog.records)
    finally:
        await _teardown_wiring_env(env)

    # Part B: Followup speaker performs joint_move -> relay stops immediately without extra hops
    env_fu = await _init_wiring_env(tmp_path, subdir="multi_char_followup_jm")
    try:
        db_fu: Database = env_fu["db"]
        llm_fu: _StubLLMClient = env_fu["llm_client"]
        orch_fu: TurnOrchestrator = env_fu["orchestrator"]
        sched_fu: ScheduleService = env_fu["schedule_service"]

        fake_air_fu = _FakeMultiCharAirCoordinator(targets=["char_a"], followup_next="char_b")
        orch_fu.air_coordinator = fake_air_fu

        async def _fu_joint_move(
            character_id: str,
            raw_target_room: str,
            *,
            together: bool = False,
            map_service: Any = None,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            await db_fu.execute_write(
                "UPDATE character_states SET room_id = ? WHERE character_id = ?",
                (raw_target_room, character_id),
            )
            if map_service is not None:
                await map_service.move_user(raw_target_room)
            return {
                "moved": True,
                "joint_move": bool(together),
                "user_moved": bool(together),
                "from_room_id": "home_char_a_bedroom",
                "target_room_id": raw_target_room,
                "applied": [{"room_id": raw_target_room, "room_name": "客厅"}],
                "skipped_reason": None,
                "transit": None,
            }

        sched_fu.apply_immediate_chat_move = _fu_joint_move  # type: ignore[method-assign]

        def _stream_fu(info: dict[str, Any], _c: Any) -> list[dict[str, Any]]:
            if info["character_id"] == "char_a":
                return [
                    {"type": "content_delta", "delta": "我还有两页没看完，让小禾陪你先去吧"},
                    {"type": "done"},
                ]
            return [
                {"type": "content_delta", "delta": '那我陪你先去客厅吧！<move room="home_living" together="true" />'},
                {"type": "done"},
            ]

        llm_fu.set_stream_handler(_stream_fu)

        with caplog.at_level(logging.INFO, logger="app.chat.turn_orchestrator"):
            caplog.clear()
            run_fu, q_fu = await orch_fu.start_send_turn(
                channel="in_person",
                room_key="room:home_char_a_bedroom",
                room_id="home_char_a_bedroom",
                visible_char_ids=["char_a", "char_b"],
                content="谁先陪我去客厅看看电影？",
            )
            async for _ in orch_fu.iter_run_events(run_fu, q_fu):
                pass
            await orch_fu.flush_post_turn_tasks(timeout=2.0)

        # decide_followup_speaker called ONCE (selected char_b); NEVER called a 2nd time after char_b's joint_move!
        assert fake_air_fu.followup_decide_calls == 1
        assert await db_fu.get_config("user_room_id") == "home_living"
        assert any("Stopping in-person followup relay" in rec.message for rec in caplog.records)
    finally:
        await _teardown_wiring_env(env_fu)
