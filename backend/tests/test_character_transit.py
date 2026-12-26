"""Comprehensive tests for the character walking transit system (T1–T5 + config/conftest).

Coverage:
- Config & conftest: ``RP_TOWN_WALK_SECONDS_PER_HOP`` defaults to ``"0"`` in tests via
  ``tests/conftest.py`` (keeping legacy ``create_app()`` tests green), preserves the
  production default ``5.0`` when unset, supports ``monkeypatch.setenv`` overrides, and
  logs warnings on invalid values.
- T1: Hop-count formula & corridor/stairs/town-road waypoints (0/1/2/3/4/5 hops,
  ``home 1f``/``2f`` non-wall-clipping corridors, stairs, cross-building town road,
  and ``max_hops`` clamping).
- T2: Real timed walking lifecycle, immediate wakeup (``asleep -> awake``) while
  keeping ``character_states.room_id`` at origin until arrival, WS ``character.walking``
  / ``character.moved(via_walk=True, final_room_id=...)``, and ``transit`` passthrough
  across ``/api/map/town``, ``/api/map/places/{id}``, ``/api/characters``, and
  ``/api/town/digest``.
- T3: Mid-walk rerouting (indoor & town-road) cancelling stale timers from interpolated
  positions with zero stale overwrites + ``BackgroundLifeScheduler.run_minute_sync_tick``
  anti-race protection (never teleports or restarts an active walk heading to the same
  active slot destination).
- T4: User 0ms instant teleport (``POST /api/map/move-user`` / ``MapService.move_user``),
  push-door early arrival on ``in_person`` chat even with ``visible_char_ids=[]``
  (DB commits immediately + ``character.moved(early_arrival=True)``, no 400 empty-room
  error; empty message 400 does not cut short walk), and ``phone`` chat while a
  character is walking out of the user's room (no 409 and does not interrupt walk).
- T5: All schedule entrypoints (``ScheduleService.revise_from_interaction``
  ``[STUB: LLM]``, ``patch_slot``, ``split_hour``/``merge_hour``,
  ``POST /api/schedule/invite`` recommending ``in_person`` when heading to user's room)
  and ``PUT /api/characters/{id}`` manual ``room_id`` override cancelling active walk.

All SQLite (v7), service, orchestrator, scheduler, and FastAPI router logic executes
for real. Only external LLM calls use explicit ``[STUB: LLM]`` doubles.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable
from zoneinfo import ZoneInfo

import pytest

from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import DEFAULT_WALK_SECONDS_PER_HOP, AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult, LLMStreamChunk
from app.prompt.composer import PromptComposer
from app.world import schedule_service as schedule_service_mod
from app.world.background_life import BackgroundLifeScheduler
from app.world.map_service import MapService
from app.world.schedule_service import ScheduleService
from app.world.transit_service import CharacterTransitService, _ActiveTransit

try:
    from fastapi.testclient import TestClient

    from app.api import schedule as schedule_api
    from app.main import create_app

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - allows non-HTTP transit tests on minimal local Python
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "TransitTestPass!2026"


# ---------------------------------------------------------------------------
# Shared Helpers & Explicit [STUB: LLM] Double
# ---------------------------------------------------------------------------


class _RecordingWSHub:
    """In-memory WebSocket broadcast spy capturing exact event types and payloads."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))

    def clear(self) -> None:
        self.events.clear()

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]


class _StubLLM:
    """[STUB: LLM] Deterministic external LLM double for complete() and stream_chat()."""

    def __init__(
        self,
        *,
        complete_responses: list[dict[str, Any] | str] | None = None,
        chat_reply: str = "好呀，我这就过来陪你。",
    ) -> None:
        self._complete_responses = list(complete_responses or [{"should_revise": False, "revisions": []}])
        self._chat_reply = chat_reply
        self.complete_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []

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
        self.complete_calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
            }
        )
        idx = min(len(self.complete_calls) - 1, len(self._complete_responses) - 1)
        raw = self._complete_responses[idx]
        content = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_complete_{len(self.complete_calls)}",
            provider_id="stub_provider",
            model_id="stub_model",
        )

    async def stream_chat(
        self,
        *,
        purpose: str = "chat_main",
        system_prompt: str = "",
        messages: list[dict[str, Any]] | None = None,
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[LLMStreamChunk]:
        self.stream_calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": list(messages or []),
                "manifest": manifest,
                "character_id": character_id,
            }
        )
        reply = self._chat_reply
        trace_id = f"stub_stream_{len(self.stream_calls)}"
        yield LLMStreamChunk(kind="content", delta=reply)
        yield LLMStreamChunk(
            kind="done",
            result=LLMResult(
                content=reply,
                thought_content="",
                raw_reasoning="",
                trace_id=trace_id,
                provider_id="stub_provider",
                model_id="stub_model",
            ),
        )


def _assert_valid_waypoints(waypoints: list[dict[str, Any]]) -> None:
    """Assert normalized waypoint invariants shared between backend and frontend."""
    assert isinstance(waypoints, list) and len(waypoints) >= 1
    assert waypoints[0]["t_start"] == 0.0
    assert waypoints[-1]["t_end"] == 1.0
    prev_end = 0.0
    for idx, seg in enumerate(waypoints):
        scope = seg["scope"]
        assert scope in ("floor", "town")
        if scope == "floor":
            assert isinstance(seg["place_id"], str) and seg["place_id"]
            assert isinstance(seg.get("floor_id"), str) and seg["floor_id"]
        else:
            assert seg["place_id"] == ""
            assert "floor_id" not in seg
        for coord_key in ("from_x", "from_y", "to_x", "to_y"):
            assert isinstance(seg[coord_key], (int, float))
        t0, t1 = float(seg["t_start"]), float(seg["t_end"])
        assert 0.0 <= t0 < t1 <= 1.0, f"Invalid t range at seg {idx}: {seg}"
        if idx > 0:
            assert t0 == prev_end, f"Non-contiguous waypoint at seg {idx}: {t0} != {prev_end}"
        prev_end = t1


def _assert_clock_relative_fields(payload: dict[str, Any], *, at_start: bool = False) -> None:
    """Assert clock-skew-immune relative timing fields on transit snapshots and WS events."""
    server_now = payload.get("server_now")
    assert isinstance(server_now, str) and server_now.endswith("Z"), f"Invalid server_now: {server_now!r}"
    datetime.fromisoformat(server_now.replace("Z", "+00:00"))

    duration_ms = payload["duration_ms"]
    elapsed_ms = payload.get("elapsed_ms")
    remaining_ms = payload.get("remaining_ms")
    assert type(elapsed_ms) is int, f"elapsed_ms must be int, got {elapsed_ms!r}"
    assert type(remaining_ms) is int, f"remaining_ms must be int, got {remaining_ms!r}"
    assert 0 <= elapsed_ms <= duration_ms, f"elapsed_ms={elapsed_ms} out of [0, {duration_ms}]"
    assert remaining_ms >= 0, f"remaining_ms must be >= 0, got {remaining_ms}"
    if at_start:
        assert elapsed_ms == 0
        assert remaining_ms == duration_ms
        assert server_now == payload["started_at"]


async def _wait_until(
    predicate: Callable[[], Any],
    *,
    timeout: float = 2.5,
    interval: float = 0.02,
) -> None:
    deadline = time.monotonic() + timeout
    while True:
        res = predicate()
        if asyncio.iscoroutine(res):
            res = await res
        if res:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"Condition not satisfied within {timeout:.2f}s")
        await asyncio.sleep(interval)


def _wait_until_sync(
    predicate: Callable[[], bool],
    *,
    timeout: float = 3.0,
    interval: float = 0.02,
) -> None:
    deadline = time.monotonic() + timeout
    while True:
        if predicate():
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"Condition not satisfied within {timeout:.2f}s")
        time.sleep(interval)


def _parse_sse_events(raw_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in raw_text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                payload = line[6:].strip()
                if payload and payload != "[DONE]":
                    events.append(json.loads(payload))
    return events


def _drain_ws_until_pong(ws: Any) -> list[dict[str, Any]]:
    """Flush all pending WS events deterministically via a ping/pong barrier."""
    ws.send_json({"type": "ping"})
    frames: list[dict[str, Any]] = []
    while True:
        msg = ws.receive_json()
        if msg.get("type") == "pong":
            return frames
        frames.append(msg)


async def _init_world(
    tmp_path: Path,
    *,
    walk_seconds_per_hop: float = 5.0,
) -> tuple[Settings, Database, _RecordingWSHub]:
    settings = Settings(
        data_dir=tmp_path / "data",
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
              ('char_a', '林晚', '爱喝手冲的温和室友', '你是林晚，语气温和自然。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?),
              ('char_b', '苏禾', '喜欢画水彩的室友', '你是苏禾，开朗细致。',
               '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?)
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
              ('char_a', 'home_living', '在客厅看画册', 'planned', 'awake', 1, ?, ?),
              ('char_b', 'home_char_b_bedroom', '在卧室整理颜料', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso),
        )
    return settings, db, _RecordingWSHub()


async def _seed_24h_schedule(
    db: Database,
    char_id: str,
    local_date: str,
    overrides: dict[int, tuple[str, str, str, int, str]] | None = None,
) -> None:
    now_iso = utc_now_iso()
    ov = overrides or {}
    async with db.write_transaction() as conn:
        await conn.execute(
            "DELETE FROM schedule_slots WHERE character_id = ? AND local_date = ?",
            (char_id, local_date),
        )
        for hour in range(24):
            if hour in ov:
                room_id, activity, status, locked, source = ov[hour]
            elif hour < 7 or hour >= 23:
                bed = "home_char_a_bedroom" if char_id == "char_a" else "home_char_b_bedroom"
                room_id, activity, status, locked, source = (bed, "在卧室安静睡觉", "planned", 0, "daily_gen")
            else:
                room_id, activity, status, locked, source = ("home_living", f"{hour:02d}点日常安排", "planned", 0, "daily_gen")
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json, status,
                  execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 0, 60, ?, ?, '', '[]', ?, NULL, ?, ?, ?)
                """,
                (char_id, local_date, hour, room_id, activity, status, source, locked, now_iso),
            )


def _run_portal(client: Any, coro_factory: Callable[[], Any]) -> Any:
    portal = getattr(client, "portal", None)
    assert portal is not None
    return portal.call(coro_factory)


def _login(client: Any) -> tuple[str, dict[str, str]]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "transit-pytest", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return token, {"Authorization": f"Bearer {token}"}


def _build_transit_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    seconds_per_hop: float,
    subdir: str = "app_data",
) -> Any:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    monkeypatch.setenv("RP_TOWN_WALK_SECONDS_PER_HOP", str(seconds_per_hop))
    settings = Settings(data_dir=tmp_path / subdir, admin_password=TEST_PASSWORD)
    return create_app(settings)


# ---------------------------------------------------------------------------
# Config & conftest.py Compatibility
# ---------------------------------------------------------------------------


def test_conftest_default_and_walk_seconds_config(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """conftest.py defaults tests to 0s without altering production 5.0s or monkeypatch overrides."""
    assert DEFAULT_WALK_SECONDS_PER_HOP == 5.0
    assert os.environ.get("RP_TOWN_WALK_SECONDS_PER_HOP") == "0"
    assert Settings().walk_seconds_per_hop == 0.0

    # Unsetting env restores production default 5.0
    monkeypatch.delenv("RP_TOWN_WALK_SECONDS_PER_HOP", raising=False)
    assert Settings().walk_seconds_per_hop == 5.0

    # Explicit monkeypatch override works cleanly
    monkeypatch.setenv("RP_TOWN_WALK_SECONDS_PER_HOP", "0.15")
    assert Settings().walk_seconds_per_hop == pytest.approx(0.15)

    # Invalid values log WARNING and fall back to 5.0 (never silently swallowed)
    for bad_raw in ("-1", "abc", "nan", "inf"):
        caplog.clear()
        monkeypatch.setenv("RP_TOWN_WALK_SECONDS_PER_HOP", bad_raw)
        with caplog.at_level(logging.WARNING, logger="app.config"):
            assert Settings().walk_seconds_per_hop == 5.0
        assert any("RP_TOWN_WALK_SECONDS_PER_HOP" in rec.message for rec in caplog.records), (
            f"Expected warning log for invalid env value {bad_raw!r}"
        )


def test_frontend_dist_blank_env_falls_back_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty or whitespace RP_TOWN_FRONTEND_DIST must fall back to default frontend/dist, never Path('.')."""
    expected_default = Path(__file__).resolve().parents[2] / "frontend" / "dist"

    monkeypatch.delenv("RP_TOWN_FRONTEND_DIST", raising=False)
    assert Settings().frontend_dist_dir == expected_default

    for blank in ("", "   ", "\t\n"):
        monkeypatch.setenv("RP_TOWN_FRONTEND_DIST", blank)
        resolved = Settings().frontend_dist_dir
        assert resolved == expected_default
        assert resolved != Path(".")

    monkeypatch.setenv("RP_TOWN_FRONTEND_DIST", "  /custom/dist/path  ")
    assert Settings().frontend_dist_dir == Path("/custom/dist/path")


# ---------------------------------------------------------------------------
# T1: Distance Hops & Corridor / Stairs / Cross-Building Waypoints
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t1_hops_and_corridor_stairs_town_waypoints(tmp_path: Path) -> None:
    """Verify 0/1/2/3/4/5 hops, home 1f/2f non-wall-clipping corridors, stairs, town roads, and clamping."""
    _settings, db, ws_hub = await _init_world(tmp_path, walk_seconds_per_hop=5.0)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0, max_hops=5)
    disabled_transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.0)
    clamped_transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0, max_hops=3)

    try:
        # 0. Disabled mode (seconds_per_hop=0) returns None cleanly
        assert disabled_transit.is_enabled() is False
        assert await disabled_transit.start_walk("char_a", "home_living", "home_kitchen") is None
        assert ws_hub.events == []

        # 1. Same room -> 0 hops (no walk, no WS)
        assert transit.is_enabled() is True
        assert await transit.start_walk("char_a", "home_living", "home_living") is None
        assert transit.get_transit("char_a") is None
        assert ws_hub.events == []

        # 2. 1 hop: home 1f (home_living 27,52 -> home_kitchen 73,30), 5s, routes via corridor x=50
        w_1f = await transit.start_walk("char_a", "home_living", "home_kitchen", source="schedule")
        assert w_1f is not None
        assert w_1f["hops"] == 1
        assert w_1f["duration_ms"] == 5000
        _assert_clock_relative_fields(w_1f, at_start=True)
        assert w_1f["from_floor_id"] == "1f" and w_1f["to_floor_id"] == "1f"
        wp_1f = w_1f["waypoints"]
        _assert_valid_waypoints(wp_1f)
        assert all(s["scope"] == "floor" and s["place_id"] == "home" and s["floor_id"] == "1f" for s in wp_1f)
        # Must route through central corridor x=50.0 instead of cutting diagonally through walls
        assert len(wp_1f) == 3
        assert (wp_1f[0]["from_x"], wp_1f[0]["from_y"], wp_1f[0]["to_x"], wp_1f[0]["to_y"]) == (27.0, 52.0, 50.0, 52.0)
        assert (wp_1f[1]["from_x"], wp_1f[1]["from_y"], wp_1f[1]["to_x"], wp_1f[1]["to_y"]) == (50.0, 52.0, 50.0, 30.0)
        assert (wp_1f[2]["from_x"], wp_1f[2]["from_y"], wp_1f[2]["to_x"], wp_1f[2]["to_y"]) == (50.0, 30.0, 73.0, 30.0)
        await transit.cancel_walk("char_a")

        async def _place_char_a(rid: str) -> None:
            async with db.write_transaction() as conn:
                await conn.execute(
                    "UPDATE character_states SET room_id = ? WHERE character_id = 'char_a'",
                    (rid,),
                )

        # 3. 1 hop: home 2f (home_my_bedroom 34,28 -> home_char_b_bedroom 74,70), 5s, routes via corridor y=55
        await _place_char_a("home_my_bedroom")
        w_2f = await transit.start_walk("char_a", "home_my_bedroom", "home_char_b_bedroom", source="schedule")
        assert w_2f is not None
        assert w_2f["hops"] == 1
        assert w_2f["duration_ms"] == 5000
        wp_2f = w_2f["waypoints"]
        _assert_valid_waypoints(wp_2f)
        assert all(s["scope"] == "floor" and s["place_id"] == "home" and s["floor_id"] == "2f" for s in wp_2f)
        assert len(wp_2f) == 3
        assert (wp_2f[0]["from_x"], wp_2f[0]["from_y"], wp_2f[0]["to_x"], wp_2f[0]["to_y"]) == (34.0, 28.0, 34.0, 55.0)
        assert (wp_2f[1]["from_x"], wp_2f[1]["from_y"], wp_2f[1]["to_x"], wp_2f[1]["to_y"]) == (34.0, 55.0, 74.0, 55.0)
        assert (wp_2f[2]["from_x"], wp_2f[2]["from_y"], wp_2f[2]["to_x"], wp_2f[2]["to_y"]) == (74.0, 55.0, 74.0, 70.0)
        await transit.cancel_walk("char_a")

        # 4. 2 hops: home 1f <-> 2f via stairs (10s)
        await _place_char_a("home_living")
        w_up = await transit.start_walk("char_a", "home_living", "home_char_a_bedroom")
        assert w_up is not None
        assert w_up["hops"] == 2
        assert w_up["duration_ms"] == 10000
        wp_up = w_up["waypoints"]
        _assert_valid_waypoints(wp_up)
        segs_1f = [s for s in wp_up if s["floor_id"] == "1f"]
        segs_2f = [s for s in wp_up if s["floor_id"] == "2f"]
        assert segs_1f and segs_2f
        assert (segs_1f[-1]["to_x"], segs_1f[-1]["to_y"]) == (50.0, 28.0)  # home 1f stairs
        assert (segs_2f[0]["from_x"], segs_2f[0]["from_y"]) == (50.0, 72.0)  # home 2f stairs
        assert (segs_2f[-1]["to_x"], segs_2f[-1]["to_y"]) == (73.0, 28.0)
        await transit.cancel_walk("char_a")

        await _place_char_a("home_char_a_bedroom")
        w_down = await transit.start_walk("char_a", "home_char_a_bedroom", "home_kitchen")
        assert w_down is not None
        assert w_down["hops"] == 2
        assert w_down["duration_ms"] == 10000
        wp_down = w_down["waypoints"]
        _assert_valid_waypoints(wp_down)
        assert wp_down[0]["floor_id"] == "2f" and wp_down[-1]["floor_id"] == "1f"
        down_2f = [s for s in wp_down if s["floor_id"] == "2f"]
        down_1f = [s for s in wp_down if s["floor_id"] == "1f"]
        assert (down_2f[-1]["to_x"], down_2f[-1]["to_y"]) == (50.0, 72.0)
        assert (down_1f[0]["from_x"], down_1f[0]["from_y"]) == (50.0, 28.0)
        assert (down_1f[-1]["to_x"], down_1f[-1]["to_y"]) == (73.0, 30.0)
        await transit.cancel_walk("char_a")

        # 5. 3 hops: home 1f -> cafe 1f via town road (15s)
        await _place_char_a("home_living")
        w_3 = await transit.start_walk("char_a", "home_living", "cafe_bar")
        assert w_3 is not None
        assert w_3["hops"] == 3
        assert w_3["duration_ms"] == 15000
        wp_3 = w_3["waypoints"]
        _assert_valid_waypoints(wp_3)
        town_segs_3 = [s for s in wp_3 if s["scope"] == "town"]
        assert len(town_segs_3) == 1
        assert (town_segs_3[0]["from_x"], town_segs_3[0]["from_y"]) == (10.5, 22.0)
        assert (town_segs_3[0]["to_x"], town_segs_3[0]["to_y"]) == (89.5, 21.0)
        home_exit_segs = [s for s in wp_3 if s["scope"] == "floor" and s["place_id"] == "home"]
        cafe_enter_segs = [s for s in wp_3 if s["scope"] == "floor" and s["place_id"] == "cafe"]
        assert (home_exit_segs[-1]["to_x"], home_exit_segs[-1]["to_y"]) == (50.0, 90.0)
        assert (cafe_enter_segs[0]["from_x"], cafe_enter_segs[0]["from_y"]) == (50.0, 90.0)
        assert (cafe_enter_segs[-1]["to_x"], cafe_enter_segs[-1]["to_y"]) == (31.0, 54.0)
        await transit.cancel_walk("char_a")

        # 6. 4 hops: home 2f -> cafe 1f (20s)
        await _place_char_a("home_char_a_bedroom")
        w_4 = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_window")
        assert w_4 is not None
        assert w_4["hops"] == 4
        assert w_4["duration_ms"] == 20000
        wp_4 = w_4["waypoints"]
        _assert_valid_waypoints(wp_4)
        leg_sequence_4: list[tuple[str, str, str | None]] = []
        for s in wp_4:
            key = (s["scope"], s["place_id"], s.get("floor_id"))
            if not leg_sequence_4 or leg_sequence_4[-1] != key:
                leg_sequence_4.append(key)
        assert leg_sequence_4 == [
            ("floor", "home", "2f"),
            ("floor", "home", "1f"),
            ("town", "", None),
            ("floor", "cafe", "1f"),
        ]
        await transit.cancel_walk("char_a")

        # 7. 5 hops & max_hops clamping (25s): add upper floors on cafe (2f/3f) & home (3f)
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE town_places SET floors_json = ? WHERE id = 'home'",
                (
                    json.dumps(
                        [
                            {"id": "1f", "name": "1F", "sort_order": 1, "bg_cleared": False},
                            {"id": "2f", "name": "2F", "sort_order": 2, "bg_cleared": False},
                            {"id": "3f", "name": "3F", "sort_order": 3, "bg_cleared": False},
                        ],
                        ensure_ascii=False,
                    ),
                ),
            )
            await conn.execute(
                "UPDATE town_places SET floors_json = ? WHERE id = 'cafe'",
                (
                    json.dumps(
                        [
                            {"id": "1f", "name": "1F", "sort_order": 1, "bg_cleared": False},
                            {"id": "2f", "name": "2F", "sort_order": 2, "bg_cleared": False},
                            {"id": "3f", "name": "3F", "sort_order": 3, "bg_cleared": False},
                        ],
                        ensure_ascii=False,
                    ),
                ),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, floor_id, name, description, room_x, room_y, sort_order, enabled, created_at)
                VALUES
                  ('home_3f_attic', 'home', '3f', '三楼阁楼', '', 40.0, 35.0, 9, 1, ?),
                  ('cafe_2f_lounge', 'cafe', '2f', '咖啡馆二楼露台', '', 65.0, 38.0, 3, 1, ?),
                  ('cafe_3f_deck', 'cafe', '3f', '咖啡馆天台', '', 60.0, 30.0, 4, 1, ?)
                """,
                (now_iso, now_iso, now_iso),
            )

        await _place_char_a("home_char_a_bedroom")
        w_5 = await transit.start_walk("char_a", "home_char_a_bedroom", "cafe_2f_lounge")
        assert w_5 is not None
        assert w_5["hops"] == 5
        assert w_5["duration_ms"] == 25000
        _assert_valid_waypoints(w_5["waypoints"])
        await transit.cancel_walk("char_a")

        # 3F -> 3F cross-building stays clamped at 5 hops (25s)
        await _place_char_a("home_3f_attic")
        w_3f_clamped = await transit.start_walk("char_a", "home_3f_attic", "cafe_3f_deck")
        assert w_3f_clamped is not None
        assert w_3f_clamped["hops"] == 5
        assert w_3f_clamped["duration_ms"] == 25000
        _assert_valid_waypoints(w_3f_clamped["waypoints"])
        await transit.cancel_walk("char_a")

        # Explicit max_hops=3 clamps a 5-hop cross-building route to 3 hops (15s)
        await _place_char_a("home_char_a_bedroom")
        w_custom_cap = await clamped_transit.start_walk("char_a", "home_char_a_bedroom", "cafe_2f_lounge")
        assert w_custom_cap is not None
        assert w_custom_cap["hops"] == 3
        assert w_custom_cap["duration_ms"] == 15000
        _assert_valid_waypoints(w_custom_cap["waypoints"])
        await clamped_transit.cancel_walk("char_a")
    finally:
        await transit.stop()
        await disabled_transit.stop()
        await clamped_transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_clock_skew_immune_relative_time_fields(tmp_path: Path) -> None:
    """to_dict(), character.walking, get_transit(), and get_all_transits() expose server_now/elapsed_ms/remaining_ms."""
    # 1. Deterministic _ActiveTransit.to_dict(now=...) coverage (start, mid, arrival, post-arrival, default now)
    t0 = datetime(2026, 12, 10, 6, 0, 0, tzinfo=timezone.utc)
    dur_ms = 500
    sample = _ActiveTransit(
        walk_id="walk_unit_001",
        character_id="char_a",
        character_name="林晚",
        from_meta=("home_living", "客厅", "home", "家", "1f"),
        to_geo={
            "room_id": "home_kitchen",
            "room_name": "厨房",
            "place_id": "home",
            "place_name": "家",
            "floor_id": "1f",
        },
        started_at=t0,
        arrive_at=t0 + timedelta(milliseconds=dur_ms),
        duration_ms=dur_ms,
        hops=1,
        source="schedule",
        waypoints=[
            {
                "scope": "floor",
                "place_id": "home",
                "floor_id": "1f",
                "from_x": 27.0,
                "from_y": 52.0,
                "to_x": 73.0,
                "to_y": 30.0,
                "t_start": 0.0,
                "t_end": 1.0,
            }
        ],
        target_activity="泡咖啡",
        target_sleep_state="awake",
        target_activity_basis="planned",
    )

    d_start = sample.to_dict(now=t0)
    _assert_clock_relative_fields(d_start, at_start=True)

    d_mid = sample.to_dict(now=t0 + timedelta(milliseconds=180))
    _assert_clock_relative_fields(d_mid)
    assert d_mid["elapsed_ms"] == 180
    assert d_mid["remaining_ms"] == 320
    assert d_mid["server_now"] > d_start["server_now"]

    d_arrive = sample.to_dict(now=t0 + timedelta(milliseconds=dur_ms))
    _assert_clock_relative_fields(d_arrive)
    assert d_arrive["elapsed_ms"] == dur_ms
    assert d_arrive["remaining_ms"] == 0

    d_overdue = sample.to_dict(now=t0 + timedelta(milliseconds=dur_ms + 750))
    _assert_clock_relative_fields(d_overdue)
    assert d_overdue["elapsed_ms"] == dur_ms
    assert d_overdue["remaining_ms"] == 0

    d_default = sample.to_dict()
    _assert_clock_relative_fields(d_default)

    # 2. Real timed walk: character.walking starts at elapsed=0/remaining=duration_ms,
    #    while get_transit() & get_all_transits() tick forward with strictly decreasing remaining_ms
    _settings, db, ws_hub = await _init_world(tmp_path, walk_seconds_per_hop=0.30)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.30)
    try:
        walk_payload = await transit.start_walk(
            "char_a",
            "home_living",
            "home_char_a_bedroom",  # 2 hops = 600ms
            target_activity="回卧室拿围巾",
            source="schedule",
        )
        assert walk_payload is not None
        assert walk_payload["duration_ms"] == 600
        _assert_clock_relative_fields(walk_payload, at_start=True)

        ws_walks = ws_hub.by_type("character.walking")
        assert len(ws_walks) == 1
        _assert_clock_relative_fields(ws_walks[0], at_start=True)
        assert ws_walks[0]["server_now"] == walk_payload["server_now"]

        await asyncio.sleep(0.09)
        snap_1 = transit.get_transit("char_a")
        all_1 = transit.get_all_transits()
        assert snap_1 is not None and "char_a" in all_1
        _assert_clock_relative_fields(snap_1)
        _assert_clock_relative_fields(all_1["char_a"])
        assert 0 < snap_1["elapsed_ms"] <= snap_1["duration_ms"]
        assert snap_1["remaining_ms"] < walk_payload["remaining_ms"]
        assert abs((snap_1["elapsed_ms"] + snap_1["remaining_ms"]) - snap_1["duration_ms"]) <= 1
        assert snap_1["server_now"] > walk_payload["server_now"]

        await asyncio.sleep(0.09)
        snap_2 = transit.get_transit("char_a")
        all_2 = transit.get_all_transits()
        assert snap_2 is not None and "char_a" in all_2
        _assert_clock_relative_fields(snap_2)
        _assert_clock_relative_fields(all_2["char_a"])
        assert snap_1["elapsed_ms"] < snap_2["elapsed_ms"] <= snap_2["duration_ms"]
        assert snap_2["remaining_ms"] < snap_1["remaining_ms"]
        assert abs((snap_2["elapsed_ms"] + snap_2["remaining_ms"]) - snap_2["duration_ms"]) <= 1
        assert snap_2["server_now"] > snap_1["server_now"]
        assert all_2["char_a"]["remaining_ms"] < all_1["char_a"]["remaining_ms"]

        # Same-destination idempotent start_walk mid-walk also reports live elapsed/remaining
        idemp = await transit.start_walk(
            "char_a",
            "home_living",
            "home_char_a_bedroom",
            target_activity="回卧室拿围巾",
            source="schedule",
        )
        assert idemp is not None and idemp["walk_id"] == walk_payload["walk_id"]
        _assert_clock_relative_fields(idemp)
        assert idemp["elapsed_ms"] >= snap_2["elapsed_ms"]
        assert idemp["remaining_ms"] <= snap_2["remaining_ms"]

        await _wait_until(lambda: transit.get_transit("char_a") is None, timeout=2.0)
        assert transit.get_all_transits() == {}
    finally:
        await transit.stop()
        await db.close()


# ---------------------------------------------------------------------------
# T2: Timed Walking Lifecycle, Wakeup, WS Events & Full Endpoint Transit Passthrough
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t2_service_timed_walk_wakeup_and_map_transit_passthrough(tmp_path: Path) -> None:
    """Timed walk wakes asleep character immediately, holds DB room_id until arrival, exposes transit on MapService."""
    settings, db, ws_hub = await _init_world(tmp_path, walk_seconds_per_hop=0.12)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.12)
    map_svc = MapService(db=db, settings=settings, ws_hub=ws_hub, transit_service=transit)
    sched_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)

    try:
        fixed_now = datetime(2026, 12, 10, 14, 10, tzinfo=TZ)
        target_date = "2026-12-10"
        await db.execute_write(
            """
            UPDATE character_states
            SET room_id = 'home_char_a_bedroom', activity_text = '在卧室午睡', sleep_state = 'asleep'
            WHERE character_id = 'char_a'
            """
        )
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={14: ("home_char_a_bedroom", "在卧室午睡", "planned", 0, "daily_gen")},
        )
        slot_row = await db.fetchone(
            "SELECT id FROM schedule_slots WHERE character_id='char_a' AND local_date=? AND hour=14",
            (target_date,),
        )
        assert slot_row is not None

        ws_hub.clear()
        t_start = time.monotonic()
        await sched_svc.patch_slot(
            int(slot_row["id"]),
            {"room_id": "home_living", "activity": "下楼泡挂耳咖啡"},
            now=fixed_now,
        )

        # Immediately mid-walk: WS character.walking + character.woke_up, ZERO premature character.moved
        walk_evts = ws_hub.by_type("character.walking")
        assert len(walk_evts) == 1
        walk_evt = walk_evts[0]
        assert walk_evt["character_id"] == "char_a"
        assert walk_evt["from_room_id"] == "home_char_a_bedroom"
        assert walk_evt["to_room_id"] == "home_living"
        assert walk_evt["hops"] == 2
        assert walk_evt["duration_ms"] == 240
        _assert_clock_relative_fields(walk_evt, at_start=True)
        _assert_valid_waypoints(walk_evt["waypoints"])
        assert len(ws_hub.by_type("character.woke_up")) == 1
        assert ws_hub.by_type("character.moved") == []

        # DB room_id stays at origin while sleep_state flips to 'awake' immediately
        st_mid = await db.fetchone(
            "SELECT room_id, sleep_state FROM character_states WHERE character_id = 'char_a'"
        )
        assert st_mid is not None
        assert st_mid["room_id"] == "home_char_a_bedroom"
        assert st_mid["sleep_state"] == "awake"

        # MapService L1 & L2 views both surface active transit
        town_mid = await map_svc.get_town_map()
        home_place_mid = next(p for p in town_mid["places"] if p["id"] == "home")
        char_town_mid = next(c for c in home_place_mid["characters"] if c["id"] == "char_a")
        assert char_town_mid["room_id"] == "home_char_a_bedroom"
        assert char_town_mid["transit"] is not None
        assert char_town_mid["transit"]["walk_id"] == walk_evt["walk_id"]
        _assert_clock_relative_fields(char_town_mid["transit"])

        place_mid = await map_svc.get_place_detail("home")
        bed_room_mid = next(r for r in place_mid["rooms"] if r["id"] == "home_char_a_bedroom")
        char_room_mid = next(c for c in bed_room_mid["characters"] if c["id"] == "char_a")
        assert char_room_mid["transit"] is not None
        assert char_room_mid["transit"]["to_room_id"] == "home_living"
        _assert_clock_relative_fields(char_room_mid["transit"])

        # Wait for natural arrival
        await _wait_until(
            lambda: transit.get_transit("char_a") is None and len(ws_hub.by_type("character.moved")) == 1,
            timeout=2.0,
        )
        elapsed_ms = (time.monotonic() - t_start) * 1000.0
        assert elapsed_ms >= 180.0, f"Arrived suspiciously early ({elapsed_ms:.1f}ms for 240ms walk)"

        # Post-arrival DB, WS, and MapService checks
        st_done = await db.fetchone(
            "SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id = 'char_a'"
        )
        assert st_done is not None
        assert st_done["room_id"] == "home_living"
        assert st_done["activity_text"] == "下楼泡挂耳咖啡"
        assert st_done["sleep_state"] == "awake"

        moved_evts = ws_hub.by_type("character.moved")
        assert len(moved_evts) == 1
        assert moved_evts[0]["character_id"] == "char_a"
        assert moved_evts[0]["to_room_id"] == "home_living"
        assert moved_evts[0]["final_room_id"] == "home_living"
        assert moved_evts[0]["via_walk"] is True
        assert moved_evts[0]["early_arrival"] is False
        assert moved_evts[0]["hops"] == 2
        assert moved_evts[0]["walk_id"] == walk_evt["walk_id"]

        town_done = await map_svc.get_town_map()
        home_place_done = next(p for p in town_done["places"] if p["id"] == "home")
        char_town_done = next(c for c in home_place_done["characters"] if c["id"] == "char_a")
        assert char_town_done["room_id"] == "home_living"
        assert char_town_done["transit"] is None

        place_done = await map_svc.get_place_detail("home")
        living_done = next(r for r in place_done["rooms"] if r["id"] == "home_living")
        char_living_done = next(c for c in living_done["characters"] if c["id"] == "char_a")
        assert char_living_done["transit"] is None
    finally:
        await transit.stop()
        await db.close()


@_SKIP_WITHOUT_FASTAPI
def test_t2_http_timed_walk_ws_and_all_four_endpoints_transit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E FastAPI TestClient: WS character.walking/moved + transit on town/place/characters/digest."""
    fixed_now = datetime(2026, 12, 10, 14, 22, tzinfo=TZ)
    target_date = "2026-12-10"
    monkeypatch.setattr(schedule_api, "get_local_now", lambda _tz=None: fixed_now)
    monkeypatch.setattr(
        schedule_service_mod,
        "_resolve_local_dt",
        lambda tz, now=None: fixed_now if now is None else (now.astimezone(tz) if now.tzinfo else now.replace(tzinfo=tz)),
    )

    # 0.15s/hop * 4 hops (home 2F -> cafe 1F) = 600ms: comfortable headroom for 4 HTTP GETs
    app = _build_transit_app(tmp_path, monkeypatch, seconds_per_hop=0.15, subdir="t2_http")
    with TestClient(app) as client:
        container = app.state.container
        token, headers = _login(client)

        async def _seed() -> None:
            now_iso = utc_now_iso()
            async with container.db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                    VALUES ('char_a', '林晚', '温和室友', '你是林晚。', '{"wake_hour":7,"sleep_hour":23}', 0, 1, ?, ?)
                    """,
                    (now_iso, now_iso),
                )
                await conn.execute(
                    """
                    INSERT INTO character_states (
                      character_id, room_id, activity_text, activity_basis,
                      sleep_state, input_epoch, mood_updated_at, updated_at
                    )
                    VALUES ('char_a', 'home_char_a_bedroom', '在卧室午睡', 'planned', 'asleep', 1, ?, ?)
                    """,
                    (now_iso, now_iso),
                )
            await _seed_24h_schedule(
                container.db,
                "char_a",
                target_date,
                overrides={14: ("home_char_a_bedroom", "在卧室午睡", "planned", 0, "daily_gen")},
            )

        _run_portal(client, _seed)

        with client.websocket_connect(f"/api/ws?client=web&token={token}") as ws:
            # Trigger 4-hop cross-building walk via real HTTP invite
            inv_resp = client.post(
                "/api/schedule/invite",
                json={
                    "character_id": "char_a",
                    "date": target_date,
                    "hour": 14,
                    "room_id": "cafe_bar",
                    "activity": "去咖啡馆吧台喝手冲",
                },
                headers=headers,
            )
            assert inv_resp.status_code == 200
            inv_body = inv_resp.json()
            assert inv_body["transit"] is not None
            walk_id = inv_body["transit"]["walk_id"]
            assert inv_body["transit"]["hops"] == 4
            assert inv_body["transit"]["duration_ms"] == 600
            _assert_clock_relative_fields(inv_body["transit"], at_start=True)

            # Real WS must immediately deliver character.walking + character.woke_up, NOT character.moved
            initial_frames = _drain_ws_until_pong(ws)
            walking_frames = [f for f in initial_frames if f.get("type") == "character.walking"]
            assert len(walking_frames) == 1
            assert walking_frames[0]["walk_id"] == walk_id
            assert walking_frames[0]["to_room_id"] == "cafe_bar"
            _assert_clock_relative_fields(walking_frames[0], at_start=True)
            assert any(f.get("type") == "character.woke_up" and f.get("character_id") == "char_a" for f in initial_frames)
            assert not any(f.get("type") == "character.moved" for f in initial_frames)

            # DB still holds origin room while sleep_state is immediately 'awake'
            async def _read_state() -> dict[str, Any]:
                row = await container.db.fetchone(
                    "SELECT room_id, sleep_state, activity_text FROM character_states WHERE character_id = 'char_a'"
                )
                assert row is not None
                return dict(row)

            st_mid = _run_portal(client, _read_state)
            assert st_mid["room_id"] == "home_char_a_bedroom"
            assert st_mid["sleep_state"] == "awake"

            # All 4 read endpoints MUST expose non-null transit matching walk_id
            town_mid = client.get("/api/map/town", headers=headers)
            assert town_mid.status_code == 200
            home_mid = next(p for p in town_mid.json()["places"] if p["id"] == "home")
            c_town = next(c for c in home_mid["characters"] if c["id"] == "char_a")
            assert c_town["transit"] is not None and c_town["transit"]["walk_id"] == walk_id
            _assert_clock_relative_fields(c_town["transit"])

            place_mid = client.get("/api/map/places/home", headers=headers)
            assert place_mid.status_code == 200
            bed_mid = next(r for r in place_mid.json()["rooms"] if r["id"] == "home_char_a_bedroom")
            c_place = next(c for c in bed_mid["characters"] if c["id"] == "char_a")
            assert c_place["transit"] is not None and c_place["transit"]["walk_id"] == walk_id
            _assert_clock_relative_fields(c_place["transit"])

            chars_mid = client.get("/api/characters", headers=headers)
            assert chars_mid.status_code == 200
            c_list = next(c for c in chars_mid.json()["characters"] if c["id"] == "char_a")
            assert c_list["room_id"] == "home_char_a_bedroom"
            assert c_list["sleep_state"] == "awake"
            assert c_list["transit"] is not None and c_list["transit"]["walk_id"] == walk_id
            _assert_clock_relative_fields(c_list["transit"])

            digest_mid = client.get(f"/api/town/digest?date={target_date}", headers=headers)
            assert digest_mid.status_code == 200
            c_digest = next(c for c in digest_mid.json()["characters"] if c["id"] == "char_a")
            assert c_digest["transit"] is not None and c_digest["transit"]["walk_id"] == walk_id
            _assert_clock_relative_fields(c_digest["transit"])

            # Wait for natural arrival and collect character.moved on the real WS
            moved_frame: dict[str, Any] | None = None
            deadline = time.monotonic() + 3.0
            while moved_frame is None and time.monotonic() < deadline:
                time.sleep(0.05)
                for frame in _drain_ws_until_pong(ws):
                    if frame.get("type") == "character.moved" and frame.get("character_id") == "char_a":
                        moved_frame = frame
                        break
            assert moved_frame is not None, "Timed out waiting for WS character.moved after walk"
            assert moved_frame["via_walk"] is True
            assert moved_frame["final_room_id"] == "cafe_bar"
            assert moved_frame["to_room_id"] == "cafe_bar"
            assert moved_frame["early_arrival"] is False
            assert moved_frame["walk_id"] == walk_id

        # Post-arrival DB & all 4 endpoints: room_id switched to cafe_bar, transit cleared
        st_done = _run_portal(client, _read_state)
        assert st_done["room_id"] == "cafe_bar"
        assert st_done["activity_text"] == "去咖啡馆吧台喝手冲"

        town_done = client.get("/api/map/town", headers=headers).json()
        cafe_done = next(p for p in town_done["places"] if p["id"] == "cafe")
        c_town_done = next(c for c in cafe_done["characters"] if c["id"] == "char_a")
        assert c_town_done["room_id"] == "cafe_bar"
        assert c_town_done["transit"] is None

        place_cafe_done = client.get("/api/map/places/cafe", headers=headers).json()
        bar_done = next(r for r in place_cafe_done["rooms"] if r["id"] == "cafe_bar")
        c_place_done = next(c for c in bar_done["characters"] if c["id"] == "char_a")
        assert c_place_done["transit"] is None

        chars_done = client.get("/api/characters", headers=headers).json()
        c_list_done = next(c for c in chars_done["characters"] if c["id"] == "char_a")
        assert c_list_done["room_id"] == "cafe_bar"
        assert c_list_done["transit"] is None

        digest_done = client.get(f"/api/town/digest?date={target_date}", headers=headers).json()
        c_digest_done = next(c for c in digest_done["characters"] if c["id"] == "char_a")
        assert c_digest_done["room_id"] == "cafe_bar"
        assert c_digest_done["transit"] is None


# ---------------------------------------------------------------------------
# T3: Mid-Walk Rerouting & Minute-Sync Anti-Race Protection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t3_mid_walk_reroute_cancels_old_timer_and_starts_from_interpolated_point(
    tmp_path: Path,
) -> None:
    """Rerouting mid-walk cancels old timer (zero stale writes) and starts from interpolated coordinates."""
    _settings, db, ws_hub = await _init_world(tmp_path, walk_seconds_per_hop=0.25)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.25)

    try:
        # --- Case 1: Indoor reroute (home_living -> home_kitchen interrupted -> home_bath) ---
        walk_a = await transit.start_walk(
            "char_a",
            "home_living",
            "home_kitchen",
            target_activity="去厨房倒水",
            source="schedule",
        )
        assert walk_a is not None
        assert walk_a["duration_ms"] == 250

        await asyncio.sleep(0.11)  # ~44% through walk along corridor
        walk_b = await transit.start_walk(
            "char_a",
            "home_living",
            "home_bath",
            target_activity="改去浴室洗手",
            source="user_interaction",
        )
        assert walk_b is not None
        assert walk_b["walk_id"] != walk_a["walk_id"]
        assert walk_b["to_room_id"] == "home_bath"
        _assert_valid_waypoints(walk_b["waypoints"])

        # New walk starts from mid-walk interpolated position, NOT snapped back to home_living (27, 52)
        first_seg = walk_b["waypoints"][0]
        assert first_seg["scope"] == "floor" and first_seg["place_id"] == "home" and first_seg["floor_id"] == "1f"
        assert (first_seg["from_x"], first_seg["from_y"]) != (27.0, 52.0), (
            f"Expected reroute to start from interpolated point, got origin {first_seg}"
        )

        # Wait past BOTH old timer (250ms) and new timer (250ms) + extra margin to prove old timer never fires
        await _wait_until(
            lambda: transit.get_transit("char_a") is None and len(ws_hub.by_type("character.moved")) >= 1,
            timeout=2.0,
        )
        await asyncio.sleep(0.20)

        st_indoor = await db.fetchone(
            "SELECT room_id, activity_text FROM character_states WHERE character_id = 'char_a'"
        )
        assert st_indoor is not None
        assert st_indoor["room_id"] == "home_bath"
        assert st_indoor["activity_text"] == "改去浴室洗手"
        moved_indoor = ws_hub.by_type("character.moved")
        assert len(moved_indoor) == 1
        assert moved_indoor[0]["to_room_id"] == "home_bath"
        assert moved_indoor[0]["walk_id"] == walk_b["walk_id"]
        assert not any(m["to_room_id"] == "home_kitchen" for m in moved_indoor)

        # --- Case 2: Town-road reroute (home_bath -> cafe_bar interrupted on town road -> park_lake) ---
        ws_hub.clear()
        transit_fast = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.15)
        try:
            walk_c = await transit_fast.start_walk(
                "char_a",
                "home_bath",
                "cafe_bar",
                target_activity="去咖啡馆",
                source="schedule",
            )
            assert walk_c is not None
            assert walk_c["hops"] == 3 and walk_c["duration_ms"] == 450  # town leg spans [0.333, 0.667]

            await asyncio.sleep(0.22)  # ~49% -> squarely on the L1 town road
            walk_d = await transit_fast.start_walk(
                "char_a",
                "home_bath",
                "park_lake",
                target_activity="中途改去公园湖边",
                source="user_interaction",
            )
            assert walk_d is not None
            assert walk_d["walk_id"] != walk_c["walk_id"]
            _assert_valid_waypoints(walk_d["waypoints"])
            assert walk_d["waypoints"][0]["scope"] == "town"
            # Interpolated X along road between home (10.5) and cafe (89.5)
            assert 10.5 < walk_d["waypoints"][0]["from_x"] < 89.5
            assert (walk_d["waypoints"][0]["to_x"], walk_d["waypoints"][0]["to_y"]) == (83.5, 52.0)

            await _wait_until(
                lambda: transit_fast.get_transit("char_a") is None and len(ws_hub.by_type("character.moved")) >= 1,
                timeout=2.0,
            )
            await asyncio.sleep(0.25)

            st_town = await db.fetchone(
                "SELECT room_id, activity_text FROM character_states WHERE character_id = 'char_a'"
            )
            assert st_town is not None
            assert st_town["room_id"] == "park_lake"
            assert st_town["activity_text"] == "中途改去公园湖边"
            moved_town = ws_hub.by_type("character.moved")
            assert len(moved_town) == 1
            assert moved_town[0]["to_room_id"] == "park_lake"
            assert not any(m["to_room_id"] == "cafe_bar" for m in moved_town)
        finally:
            await transit_fast.stop()
    finally:
        await transit.stop()
        await db.close()


@pytest.mark.asyncio
async def test_t3_minute_sync_tick_anti_race_does_not_teleport_or_restart_active_walk(
    tmp_path: Path,
) -> None:
    """run_minute_sync_tick mid-walk to the same slot destination must neither teleport nor restart."""
    settings, db, ws_hub = await _init_world(tmp_path, walk_seconds_per_hop=0.15)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.15)
    sched_svc = ScheduleService(db=db, settings=settings, llm_client=None, ws_hub=ws_hub, transit_service=transit)
    scheduler = BackgroundLifeScheduler(
        db=db,
        settings=settings,
        schedule_service=sched_svc,
        ws_hub=ws_hub,
        transit_service=transit,
    )

    try:
        target_date = "2026-12-10"
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={14: ("cafe_bar", "在咖啡馆吧台喝手冲", "planned", 0, "daily_gen")},
        )
        await _seed_24h_schedule(
            db,
            "char_b",
            target_date,
            overrides={14: ("home_char_b_bedroom", "在卧室整理颜料", "planned", 0, "daily_gen")},
        )

        # Tick 1 at 14:00 -> char_a starts 3-hop (450ms) deferred walk home_living -> cafe_bar
        res1 = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 10, 14, 0, tzinfo=TZ))
        tr1 = transit.get_transit("char_a")
        assert tr1 is not None
        assert tr1["to_room_id"] == "cafe_bar"
        assert tr1["hops"] == 3 and tr1["duration_ms"] == 450
        assert res1["moved_characters"] == []
        assert len(ws_hub.by_type("character.walking")) == 1
        assert ws_hub.by_type("character.moved") == []

        st_after_t1 = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_after_t1 is not None and st_after_t1["room_id"] == "home_living"

        # Tick 2 mid-walk at 14:01 -> active slot STILL targets cafe_bar; MUST NOT teleport or restart!
        await asyncio.sleep(0.10)
        res2 = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 10, 14, 1, tzinfo=TZ))
        tr2 = transit.get_transit("char_a")
        assert tr2 is not None
        assert tr2["walk_id"] == tr1["walk_id"], "Minute sync must not restart an active walk to the same room"
        assert tr2["started_at"] == tr1["started_at"]
        assert res2["moved_characters"] == []
        assert len(ws_hub.by_type("character.walking")) == 1
        assert ws_hub.by_type("character.moved") == []

        st_after_t2 = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_after_t2 is not None and st_after_t2["room_id"] == "home_living"

        # Wait for natural completion
        await _wait_until(
            lambda: transit.get_transit("char_a") is None and len(ws_hub.by_type("character.moved")) == 1,
            timeout=2.0,
        )
        st_final = await db.fetchone(
            "SELECT room_id, activity_text FROM character_states WHERE character_id = 'char_a'"
        )
        assert st_final is not None
        assert st_final["room_id"] == "cafe_bar"
        assert st_final["activity_text"] == "在咖啡馆吧台喝手冲"

        moved = ws_hub.by_type("character.moved")
        assert len(moved) == 1
        assert moved[0]["walk_id"] == tr1["walk_id"]
        assert moved[0]["via_walk"] is True
        assert moved[0]["final_room_id"] == "cafe_bar"
    finally:
        await transit.stop()
        await db.close()


# ---------------------------------------------------------------------------
# T4: User Teleport + Push-Door Early Arrival + Phone Chat While Walking
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t4_service_user_teleport_early_arrival_and_phone_while_walking(
    tmp_path: Path,
) -> None:
    """Service-layer verification of instant user teleport, push-door early arrival, and phone-while-walking."""
    settings, db, ws_hub = await _init_world(tmp_path, walk_seconds_per_hop=0.25)
    await db.set_config("phone_debounce_enabled", False)

    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.25)
    map_svc = MapService(db=db, settings=settings, ws_hub=ws_hub, transit_service=transit)
    timeline_svc = TimelineService(db=db, settings=settings)
    composer = PromptComposer(db=db, settings=settings, timeline_service=timeline_svc)
    # [STUB: LLM]
    stub_llm = _StubLLM(chat_reply="我推门进来啦，水马上就开。")
    orchestrator = TurnOrchestrator(
        db=db,
        settings=settings,
        llm_client=stub_llm,
        prompt_composer=composer,
        timeline_service=timeline_svc,
        ws_hub=ws_hub,
        transit_service=transit,
    )

    try:
        # 1. User teleport is instantaneous (0ms walk delay)
        t0 = time.monotonic()
        move_res = await map_svc.move_user("home_kitchen")
        assert (time.monotonic() - t0) < 0.15
        assert move_res["user_room_id"] == "home_kitchen"
        assert await db.get_config("user_room_id") == "home_kitchen"
        assert any(e["user_room_id"] == "home_kitchen" for e in ws_hub.by_type("user.moved"))

        # 2. char_a walks from home_char_a_bedroom -> home_kitchen (2 hops = 500ms)
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )
        ws_hub.clear()
        walk_a = await transit.start_walk(
            "char_a",
            "home_char_a_bedroom",
            "home_kitchen",
            target_activity="去厨房烧水",
            source="schedule",
        )
        assert walk_a is not None

        # Empty message must raise 400 WITHOUT interrupting char_a's active walk
        with pytest.raises(AppError) as empty_exc:
            await orchestrator.start_send_turn(
                channel="in_person",
                room_key="room:home_kitchen",
                room_id="home_kitchen",
                visible_char_ids=[],
                content="",
            )
        assert empty_exc.value.status_code == 400
        assert transit.get_transit("char_a") is not None

        # Non-empty in_person chat with visible_char_ids=[] triggers push-door early arrival (NO 400!)
        run, queue = await orchestrator.start_send_turn(
            channel="in_person",
            room_key="room:home_kitchen",
            room_id="home_kitchen",
            visible_char_ids=[],
            content="水烧开了吗？",
        )
        st_a = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_a is not None and st_a["room_id"] == "home_kitchen"
        assert transit.get_transit("char_a") is None

        early_evts = ws_hub.by_type("character.moved")
        assert len(early_evts) == 1
        assert early_evts[0]["character_id"] == "char_a"
        assert early_evts[0]["to_room_id"] == "home_kitchen"
        assert early_evts[0]["final_room_id"] == "home_kitchen"
        assert early_evts[0]["early_arrival"] is True
        assert early_evts[0]["via_walk"] is True

        events_in_person = [evt async for evt in orchestrator.iter_run_events(run, queue)]
        assert any(
            e.get("type") == "character_done" and e.get("character_id") == "char_a"
            for e in events_in_person
        )

        # 3. Phone chat while char_b is walking OUT of user's current room
        await map_svc.move_user("home_living")
        await db.execute_write("UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_b'")

        # Reverse guard: stationary in same room MUST still block phone with 409
        with pytest.raises(AppError) as guard_exc:
            await orchestrator.assert_phone_allowed("phone", ["char_b"])
        assert guard_exc.value.status_code == 409
        assert guard_exc.value.code == "ERR_CHARACTER_IN_SAME_ROOM"

        # Start char_b walking away: home_living -> cafe_bar (3 hops = 750ms)
        ws_hub.clear()
        walk_b = await transit.start_walk(
            "char_b",
            "home_living",
            "cafe_bar",
            target_activity="出门买咖啡",
            source="schedule",
        )
        assert walk_b is not None
        # DB room_id is STILL home_living (same as user), yet phone DM must succeed & keep walk alive
        st_b_mid = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_b'")
        assert st_b_mid is not None and st_b_mid["room_id"] == "home_living"

        phone_run, phone_q = await orchestrator.start_send_turn(
            channel="phone",
            room_key="phone:dm:char_b",
            room_id=None,
            visible_char_ids=["char_b"],
            content="路上注意安全，帮我带块可颂",
        )
        phone_events = [evt async for evt in orchestrator.iter_run_events(phone_run, phone_q)]
        assert any(
            e.get("type") == "character_done" and e.get("character_id") == "char_b"
            for e in phone_events
        )

        # Walk MUST NOT be cancelled or early-arrived by phone DM
        still_walking = transit.get_transit("char_b")
        assert still_walking is not None
        assert still_walking["walk_id"] == walk_b["walk_id"]

        # Let char_b finish walking naturally
        await _wait_until(
            lambda: transit.get_transit("char_b") is None and len(ws_hub.by_type("character.moved")) == 1,
            timeout=2.5,
        )
        st_b_done = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_b'")
        assert st_b_done is not None and st_b_done["room_id"] == "cafe_bar"
        assert ws_hub.by_type("character.moved")[0]["early_arrival"] is False
    finally:
        await orchestrator.flush_post_turn_tasks(timeout=2.0)
        await transit.stop()
        await db.close()


@_SKIP_WITHOUT_FASTAPI
def test_t4_http_user_teleport_early_arrival_and_phone_while_walking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E FastAPI TestClient: POST /api/map/move-user 0ms teleport, push-door early arrival, phone while walking."""
    app = _build_transit_app(tmp_path, monkeypatch, seconds_per_hop=0.20, subdir="t4_http")
    with TestClient(app) as client:
        container = app.state.container
        _token, headers = _login(client)

        # [STUB: LLM]
        stub_llm = _StubLLM(chat_reply="嗯嗯，没问题，收到啦！")
        container.llm_client = stub_llm
        container.turn_orchestrator.llm_client = stub_llm
        container.schedule_service.llm_client = stub_llm

        cfg_res = client.put(
            "/api/system/config",
            json={"phone_debounce_enabled": False},
            headers=headers,
        )
        assert cfg_res.status_code == 200

        broadcasts: list[tuple[str, dict[str, Any]]] = []
        orig_broadcast = container.ws_hub.broadcast

        async def _spy_broadcast(event_type: str, payload: dict[str, Any]) -> Any:
            broadcasts.append((event_type, dict(payload)))
            return await orig_broadcast(event_type, payload)

        container.ws_hub.broadcast = _spy_broadcast  # type: ignore[method-assign]

        async def _seed() -> None:
            now_iso = utc_now_iso()
            async with container.db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                    VALUES
                      ('char_a', '林晚', '温和室友', '你是林晚。', '{}', 0, 1, ?, ?),
                      ('char_b', '苏禾', '开朗室友', '你是苏禾。', '{}', 1, 1, ?, ?)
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
                      ('char_a', 'home_char_a_bedroom', '在卧室整理书包', 'planned', 'awake', 1, ?, ?),
                      ('char_b', 'home_living', '在客厅收拾出门', 'planned', 'awake', 1, ?, ?)
                    """,
                    (now_iso, now_iso, now_iso, now_iso),
                )

        _run_portal(client, _seed)

        # 1. User teleport via POST /api/map/move-user is 0ms instantaneous
        t0 = time.monotonic()
        move_resp = client.post("/api/map/move-user", json={"room_id": "home_kitchen"}, headers=headers)
        assert move_resp.status_code == 200
        assert (time.monotonic() - t0) < 0.25
        assert move_resp.json()["user_room_id"] == "home_kitchen"

        # 2. char_a walks to home_kitchen (2 hops = 400ms); user sends in_person with visible_char_ids=[]
        broadcasts.clear()
        walk_a = _run_portal(
            client,
            lambda: container.transit_service.start_walk(
                "char_a",
                "home_char_a_bedroom",
                "home_kitchen",
                target_activity="下楼煮茶",
                source="schedule",
            ),
        )
        assert walk_a is not None

        # Empty message returns 400 without cancelling walk
        bad_empty = client.post(
            "/api/chat/send",
            json={
                "channel": "in_person",
                "room_key": "room:home_kitchen",
                "room_id": "home_kitchen",
                "visible_char_ids": [],
                "content": "",
            },
            headers=headers,
        )
        assert bad_empty.status_code == 400
        assert container.transit_service.get_transit("char_a") is not None

        chat_in_person = client.post(
            "/api/chat/send",
            json={
                "channel": "in_person",
                "room_key": "room:home_kitchen",
                "room_id": "home_kitchen",
                "visible_char_ids": [],
                "content": "茶壶我先放灶上了",
            },
            headers=headers,
        )
        assert chat_in_person.status_code == 200
        sse_in_person = _parse_sse_events(chat_in_person.text)
        assert any(e.get("type") == "character_done" and e.get("character_id") == "char_a" for e in sse_in_person)

        async def _get_room(cid: str) -> str | None:
            row = await container.db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (cid,))
            return str(row["room_id"]) if row and row["room_id"] else None

        assert _run_portal(client, lambda: _get_room("char_a")) == "home_kitchen"
        assert container.transit_service.get_transit("char_a") is None
        assert any(
            et == "character.moved"
            and p.get("character_id") == "char_a"
            and p.get("final_room_id") == "home_kitchen"
            and p.get("early_arrival") is True
            for et, p in broadcasts
        )

        # 3. Move user to home_living; stationary char_b blocks phone (409), walking-away char_b allows phone (200)
        assert client.post("/api/map/move-user", json={"room_id": "home_living"}, headers=headers).status_code == 200
        blocked = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:dm:char_b",
                "visible_char_ids": ["char_b"],
                "content": "你在客厅吗",
            },
            headers=headers,
        )
        assert blocked.status_code == 409
        assert blocked.json()["error"]["code"] == "ERR_CHARACTER_IN_SAME_ROOM"

        broadcasts.clear()
        walk_b = _run_portal(
            client,
            lambda: container.transit_service.start_walk(
                "char_b",
                "home_living",
                "cafe_bar",
                target_activity="去咖啡馆买甜点",
                source="schedule",
            ),
        )
        assert walk_b is not None  # 3 hops * 0.20s = 600ms

        phone_ok = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:dm:char_b",
                "visible_char_ids": ["char_b"],
                "content": "路上小心，记得多喝水呀",
            },
            headers=headers,
        )
        assert phone_ok.status_code == 200
        sse_phone = _parse_sse_events(phone_ok.text)
        assert any(e.get("type") == "character_done" and e.get("character_id") == "char_b" for e in sse_phone)

        # Walk must remain intact after phone DM
        chars_mid = client.get("/api/characters", headers=headers).json()["characters"]
        char_b_mid = next(c for c in chars_mid if c["id"] == "char_b")
        assert char_b_mid["transit"] is not None
        assert char_b_mid["transit"]["walk_id"] == walk_b["walk_id"]

        # Wait for natural completion to cafe_bar
        _wait_until_sync(lambda: container.transit_service.get_transit("char_b") is None, timeout=3.0)
        assert _run_portal(client, lambda: _get_room("char_b")) == "cafe_bar"
        assert any(
            et == "character.moved"
            and p.get("character_id") == "char_b"
            and p.get("final_room_id") == "cafe_bar"
            and p.get("early_arrival") is False
            for et, p in broadcasts
        )


# ---------------------------------------------------------------------------
# T5: All Schedule Entrypoints Walking + PUT /api/characters/{id} Walk Cancel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t5_service_schedule_entrypoints_walk_smoothly(tmp_path: Path) -> None:
    """revise_from_interaction [STUB: LLM], patch_slot, split_hour, and merge_hour all walk smoothly."""
    settings, db, ws_hub = await _init_world(tmp_path, walk_seconds_per_hop=0.12)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.12)
    fixed_now = datetime(2026, 12, 10, 14, 10, tzinfo=TZ)
    target_date = "2026-12-10"

    # [STUB: LLM]
    stub_llm = _StubLLM(
        complete_responses=[
            {
                "should_revise": True,
                "revisions": [
                    {
                        "local_date": target_date,
                        "hour": 14,
                        "timing": "now",
                        "start_minute": 0,
                        "duration_minutes": 60,
                        "room_id": "home_kitchen",
                        "activity": "现在去厨房热牛奶",
                        "companion_with": ["user"],
                        "reason": "聊天中决定去厨房热牛奶",
                    }
                ],
            }
        ]
    )
    sched_svc = ScheduleService(
        db=db,
        settings=settings,
        llm_client=stub_llm,
        ws_hub=ws_hub,
        transit_service=transit,
    )

    try:
        await _seed_24h_schedule(
            db,
            "char_a",
            target_date,
            overrides={14: ("home_living", "在客厅看画册", "planned", 0, "daily_gen")},
        )

        # 5a. revise_from_interaction ([STUB: LLM]) -> smooth walk, no premature character.moved
        ws_hub.clear()
        rev_res = await sched_svc.revise_from_interaction(
            "char_a",
            "我现在去厨房热杯牛奶吧",
            now=fixed_now,
        )
        assert rev_res["revised"] is True
        assert rev_res["moved"] is None
        assert rev_res["transit"] is not None
        assert rev_res["transit"]["source"] == "user_interaction"
        assert rev_res["transit"]["from_room_id"] == "home_living"
        assert rev_res["transit"]["to_room_id"] == "home_kitchen"
        assert len(ws_hub.by_type("character.walking")) == 1
        assert ws_hub.by_type("character.moved") == []

        st_mid_rev = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_mid_rev is not None and st_mid_rev["room_id"] == "home_living"

        await _wait_until(
            lambda: transit.get_transit("char_a") is None and len(ws_hub.by_type("character.moved")) == 1,
            timeout=2.0,
        )
        st_done_rev = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_done_rev is not None and st_done_rev["room_id"] == "home_kitchen"
        assert ws_hub.by_type("character.moved")[0]["via_walk"] is True

        # 5b. patch_slot -> smooth walk (home_kitchen -> home_char_a_bedroom, 2 hops = 240ms)
        ws_hub.clear()
        slot_14 = await db.fetchone(
            "SELECT id FROM schedule_slots WHERE character_id='char_a' AND local_date=? AND hour=14 AND start_minute=0",
            (target_date,),
        )
        assert slot_14 is not None
        await sched_svc.patch_slot(
            int(slot_14["id"]),
            {"room_id": "home_char_a_bedroom", "activity": "回二楼卧室拿画本"},
            now=fixed_now,
        )
        assert len(ws_hub.by_type("character.walking")) == 1
        assert ws_hub.by_type("character.walking")[0]["source"] == "manual"
        assert ws_hub.by_type("character.walking")[0]["to_room_id"] == "home_char_a_bedroom"
        assert ws_hub.by_type("character.moved") == []
        st_mid_patch = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_mid_patch is not None and st_mid_patch["room_id"] == "home_kitchen"

        await _wait_until(
            lambda: transit.get_transit("char_a") is None and len(ws_hub.by_type("character.moved")) == 1,
            timeout=2.0,
        )
        st_done_patch = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_done_patch is not None and st_done_patch["room_id"] == "home_char_a_bedroom"

        # 5c. split_hour + merge_hour covering active minute -> smooth walk, no premature character.moved
        ws_hub.clear()
        split_now = datetime(2026, 12, 10, 14, 35, tzinfo=TZ)
        split_slots = await sched_svc.split_hour(
            "char_a",
            target_date,
            14,
            mode="split_at",
            split_at_minute=30,
            second_room_id="home_living",
            second_activity="下半小时去客厅画画",
            now=split_now,
        )
        assert len(split_slots) == 2
        assert len(ws_hub.by_type("character.walking")) == 1
        assert ws_hub.by_type("character.walking")[0]["to_room_id"] == "home_living"
        assert ws_hub.by_type("character.moved") == []

        await _wait_until(
            lambda: transit.get_transit("char_a") is None and len(ws_hub.by_type("character.moved")) == 1,
            timeout=2.0,
        )
        st_after_split = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_after_split is not None and st_after_split["room_id"] == "home_living"

        ws_hub.clear()
        first_slot_id = int(split_slots[0]["id"])  # home_char_a_bedroom
        await sched_svc.merge_hour(
            "char_a",
            target_date,
            14,
            keep_slot_id=first_slot_id,
            now=split_now,
        )
        assert len(ws_hub.by_type("character.walking")) == 1
        assert ws_hub.by_type("character.walking")[0]["to_room_id"] == "home_char_a_bedroom"
        assert ws_hub.by_type("character.moved") == []

        await _wait_until(
            lambda: transit.get_transit("char_a") is None and len(ws_hub.by_type("character.moved")) == 1,
            timeout=2.0,
        )
        st_after_merge = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
        assert st_after_merge is not None and st_after_merge["room_id"] == "home_char_a_bedroom"
    finally:
        await transit.stop()
        await db.close()


@_SKIP_WITHOUT_FASTAPI
def test_t5_http_invite_patch_and_put_character_cancels_walk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E FastAPI TestClient: invite walks & recommends in_person, HTTP patch_slot walks, PUT cancels walk."""
    fixed_now = datetime(2026, 12, 10, 14, 22, tzinfo=TZ)
    target_date = "2026-12-10"
    monkeypatch.setattr(schedule_api, "get_local_now", lambda _tz=None: fixed_now)
    monkeypatch.setattr(
        schedule_service_mod,
        "_resolve_local_dt",
        lambda tz, now=None: fixed_now if now is None else (now.astimezone(tz) if now.tzinfo else now.replace(tzinfo=tz)),
    )

    app = _build_transit_app(tmp_path, monkeypatch, seconds_per_hop=0.20, subdir="t5_http")
    with TestClient(app) as client:
        container = app.state.container
        _token, headers = _login(client)

        broadcasts: list[tuple[str, dict[str, Any]]] = []
        orig_broadcast = container.ws_hub.broadcast

        async def _spy_broadcast(event_type: str, payload: dict[str, Any]) -> Any:
            broadcasts.append((event_type, dict(payload)))
            return await orig_broadcast(event_type, payload)

        container.ws_hub.broadcast = _spy_broadcast  # type: ignore[method-assign]

        async def _seed() -> None:
            now_iso = utc_now_iso()
            async with container.db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                    VALUES
                      ('char_a', '林晚', '温和室友', '你是林晚。', '{}', 0, 1, ?, ?),
                      ('char_b', '苏禾', '开朗室友', '你是苏禾。', '{}', 1, 1, ?, ?)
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
                      ('char_a', 'home_char_a_bedroom', '在卧室午休', 'planned', 'asleep', 1, ?, ?),
                      ('char_b', 'cafe_bar', '在咖啡馆喝拿铁', 'planned', 'awake', 1, ?, ?)
                    """,
                    (now_iso, now_iso, now_iso, now_iso),
                )
            # char_a has full 24h schedule; char_b intentionally has NO schedule rows (empty-hour invite branch!)
            await _seed_24h_schedule(
                container.db,
                "char_a",
                target_date,
                overrides={14: ("home_char_a_bedroom", "在卧室午休", "planned", 0, "daily_gen")},
            )

        _run_portal(client, _seed)

        async def _get_state(cid: str) -> dict[str, Any]:
            row = await container.db.fetchone(
                "SELECT room_id, sleep_state, activity_text FROM character_states WHERE character_id = ?",
                (cid,),
            )
            assert row is not None
            return dict(row)

        # Put user in home_living so inviting to home_living targets user's exact room
        assert client.post("/api/map/move-user", json={"room_id": "home_living"}, headers=headers).status_code == 200

        # 1. POST /api/schedule/invite (existing-hour branch) to user's room: walks smoothly & recommends in_person
        broadcasts.clear()
        inv_a = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_a",
                "date": target_date,
                "hour": 14,
                "room_id": "home_living",
                "activity": "一起在客厅看电影",
            },
            headers=headers,
        )
        assert inv_a.status_code == 200
        body_a = inv_a.json()
        assert body_a["transit"] is not None
        assert body_a["transit"]["to_room_id"] == "home_living"
        assert body_a["transit"]["hops"] == 2
        assert body_a["invite_context"]["recommended_channel"] == "in_person"
        assert body_a["invite_context"]["recommended_room_key"] == "room:home_living"
        assert body_a["invite_context"]["transit"]["walk_id"] == body_a["transit"]["walk_id"]

        assert any(et == "character.walking" and p["character_id"] == "char_a" for et, p in broadcasts)
        assert not any(et == "character.moved" and p["character_id"] == "char_a" for et, p in broadcasts)
        st_a_mid = _run_portal(client, lambda: _get_state("char_a"))
        assert st_a_mid["room_id"] == "home_char_a_bedroom"
        assert st_a_mid["sleep_state"] == "awake"

        _wait_until_sync(lambda: container.transit_service.get_transit("char_a") is None, timeout=3.0)
        assert _run_portal(client, lambda: _get_state("char_a"))["room_id"] == "home_living"
        assert any(
            et == "character.moved"
            and p["character_id"] == "char_a"
            and p.get("via_walk") is True
            and p.get("final_room_id") == "home_living"
            for et, p in broadcasts
        )

        # 2. PATCH /api/schedules/slots/{id} via HTTP on the active slot walks smoothly
        active_slot_id = int(body_a["slot"]["id"])
        broadcasts.clear()
        patch_resp = client.patch(
            f"/api/schedules/slots/{active_slot_id}",
            json={"room_id": "home_kitchen", "activity": "厨房端水果盘"},
            headers=headers,
        )
        assert patch_resp.status_code == 200
        assert any(
            et == "character.walking"
            and p["character_id"] == "char_a"
            and p["to_room_id"] == "home_kitchen"
            for et, p in broadcasts
        )
        assert not any(et == "character.moved" and p["character_id"] == "char_a" for et, p in broadcasts)
        assert _run_portal(client, lambda: _get_state("char_a"))["room_id"] == "home_living"

        _wait_until_sync(lambda: container.transit_service.get_transit("char_a") is None, timeout=3.0)
        assert _run_portal(client, lambda: _get_state("char_a"))["room_id"] == "home_kitchen"

        # 3. POST /api/schedule/invite (empty-hour branch) for char_b (cafe_bar -> home_living, 3 hops = 600ms)
        #    followed immediately by PUT /api/characters/char_b manual room_id override cancelling active walk!
        broadcasts.clear()
        inv_b = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_b",
                "date": target_date,
                "hour": 14,
                "room_id": "home_living",
                "activity": "回客厅一起聊天",
            },
            headers=headers,
        )
        assert inv_b.status_code == 200
        body_b = inv_b.json()
        assert body_b["transit"] is not None
        assert body_b["transit"]["source"] == "invite"
        assert body_b["transit"]["to_room_id"] == "home_living"
        assert body_b["transit"]["duration_ms"] == 600
        assert body_b["invite_context"]["recommended_channel"] == "in_person"
        assert not any(et == "character.moved" and p["character_id"] == "char_b" for et, p in broadcasts)

        # Manually override char_b's room_id mid-walk -> MUST cancel active walk so old timer cannot overwrite
        put_resp = client.put(
            "/api/characters/char_b",
            json={"room_id": "bookstore_reading"},
            headers=headers,
        )
        assert put_resp.status_code == 200
        put_body = put_resp.json()
        assert put_body["room_id"] == "bookstore_reading"
        assert put_body["transit"] is None
        assert container.transit_service.get_transit("char_b") is None

        # Wait well past the cancelled walk's 600ms timer to prove ZERO stale overwrite or moved event
        time.sleep(0.80)
        assert _run_portal(client, lambda: _get_state("char_b"))["room_id"] == "bookstore_reading"
        assert not any(
            et == "character.moved"
            and p.get("character_id") == "char_b"
            and p.get("to_room_id") == "home_living"
            for et, p in broadcasts
        )


@pytest.mark.asyncio
async def test_arrival_commit_race_holds_transit_until_db_committed_and_handles_closed_db(
    tmp_path: Path,
) -> None:
    """Regression test for #813 transit arrival commit race and graceful DB-closed shutdown."""
    _settings, db, ws_hub = await _init_world(tmp_path, walk_seconds_per_hop=0.06)
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.06)

    try:
        walk = await transit.start_walk(
            "char_a",
            "home_living",
            "home_kitchen",  # 1 hop = 60ms
            target_activity="去厨房泡茶",
            source="schedule",
        )
        assert walk is not None
        walk_id = walk["walk_id"]

        # Hold SQLite write lock PAST arrive_at (140ms > 60ms) so _timer_worker wakes up
        # and blocks waiting for write_transaction().
        async with db._write_lock:
            await asyncio.sleep(0.14)
            # Even though now >= arrive_at, DB has NOT committed yet -> get_transit MUST NOT return None!
            snap = transit.get_transit("char_a")
            assert snap is not None, "get_transit() returned None before arrival DB commit completed"
            assert snap["walk_id"] == walk_id
            assert snap["remaining_ms"] == 0
            assert "char_a" in transit.get_all_transits()
            assert "char_a" in transit.get_characters_heading_to("home_kitchen")

            st_before = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = 'char_a'")
            assert st_before is not None and st_before["room_id"] == "home_living"

        # Once write lock releases, the very instant get_transit("char_a") becomes None,
        # DB room_id MUST already be committed as 'home_kitchen' (zero race window).
        await _wait_until(lambda: transit.get_transit("char_a") is None, timeout=2.0, interval=0.005)
        st_after = await db.fetchone("SELECT room_id, activity_text FROM character_states WHERE character_id = 'char_a'")
        assert st_after is not None
        assert st_after["room_id"] == "home_kitchen"
        assert st_after["activity_text"] == "去厨房泡茶"
        moved = ws_hub.by_type("character.moved")
        assert len(moved) == 1 and moved[0]["final_room_id"] == "home_kitchen"

        # Verify stop() drains an in-flight commit cleanly instead of crashing on closed DB
        ws_hub.clear()
        walk2 = await transit.start_walk(
            "char_a",
            "home_kitchen",
            "home_living",
            target_activity="端茶回客厅",
            source="schedule",
        )
        assert walk2 is not None
        async with db._write_lock:
            await asyncio.sleep(0.12)
            stop_task = asyncio.create_task(transit.stop())
            await asyncio.sleep(0.02)
        await stop_task
        assert transit.get_transit("char_a") is None

        # Verify _commit_arrival after db.close() exits cleanly without ProgrammingError / ValueError
        transit2 = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=5.0)
        walk3 = await transit2.start_walk("char_b", "home_char_b_bedroom", "home_living", source="schedule")
        assert walk3 is not None
        await db.close()
        res_closed = await transit2._commit_arrival("char_b", walk3["walk_id"], early=False)
        assert res_closed is None
        await transit2.stop()
    finally:
        await transit.stop()
        await db.close()
