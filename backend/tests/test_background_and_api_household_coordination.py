"""Tests for BackgroundLifeScheduler & POST /api/schedules/generate household coordination integration.

Coverage:
1. ``BackgroundLifeScheduler._ensure_daily_schedules``:
   - Delegates to ``schedule_service.generate_coordinated_daily_schedules`` with exact
     ``tasks_spec``, ``local_date``, ``now``, ``char_timeout_seconds``, and
     ``force_meal_plan_regen=False``; classifies ``generated_schedules`` and
     ``fallback_healed_schedules`` across success, ``fallback_used=True``,
     ``timed_out=True``, and ``ok=False`` outcomes.
   - Preserves backward-compatible ``asyncio.gather`` fallback when given a lightweight
     stub ``schedule_service`` without ``generate_coordinated_daily_schedules``.
   - End-to-end with real ``ScheduleService`` + real DB: 3 cohabiting characters in
     ``run_tick`` at 00:05 execute serially within the household group (previous member's
     24h slots persisted before next member runs) and isolate per-character timeouts.
2. ``POST /api/schedules/generate``:
   - All-character mode (``character_id=None``) delegates to
     ``generate_coordinated_daily_schedules(..., force_meal_plan_regen=bool(force_unlocked))``
     and preserves the ``{"local_date": ..., "schedules": [...]}`` contract.
   - Single-character mode (``character_id`` provided) calls ``generate_daily_schedule``
     directly without touching ``generate_coordinated_daily_schedules``.
   - Explicit error propagation when any outcome has ``ok=False``, carries an ``AppError``,
     omits ``schedule``, or returns an incomplete list (never silently returns partial data).
   - Graceful fallback to sequential ``generate_daily_schedule`` when a service double
     lacks ``generate_coordinated_daily_schedules``.
   - End-to-end FastAPI ``TestClient`` test with real ``ScheduleService`` (``[STUB: LLM]``)
     confirming household meal plan + serial coordination + ``force_unlocked=True`` regen.

Note: External LLM calls and isolated contract doubles are explicitly marked ``[STUB]``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pytest

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.world.background_life import BackgroundLifeScheduler, FALLBACK_REGEN_STATE_KEY
from app.world.schedule_service import ScheduleService

TZ = ZoneInfo("Asia/Shanghai")


class _StubLLM:
    """Deterministic [STUB: LLM] client recording calls and replaying scripted outcomes."""

    def __init__(self, handler: Callable[[dict[str, Any], int], Any], *, db: Database | None = None) -> None:
        self._handler = handler
        self.db = db
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: Any = None,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> LLMResult:
        call = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": messages,
            "manifest": manifest,
            "character_id": character_id,
            "params": dict(params or {}),
        }
        self.calls.append(call)
        outcome = self._handler(call, len(self.calls))
        if asyncio.iscoroutine(outcome):
            outcome = await outcome
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, LLMResult):
            return outcome
        content = json.dumps(outcome, ensure_ascii=False) if isinstance(outcome, dict) else str(outcome)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_coord_stub_{len(self.calls)}",
            provider_id="stub_prov",
            model_id=f"stub_{purpose}",
        )


def _make_24h_slots(
    *,
    bedroom_id: str = "home_char_a_bedroom",
    day_room_id: str = "home_living",
    activity_prefix: str = "日常活动",
) -> list[dict[str, Any]]:
    return [
        {
            "hour": h,
            "room_id": bedroom_id if (h < 7 or h >= 23) else day_room_id,
            "activity": "在自己房间安静睡觉" if (h < 7 or h >= 23) else f"{activity_prefix}_{h:02d}",
            "detail_note": "",
            "companion_with": [],
        }
        for h in range(24)
    ]


async def _seed_characters(
    db: Database,
    specs: list[tuple[str, str, str, int]],
) -> None:
    """Insert enabled characters and initial states.

    Each tuple in ``specs`` is ``(char_id, name, bedroom_room_id, sort_order)``.
    """
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for cid, name, bedroom_id, order_idx in specs:
            routine = json.dumps(
                {"bedroom_room_id": bedroom_id, "wake_hour": 7, "sleep_hour": 23},
                ensure_ascii=False,
            )
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, aliases_json, short_bio, persona_text,
                  default_routine_json, tts_provider, tts_voice_id, tts_config_json,
                  sort_order, enabled, created_at, updated_at
                )
                VALUES (?, ?, '[]', ?, ?, ?, 'fish_audio', 'voice_stub', '{}', ?, 1, ?, ?)
                """,
                (cid, name, f"{name}简介", f"<Role_Profile>\n{name}人设\n</Role_Profile>", routine, order_idx, now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO character_states (
                  character_id, room_id, activity_text, activity_basis,
                  energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
                  mood_updated_at, sleep_state, busy_until, conditions_json,
                  input_epoch, updated_at
                )
                VALUES (?, ?, '休息中', 'planned', 80, 6.0, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 0, ?)
                """,
                (cid, bedroom_id, now_iso, now_iso),
            )


async def _seed_fallback_24h(db: Database, char_id: str, local_date: str) -> None:
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for h in range(24):
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, room_id, activity, detail_note,
                  companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 'home_living', ?, '', '[]', 'planned', NULL, 'fallback', 0, ?)
                """,
                (char_id, local_date, h, f"模板活动_{h:02d}", now_iso),
            )


async def _init_db(tmp_path: Path, name: str = "coord_data") -> tuple[Settings, Database]:
    settings = Settings(data_dir=tmp_path / name, admin_password="CoordTestPassword!9")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    await db.set_config("user_room_id", "home_my_bedroom")
    return settings, db


# ---------------------------------------------------------------------------
# 1. BackgroundLifeScheduler._ensure_daily_schedules contract & fallback tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_background_ensure_daily_schedules_delegates_to_coordinated_entrypoint_and_classifies_outcomes(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] _ensure_daily_schedules passes exact args to coordinated entrypoint and handles all outcome states."""
    settings, db = await _init_db(tmp_path, "bg_coord_contract")
    try:
        today = "2026-12-12"
        local_dt = datetime(2026, 12, 12, 10, 0, tzinfo=TZ)
        await _seed_characters(
            db,
            [
                ("char_a", "林汐", "home_char_a_bedroom", 0),
                ("char_b", "白桃", "home_char_b_bedroom", 1),
                ("char_c", "苏晚晴", "home_living", 2),
                ("char_d", "沈星", "home_living", 3),
                ("char_e", "陆安", "home_living", 4),
            ],
        )
        # char_b & char_c have 24 fallback slots -> eligible for fallback_self_heal.
        # char_a, char_d, char_e have 0 slots -> missing_slots.
        await _seed_fallback_24h(db, "char_b", today)
        await _seed_fallback_24h(db, "char_c", today)

        recorded_calls: list[dict[str, Any]] = []

        class _CoordinatedScheduleServiceStub:
            async def generate_coordinated_daily_schedules(
                self,
                tasks_spec: list[tuple[str, bool, str]],
                *,
                local_date: str | None = None,
                now: datetime | None = None,
                char_timeout_seconds: float | None = None,
                force_meal_plan_regen: bool = False,
            ) -> list[dict[str, Any]]:
                recorded_calls.append(
                    {
                        "tasks_spec": list(tasks_spec),
                        "local_date": local_date,
                        "now": now,
                        "char_timeout_seconds": char_timeout_seconds,
                        "force_meal_plan_regen": force_meal_plan_regen,
                    }
                )
                return [
                    {
                        "character_id": "char_a",
                        "reason": "missing_slots",
                        "ok": True,
                        "timed_out": False,
                        "error": None,
                        "schedule": {"character_id": "char_a", "local_date": local_date, "fallback_used": False},
                    },
                    {
                        "character_id": "char_b",
                        "reason": "fallback_self_heal",
                        "ok": True,
                        "timed_out": False,
                        "error": None,
                        "schedule": {"character_id": "char_b", "local_date": local_date, "fallback_used": False},
                    },
                    {
                        "character_id": "char_c",
                        "reason": "fallback_self_heal",
                        "ok": True,
                        "timed_out": False,
                        "error": None,
                        "schedule": {"character_id": "char_c", "local_date": local_date, "fallback_used": True},
                    },
                    {
                        "character_id": "char_d",
                        "reason": "missing_slots",
                        "ok": False,
                        "timed_out": True,
                        "error": "TimeoutError",
                        "schedule": None,
                    },
                    {
                        "character_id": "char_e",
                        "reason": "missing_slots",
                        "ok": False,
                        "timed_out": False,
                        "error": "upstream 502 bad gateway",
                        "schedule": None,
                    },
                ]

            async def generate_daily_schedule(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                raise AssertionError("Legacy per-character generate_daily_schedule must not be called")

        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=_CoordinatedScheduleServiceStub(),
            schedule_char_timeout_seconds=12.5,
        )
        characters = await db.fetchall("SELECT id FROM characters WHERE enabled = 1 ORDER BY sort_order ASC, id ASC")

        with caplog.at_level(logging.WARNING, logger="app.world.background_life"):
            generated, healed = await scheduler._ensure_daily_schedules(
                characters=characters,
                local_dt=local_dt,
                today_str=today,
                current_hour=local_dt.hour,
                now_iso=utc_now_iso(),
            )

        assert len(recorded_calls) == 1
        call = recorded_calls[0]
        assert call["tasks_spec"] == [
            ("char_a", False, "missing_slots"),
            ("char_b", True, "fallback_self_heal"),
            ("char_c", True, "fallback_self_heal"),
            ("char_d", False, "missing_slots"),
            ("char_e", False, "missing_slots"),
        ]
        assert call["local_date"] == today
        assert call["now"] == local_dt
        assert call["char_timeout_seconds"] == pytest.approx(12.5)
        assert call["force_meal_plan_regen"] is False

        assert generated == ["char_a", "char_b", "char_c"]
        assert healed == ["char_b"], "fallback_used=True (char_c) must NOT be classified as fallback_healed"

        warn_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("timed out (12.5s)" in msg and "char=char_d" in msg for msg in warn_messages)
        assert any(
            "failed for char=char_e" in msg and "upstream 502 bad gateway" in msg for msg in warn_messages
        )

        regen_state = await db.get_config(FALLBACK_REGEN_STATE_KEY, {})
        assert isinstance(regen_state, dict)
        assert regen_state[f"char_b:{today}"]["attempts"] == 1
        assert regen_state[f"char_c:{today}"]["attempts"] == 1
        assert f"char_a:{today}" not in regen_state
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_background_ensure_daily_schedules_falls_back_for_legacy_stub_without_coordinated_method(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Lightweight schedule_service stub without generate_coordinated_daily_schedules still works."""
    settings, db = await _init_db(tmp_path, "bg_legacy_stub")
    try:
        today = "2026-12-12"
        local_dt = datetime(2026, 12, 12, 10, 0, tzinfo=TZ)
        await _seed_characters(
            db,
            [
                ("char_a", "林汐", "home_char_a_bedroom", 0),
                ("char_b", "白桃", "home_char_b_bedroom", 1),
                ("char_c", "苏晚晴", "home_living", 2),
                ("char_d", "沈星", "home_living", 3),
            ],
        )
        await _seed_fallback_24h(db, "char_b", today)

        legacy_calls: list[tuple[str, str | None, bool]] = []

        class _LegacyOnlyScheduleServiceStub:
            async def generate_daily_schedule(
                self,
                char_id: str,
                *,
                local_date: str | None = None,
                force_unlocked: bool = False,
                now: datetime | None = None,
            ) -> dict[str, Any]:
                legacy_calls.append((char_id, local_date, force_unlocked))
                if char_id == "char_c":
                    await asyncio.sleep(1.0)
                if char_id == "char_d":
                    raise RuntimeError("legacy boom")
                return {"character_id": char_id, "local_date": local_date, "fallback_used": False}

        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=_LegacyOnlyScheduleServiceStub(),
            schedule_char_timeout_seconds=0.1,
        )
        characters = await db.fetchall("SELECT id FROM characters WHERE enabled = 1 ORDER BY sort_order ASC, id ASC")

        with caplog.at_level(logging.WARNING, logger="app.world.background_life"):
            generated, healed = await scheduler._ensure_daily_schedules(
                characters=characters,
                local_dt=local_dt,
                today_str=today,
                current_hour=local_dt.hour,
                now_iso=utc_now_iso(),
            )

        assert {cid for cid, _d, _f in legacy_calls} == {"char_a", "char_b", "char_c", "char_d"}
        assert set(generated) == {"char_a", "char_b"}
        assert healed == ["char_b"]
        warn_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("timed out" in msg and "char=char_c" in msg for msg in warn_messages)
        assert any("failed for char=char_d" in msg and "legacy boom" in msg for msg in warn_messages)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. Real ScheduleService + BackgroundLifeScheduler 3-char cohabiting run_tick
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_background_run_tick_real_schedule_service_three_cohabiting_chars_serial_and_timeout_isolation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: LLM] Real ScheduleService + BackgroundLifeScheduler serializes 3 cohabiting chars & isolates timeout."""
    assert callable(
        getattr(ScheduleService, "generate_coordinated_daily_schedules", None)
    ), "ScheduleService.generate_coordinated_daily_schedules must be implemented before E2E verification"

    settings, db = await _init_db(tmp_path, "bg_real_svc_e2e")
    try:
        # All 3 characters live in place_id='home' sharing 'home_kitchen'.
        await _seed_characters(
            db,
            [
                ("char_a", "林汐", "home_char_a_bedroom", 0),
                ("char_b", "白桃", "home_char_b_bedroom", 1),
                ("char_c", "苏晚晴", "home_living", 2),
            ],
        )

        # --- Part A: 00:05 tick coordinates 3 cohabiting members serially ---
        target_date = "2026-12-12"
        in_flight_chars: set[str] = set()
        max_in_flight = 0
        started_order: list[str] = []
        prior_persisted_counts: list[tuple[str, str, int]] = []
        meal_plan_calls = 0

        async def _serial_handler(call: dict[str, Any], _n: int) -> Any:
            nonlocal max_in_flight, meal_plan_calls
            cid = call["character_id"]
            if cid is None:
                meal_plan_calls += 1
                return {
                    "meals": [
                        {
                            "meal_type": "dinner",
                            "meal_label": "晚饭",
                            "cook_hour": 18,
                            "eat_hour": 19,
                            "menu": "番茄炖牛腩配米饭",
                            "chef_id": "char_a",
                            "helper_ids": ["char_b"],
                            "diner_ids": ["char_a", "char_b", "char_c"],
                            "eat_room_id": "home_living",
                            "note": "晚上一起在客厅吃热乎晚饭",
                        }
                    ],
                    "solo_notes": {},
                    "summary": "今晚林汐掌勺番茄炖牛腩，白桃打下手，三人同桌吃晚饭。",
                }

            in_flight_chars.add(cid)
            max_in_flight = max(max_in_flight, len(in_flight_chars))
            try:
                if started_order:
                    prev_cid = started_order[-1]
                    row = await db.fetchone(
                        "SELECT COUNT(*) AS cnt FROM schedule_slots WHERE character_id = ? AND local_date = ?",
                        (prev_cid, target_date),
                    )
                    prior_persisted_counts.append((cid, prev_cid, int(row["cnt"]) if row else 0))
                started_order.append(cid)
                await asyncio.sleep(0.03)
                bedroom_map = {
                    "char_a": "home_char_a_bedroom",
                    "char_b": "home_char_b_bedroom",
                    "char_c": "home_living",
                }
                day_room_map = {
                    "char_a": "cafe_window",
                    "char_b": "bookstore_reading",
                    "char_c": "park_lake",
                }
                return {
                    "town_weather": "冬日微晴",
                    "daily_outfit": f"{cid}的针织毛衣",
                    "slots": _make_24h_slots(
                        bedroom_id=bedroom_map[cid],
                        day_room_id=day_room_map[cid],
                        activity_prefix=f"{cid}_日常",
                    ),
                }
            finally:
                in_flight_chars.discard(cid)

        stub_llm = _StubLLM(_serial_handler, db=db)
        svc = ScheduleService(
            db=db,
            settings=settings,
            llm_client=stub_llm,
            transient_retry_backoff_seconds=0.0,
        )
        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=svc,
            llm_client=stub_llm,
        )

        tick_res = await scheduler.run_tick(now=datetime(2026, 12, 12, 0, 5, tzinfo=TZ))
        assert set(tick_res["generated_schedules"]) == {"char_a", "char_b", "char_c"}
        assert meal_plan_calls == 1, "Shared household meal plan should be generated once for the 3-char home"
        assert max_in_flight == 1, f"Cohabiting household members must run serially, got max_in_flight={max_in_flight}"
        assert len(prior_persisted_counts) == 2
        for cur_cid, prev_cid, cnt in prior_persisted_counts:
            assert cnt == 24, (
                f"Expected previous cohabiting member {prev_cid} to have 24 persisted slots before {cur_cid} ran, got {cnt}"
            )
        for cid in ("char_a", "char_b", "char_c"):
            rows = await db.fetchall(
                "SELECT source FROM schedule_slots WHERE character_id = ? AND local_date = ?",
                (cid, target_date),
            )
            assert len(rows) == 24 and all(r["source"] == "daily_gen" for r in rows)

        # --- Part B: Next-day 00:05 tick isolates a single hung character timeout ---
        next_day = "2026-12-13"

        async def _timeout_a_fast_bc(call: dict[str, Any], _n: int) -> Any:
            cid = call["character_id"]
            if cid is None:
                return {}
            if cid == "char_a":
                await asyncio.sleep(2.0)  # Exceeds 0.15s per-character timeout
            bedroom_map = {
                "char_a": "home_char_a_bedroom",
                "char_b": "home_char_b_bedroom",
                "char_c": "home_living",
            }
            return {
                "town_weather": "晴冷",
                "daily_outfit": "米白厚毛衣",
                "slots": _make_24h_slots(
                    bedroom_id=bedroom_map.get(cid, "home_living"),
                    day_room_id="home_living",
                    activity_prefix=f"{cid}_次日",
                ),
            }

        llm_to = _StubLLM(_timeout_a_fast_bc, db=db)
        svc_to = ScheduleService(
            db=db,
            settings=settings,
            llm_client=llm_to,
            transient_retry_backoff_seconds=0.0,
        )
        sched_to = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=svc_to,
            llm_client=llm_to,
            schedule_char_timeout_seconds=0.15,
        )

        loop = asyncio.get_running_loop()
        t0 = loop.time()
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.world.background_life"):
            tick_next = await sched_to.run_tick(now=datetime(2026, 12, 13, 0, 5, tzinfo=TZ))
        elapsed = loop.time() - t0

        assert elapsed < 1.0, f"Per-character timeout must not block for 2.0s hung char_a (took {elapsed:.2f}s)"
        assert set(tick_next["generated_schedules"]) == {"char_b", "char_c"}
        assert "char_a" not in tick_next["generated_schedules"]
        for cid, expected_cnt in (("char_a", 0), ("char_b", 24), ("char_c", 24)):
            row = await db.fetchone(
                "SELECT COUNT(*) AS cnt FROM schedule_slots WHERE character_id = ? AND local_date = ?",
                (cid, next_day),
            )
            assert int(row["cnt"]) == expected_cnt
        assert any(
            "timed out" in r.message and "char=char_a" in r.message
            for r in caplog.records
            if r.levelno >= logging.WARNING
        )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. POST /api/schedules/generate API contract tests (all vs single & errors)
# ---------------------------------------------------------------------------


def test_api_post_schedules_generate_all_vs_single_and_error_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: ScheduleService] FastAPI POST /api/schedules/generate routing, flags, fallback, and error surfacing."""
    from fastapi.testclient import TestClient

    from app.api import schedule as schedule_api
    from app.main import create_app

    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    fixed_now = datetime(2026, 12, 14, 9, 30, tzinfo=TZ)
    target_date = "2026-12-14"
    monkeypatch.setattr(schedule_api, "get_local_now", lambda _tz=None: fixed_now)

    password = "ApiCoordTestPass!2026"
    settings = Settings(data_dir=tmp_path / "api_coord_contract", admin_password=password)
    app = create_app(settings)

    def _run_loop(client: TestClient, coro_factory: Callable[[], Any]) -> Any:
        portal = getattr(client, "portal", None)
        assert portal is not None
        return portal.call(coro_factory)

    with TestClient(app) as client:
        container = app.state.container
        _run_loop(
            client,
            lambda: _seed_characters(
                container.db,
                [
                    ("char_a", "林汐", "home_char_a_bedroom", 0),
                    ("char_b", "白桃", "home_char_b_bedroom", 1),
                ],
            ),
        )

        # Unauthenticated request strictly returns 401
        unauth = client.post("/api/schedules/generate", json={"date": target_date})
        assert unauth.status_code == 401

        login = client.post("/api/auth/login", json={"password": password, "issue_token": True})
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['token']}"}

        coord_calls: list[dict[str, Any]] = []
        single_calls: list[dict[str, Any]] = []
        mode = {"behavior": "ok"}

        class _SpyCoordinatedService:
            async def generate_daily_schedule(
                self,
                character_id: str,
                *,
                local_date: str | None = None,
                force_unlocked: bool = False,
                now: datetime | None = None,
            ) -> dict[str, Any]:
                single_calls.append(
                    {
                        "character_id": character_id,
                        "local_date": local_date,
                        "force_unlocked": force_unlocked,
                        "now": now,
                    }
                )
                return {
                    "character_id": character_id,
                    "local_date": local_date or target_date,
                    "slots": [],
                    "fallback_used": False,
                }

            async def generate_coordinated_daily_schedules(
                self,
                tasks_spec: list[tuple[str, bool, str]],
                *,
                local_date: str | None = None,
                now: datetime | None = None,
                char_timeout_seconds: float | None = None,
                force_meal_plan_regen: bool = False,
            ) -> list[dict[str, Any]]:
                coord_calls.append(
                    {
                        "tasks_spec": list(tasks_spec),
                        "local_date": local_date,
                        "now": now,
                        "char_timeout_seconds": char_timeout_seconds,
                        "force_meal_plan_regen": force_meal_plan_regen,
                    }
                )
                beh = mode["behavior"]
                if beh == "fail_string":
                    return [
                        {
                            "character_id": "char_a",
                            "reason": "api_generate_all",
                            "ok": True,
                            "timed_out": False,
                            "error": None,
                            "schedule": {"character_id": "char_a", "local_date": target_date, "slots": []},
                        },
                        {
                            "character_id": "char_b",
                            "reason": "api_generate_all",
                            "ok": False,
                            "timed_out": False,
                            "error": "model route down",
                            "schedule": None,
                        },
                    ]
                if beh == "fail_app_error":
                    return [
                        {
                            "character_id": "char_a",
                            "reason": "api_generate_all",
                            "ok": False,
                            "timed_out": False,
                            "error": "rate limited",
                            "exception": AppError("ERR_UPSTREAM_RATE_LIMITED", "触发限流", status_code=429),
                            "schedule": None,
                        },
                    ]
                if beh == "missing_schedule_payload":
                    return [
                        {
                            "character_id": "char_a",
                            "reason": "api_generate_all",
                            "ok": True,
                            "timed_out": False,
                            "error": None,
                            "schedule": None,
                        },
                        {
                            "character_id": "char_b",
                            "reason": "api_generate_all",
                            "ok": True,
                            "timed_out": False,
                            "error": None,
                            "schedule": {"character_id": "char_b", "local_date": target_date, "slots": []},
                        },
                    ]
                if beh == "incomplete_outcomes":
                    return [
                        {
                            "character_id": "char_a",
                            "reason": "api_generate_all",
                            "ok": True,
                            "timed_out": False,
                            "error": None,
                            "schedule": {"character_id": "char_a", "local_date": target_date, "slots": []},
                        },
                    ]
                return [
                    {
                        "character_id": cid,
                        "reason": reason,
                        "ok": True,
                        "timed_out": False,
                        "error": None,
                        "schedule": {
                            "character_id": cid,
                            "local_date": local_date or target_date,
                            "slots": [{"hour": 9, "activity": f"{cid}_plan"}],
                            "fallback_used": False,
                        },
                    }
                    for cid, _force, reason in tasks_spec
                ]

        container.schedule_service = _SpyCoordinatedService()

        # Case 1A: All-character mode with force_unlocked=True -> force_meal_plan_regen=True
        resp_all_force = client.post(
            "/api/schedules/generate",
            json={"date": target_date, "force_unlocked": True},
            headers=headers,
        )
        assert resp_all_force.status_code == 200
        body_all = resp_all_force.json()
        assert body_all["local_date"] == target_date
        assert [s["character_id"] for s in body_all["schedules"]] == ["char_a", "char_b"]
        assert len(coord_calls) == 1
        assert len(single_calls) == 0
        assert coord_calls[0]["tasks_spec"] == [
            ("char_a", True, "api_generate_all"),
            ("char_b", True, "api_generate_all"),
        ]
        assert coord_calls[0]["local_date"] == target_date
        assert coord_calls[0]["now"] == fixed_now
        assert coord_calls[0]["force_meal_plan_regen"] is True

        # Case 1B: All-character mode with force_unlocked=False -> force_meal_plan_regen=False
        resp_all_noforce = client.post(
            "/api/schedules/generate",
            json={"date": target_date, "force_unlocked": False},
            headers=headers,
        )
        assert resp_all_noforce.status_code == 200
        assert len(coord_calls) == 2
        assert coord_calls[1]["tasks_spec"] == [
            ("char_a", False, "api_generate_all"),
            ("char_b", False, "api_generate_all"),
        ]
        assert coord_calls[1]["force_meal_plan_regen"] is False

        # Case 2: Single-character mode -> bypasses coordinated entrypoint
        resp_single = client.post(
            "/api/schedules/generate",
            json={"character_id": "char_a", "date": target_date, "force_unlocked": True},
            headers=headers,
        )
        assert resp_single.status_code == 200
        assert resp_single.json()["character_id"] == "char_a"
        assert len(coord_calls) == 2, "Single-character mode must NOT call generate_coordinated_daily_schedules"
        assert len(single_calls) == 1
        assert single_calls[0]["character_id"] == "char_a"
        assert single_calls[0]["local_date"] == target_date
        assert single_calls[0]["force_unlocked"] is True

        # Case 3: Reverse check — one character fails (ok=False, string error) -> explicit HTTP 500 error
        mode["behavior"] = "fail_string"
        resp_fail = client.post(
            "/api/schedules/generate",
            json={"date": target_date, "force_unlocked": True},
            headers=headers,
        )
        assert resp_fail.status_code == 500
        err_payload = resp_fail.json()["error"]
        assert err_payload["code"] == "ERR_SCHEDULE_GENERATE_FAILED"
        assert "char_b" in err_payload["message"]
        assert "model route down" in err_payload["message"]

        # Case 4: Reverse check — outcome carries AppError -> preserves original status_code & error code
        mode["behavior"] = "fail_app_error"
        resp_app_err = client.post(
            "/api/schedules/generate",
            json={"date": target_date},
            headers=headers,
        )
        assert resp_app_err.status_code == 429
        assert resp_app_err.json()["error"]["code"] == "ERR_UPSTREAM_RATE_LIMITED"

        # Case 5: Reverse check — ok=True with schedule=None or missing character -> explicit error, never partial list
        mode["behavior"] = "missing_schedule_payload"
        resp_missing_sched = client.post("/api/schedules/generate", json={"date": target_date}, headers=headers)
        assert resp_missing_sched.status_code == 500
        assert resp_missing_sched.json()["error"]["code"] == "ERR_SCHEDULE_GENERATE_FAILED"

        mode["behavior"] = "incomplete_outcomes"
        resp_incomplete = client.post("/api/schedules/generate", json={"date": target_date}, headers=headers)
        assert resp_incomplete.status_code == 500
        assert resp_incomplete.json()["error"]["code"] == "ERR_SCHEDULE_GENERATE_FAILED"
        assert "char_b" in resp_incomplete.json()["error"]["message"]

        # Case 6: Legacy service without generate_coordinated_daily_schedules falls back cleanly
        legacy_api_calls: list[str] = []

        class _LegacyApiService:
            async def generate_daily_schedule(
                self,
                character_id: str,
                *,
                local_date: str | None = None,
                force_unlocked: bool = False,
                now: datetime | None = None,
            ) -> dict[str, Any]:
                legacy_api_calls.append(character_id)
                return {
                    "character_id": character_id,
                    "local_date": local_date or target_date,
                    "slots": [],
                }

        container.schedule_service = _LegacyApiService()
        resp_legacy = client.post(
            "/api/schedules/generate",
            json={"date": target_date, "force_unlocked": False},
            headers=headers,
        )
        assert resp_legacy.status_code == 200
        assert legacy_api_calls == ["char_a", "char_b"]
        assert [s["character_id"] for s in resp_legacy.json()["schedules"]] == ["char_a", "char_b"]


def test_api_post_schedules_generate_all_with_real_schedule_service_coordinated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: LLM] Real FastAPI POST /api/schedules/generate + real ScheduleService serializes household & regens meal plan."""
    from fastapi.testclient import TestClient

    from app.api import schedule as schedule_api
    from app.main import create_app
    from app.world import schedule_service as schedule_service_mod

    assert callable(
        getattr(ScheduleService, "generate_coordinated_daily_schedules", None)
    ), "ScheduleService.generate_coordinated_daily_schedules must be implemented before E2E verification"

    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    fixed_now = datetime(2026, 12, 15, 8, 0, tzinfo=TZ)
    target_date = "2026-12-15"
    monkeypatch.setattr(schedule_api, "get_local_now", lambda _tz=None: fixed_now)
    monkeypatch.setattr(schedule_service_mod, "get_local_now", lambda _tz=None: fixed_now)

    password = "ApiRealCoordPass!2026"
    settings = Settings(data_dir=tmp_path / "api_real_coord", admin_password=password)
    app = create_app(settings)

    def _run_loop(client: TestClient, coro_factory: Callable[[], Any]) -> Any:
        portal = getattr(client, "portal", None)
        assert portal is not None
        return portal.call(coro_factory)

    with TestClient(app) as client:
        container = app.state.container
        _run_loop(
            client,
            lambda: _seed_characters(
                container.db,
                [
                    ("char_a", "林汐", "home_char_a_bedroom", 0),
                    ("char_b", "白桃", "home_char_b_bedroom", 1),
                    ("char_c", "苏晚晴", "home_living", 2),
                ],
            ),
        )

        in_flight: set[str] = set()
        max_in_flight = 0
        meal_plan_calls = 0

        async def _api_llm_handler(call: dict[str, Any], _n: int) -> Any:
            nonlocal max_in_flight, meal_plan_calls
            cid = call["character_id"]
            if cid is None:
                meal_plan_calls += 1
                return {
                    "meals": [
                        {
                            "meal_type": "lunch",
                            "meal_label": "午饭",
                            "cook_hour": 11,
                            "eat_hour": 12,
                            "menu": "咖喱鸡排饭",
                            "chef_id": "char_b",
                            "helper_ids": ["char_c"],
                            "diner_ids": ["char_a", "char_b", "char_c"],
                            "eat_room_id": "home_living",
                            "note": "中午三人一起在客厅吃午饭",
                        }
                    ],
                    "solo_notes": {},
                    "summary": "白桃主厨做咖喱鸡排饭，苏晚晴打下手。",
                }

            in_flight.add(cid)
            max_in_flight = max(max_in_flight, len(in_flight))
            try:
                await asyncio.sleep(0.02)
                bedroom_map = {
                    "char_a": "home_char_a_bedroom",
                    "char_b": "home_char_b_bedroom",
                    "char_c": "home_living",
                }
                return {
                    "town_weather": "晴朗微风",
                    "daily_outfit": f"{cid}_今日穿搭",
                    "slots": _make_24h_slots(
                        bedroom_id=bedroom_map[cid],
                        day_room_id="home_living",
                        activity_prefix=f"{cid}_API日程",
                    ),
                }
            finally:
                in_flight.discard(cid)

        stub_llm = _StubLLM(_api_llm_handler, db=container.db)
        container.llm_client = stub_llm
        container.schedule_service = ScheduleService(
            db=container.db,
            settings=container.settings,
            llm_client=stub_llm,
            ws_hub=container.ws_hub,
            calendar_fn=container.calendar_context,
            state_service=container.state_service,
            transit_service=container.transit_service,
            rest_gate=getattr(container, "rest_gate", None),
            transient_retry_backoff_seconds=0.0,
        )

        login = client.post("/api/auth/login", json={"password": password, "issue_token": True})
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['token']}"}

        resp1 = client.post(
            "/api/schedules/generate",
            json={"date": target_date, "force_unlocked": False},
            headers=headers,
        )
        assert resp1.status_code == 200
        body1 = resp1.json()
        assert body1["local_date"] == target_date
        assert [s["character_id"] for s in body1["schedules"]] == ["char_a", "char_b", "char_c"]
        assert all(len(s["slots"]) == 24 for s in body1["schedules"])
        assert max_in_flight == 1
        assert meal_plan_calls == 1

        # Calling again with force_unlocked=False reuses existing 24h schedules & cached meal plan
        resp_cached = client.post(
            "/api/schedules/generate",
            json={"date": target_date, "force_unlocked": False},
            headers=headers,
        )
        assert resp_cached.status_code == 200
        assert [s["character_id"] for s in resp_cached.json()["schedules"]] == ["char_a", "char_b", "char_c"]
        assert meal_plan_calls == 1

        # Calling again with force_unlocked=True triggers force_meal_plan_regen=True
        resp2 = client.post(
            "/api/schedules/generate",
            json={"date": target_date, "force_unlocked": True},
            headers=headers,
        )
        assert resp2.status_code == 200
        assert [s["character_id"] for s in resp2.json()["schedules"]] == ["char_a", "char_b", "char_c"]
        assert max_in_flight == 1
        assert meal_plan_calls == 2
