"""Comprehensive tests for Wave v39 Companion Schedule Detach Cascade (Plan 1B).

Coverage:
1. Companion identity indexing & token normalization (`id`, Chinese `name`, unique `alias`,
   colliding alias exclusion, `"user"`, self-reference removal, custom string preservation,
   order-preserving deduplication) + persistence wiring in `generate_daily_schedule`,
   `revise_from_interaction`, and `patch_slot`.
2. `POST /api/schedule/invite` (all 3 paths: explicit `slot_id`, `exact_match`, and sub-slot
   `upsert_hour_segment` split): room-change invite strips stale companions to `["user"]` and
   cascades peer detach; same-room invite preserves existing peers + `"user"` without breaking up.
3. All 5 peer-detach trigger entries:
   - `ScheduleService.revise_from_interaction` (including legacy unnormalized Chinese name in
     `companion_with_json` and `companion_with=[]` text-only mention dirty data)
   - `POST /api/schedule/invite` (Path 1 / 2a / 2b)
   - `ScheduleService.patch_slot` (room change & companion removal)
   - `BackgroundLifeScheduler._sync_active_slots_for_minute` (`in_person_chat_hold` 15-min hold
     splits and detaches only C's overlapping 15-min sub-slot, preserving remaining 45 mins)
   - `ScheduleService.retain_character_in_room_for_active_slot` (prunes off-room companions while
     keeping `"user"` and peers currently in B's retained room, and detaches aborted-room peers)
4. Guard negative cases:
   - `C.room_id == B_new_room_id` never breaks up peers staying in the same room
   - `locked_by_user == 1` skipped
   - `status in ('completed', 'skipped')` skipped
   - `character_states.sleep_state == 'asleep'` strictly preserved during active slot sync
   - Cross-hour overlap splitting across hour boundary
5. Step 2 non-blocking async utility LLM rewrite:
   - Normal JSON rewrite (`purpose='schedule_revisor'`, `disable_thinking=True`, no small
     `max_tokens`), DB write-back, active `activity_text` sync without touching `sleep_state`,
     second `schedule.updated` broadcast, and 0 LLM calls when original text did not mention B
   - Rejection when LLM output still contains B's name/unique alias or empty `activity`
   - Optimistic concurrency abort when `updated_at` changes or slot is locked while LLM is in flight
   - Graceful degradation when `llm_client is None` or LLM call times out

All SQLite, migrations, ScheduleService, BackgroundLifeScheduler, CharacterTransitService, and
FastAPI endpoints run for real. Only external LLM network calls use explicit `[STUB: LLM]` doubles.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.main import create_app
from app.world.background_life import BackgroundLifeScheduler
from app.world.schedule_service import (
    ScheduleService,
    _load_character_identity_index,
    _normalize_companion_tokens,
    _strip_departed_companion_text,
)
from app.world.transit_service import CharacterTransitService

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "CompanionDetachPass!2026"
BASE_DATE = "2026-12-16"

CHAR_B = "char_b"  # 苏晴
CHAR_C = "char_c"  # 林雪
CHAR_D = "char_d"  # 米娅


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class _RecordingWSHub:
    """In-memory WebSocket broadcast spy."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        client_types: tuple[str, ...] | None = None,
    ) -> int:
        self.events.append((event_type, dict(payload)))
        return 1

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]

    def clear(self) -> None:
        self.events.clear()


class _StubLLM:
    """[STUB: LLM] Deterministic external LLM double with optional async flight control."""

    def __init__(
        self,
        responses: list[dict[str, Any] | str] | Callable[[dict[str, Any], int], Any],
        *,
        on_start: asyncio.Event | None = None,
        allow_return: asyncio.Event | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._responses = responses
        self._on_start = on_start
        self._allow_return = allow_return
        self._delay_seconds = delay_seconds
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
        **extra_kwargs: Any,
    ) -> LLMResult:
        call_record = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": list(messages),
            "manifest": manifest,
            "character_id": character_id,
            "disable_thinking": disable_thinking,
            "extra_kwargs": dict(extra_kwargs),
        }
        self.calls.append(call_record)
        call_idx = len(self.calls) - 1

        if self._on_start is not None:
            self._on_start.set()
        if self._allow_return is not None:
            await self._allow_return.wait()
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)

        if callable(self._responses):
            raw = self._responses(call_record, call_idx)
        else:
            raw = self._responses[min(call_idx, len(self._responses) - 1)]

        content = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_trace_{call_idx + 1}",
            provider_id="stub_util",
            model_id="stub-fast",
        )


async def _setup_world(
    tmp_path: Path,
    *,
    subdir: str = "detach_world",
    llm_client: Any = None,
    initial_rooms: dict[str, str] | None = None,
    user_room_id: str = "home_living",
) -> dict[str, Any]:
    settings = Settings(
        data_dir=tmp_path / subdir,
        admin_password=TEST_PASSWORD,
        walk_seconds_per_hop=0.0,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now_iso = utc_now_iso()
    rooms_map = initial_rooms or {
        CHAR_B: "cafe_window",
        CHAR_C: "cafe_window",
        CHAR_D: "home_living",
    }

    async with db.write_transaction() as conn:
        char_defs = (
            (CHAR_B, "苏晴", ["晴宝", "小甜心"], "home_char_a_bedroom", 0),
            (CHAR_C, "林雪", ["雪儿", "小甜心"], "home_char_b_bedroom", 1),
            (CHAR_D, "米娅", ["Mia"], "home_my_bedroom", 2),
        )
        for cid, name, aliases, bedroom, sort_ord in char_defs:
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, aliases_json, short_bio, persona_text, default_routine_json,
                  sort_order, enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, '测试虚构角色', ?, ?, ?, 1, ?, ?)
                """,
                (
                    cid,
                    name,
                    json.dumps(aliases, ensure_ascii=False),
                    f"你是{name}，性格温和友善。",
                    json.dumps({"wake_hour": 7, "sleep_hour": 23, "bedroom_room_id": bedroom}),
                    sort_ord,
                    now_iso,
                    now_iso,
                ),
            )
            await conn.execute(
                """
                INSERT INTO character_states (
                  character_id, room_id, activity_text, activity_basis,
                  sleep_state, input_epoch, mood_updated_at, updated_at
                )
                VALUES (?, ?, '日常活动', 'planned', 'awake', 1, ?, ?)
                """,
                (cid, rooms_map.get(cid, "home_living"), now_iso, now_iso),
            )

    await db.set_config("user_room_id", user_room_id)
    await db.set_config("system_timezone", "Asia/Shanghai")

    ws_hub = _RecordingWSHub()
    transit = CharacterTransitService(db=db, ws_hub=ws_hub, seconds_per_hop=0.0)
    svc = ScheduleService(
        db=db,
        settings=settings,
        llm_client=llm_client,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    scheduler = BackgroundLifeScheduler(
        db=db,
        settings=settings,
        schedule_service=svc,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    return {
        "settings": settings,
        "db": db,
        "ws_hub": ws_hub,
        "transit": transit,
        "schedule_service": svc,
        "scheduler": scheduler,
    }


async def _insert_slot(
    db: Database,
    *,
    character_id: str,
    local_date: str = BASE_DATE,
    hour: int = 14,
    start_minute: int = 0,
    duration_minutes: int = 60,
    room_id: str = "cafe_window",
    activity: str = "日常活动",
    detail_note: str = "",
    companion_with: list[str] | None = None,
    status: str = "planned",
    source: str = "daily_gen",
    locked_by_user: int = 0,
    updated_at: str | None = None,
) -> int:
    ts = updated_at or utc_now_iso()
    async with db.write_transaction() as conn:
        cur = await conn.execute(
            """
            INSERT INTO schedule_slots (
              character_id, local_date, hour, start_minute, duration_minutes,
              room_id, activity, detail_note, companion_with_json,
              status, execution_receipt, source, locked_by_user, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
            """,
            (
                character_id,
                local_date,
                hour,
                start_minute,
                duration_minutes,
                room_id,
                activity,
                detail_note,
                json.dumps(companion_with or [], ensure_ascii=False),
                status,
                source,
                locked_by_user,
                ts,
            ),
        )
        return int(cur.lastrowid or 0)


async def _seed_day_defaults(
    db: Database,
    character_id: str,
    local_date: str = BASE_DATE,
    *,
    skip_hours: set[int] | None = None,
) -> None:
    skip = skip_hours or set()
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for h in range(24):
            if h in skip:
                continue
            rid = "home_char_a_bedroom" if (h < 7 or h >= 23) else "home_living"
            act = "在卧室安静睡觉" if (h < 7 or h >= 23) else f"{h:02d}点客厅日常"
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 0, 60, ?, ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                """,
                (character_id, local_date, h, rid, act, now_iso),
            )


async def _insert_in_person_message(
    db: Database,
    *,
    room_id: str,
    sender_type: str,
    sender_id: str,
    visible_char_ids: list[str],
    content: str,
    created_at_dt: datetime,
) -> int:
    async with db.write_transaction() as conn:
        seq = await db.next_timeline_seq(conn)
        cur = await conn.execute(
            """
            INSERT INTO timeline_messages (
              seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json,
              is_proactive, recalled_at, created_at
            )
            VALUES (?, 'in_person', ?, ?, ?, ?, ?, ?, '[]', 0, NULL, ?)
            """,
            (
                seq,
                f"room:{room_id}",
                room_id,
                sender_type,
                sender_id,
                json.dumps(visible_char_ids, ensure_ascii=False),
                content,
                _utc_iso(created_at_dt),
            ),
        )
        return int(cur.lastrowid or 0)


# ---------------------------------------------------------------------------
# 1. Companion Token Normalization (Unit + Persistence Wiring)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_companion_token_normalization_unit_and_persistence(tmp_path: Path) -> None:
    """Verify id/name/unique-alias/colliding-alias/user/self-loop/custom-text normalization & persistence."""
    planner_slots = [
        {
            "hour": h,
            "room_id": "cafe_window" if h == 14 else ("home_char_a_bedroom" if (h < 7 or h >= 23) else "home_living"),
            "activity": "在咖啡馆聊天" if h == 14 else ("在卧室安静睡觉" if (h < 7 or h >= 23) else "日常整理"),
            "detail_note": "",
            "companion_with": ["林雪", "晴宝", "USER", "Mia", "小甜心", "咖啡店老板", "雪儿"] if h == 14 else [],
        }
        for h in range(24)
    ]
    revisor_payload = {
        "should_revise": True,
        "revisions": [
            {
                "local_date": BASE_DATE,
                "hour": 15,
                "timing": "scheduled",
                "start_minute": 0,
                "duration_minutes": 60,
                "room_id": "cafe_window",
                "activity": "去咖啡馆点甜点",
                "detail_note": "",
                "companion_with": ["雪儿", "苏晴", "user", "mia"],
                "reason": "约定见面",
            }
        ],
    }
    stub_llm = _StubLLM(
        [
            {"town_weather": "晴朗微风", "daily_outfit": "米白针织开衫", "slots": planner_slots},
            revisor_payload,
        ]
    )
    env = await _setup_world(tmp_path, subdir="norm_world", llm_client=stub_llm)
    db: Database = env["db"]
    svc: ScheduleService = env["schedule_service"]

    try:
        idx = await _load_character_identity_index(db)

        # Colliding alias "小甜心" (shared by char_b & char_c) must NOT be mapped uniquely
        assert "小甜心" in idx["ambiguous_tokens"]
        assert "晴宝" in idx["by_id"][CHAR_B]["unique_aliases"]
        assert "雪儿" in idx["by_id"][CHAR_C]["unique_aliases"]
        assert "小甜心" not in idx["by_id"][CHAR_B]["unique_aliases"]
        assert "小甜心" not in idx["by_id"][CHAR_C]["unique_aliases"]

        # Direct normalization unit assertions
        norm_for_b = _normalize_companion_tokens(
            ["char_b", "苏晴", "晴宝", "USER", "林雪", "雪儿", "mia", "小甜心", "咖啡店老板", "  ", "林雪"],
            idx,
            self_char_id=CHAR_B,
        )
        assert norm_for_b == ["user", CHAR_C, CHAR_D, "小甜心", "咖啡店老板"]

        # Without self_char_id, char_b tokens collapse canonically to CHAR_B in first-seen order
        norm_global = _normalize_companion_tokens(
            ["晴宝", "苏晴", "char_b", "user", "Mia"],
            idx,
        )
        assert norm_global == [CHAR_B, "user", CHAR_D]

        # 1a. generate_daily_schedule normalizes companion_with before DB persistence
        now_dt = datetime(2026, 12, 16, 10, 0, tzinfo=SH_TZ)
        await svc.generate_daily_schedule(CHAR_B, local_date=BASE_DATE, force_unlocked=True, now=now_dt)
        row_14 = await db.fetchone(
            "SELECT companion_with_json FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = 14",
            (CHAR_B, BASE_DATE),
        )
        assert row_14 is not None
        assert json.loads(row_14["companion_with_json"]) == [CHAR_C, "user", CHAR_D, "小甜心", "咖啡店老板"]

        # 1b. revise_from_interaction normalizes companion_with before DB persistence
        rev_res = await svc.revise_from_interaction(
            CHAR_B,
            user_text="下午3点一起去咖啡馆见林雪吧",
            reply_content="好呀，下午3点我们去咖啡馆找林雪和米娅！",
            channel="phone",
            now=now_dt,
        )
        assert rev_res["revised"] is True
        row_15 = await db.fetchone(
            "SELECT id, companion_with_json FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = 15",
            (CHAR_B, BASE_DATE),
        )
        assert row_15 is not None
        assert json.loads(row_15["companion_with_json"]) == [CHAR_C, "user", CHAR_D]

        # 1c. patch_slot normalizes companion_with before DB persistence
        patched = await svc.patch_slot(
            int(row_15["id"]),
            {"companion_with": ["雪儿", "晴宝", "USER", "小甜心", "书店老板"]},
            now=now_dt,
        )
        assert patched["companion_with"] == [CHAR_C, "user", "小甜心", "书店老板"]
    finally:
        await svc.wait_peer_rewrite_tasks(timeout=5.0)
        await db.close()


# ---------------------------------------------------------------------------
# 2. invite_character_schedule (All 3 Paths + Same-Room Guard)
# ---------------------------------------------------------------------------


def _login_client(client: TestClient) -> None:
    resp = client.post("/api/auth/login", json={"password": TEST_PASSWORD})
    assert resp.status_code == 200, resp.text


def test_invite_room_change_strips_old_companion_and_detaches_peer_all_three_paths(tmp_path: Path) -> None:
    """Real FastAPI /api/schedule/invite across Path 1 (slot_id), Path 2a (exact), and Path 2b (sub-slot split)."""
    settings = Settings(
        data_dir=tmp_path / "invite_http_world",
        admin_password=TEST_PASSWORD,
        walk_seconds_per_hop=0.0,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        _login_client(client)
        container = app.state.container
        db: Database = container.db
        ws_hub = _RecordingWSHub()
        container.ws_hub = ws_hub
        if container.schedule_service is not None:
            container.schedule_service.ws_hub = ws_hub
            container.schedule_service.llm_client = None  # Pure Step 1 verification

        now_local = datetime.now(SH_TZ)
        tomorrow_str = (now_local.date() + timedelta(days=1)).isoformat()

        async def _seed() -> dict[str, int]:
            now_iso = utc_now_iso()
            async with db.write_transaction() as conn:
                for cid, name, aliases, bedroom, sort_ord in (
                    (CHAR_B, "苏晴", ["晴宝"], "home_char_a_bedroom", 0),
                    (CHAR_C, "林雪", ["雪儿"], "home_char_b_bedroom", 1),
                ):
                    await conn.execute(
                        """
                        INSERT OR REPLACE INTO characters (
                          id, name, aliases_json, short_bio, persona_text, default_routine_json,
                          sort_order, enabled, created_at, updated_at
                        )
                        VALUES (?, ?, ?, '测试角色', ?, ?, ?, 1, ?, ?)
                        """,
                        (
                            cid,
                            name,
                            json.dumps(aliases, ensure_ascii=False),
                            f"你是{name}。",
                            json.dumps({"wake_hour": 7, "sleep_hour": 23, "bedroom_room_id": bedroom}),
                            sort_ord,
                            now_iso,
                            now_iso,
                        ),
                    )
                    await conn.execute(
                        """
                        INSERT OR REPLACE INTO character_states (
                          character_id, room_id, activity_text, activity_basis,
                          sleep_state, input_epoch, mood_updated_at, updated_at
                        )
                        VALUES (?, 'cafe_window', '日常活动', 'planned', 'awake', 1, ?, ?)
                        """,
                        (cid, now_iso, now_iso),
                    )

            # Hour 10 -> Path 1 (explicit slot_id): B & C together at cafe_window -> invite B to home_living
            b_slot_10 = await _insert_slot(
                db,
                character_id=CHAR_B,
                local_date=tomorrow_str,
                hour=10,
                room_id="cafe_window",
                activity="和林雪一起喝早茶",
                companion_with=[CHAR_C],
            )
            c_slot_10 = await _insert_slot(
                db,
                character_id=CHAR_C,
                local_date=tomorrow_str,
                hour=10,
                room_id="cafe_window",
                activity="和苏晴一起喝早茶",
                detail_note="约好跟苏晴尝新作的可颂",
                companion_with=[CHAR_B],
            )

            # Hour 11 -> Path 2a (exact match without slot_id): B & C at cafe_window -> invite B to home_living
            await _insert_slot(
                db,
                character_id=CHAR_B,
                local_date=tomorrow_str,
                hour=11,
                room_id="cafe_window",
                activity="和林雪挑甜品",
                companion_with=[CHAR_C],
            )
            c_slot_11 = await _insert_slot(
                db,
                character_id=CHAR_C,
                local_date=tomorrow_str,
                hour=11,
                room_id="cafe_window",
                activity="和苏晴在咖啡馆看书",
                companion_with=[CHAR_B],
            )

            # Hour 12 -> Path 2b (sub-slot split 12:15..12:30): B & C at cafe_window -> invite B 12:15..12:30 to home_living
            await _insert_slot(
                db,
                character_id=CHAR_B,
                local_date=tomorrow_str,
                hour=12,
                room_id="cafe_window",
                activity="和林雪吃午饭",
                companion_with=[CHAR_C],
            )
            await _insert_slot(
                db,
                character_id=CHAR_C,
                local_date=tomorrow_str,
                hour=12,
                room_id="cafe_window",
                activity="和苏晴一起吃午饭",
                detail_note="跟苏晴分享奶油意面",
                companion_with=[CHAR_B],
            )

            # Hour 13 -> Same-room invite (no room change): B & C stay together at cafe_window
            b_slot_13 = await _insert_slot(
                db,
                character_id=CHAR_B,
                local_date=tomorrow_str,
                hour=13,
                room_id="cafe_window",
                activity="和林雪喝下午茶",
                companion_with=["林雪"],  # unnormalized Chinese name to verify normalization too
            )
            c_slot_13 = await _insert_slot(
                db,
                character_id=CHAR_C,
                local_date=tomorrow_str,
                hour=13,
                room_id="cafe_window",
                activity="和苏晴喝下午茶",
                companion_with=[CHAR_B],
            )
            return {
                "b_slot_10": b_slot_10,
                "c_slot_10": c_slot_10,
                "c_slot_11": c_slot_11,
                "b_slot_13": b_slot_13,
                "c_slot_13": c_slot_13,
            }

        ids = asyncio.run(_seed())

        # --- Path 1: Explicit slot_id, room changes cafe_window -> home_living ---
        ws_hub.clear()
        r1 = client.post(
            "/api/schedule/invite",
            json={
                "character_id": CHAR_B,
                "date": tomorrow_str,
                "hour": 10,
                "slot_id": ids["b_slot_10"],
                "room_id": "home_living",
                "activity": "在客厅一起看电影",
            },
        )
        assert r1.status_code == 200, r1.text
        assert r1.json()["slot"]["room_id"] == "home_living"
        assert r1.json()["slot"]["companion_with"] == ["user"]

        # --- Path 2a: Exact match (full hour), room changes cafe_window -> home_living ---
        r2a = client.post(
            "/api/schedule/invite",
            json={
                "character_id": CHAR_B,
                "date": tomorrow_str,
                "hour": 11,
                "room_id": "home_living",
                "activity": "回客厅泡茶",
            },
        )
        assert r2a.status_code == 200, r2a.text
        assert r2a.json()["slot"]["room_id"] == "home_living"
        assert r2a.json()["slot"]["companion_with"] == ["user"]

        # --- Path 2b: Sub-slot split (12:15..12:30), room changes cafe_window -> home_living ---
        r2b = client.post(
            "/api/schedule/invite",
            json={
                "character_id": CHAR_B,
                "date": tomorrow_str,
                "hour": 12,
                "start_minute": 15,
                "duration_minutes": 15,
                "room_id": "home_living",
                "activity": "回客厅拿东西",
            },
        )
        assert r2b.status_code == 200, r2b.text
        assert r2b.json()["slot"]["room_id"] == "home_living"
        assert r2b.json()["slot"]["start_minute"] == 15
        assert r2b.json()["slot"]["duration_minutes"] == 15
        assert r2b.json()["slot"]["companion_with"] == ["user"]

        # --- Same-room invite: B stays in cafe_window -> preserves C (normalized) + user, C untouched ---
        r_same = client.post(
            "/api/schedule/invite",
            json={
                "character_id": CHAR_B,
                "date": tomorrow_str,
                "hour": 13,
                "slot_id": ids["b_slot_13"],
                "room_id": "cafe_window",
                "activity": "在咖啡馆一起喝下午茶",
            },
        )
        assert r_same.status_code == 200, r_same.text
        assert r_same.json()["slot"]["room_id"] == "cafe_window"
        assert r_same.json()["slot"]["companion_with"] == [CHAR_C, "user"]

        # Inspect DB state for C across hours 10, 11, 12, 13
        async def _verify_db() -> None:
            c10 = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (ids["c_slot_10"],))
            assert c10 is not None
            assert json.loads(c10["companion_with_json"]) == []
            assert "苏晴" not in c10["activity"]
            assert c10["activity"].strip() != ""
            assert c10["detail_note"] == ""
            assert c10["source"] == "peer_interaction"

            c11 = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (ids["c_slot_11"],))
            assert c11 is not None
            assert json.loads(c11["companion_with_json"]) == []
            assert "苏晴" not in c11["activity"]
            assert c11["source"] == "peer_interaction"

            # Hour 12: C must be cleanly split into [0..15), [15..30) detached, [30..60) preserved
            c12_rows = await db.fetchall(
                "SELECT * FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = 12 ORDER BY start_minute ASC",
                (CHAR_C, tomorrow_str),
            )
            assert [(r["start_minute"], r["duration_minutes"]) for r in c12_rows] == [
                (0, 15),
                (15, 15),
                (30, 30),
            ]
            assert json.loads(c12_rows[0]["companion_with_json"]) == [CHAR_B]
            assert "苏晴" in c12_rows[0]["activity"]
            assert json.loads(c12_rows[1]["companion_with_json"]) == []
            assert "苏晴" not in c12_rows[1]["activity"]
            assert c12_rows[1]["detail_note"] == ""
            assert c12_rows[1]["source"] == "peer_interaction"
            assert json.loads(c12_rows[2]["companion_with_json"]) == [CHAR_B]
            assert "苏晴" in c12_rows[2]["activity"]

            # Hour 13: same-room invite must NOT detach C
            c13 = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (ids["c_slot_13"],))
            assert c13 is not None
            assert json.loads(c13["companion_with_json"]) == [CHAR_B]
            assert c13["activity"] == "和苏晴喝下午茶"
            assert c13["source"] == "daily_gen"

            # Check peer_interaction audit revisions for C (hours 10, 11, 12 only; NOT hour 13)
            revs = await db.fetchall(
                """
                SELECT hour, start_minute, duration_minutes, reason, trigger_type
                FROM schedule_revisions
                WHERE character_id = ? AND local_date = ? AND trigger_type = 'peer_interaction'
                ORDER BY hour ASC, start_minute ASC
                """,
                (CHAR_C, tomorrow_str),
            )
            assert [(r["hour"], r["start_minute"], r["duration_minutes"]) for r in revs] == [
                (10, 0, 60),
                (11, 0, 60),
                (12, 15, 15),
            ]
            for r in revs:
                assert r["reason"] == "同伴苏晴临时改约离开，已自动转为独自安排"

        asyncio.run(_verify_db())

        # WS broadcasts for C's schedule.updated
        c_ws_events = [
            evt
            for evt in ws_hub.by_type("schedule.updated")
            if evt.get("character_id") == CHAR_C and evt.get("source") == "peer_interaction"
        ]
        assert len(c_ws_events) == 3
        assert {evt["hour"] for evt in c_ws_events} == {10, 11, 12}


# ---------------------------------------------------------------------------
# 3. revise_from_interaction (Legacy Chinese Name & Text-Only Dirty Data)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_revise_from_interaction_detaches_legacy_chinese_name_and_text_only_peers(
    tmp_path: Path,
) -> None:
    """revise_from_interaction detaches C (stored as legacy ['苏晴','米娅']) and D (companion_with=[], alias text)."""
    revisor_resp = {
        "should_revise": True,
        "revisions": [
            {
                "local_date": BASE_DATE,
                "hour": 14,
                "timing": "now",
                "start_minute": 0,
                "duration_minutes": 60,
                "room_id": "home_living",
                "activity": "回客厅陪用户看电影",
                "detail_note": "",
                "companion_with": ["user"],
                "reason": "用户邀约回客厅",
            }
        ],
    }
    # Pass None for Step 2 verification? No, pass stub returning revisor first, then Step 2 responses!
    stub_llm = _StubLLM(
        [
            revisor_resp,
            {"activity": "和米娅在咖啡馆慢悠悠喝下午茶", "detail_note": "聊聊近况"},
            {"activity": "在咖啡馆靠窗独自发呆听音乐", "detail_note": ""},
        ]
    )
    env = await _setup_world(
        tmp_path,
        subdir="revise_detach_world",
        llm_client=stub_llm,
        initial_rooms={CHAR_B: "cafe_window", CHAR_C: "cafe_window", CHAR_D: "cafe_window"},
    )
    db: Database = env["db"]
    svc: ScheduleService = env["schedule_service"]
    ws_hub: _RecordingWSHub = env["ws_hub"]

    try:
        await _insert_slot(
            db,
            character_id=CHAR_B,
            hour=14,
            room_id="cafe_window",
            activity="和林雪喝下午茶",
            companion_with=[CHAR_C],
            status="in_progress",
        )
        # C stores legacy unnormalized Chinese names in companion_with_json
        c_slot_id = await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=14,
            room_id="cafe_window",
            activity="和苏晴、米娅一起喝下午茶",
            detail_note="跟苏晴约好试吃新品芝士蛋糕",
            companion_with=["苏晴", "米娅"],
            status="in_progress",
        )
        # D has empty companion_with=[] (dirty legacy data) but mentions B's unique alias "晴宝" in activity
        d_slot_id = await _insert_slot(
            db,
            character_id=CHAR_D,
            hour=14,
            room_id="cafe_window",
            activity="偶遇晴宝聊天",
            detail_note="",
            companion_with=[],
            status="in_progress",
        )

        now_dt = datetime(2026, 12, 16, 14, 10, tzinfo=SH_TZ)
        res = await svc.revise_from_interaction(
            CHAR_B,
            user_text="现在回客厅陪我看电影吧",
            reply_content="好呀，我这就回客厅陪你看电影！",
            channel="phone",
            now=now_dt,
        )
        assert res["revised"] is True

        # Step 1 already applied synchronously before awaiting background Step 2
        c_row_s1 = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (c_slot_id,))
        d_row_s1 = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (d_slot_id,))
        assert c_row_s1 is not None and d_row_s1 is not None
        assert json.loads(c_row_s1["companion_with_json"]) == [CHAR_D]
        assert "苏晴" not in c_row_s1["activity"]
        assert "米娅" in c_row_s1["activity"]
        assert c_row_s1["detail_note"] == ""
        assert c_row_s1["status"] == "in_progress"
        assert c_row_s1["source"] == "peer_interaction"

        assert json.loads(d_row_s1["companion_with_json"]) == []
        assert "晴宝" not in d_row_s1["activity"]
        assert d_row_s1["activity"].strip() != ""
        assert d_row_s1["source"] == "peer_interaction"

        # Wait for Step 2 async rewrites
        await svc.wait_peer_rewrite_tasks(timeout=5.0)
        c_row_s2 = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (c_slot_id,))
        d_row_s2 = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (d_slot_id,))
        assert c_row_s2["activity"] == "和米娅在咖啡馆慢悠悠喝下午茶"
        assert c_row_s2["detail_note"] == "聊聊近况"
        assert d_row_s2["activity"] == "在咖啡馆靠窗独自发呆听音乐"

        # Active character_states.activity_text updated for both C and D
        c_state = await db.fetchone("SELECT activity_text FROM character_states WHERE character_id = ?", (CHAR_C,))
        d_state = await db.fetchone("SELECT activity_text FROM character_states WHERE character_id = ?", (CHAR_D,))
        assert c_state["activity_text"] == "和米娅在咖啡馆慢悠悠喝下午茶"
        assert d_state["activity_text"] == "在咖啡馆靠窗独自发呆听音乐"

        peer_ws = [
            e
            for e in ws_hub.by_type("schedule.updated")
            if e.get("source") == "peer_interaction"
        ]
        # 2 Step-1 + 2 Step-2 broadcasts
        assert len(peer_ws) == 4
    finally:
        await svc.wait_peer_rewrite_tasks(timeout=5.0)
        await db.close()


# ---------------------------------------------------------------------------
# 4. patch_slot (Room Change & Companion Removal)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_patch_slot_room_change_and_companion_removal_detaches_peer(tmp_path: Path) -> None:
    """patch_slot triggers peer detach both when changing B's room and when removing an off-room companion."""
    env = await _setup_world(tmp_path, subdir="patch_detach_world", llm_client=None)
    db: Database = env["db"]
    svc: ScheduleService = env["schedule_service"]

    try:
        # Case A: room change (cafe_window -> home_living)
        b_slot_14 = await _insert_slot(
            db,
            character_id=CHAR_B,
            hour=14,
            room_id="cafe_window",
            activity="和林雪逛咖啡馆",
            companion_with=[CHAR_C],
        )
        c_slot_14 = await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=14,
            room_id="cafe_window",
            activity="和苏晴逛咖啡馆",
            companion_with=[CHAR_B],
        )

        # Case B: companion removal while B and C are already in different rooms
        b_slot_15 = await _insert_slot(
            db,
            character_id=CHAR_B,
            hour=15,
            room_id="home_living",
            activity="在客厅看书",
            companion_with=[CHAR_C],
        )
        c_slot_15 = await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=15,
            room_id="cafe_window",
            activity="在咖啡馆等苏晴",
            companion_with=[CHAR_B],
        )

        now_dt = datetime(2026, 12, 16, 10, 0, tzinfo=SH_TZ)

        await svc.patch_slot(b_slot_14, {"room_id": "home_living", "companion_with": ["user"]}, now=now_dt)
        c14_after = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (c_slot_14,))
        assert json.loads(c14_after["companion_with_json"]) == []
        assert "苏晴" not in c14_after["activity"]
        assert c14_after["source"] == "peer_interaction"

        await svc.patch_slot(b_slot_15, {"companion_with": []}, now=now_dt)
        c15_after = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (c_slot_15,))
        assert json.loads(c15_after["companion_with_json"]) == []
        assert "苏晴" not in c15_after["activity"]
        assert c15_after["source"] == "peer_interaction"
    finally:
        await svc.wait_peer_rewrite_tasks(timeout=5.0)
        await db.close()


# ---------------------------------------------------------------------------
# 5. in_person_chat_hold (15-min sub-slot split preserving remaining 45 mins)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_in_person_chat_hold_splits_only_overlapping_15min_subslot(tmp_path: Path) -> None:
    """15-min in_person_chat_hold keeping B in home_living detaches ONLY C's 14:15..14:30 sub-slot."""
    env = await _setup_world(
        tmp_path,
        subdir="hold_detach_world",
        llm_client=None,
        initial_rooms={CHAR_B: "home_living", CHAR_C: "cafe_window", CHAR_D: "home_living"},
        user_room_id="home_living",
    )
    db: Database = env["db"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]
    ws_hub: _RecordingWSHub = env["ws_hub"]

    try:
        await _seed_day_defaults(db, CHAR_B, skip_hours={14})
        await _seed_day_defaults(db, CHAR_C, skip_hours={14})
        await _seed_day_defaults(db, CHAR_D, skip_hours={14})

        # B was scheduled to go to cafe_window with C during 14:00..15:00
        await _insert_slot(
            db,
            character_id=CHAR_B,
            hour=14,
            room_id="cafe_window",
            activity="和林雪在咖啡馆看书",
            companion_with=[CHAR_C],
            status="planned",
        )
        # C is scheduled for the full hour 14:00..15:00 at cafe_window with B
        await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=14,
            room_id="cafe_window",
            activity="和苏晴在咖啡馆看书",
            detail_note="约好跟苏晴互换书单",
            companion_with=[CHAR_B],
            status="in_progress",
        )
        # D is in home_living (same room where B is held!) with B -> MUST NOT be detached
        d_slot_id = await _insert_slot(
            db,
            character_id=CHAR_D,
            hour=14,
            room_id="home_living",
            activity="和苏晴在客厅聊天",
            companion_with=[CHAR_B],
            status="in_progress",
        )

        # Active in-person hot chat between user and B in home_living at 14:12 (3 min before 14:15 tick)
        tick_dt = datetime(2026, 12, 16, 14, 15, tzinfo=SH_TZ)
        await _insert_in_person_message(
            db,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_B, CHAR_D],
            content="苏晴别急着走，再陪我多聊一会儿嘛",
            created_at_dt=tick_dt - timedelta(minutes=3),
        )

        ws_hub.clear()
        await scheduler.run_minute_sync_tick(now=tick_dt)

        # B's 14:15..14:30 is held in home_living
        b_rows = await db.fetchall(
            "SELECT * FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = 14 ORDER BY start_minute ASC",
            (CHAR_B, BASE_DATE),
        )
        b_held = [r for r in b_rows if r["start_minute"] == 15 and r["duration_minutes"] == 15]
        assert len(b_held) == 1
        assert b_held[0]["room_id"] == "home_living"
        assert b_held[0]["source"] == "in_person_chat_hold"

        # C's hour 14 is split into [0..15), [15..30) detached, [30..60) original plan preserved!
        c_rows = await db.fetchall(
            "SELECT * FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = 14 ORDER BY start_minute ASC",
            (CHAR_C, BASE_DATE),
        )
        assert [(r["start_minute"], r["duration_minutes"]) for r in c_rows] == [
            (0, 15),
            (15, 15),
            (30, 30),
        ]
        # [0..15) untouched original plan
        assert json.loads(c_rows[0]["companion_with_json"]) == [CHAR_B]
        assert "苏晴" in c_rows[0]["activity"]
        # [15..30) detached
        assert c_rows[1]["room_id"] == "cafe_window"
        assert json.loads(c_rows[1]["companion_with_json"]) == []
        assert "苏晴" not in c_rows[1]["activity"]
        assert c_rows[1]["detail_note"] == ""
        assert c_rows[1]["source"] == "peer_interaction"
        # [30..60) untouched remaining 30 mins (total 45 mins preserved!)
        assert json.loads(c_rows[2]["companion_with_json"]) == [CHAR_B]
        assert "苏晴" in c_rows[2]["activity"]

        # C's active character_states.activity_text matches detached 14:15..14:30 sub-slot
        c_state = await db.fetchone("SELECT activity_text FROM character_states WHERE character_id = ?", (CHAR_C,))
        assert c_state["activity_text"] == c_rows[1]["activity"]
        assert "苏晴" not in c_state["activity_text"]

        # D stayed in home_living (same room as B's held room) -> guard kept D intact!
        d_after = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (d_slot_id,))
        assert json.loads(d_after["companion_with_json"]) == [CHAR_B]
        assert d_after["activity"] == "和苏晴在客厅聊天"
    finally:
        await env["schedule_service"].wait_peer_rewrite_tasks(timeout=5.0)
        await db.close()


@pytest.mark.asyncio
async def test_in_person_chat_hold_works_when_peer_c_sorts_before_b(tmp_path: Path) -> None:
    """Even when peer C is processed before B in minute_sync order, B's hold still detaches C & updates C's state."""
    env = await _setup_world(
        tmp_path,
        subdir="hold_reverse_order_world",
        llm_client=None,
        initial_rooms={CHAR_B: "home_living", CHAR_C: "cafe_window", CHAR_D: "home_living"},
        user_room_id="home_living",
    )
    db: Database = env["db"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]

    try:
        # Flip sort_order so C runs strictly BEFORE B during _sync_active_slots_for_minute
        async with db.write_transaction() as conn:
            await conn.execute("UPDATE characters SET sort_order = 0 WHERE id = ?", (CHAR_C,))
            await conn.execute("UPDATE characters SET sort_order = 10 WHERE id = ?", (CHAR_B,))

        await _seed_day_defaults(db, CHAR_B, skip_hours={14})
        await _seed_day_defaults(db, CHAR_C, skip_hours={14})
        await _seed_day_defaults(db, CHAR_D, skip_hours={14})

        await _insert_slot(
            db,
            character_id=CHAR_B,
            hour=14,
            room_id="cafe_window",
            activity="和林雪喝下午茶",
            companion_with=[CHAR_C],
            status="planned",
        )
        await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=14,
            room_id="cafe_window",
            activity="和苏晴喝下午茶",
            companion_with=[CHAR_B],
            status="planned",
        )

        tick_dt = datetime(2026, 12, 16, 14, 15, tzinfo=SH_TZ)
        await _insert_in_person_message(
            db,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_B],
            content="苏晴先别走，再陪我坐一会儿",
            created_at_dt=tick_dt - timedelta(minutes=2),
        )

        await scheduler.run_minute_sync_tick(now=tick_dt)

        c_rows = await db.fetchall(
            "SELECT * FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = 14 ORDER BY start_minute ASC",
            (CHAR_C, BASE_DATE),
        )
        assert [(r["start_minute"], r["duration_minutes"]) for r in c_rows] == [
            (0, 15),
            (15, 15),
            (30, 30),
        ]
        assert json.loads(c_rows[1]["companion_with_json"]) == []
        assert "苏晴" not in c_rows[1]["activity"]
        assert c_rows[1]["source"] == "peer_interaction"

        c_state = await db.fetchone("SELECT activity_text FROM character_states WHERE character_id = ?", (CHAR_C,))
        assert c_state["activity_text"] == c_rows[1]["activity"]
        assert "苏晴" not in c_state["activity_text"]
    finally:
        await env["schedule_service"].wait_peer_rewrite_tasks(timeout=5.0)
        await db.close()


# ---------------------------------------------------------------------------
# 6. retain_character_in_room_for_active_slot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retain_character_in_room_prunes_offroom_companions_and_detaches_aborted_peer(
    tmp_path: Path,
) -> None:
    """Retaining B in home_char_a_bedroom keeps 'user' + in-room peer D, prunes off-room C, and detaches C."""
    env = await _setup_world(
        tmp_path,
        subdir="retain_detach_world",
        llm_client=None,
        initial_rooms={
            CHAR_B: "home_char_a_bedroom",
            CHAR_C: "cafe_window",
            CHAR_D: "home_char_a_bedroom",
        },
        user_room_id="home_char_a_bedroom",
    )
    db: Database = env["db"]
    svc: ScheduleService = env["schedule_service"]

    try:
        # B's active sub-slot (14:00..14:30) was revised by user_interaction to go to cafe_window
        b_slot_id = await _insert_slot(
            db,
            character_id=CHAR_B,
            hour=14,
            start_minute=0,
            duration_minutes=30,
            room_id="cafe_window",
            activity="去咖啡馆找林雪",
            companion_with=[CHAR_C, CHAR_D, "user", "外部路人"],
            status="modified",
            source="user_interaction",
            locked_by_user=0,
        )
        await _insert_slot(
            db,
            character_id=CHAR_B,
            hour=14,
            start_minute=30,
            duration_minutes=30,
            room_id="home_living",
            activity="客厅看书",
        )
        # C is at cafe_window for full hour 14:00..15:00 with B
        await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=14,
            start_minute=0,
            duration_minutes=60,
            room_id="cafe_window",
            activity="和苏晴喝咖啡",
            companion_with=[CHAR_B],
            status="in_progress",
        )
        # D is in home_char_a_bedroom with B
        d_slot_id = await _insert_slot(
            db,
            character_id=CHAR_D,
            hour=14,
            start_minute=0,
            duration_minutes=60,
            room_id="home_char_a_bedroom",
            activity="和苏晴聊天",
            companion_with=[CHAR_B],
            status="in_progress",
        )

        now_dt = datetime(2026, 12, 16, 14, 10, tzinfo=SH_TZ)
        retained = await svc.retain_character_in_room_for_active_slot(
            CHAR_B,
            "home_char_a_bedroom",
            now=now_dt,
        )
        assert retained is True

        # B's slot returned to home_char_a_bedroom, keeping D (in same room) & "user", pruning C & unknown
        b_after = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (b_slot_id,))
        assert b_after["room_id"] == "home_char_a_bedroom"
        assert json.loads(b_after["companion_with_json"]) == [CHAR_D, "user"]

        # C's overlapping 14:00..14:30 detached; 14:30..15:00 preserved
        c_rows = await db.fetchall(
            "SELECT * FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = 14 ORDER BY start_minute ASC",
            (CHAR_C, BASE_DATE),
        )
        assert [(r["start_minute"], r["duration_minutes"]) for r in c_rows] == [(0, 30), (30, 30)]
        assert json.loads(c_rows[0]["companion_with_json"]) == []
        assert "苏晴" not in c_rows[0]["activity"]
        assert c_rows[0]["source"] == "peer_interaction"
        assert json.loads(c_rows[1]["companion_with_json"]) == [CHAR_B]
        assert "苏晴" in c_rows[1]["activity"]

        # D is in home_char_a_bedroom == B's retained room -> untouched!
        d_after = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (d_slot_id,))
        assert json.loads(d_after["companion_with_json"]) == [CHAR_B]
        assert d_after["activity"] == "和苏晴聊天"
    finally:
        await svc.wait_peer_rewrite_tasks(timeout=5.0)
        await db.close()


# ---------------------------------------------------------------------------
# 7. Guards & Edge Cases (Same-Room, Locked, Terminal Status, Asleep, Cross-Hour)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_detach_guards_same_room_locked_terminal_asleep_and_cross_hour(tmp_path: Path) -> None:
    """Verify all hard-skip guards, asleep preservation during active sync, and cross-hour splitting."""
    env = await _setup_world(tmp_path, subdir="guards_world", llm_client=None)
    db: Database = env["db"]
    svc: ScheduleService = env["schedule_service"]

    try:
        # 7a. Same-room guard: C.room_id == new_room_id ("home_living") -> MUST skip
        c_same_room_id = await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=10,
            room_id="home_living",
            activity="和苏晴在客厅玩桌游",
            companion_with=[CHAR_B],
        )
        res_same = await svc.detach_departed_companion_from_peers(
            departed_char_id=CHAR_B,
            local_date=BASE_DATE,
            hour=10,
            start_minute=0,
            duration_minutes=60,
            old_room_id="cafe_window",
            new_room_id="home_living",
            old_companions=[CHAR_C],
            new_companions=["user"],
        )
        assert res_same == []
        c_same_after = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (c_same_room_id,))
        assert json.loads(c_same_after["companion_with_json"]) == [CHAR_B]
        assert c_same_after["activity"] == "和苏晴在客厅玩桌游"

        # 7b. locked_by_user=1, status='completed', status='skipped' -> MUST skip
        c_locked_id = await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=11,
            room_id="cafe_window",
            activity="和苏晴喝咖啡",
            companion_with=[CHAR_B],
            locked_by_user=1,
        )
        c_completed_id = await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=12,
            room_id="cafe_window",
            activity="和苏晴吃午餐",
            companion_with=[CHAR_B],
            status="completed",
        )
        c_skipped_id = await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=13,
            room_id="cafe_window",
            activity="和苏晴逛公园",
            companion_with=[CHAR_B],
            status="skipped",
        )
        for hr in (11, 12, 13):
            res_skip = await svc.detach_departed_companion_from_peers(
                departed_char_id=CHAR_B,
                local_date=BASE_DATE,
                hour=hr,
                old_room_id="cafe_window",
                new_room_id="home_living",
                old_companions=[CHAR_C],
                new_companions=["user"],
            )
            assert res_skip == []

        for sid in (c_locked_id, c_completed_id, c_skipped_id):
            row = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (sid,))
            assert json.loads(row["companion_with_json"]) == [CHAR_B]
            assert "苏晴" in row["activity"]

        # 7c. Asleep preservation: C is asleep right now (14:10) -> Step 1 updates activity_text ONLY, keeps asleep!
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE character_states SET room_id = 'cafe_window', sleep_state = 'asleep', activity_text = '和苏晴一起打盹' WHERE character_id = ?",
                (CHAR_C,),
            )
        c_asleep_slot = await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=14,
            room_id="cafe_window",
            activity="和苏晴一起在沙发午睡",
            companion_with=[CHAR_B],
            status="in_progress",
        )
        res_asleep = await svc.detach_departed_companion_from_peers(
            departed_char_id=CHAR_B,
            local_date=BASE_DATE,
            hour=14,
            old_room_id="cafe_window",
            new_room_id="home_living",
            old_companions=[CHAR_C],
            new_companions=["user"],
            now=datetime(2026, 12, 16, 14, 10, tzinfo=SH_TZ),
        )
        assert len(res_asleep) == 1
        c_asleep_after = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (c_asleep_slot,))
        assert json.loads(c_asleep_after["companion_with_json"]) == []
        assert "苏晴" not in c_asleep_after["activity"]
        c_state = await db.fetchone(
            "SELECT sleep_state, activity_text FROM character_states WHERE character_id = ?",
            (CHAR_C,),
        )
        assert c_state["sleep_state"] == "asleep"
        assert c_state["activity_text"] == c_asleep_after["activity"]
        assert "苏晴" not in c_state["activity_text"]

        # 7d. Cross-hour window: 15:45 for 30 minutes -> detaches 15:45..16:00 and 16:00..16:15 only
        await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=15,
            room_id="cafe_window",
            activity="和苏晴看画册",
            companion_with=[CHAR_B],
        )
        await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=16,
            room_id="cafe_window",
            activity="和苏晴吃点心",
            companion_with=[CHAR_B],
        )
        res_cross = await svc.detach_departed_companion_from_peers(
            departed_char_id=CHAR_B,
            local_date=BASE_DATE,
            hour=15,
            start_minute=45,
            duration_minutes=30,
            old_room_id="cafe_window",
            new_room_id="home_living",
            old_companions=[CHAR_C],
            new_companions=["user"],
        )
        assert len(res_cross) == 2
        h15_rows = await db.fetchall(
            "SELECT start_minute, duration_minutes, companion_with_json FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = 15 ORDER BY start_minute ASC",
            (CHAR_C, BASE_DATE),
        )
        h16_rows = await db.fetchall(
            "SELECT start_minute, duration_minutes, companion_with_json FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = 16 ORDER BY start_minute ASC",
            (CHAR_C, BASE_DATE),
        )
        assert [(r["start_minute"], r["duration_minutes"], json.loads(r["companion_with_json"])) for r in h15_rows] == [
            (0, 45, [CHAR_B]),
            (45, 15, []),
        ]
        assert [(r["start_minute"], r["duration_minutes"], json.loads(r["companion_with_json"])) for r in h16_rows] == [
            (0, 15, []),
            (15, 45, [CHAR_B]),
        ]
    finally:
        await svc.wait_peer_rewrite_tasks(timeout=5.0)
        await db.close()


# ---------------------------------------------------------------------------
# 8. Step 2 Async LLM Natural Rewrite (Success, Rejections, Optimistic Lock, Degrade)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_step2_async_llm_rewrite_success_and_zero_llm_when_no_text_mention(tmp_path: Path) -> None:
    """Step 2 rewrites text-mentioning slots via schedule_revisor + disable_thinking=True without touching sleep_state."""
    stub_llm = _StubLLM(
        [
            {
                "activity": "独自靠窗品尝手冲咖啡",
                "detail_note": "慢慢翻看随身带的小说",
            }
        ]
    )
    env = await _setup_world(tmp_path, subdir="step2_ok_world", llm_client=stub_llm)
    db: Database = env["db"]
    svc: ScheduleService = env["schedule_service"]
    ws_hub: _RecordingWSHub = env["ws_hub"]

    try:
        # Put C asleep right now to verify BOTH Step 1 and Step 2 preserve sleep_state='asleep'
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE character_states SET room_id = 'cafe_window', sleep_state = 'asleep', activity_text = '在沙发小憩' WHERE character_id = ?",
                (CHAR_C,),
            )

        # C's slot mentions B -> triggers Step 2
        c_slot_id = await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=14,
            room_id="cafe_window",
            activity="和苏晴一起在咖啡馆听爵士乐",
            detail_note="跟苏晴讨论专辑",
            companion_with=[CHAR_B],
            status="in_progress",
        )
        # D's slot links B in companion_with ONLY (no text mention of B) -> MUST NOT call Step 2 LLM!
        d_slot_id = await _insert_slot(
            db,
            character_id=CHAR_D,
            hour=14,
            room_id="cafe_window",
            activity="独自整理速写本",
            detail_note="描摹窗外街景",
            companion_with=[CHAR_B],
            status="in_progress",
        )

        now_dt = datetime(2026, 12, 16, 14, 20, tzinfo=SH_TZ)
        detached = await svc.detach_departed_companion_from_peers(
            departed_char_id=CHAR_B,
            local_date=BASE_DATE,
            hour=14,
            old_room_id="cafe_window",
            new_room_id="home_living",
            old_companions=[CHAR_C, CHAR_D],
            new_companions=["user"],
            now=now_dt,
        )
        assert len(detached) == 2

        await svc.wait_peer_rewrite_tasks(timeout=5.0)

        # Strictly 1 LLM call (for C only; 0 calls for D!)
        assert len(stub_llm.calls) == 1
        call = stub_llm.calls[0]
        assert call["purpose"] == "schedule_revisor"
        assert call["disable_thinking"] is True
        assert call["character_id"] == CHAR_C
        assert "max_tokens" not in call["extra_kwargs"]

        # C updated to Step 2 polished copy; sleep_state strictly preserved as 'asleep'
        c_after = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (c_slot_id,))
        assert c_after["activity"] == "独自靠窗品尝手冲咖啡"
        assert c_after["detail_note"] == "慢慢翻看随身带的小说"
        c_state = await db.fetchone(
            "SELECT sleep_state, activity_text FROM character_states WHERE character_id = ?",
            (CHAR_C,),
        )
        assert c_state["sleep_state"] == "asleep"
        assert c_state["activity_text"] == "独自靠窗品尝手冲咖啡"

        # D's companion_with cleaned, text untouched
        d_after = await db.fetchone("SELECT * FROM schedule_slots WHERE id = ?", (d_slot_id,))
        assert json.loads(d_after["companion_with_json"]) == []
        assert d_after["activity"] == "独自整理速写本"
        assert d_after["detail_note"] == "描摹窗外街景"

        # C received Step 1 + Step 2 schedule.updated broadcasts
        c_events = [
            e
            for e in ws_hub.by_type("schedule.updated")
            if e.get("character_id") == CHAR_C and e.get("source") == "peer_interaction"
        ]
        assert len(c_events) == 2
        assert c_events[1]["changed_slots"][0]["activity"] == "独自靠窗品尝手冲咖啡"
        assert c_events[1]["trace_id"] == "stub_trace_1"
    finally:
        await svc.wait_peer_rewrite_tasks(timeout=5.0)
        await db.close()


@pytest.mark.asyncio
async def test_step2_async_llm_rejects_leaked_name_alias_or_empty_activity(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Step 2 rejects LLM outputs that still mention B's name, unique alias, or empty activity."""
    stub_llm = _StubLLM(
        [
            {"activity": "继续等苏晴回来喝咖啡", "detail_note": ""},  # leaks name
            {"activity": "安静喝茶", "detail_note": "想起刚才晴宝说的话"},  # leaks unique alias in detail_note
            {"activity": "   ", "detail_note": "空活动"},  # empty activity
        ]
    )
    env = await _setup_world(tmp_path, subdir="step2_reject_world", llm_client=stub_llm)
    db: Database = env["db"]
    svc: ScheduleService = env["schedule_service"]

    try:
        caplog.set_level(logging.WARNING)
        slot_ids = []
        for hr in (14, 15, 16):
            sid = await _insert_slot(
                db,
                character_id=CHAR_C,
                hour=hr,
                room_id="cafe_window",
                activity="和苏晴一起翻杂志",
                companion_with=[CHAR_B],
            )
            slot_ids.append((hr, sid))

        step1_texts: dict[int, str] = {}
        for hr, sid in slot_ids:
            detached = await svc.detach_departed_companion_from_peers(
                departed_char_id=CHAR_B,
                local_date=BASE_DATE,
                hour=hr,
                old_room_id="cafe_window",
                new_room_id="home_living",
                old_companions=[CHAR_C],
                new_companions=["user"],
            )
            assert len(detached) == 1
            step1_texts[sid] = detached[0]["activity"]

        await svc.wait_peer_rewrite_tasks(timeout=5.0)
        assert len(stub_llm.calls) == 3

        # All 3 slots must keep their exact Step 1 cleaned text!
        for _hr, sid in slot_ids:
            row = await db.fetchone("SELECT activity, detail_note FROM schedule_slots WHERE id = ?", (sid,))
            assert row["activity"] == step1_texts[sid]
            assert "苏晴" not in row["activity"]
            assert "晴宝" not in row["detail_note"]

        warn_logs = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("still mentions departed companion" in msg for msg in warn_logs)
        assert any("empty activity" in msg for msg in warn_logs)
    finally:
        await svc.wait_peer_rewrite_tasks(timeout=5.0)
        await db.close()


@pytest.mark.asyncio
async def test_step2_async_llm_optimistic_lock_aborts_on_concurrent_update(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """If the slot is modified (updated_at changes) while Step 2 LLM is in flight, Step 2 aborts write-back."""
    started_evt = asyncio.Event()
    release_evt = asyncio.Event()
    stub_llm = _StubLLM(
        [{"activity": "会被乐观锁丢弃的旧重写文案", "detail_note": ""}],
        on_start=started_evt,
        allow_return=release_evt,
    )
    env = await _setup_world(tmp_path, subdir="step2_optlock_world", llm_client=stub_llm)
    db: Database = env["db"]
    svc: ScheduleService = env["schedule_service"]

    try:
        caplog.set_level(logging.INFO)
        c_slot_id = await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=14,
            room_id="cafe_window",
            activity="和苏晴一起画速写",
            companion_with=[CHAR_B],
        )

        detached = await svc.detach_departed_companion_from_peers(
            departed_char_id=CHAR_B,
            local_date=BASE_DATE,
            hour=14,
            old_room_id="cafe_window",
            new_room_id="home_living",
            old_companions=[CHAR_C],
            new_companions=["user"],
        )
        assert len(detached) == 1
        step1_updated_at = detached[0]["step1_updated_at"]

        # Wait until Step 2 LLM call is actively in flight
        await asyncio.wait_for(started_evt.wait(), timeout=2.0)

        # Simulate concurrent update changing activity & updated_at before LLM returns
        newer_ts = "2099-01-01T00:00:00.000001Z"
        assert newer_ts != step1_updated_at
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE schedule_slots SET activity = ?, updated_at = ? WHERE id = ?",
                ("用户刚改的新安排", newer_ts, c_slot_id),
            )

        # Release LLM and await background completion
        release_evt.set()
        await svc.wait_peer_rewrite_tasks(timeout=5.0)

        row_after = await db.fetchone("SELECT activity, updated_at FROM schedule_slots WHERE id = ?", (c_slot_id,))
        assert row_after["activity"] == "用户刚改的新安排"
        assert row_after["updated_at"] == newer_ts
        info_logs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert any("optimistic lock mismatch" in msg for msg in info_logs)

        # Also verify Step 2 aborts when locked_by_user flips to 1 while LLM is in flight (even if updated_at unchanged)
        started_lock = asyncio.Event()
        release_lock = asyncio.Event()
        svc.llm_client = _StubLLM(
            [{"activity": "会被锁定丢弃的文案", "detail_note": ""}],
            on_start=started_lock,
            allow_return=release_lock,
        )
        c_slot_lock = await _insert_slot(
            db,
            character_id=CHAR_C,
            hour=15,
            room_id="cafe_window",
            activity="和苏晴一起拼拼图",
            companion_with=[CHAR_B],
        )
        det_lock = await svc.detach_departed_companion_from_peers(
            departed_char_id=CHAR_B,
            local_date=BASE_DATE,
            hour=15,
            old_room_id="cafe_window",
            new_room_id="home_living",
            old_companions=[CHAR_C],
            new_companions=["user"],
        )
        assert len(det_lock) == 1
        await asyncio.wait_for(started_lock.wait(), timeout=2.0)
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE schedule_slots SET locked_by_user = 1 WHERE id = ?",
                (c_slot_lock,),
            )
        release_lock.set()
        await svc.wait_peer_rewrite_tasks(timeout=5.0)
        locked_after = await db.fetchone("SELECT activity, locked_by_user FROM schedule_slots WHERE id = ?", (c_slot_lock,))
        assert locked_after["locked_by_user"] == 1
        assert locked_after["activity"] == det_lock[0]["activity"]
        assert any("slot locked_by_user=1" in r.getMessage() for r in caplog.records)
    finally:
        release_evt.set()
        await svc.wait_peer_rewrite_tasks(timeout=5.0)
        await db.close()


@pytest.mark.asyncio
async def test_step2_async_llm_graceful_degradation_on_none_client_and_timeout(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """When llm_client is None or Step 2 times out, Step 1 text stays intact and warnings are logged."""
    # Case A: llm_client is None
    env_none = await _setup_world(tmp_path, subdir="step2_none_world", llm_client=None)
    db_none: Database = env_none["db"]
    svc_none: ScheduleService = env_none["schedule_service"]

    # Case B: slow LLM exceeding timeout
    slow_llm = _StubLLM(
        [{"activity": "超时后才返回的文案", "detail_note": ""}],
        delay_seconds=0.4,
    )
    env_timeout = await _setup_world(tmp_path, subdir="step2_timeout_world", llm_client=slow_llm)
    db_to: Database = env_timeout["db"]
    svc_to: ScheduleService = env_timeout["schedule_service"]
    svc_to.peer_rewrite_timeout_seconds = 0.05

    try:
        caplog.set_level(logging.WARNING)

        # A: None client
        sid_none = await _insert_slot(
            db_none,
            character_id=CHAR_C,
            hour=14,
            room_id="cafe_window",
            activity="和苏晴一起逛画廊",
            companion_with=[CHAR_B],
        )
        det_none = await svc_none.detach_departed_companion_from_peers(
            departed_char_id=CHAR_B,
            local_date=BASE_DATE,
            hour=14,
            old_room_id="cafe_window",
            new_room_id="home_living",
            old_companions=[CHAR_C],
            new_companions=["user"],
        )
        assert len(det_none) == 1
        row_none = await db_none.fetchone("SELECT activity FROM schedule_slots WHERE id = ?", (sid_none,))
        assert row_none["activity"] == det_none[0]["activity"]
        assert "苏晴" not in row_none["activity"]

        # B: Timeout
        sid_to = await _insert_slot(
            db_to,
            character_id=CHAR_C,
            hour=14,
            room_id="cafe_window",
            activity="和苏晴一起挑唱片",
            companion_with=[CHAR_B],
        )
        det_to = await svc_to.detach_departed_companion_from_peers(
            departed_char_id=CHAR_B,
            local_date=BASE_DATE,
            hour=14,
            old_room_id="cafe_window",
            new_room_id="home_living",
            old_companions=[CHAR_C],
            new_companions=["user"],
        )
        assert len(det_to) == 1
        await svc_to.wait_peer_rewrite_tasks(timeout=5.0)
        row_to = await db_to.fetchone("SELECT activity FROM schedule_slots WHERE id = ?", (sid_to,))
        assert row_to["activity"] == det_to[0]["activity"]
        assert "超时" not in row_to["activity"]
        assert "苏晴" not in row_to["activity"]

        warn_logs = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("llm_client is not configured" in msg for msg in warn_logs)
        assert any("timed out" in msg for msg in warn_logs)
    finally:
        await svc_none.wait_peer_rewrite_tasks(timeout=5.0)
        await svc_to.wait_peer_rewrite_tasks(timeout=5.0)
        await db_none.close()
        await db_to.close()


def test_strip_departed_companion_text_edge_cases() -> None:
    """Direct unit verification of deterministic Step 1 text cleaner edge cases."""
    act1, det1 = _strip_departed_companion_text("和苏晴一起喝下午茶", "跟苏晴约好试吃抹茶蛋糕", ["苏晴"], room_name="咖啡馆")
    assert act1 == "喝下午茶"
    assert det1 == ""

    act2, _ = _strip_departed_companion_text("和苏晴、米娅一起逛书店", "", ["苏晴"], room_name="书店")
    assert "苏晴" not in act2
    assert "米娅" in act2

    # Pure dual-only phrase degrades gracefully to solo fallback in room_name
    act3, _ = _strip_departed_companion_text("陪苏晴聊天", "", ["苏晴"], room_name="咖啡馆")
    assert act3 == "独自在咖啡馆休息片刻"

    # Detail note with independent sentence + companion sentence keeps independent sentence
    _, det4 = _strip_departed_companion_text("在书店看书", "先整理今日读书笔记。顺便和苏晴聊聊天", ["苏晴"], room_name="书店")
    assert det4 == "先整理今日读书笔记"
