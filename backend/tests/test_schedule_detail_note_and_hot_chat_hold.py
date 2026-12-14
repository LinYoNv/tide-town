"""Targeted regression tests for:
1. Schedule `detail_note` sync & stale-note cleanup across `revise_from_interaction`,
   `patch_slot`, and `POST /api/schedule/invite` (both exact-match and sub-slot split paths).
2. Plan B `minute_sync` same-room hot-chat anti-departure guard + automatic 15-minute
   in-room sub-slot extension (`source='in_person_chat_hold'`), preserving the remainder
   of the hour's original `daily_gen` schedule intact.
3. All release & allow boundaries: user left room, >20m idle timeout, departure closing
   phrases, reverse retention/negation phrases, `locked_by_user=1` / `source='manual'`,
   config override/disable, degraded fallback, and legacy DB CHECK constraint upgrade.

All SQLite, migration, ScheduleService, CharacterTransitService, BackgroundLifeScheduler,
and FastAPI router code runs for real. Only external LLM calls use explicit `[STUB: LLM]`.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.world.background_life import (
    DEFAULT_IN_PERSON_ROOM_PROTECT_MINUTES,
    BackgroundLifeScheduler,
    _is_room_departure_closing_message,
)
from app.world.schedule_service import ScheduleService
from app.world.transit_service import CharacterTransitService

try:
    from fastapi.testclient import TestClient

    from app.main import create_app

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "DetailNoteHoldPass!2026"
BASE_DATE = "2026-12-14"

CHAR_ALPHA = "char_alpha"
CHAR_BETA = "char_beta"
CHAR_GAMMA = "char_gamma"


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class _RecordingWSHub:
    """In-memory WebSocket spy for verifying exact broadcast payloads."""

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
    """[STUB: LLM] Deterministic external LLM double for schedule_revisor calls."""

    def __init__(self, responses: list[dict[str, Any] | str]) -> None:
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
            trace_id=f"stub_revisor_{len(self.calls)}",
            provider_id="stub_util",
            model_id="stub-fast",
        )


async def _setup_three_char_world(
    tmp_path: Path,
    *,
    subdir: str = "world_data",
    walk_seconds_per_hop: float = 0.0,
    initial_room_id: str = "home_secret_basement",
    user_room_id: str = "home_secret_basement",
) -> dict[str, Any]:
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
        # Add custom basement room under home (mirrors real private basement setup)
        await conn.execute(
            """
            INSERT OR IGNORE INTO rooms (
              id, place_id, name, description, room_x, room_y, icon,
              sort_order, enabled, created_at, floor_id, room_role, auto_schedule_excluded, bg_prompt
            )
            VALUES (
              'home_secret_basement', 'home', '秘密地下室', '安静私密的地下室影音活动区。',
              50.0, 50.0, 'lock', 99, 1, ?, 'b1', 'general', 1, ''
            )
            """,
            (now_iso,),
        )
        for cid, name, bedroom, sort_ord in (
            (CHAR_ALPHA, "艾莉娅", "home_char_a_bedroom", 0),
            (CHAR_BETA, "塞蕾娜", "home_char_b_bedroom", 1),
            (CHAR_GAMMA, "芙蕾雅", "home_my_bedroom", 2),
        ):
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, short_bio, persona_text, default_routine_json,
                  sort_order, enabled, created_at, updated_at
                )
                VALUES (?, ?, '测试室友', ?, ?, ?, 1, ?, ?)
                """,
                (
                    cid,
                    name,
                    f"你是{name}，性格开朗。",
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
                VALUES (?, ?, '在地下室一起聊天', 'planned', 'awake', 1, ?, ?)
                """,
                (cid, initial_room_id, now_iso, now_iso),
            )

    await db.set_config("user_room_id", user_room_id)
    await db.set_config("system_timezone", "Asia/Shanghai")

    ws_hub = _RecordingWSHub()
    transit = CharacterTransitService(
        db=db,
        ws_hub=ws_hub,
        seconds_per_hop=walk_seconds_per_hop,
    )
    schedule_service = ScheduleService(
        db=db,
        settings=settings,
        llm_client=None,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    scheduler = BackgroundLifeScheduler(
        db=db,
        settings=settings,
        schedule_service=schedule_service,
        ws_hub=ws_hub,
        transit_service=transit,
    )
    return {
        "settings": settings,
        "db": db,
        "ws_hub": ws_hub,
        "transit": transit,
        "schedule_service": schedule_service,
        "scheduler": scheduler,
    }


async def _seed_24h_slots(
    db: Database,
    character_id: str,
    local_date: str,
    *,
    overrides: dict[int, tuple[str, str, str, str, int, str]] | None = None,
) -> None:
    """Seed 24 full-hour slots.

    overrides maps hour -> (room_id, activity, detail_note, status, locked_by_user, source).
    """
    now_iso = utc_now_iso()
    ov = overrides or {}
    async with db.write_transaction() as conn:
        await conn.execute(
            "DELETE FROM schedule_slots WHERE character_id = ? AND local_date = ?",
            (character_id, local_date),
        )
        for h in range(24):
            if h in ov:
                rid, act, note, status, locked, source = ov[h]
            elif h < 7 or h >= 23:
                rid, act, note, status, locked, source = (
                    "home_char_a_bedroom",
                    "在卧室安静睡觉",
                    "",
                    "planned",
                    0,
                    "daily_gen",
                )
            else:
                rid, act, note, status, locked, source = (
                    "home_living",
                    f"{h:02d}点客厅日常",
                    "",
                    "planned",
                    0,
                    "daily_gen",
                )
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 0, 60, ?, ?, ?, '[]', ?, NULL, ?, ?, ?)
                """,
                (character_id, local_date, h, rid, act, note, status, source, locked, now_iso),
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


async def _fetch_hour_segments(
    db: Database,
    character_id: str,
    local_date: str,
    hour: int,
) -> list[dict[str, Any]]:
    rows = await db.fetchall(
        """
        SELECT * FROM schedule_slots
        WHERE character_id = ? AND local_date = ? AND hour = ?
        ORDER BY start_minute ASC
        """,
        (character_id, local_date, hour),
    )
    return [dict(r) for r in rows]


# ===========================================================================
# 1. `schedule_revisor` `detail_note` sync & stale-note cleanup
# ===========================================================================


@pytest.mark.asyncio
async def test_schedule_revisor_detail_note_write_clear_and_preserve(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify prompt guidance + explicit new note + stale note clearing + same-room/activity retention."""
    env = await _setup_three_char_world(
        tmp_path,
        subdir="revisor_detail_note",
        initial_room_id="home_living",
        user_room_id="home_living",
    )
    try:
        db: Database = env["db"]
        settings: Settings = env["settings"]
        ws_hub: _RecordingWSHub = env["ws_hub"]

        await _seed_24h_slots(
            db,
            CHAR_ALPHA,
            BASE_DATE,
            overrides={
                15: ("home_living", "在客厅拼图", "旧备注：正在找蓝天拼图边缘", "planned", 0, "daily_gen"),
                16: ("home_living", "在客厅看杂志", "旧备注：翻看家居画报", "planned", 0, "daily_gen"),
                17: ("cafe_window", "在咖啡馆写生", "旧备注：画窗外街景速写", "planned", 0, "daily_gen"),
                18: ("park_lake", "在湖边散步", "保留备注：带了轻便外套", "planned", 0, "daily_gen"),
            },
        )

        long_detail = "  新备注：" + ("记录新鲜食材清单与步骤" * 15) + "  "
        # [STUB: LLM]
        stub_llm = _StubLLM(
            responses=[
                {
                    "should_revise": True,
                    "revisions": [
                        # Case A: explicit detail_note provided -> cleaned & truncated <= 120 chars
                        {
                            "local_date": BASE_DATE,
                            "hour": 15,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "home_kitchen",
                            "activity": "在厨房准备点心",
                            "detail_note": long_detail,
                            "companion_with": ["user"],
                            "reason": "改去厨房做点心",
                        },
                        # Case B: room changed, detail_note omitted -> MUST clear old note to ""
                        {
                            "local_date": BASE_DATE,
                            "hour": 16,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "home_secret_basement",
                            "activity": "去地下室看老电影",
                            "companion_with": ["user"],
                            "reason": "约好去地下室看电影",
                        },
                        # Case C: same room, activity changed, detail_note omitted -> MUST clear old note to ""
                        {
                            "local_date": BASE_DATE,
                            "hour": 17,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "cafe_window",
                            "activity": "在咖啡馆听黑胶聊天",
                            "companion_with": ["user"],
                            "reason": "改为听黑胶聊天",
                        },
                        # Case D: same room AND same activity, detail_note omitted -> MUST preserve old note
                        {
                            "local_date": BASE_DATE,
                            "hour": 18,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "park_lake",
                            "activity": "在湖边散步",
                            "companion_with": ["user"],
                            "reason": "增加同行人",
                        },
                    ],
                }
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)

        with caplog.at_level(logging.INFO):
            res = await svc.revise_from_interaction(
                CHAR_ALPHA,
                "下午3点去厨房，4点去地下室，5点咖啡馆聊天，6点一起去湖边",
                reply_content="好呀，按这个安排来！",
                channel="phone",
                now=datetime(2026, 12, 14, 14, 10, tzinfo=SH_TZ),
            )

        assert res["revised"] is True
        assert len(res["applied"]) == 4
        assert len(stub_llm.calls) == 1

        # Verify prompt explicitly mentions detail_note example & anti-stale rule
        sys_prompt = stub_llm.calls[0]["system_prompt"]
        assert '"detail_note":' in sys_prompt
        assert "切勿沿用旧活动细节" in sys_prompt

        slot15 = (await _fetch_hour_segments(db, CHAR_ALPHA, BASE_DATE, 15))[0]
        assert slot15["room_id"] == "home_kitchen"
        assert slot15["activity"] == "在厨房准备点心"
        assert slot15["detail_note"].startswith("新备注：")
        assert len(slot15["detail_note"]) <= 120

        slot16 = (await _fetch_hour_segments(db, CHAR_ALPHA, BASE_DATE, 16))[0]
        assert slot16["room_id"] == "home_secret_basement"
        assert slot16["activity"] == "去地下室看老电影"
        assert slot16["detail_note"] == ""

        slot17 = (await _fetch_hour_segments(db, CHAR_ALPHA, BASE_DATE, 17))[0]
        assert slot17["room_id"] == "cafe_window"
        assert slot17["activity"] == "在咖啡馆听黑胶聊天"
        assert slot17["detail_note"] == ""

        slot18 = (await _fetch_hour_segments(db, CHAR_ALPHA, BASE_DATE, 18))[0]
        assert slot18["room_id"] == "park_lake"
        assert slot18["activity"] == "在湖边散步"
        assert slot18["detail_note"] == "保留备注：带了轻便外套"

        # Structured cleanup logs emitted for Case B & Case C
        clear_logs = [
            rec.getMessage()
            for rec in caplog.records
            if "schedule_revisor cleared stale detail_note" in rec.getMessage()
        ]
        assert len(clear_logs) == 2
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()


# ===========================================================================
# 2. `patch_slot` & `POST /api/schedule/invite` `detail_note` cleanup
# ===========================================================================


@pytest.mark.asyncio
async def test_patch_slot_detail_note_clear_preserve_and_override(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = await _setup_three_char_world(
        tmp_path,
        subdir="patch_slot_detail_note",
        initial_room_id="home_living",
        user_room_id="home_living",
    )
    try:
        db: Database = env["db"]
        svc: ScheduleService = env["schedule_service"]

        await _seed_24h_slots(
            db,
            CHAR_ALPHA,
            BASE_DATE,
            overrides={
                15: ("home_living", "客厅看画册", "旧客厅备注A", "planned", 0, "daily_gen"),
                16: ("home_living", "客厅听唱片", "旧客厅备注B", "planned", 0, "daily_gen"),
                17: ("park_path", "步道慢跑", "原定备注：穿运动鞋", "planned", 0, "daily_gen"),
                18: ("cafe_bar", "吧台喝手冲", "旧咖啡馆备注", "planned", 0, "daily_gen"),
            },
        )
        fixed_now = datetime(2026, 12, 14, 14, 0, tzinfo=SH_TZ)

        slot15_id = int((await _fetch_hour_segments(db, CHAR_ALPHA, BASE_DATE, 15))[0]["id"])
        slot16_id = int((await _fetch_hour_segments(db, CHAR_ALPHA, BASE_DATE, 16))[0]["id"])
        slot17_id = int((await _fetch_hour_segments(db, CHAR_ALPHA, BASE_DATE, 17))[0]["id"])
        slot18_id = int((await _fetch_hour_segments(db, CHAR_ALPHA, BASE_DATE, 18))[0]["id"])

        with caplog.at_level(logging.INFO):
            # 1. Room changed without detail_note -> cleared to ""
            upd15 = await svc.patch_slot(slot15_id, {"room_id": "home_kitchen"}, now=fixed_now)
            assert upd15["room_id"] == "home_kitchen"
            assert upd15["detail_note"] == ""

            # 2. Activity changed without detail_note -> cleared to ""
            upd16 = await svc.patch_slot(slot16_id, {"activity": "客厅整理书架"}, now=fixed_now)
            assert upd16["activity"] == "客厅整理书架"
            assert upd16["detail_note"] == ""

            # 3. Only lock + companion changed -> retains original detail_note
            upd17 = await svc.patch_slot(
                slot17_id,
                {"locked_by_user": True, "companion_with": ["user"]},
                now=fixed_now,
            )
            assert upd17["locked_by_user"] is True
            assert upd17["companion_with"] == ["user"]
            assert upd17["detail_note"] == "原定备注：穿运动鞋"

            # 4. Explicit new detail_note alongside room & activity change -> writes new detail_note
            upd18 = await svc.patch_slot(
                slot18_id,
                {"room_id": "bookstore_reading", "activity": "书店挑新书", "detail_note": "想找建筑摄影集"},
                now=fixed_now,
            )
            assert upd18["room_id"] == "bookstore_reading"
            assert upd18["activity"] == "书店挑新书"
            assert upd18["detail_note"] == "想找建筑摄影集"

        clear_logs = [
            rec.getMessage()
            for rec in caplog.records
            if "patch_slot cleared stale detail_note" in rec.getMessage()
        ]
        assert len(clear_logs) == 2
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()


@_SKIP_WITHOUT_FASTAPI
def test_invite_to_schedule_http_detail_note_clear_preserve_and_override(tmp_path: Path) -> None:
    """Real FastAPI TestClient verification of POST /api/schedule/invite exact-match and sub-slot split paths."""
    settings = Settings(data_dir=tmp_path / "invite_http", admin_password=TEST_PASSWORD)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        portal = client.portal
        assert portal is not None
        container = app.state.container

        login = client.post(
            "/api/auth/login",
            json={"password": TEST_PASSWORD, "device_name": "invite-detail-test", "issue_token": True},
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['token']}"}

        # Seed a future date (tomorrow) so hour constraints never reject
        future_date = (datetime.now(SH_TZ) + timedelta(days=1)).strftime("%Y-%m-%d")

        async def _seed() -> None:
            now_iso = utc_now_iso()
            async with container.db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO characters (
                      id, name, short_bio, persona_text, default_routine_json,
                      sort_order, enabled, created_at, updated_at
                    )
                    VALUES (?, '艾莉娅', '测试室友', '你是艾莉娅。',
                            '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}',
                            0, 1, ?, ?)
                    """,
                    (CHAR_ALPHA, now_iso, now_iso),
                )
                await conn.execute(
                    """
                    INSERT INTO character_states (
                      character_id, room_id, activity_text, activity_basis,
                      sleep_state, input_epoch, mood_updated_at, updated_at
                    )
                    VALUES (?, 'home_living', '在客厅看书', 'planned', 'awake', 1, ?, ?)
                    """,
                    (CHAR_ALPHA, now_iso, now_iso),
                )
            await _seed_24h_slots(
                container.db,
                CHAR_ALPHA,
                future_date,
                overrides={
                    # Exact-match full-hour targets
                    14: ("home_living", "客厅画草图", "旧整点备注14", "planned", 0, "daily_gen"),
                    15: ("park_lake", "湖边吹风", "保留整点备注15", "planned", 0, "daily_gen"),
                    # Sub-slot split (`base_slot`) targets
                    16: ("home_living", "客厅做手工", "旧基槽备注16", "planned", 0, "daily_gen"),
                    17: ("bookstore_reading", "静读区看书", "保留基槽备注17", "planned", 0, "daily_gen"),
                    18: ("home_living", "客厅拼模型", "旧基槽备注18", "planned", 0, "daily_gen"),
                },
            )

        portal.call(_seed)

        # 1. Exact-match full-hour invite changing room without detail_note -> clears stale note
        r14 = client.post(
            "/api/schedule/invite",
            headers=headers,
            json={
                "character_id": CHAR_ALPHA,
                "date": future_date,
                "hour": 14,
                "room_id": "cafe_window",
                "activity": "去咖啡馆喝热茶",
            },
        )
        assert r14.status_code == 200
        assert r14.json()["slot"]["room_id"] == "cafe_window"
        assert r14.json()["slot"]["detail_note"] == ""

        # 2. Exact-match full-hour invite keeping room & activity -> preserves detail_note
        r15 = client.post(
            "/api/schedule/invite",
            headers=headers,
            json={
                "character_id": CHAR_ALPHA,
                "date": future_date,
                "hour": 15,
            },
        )
        assert r15.status_code == 200
        assert r15.json()["slot"]["room_id"] == "park_lake"
        assert r15.json()["slot"]["detail_note"] == "保留整点备注15"
        assert "user" in r15.json()["slot"]["companion_with"]

        # 3. Sub-slot split (`base_slot`) changing room/activity without detail_note -> clears on new sub-slot only
        r16 = client.post(
            "/api/schedule/invite",
            headers=headers,
            json={
                "character_id": CHAR_ALPHA,
                "date": future_date,
                "hour": 16,
                "start_minute": 15,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "厨房烤曲奇",
            },
        )
        assert r16.status_code == 200
        assert r16.json()["slot"]["start_minute"] == 15
        assert r16.json()["slot"]["duration_minutes"] == 30
        assert r16.json()["slot"]["detail_note"] == ""
        segs16 = portal.call(lambda: _fetch_hour_segments(container.db, CHAR_ALPHA, future_date, 16))
        assert [(s["start_minute"], s["duration_minutes"], s["detail_note"]) for s in segs16] == [
            (0, 15, "旧基槽备注16"),
            (15, 30, ""),
            (45, 15, "旧基槽备注16"),
        ]

        # 4. Sub-slot split (`base_slot`) with same room & omitted activity/detail_note -> preserves base detail_note
        r17 = client.post(
            "/api/schedule/invite",
            headers=headers,
            json={
                "character_id": CHAR_ALPHA,
                "date": future_date,
                "hour": 17,
                "start_minute": 0,
                "duration_minutes": 30,
            },
        )
        assert r17.status_code == 200
        assert r17.json()["slot"]["detail_note"] == "保留基槽备注17"

        # 5. Sub-slot split (`base_slot`) with explicit detail_note -> writes new detail_note
        r18 = client.post(
            "/api/schedule/invite",
            headers=headers,
            json={
                "character_id": CHAR_ALPHA,
                "date": future_date,
                "hour": 18,
                "start_minute": 30,
                "duration_minutes": 30,
                "room_id": "park_path",
                "activity": "去树荫步道散步",
                "detail_note": "带上相机拍落日",
            },
        )
        assert r18.status_code == 200
        assert r18.json()["slot"]["detail_note"] == "带上相机拍落日"


# ===========================================================================
# 3. Plan B Real-World Repro: 19:54 Basement Hot Chat -> 20:00 Hold + Sub-Slot
# ===========================================================================


@pytest.mark.asyncio
async def test_plan_b_minute_sync_hot_chat_holds_all_3_chars_and_is_idempotent(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """19:54 basement in-person chat -> 20:00 holds all 3 chars with 0 walk/move, splits 20:00-20:15 hold, preserves 20:15-21:00 daily_gen, 20:01 idempotent."""
    env = await _setup_three_char_world(
        tmp_path,
        subdir="plan_b_repro",
        walk_seconds_per_hop=1.0,  # Real walk transit enabled to prove 0 walk launched
        initial_room_id="home_secret_basement",
        user_room_id="home_secret_basement",
    )
    try:
        db: Database = env["db"]
        ws_hub: _RecordingWSHub = env["ws_hub"]
        transit: CharacterTransitService = env["transit"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        planned_20 = {
            CHAR_ALPHA: ("home_living", "在客厅整理影音清单", "原定20点客厅小字"),
            CHAR_BETA: ("home_char_b_bedroom", "回自己卧室练吉他", "原定20点卧室小字"),
            CHAR_GAMMA: ("home_kitchen", "在厨房泡晚茶", "原定20点厨房小字"),
        }
        for cid, (rid, act, note) in planned_20.items():
            await _seed_24h_slots(
                db,
                cid,
                BASE_DATE,
                overrides={
                    19: ("home_secret_basement", "在地下室聊天", "", "in_progress", 0, "user_interaction"),
                    20: (rid, act, note, "planned", 0, "daily_gen"),
                },
            )

        t_19_54 = datetime(2026, 12, 14, 19, 54, tzinfo=SH_TZ)
        t_20_00 = datetime(2026, 12, 14, 20, 0, tzinfo=SH_TZ)
        t_20_01 = datetime(2026, 12, 14, 20, 1, tzinfo=SH_TZ)

        all_chars = [CHAR_ALPHA, CHAR_BETA, CHAR_GAMMA]
        await _insert_in_person_message(
            db,
            room_id="home_secret_basement",
            sender_type="user",
            sender_id="user",
            visible_char_ids=all_chars,
            content="地下室的音响效果真棒，我们再多聊会儿吧",
            created_at_dt=t_19_54,
        )
        await _insert_in_person_message(
            db,
            room_id="home_secret_basement",
            sender_type="character",
            sender_id=CHAR_ALPHA,
            visible_char_ids=all_chars,
            content="哈哈是呀，气氛正好呢！",
            created_at_dt=t_19_54 + timedelta(seconds=20),
        )

        # 1. At 20:00 top of hour: ALL 3 characters must stay in home_secret_basement!
        ws_hub.clear()
        with caplog.at_level(logging.INFO):
            tick_2000 = await scheduler.run_minute_sync_tick(now=t_20_00)

        assert tick_2000["moved_characters"] == []
        assert tick_2000["walking_characters"] == []
        assert ws_hub.by_type("character.moved") == []
        assert ws_hub.by_type("character.walking") == []

        sched_evts = ws_hub.by_type("schedule.updated")
        assert {e["character_id"] for e in sched_evts} == set(all_chars)
        for evt in sched_evts:
            assert evt["source"] == "in_person_chat_hold"
            assert evt["changed_slots"][0]["time_label"] == "20:00–20:15"
            assert evt["changed_slots"][0]["room_id"] == "home_secret_basement"

        hold_logs = [
            rec.getMessage()
            for rec in caplog.records
            if "held character in room during active in-person chat" in rec.getMessage()
            and "extend_subslot=True" in rec.getMessage()
        ]
        assert len(hold_logs) == 3

        for cid, (orig_room, orig_act, orig_note) in planned_20.items():
            assert transit.get_transit(cid) is None
            st = await db.fetchone(
                "SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id = ?",
                (cid,),
            )
            assert st is not None
            assert st["room_id"] == "home_secret_basement"
            assert st["activity_text"] == "继续留在秘密地下室陪你聊天"
            assert st["sleep_state"] == "awake"

            segs = await _fetch_hour_segments(db, cid, BASE_DATE, 20)
            assert len(segs) == 2
            # 20:00-20:15 hold sub-slot
            assert (segs[0]["start_minute"], segs[0]["duration_minutes"]) == (0, 15)
            assert segs[0]["room_id"] == "home_secret_basement"
            assert segs[0]["activity"] == "继续留在秘密地下室陪你聊天"
            assert segs[0]["detail_note"] == ""
            assert segs[0]["source"] == "in_person_chat_hold"
            assert segs[0]["status"] == "in_progress"
            assert int(segs[0]["locked_by_user"]) == 0
            assert json.loads(segs[0]["companion_with_json"]) == ["user"]
            # 20:15-21:00 untouched original daily_gen plan
            assert (segs[1]["start_minute"], segs[1]["duration_minutes"]) == (15, 45)
            assert segs[1]["room_id"] == orig_room
            assert segs[1]["activity"] == orig_act
            assert segs[1]["detail_note"] == orig_note
            assert segs[1]["source"] == "daily_gen"
            assert segs[1]["status"] == "planned"

        # 2. At 20:01: strictly idempotent — 0 rewrites, 0 WS broadcasts, 0 moves/walks
        ws_hub.clear()
        tick_2001 = await scheduler.run_minute_sync_tick(now=t_20_01)
        assert tick_2001["changed_count"] == 0
        assert tick_2001["moved_characters"] == []
        assert tick_2001["walking_characters"] == []
        assert ws_hub.events == []
        for cid in all_chars:
            segs_after = await _fetch_hour_segments(db, cid, BASE_DATE, 20)
            assert [(s["start_minute"], s["duration_minutes"], s["source"]) for s in segs_after] == [
                (0, 15, "in_person_chat_hold"),
                (15, 45, "daily_gen"),
            ]
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()


# ===========================================================================
# 4. Release & Allow Boundaries (All Positive & Reverse Cases)
# ===========================================================================


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Clear departure / dismissal expressions -> True
        ("先散了，各自回房吧", True),
        ("先散吧，明天见", True),
        ("散了吧", True),
        ("今天先散场啦", True),
        ("解散！", True),
        ("大家各自回去歇着吧", True),
        ("回去吧，辛苦了", True),
        ("回房间吧", True),
        ("回自己房间休息", True),
        ("去忙吧", True),
        ("去忙你的", True),
        ("忙你的去吧", True),
        ("我先走了", True),
        ("那我先走了啊", True),
        ("拜拜！", True),
        ("再见～", True),
        ("晚安", True),
        ("早点睡", True),
        ("去睡吧", True),
        ("去休息吧", True),
        # Retention / negation expressions -> MUST return False
        ("别走，再陪我待会儿", False),
        ("不要走嘛", False),
        ("不许走", False),
        ("不准走，晚安还早呢", False),
        ("别回房间吧", False),
        ("别散，继续聊", False),
        ("别去忙了，陪我再待一会儿", False),
        ("我不想走，先别散场", False),
        ("不让你走", False),
        ("不准回自己房间", False),
        ("陪我再待一会儿", False),
        ("再留一会儿嘛", False),
        ("再待一会儿，去忙吧什么的等会儿再说", False),
        # Neutral / empty -> False
        ("", False),
        ("今天地下室气氛真不错", False),
    ],
)
def test_room_departure_closing_classifier(text: str, expected: bool) -> None:
    assert _is_room_departure_closing_message(text) is expected


@pytest.mark.asyncio
async def test_release_boundary_user_left_room_at_20_15(tmp_path: Path) -> None:
    """When user leaves basement before 20:15, minute_sync releases characters to their planned rooms."""
    env = await _setup_three_char_world(
        tmp_path,
        subdir="boundary_user_left",
        walk_seconds_per_hop=0.0,
        initial_room_id="home_secret_basement",
        user_room_id="home_secret_basement",
    )
    try:
        db: Database = env["db"]
        ws_hub: _RecordingWSHub = env["ws_hub"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        await _seed_24h_slots(
            db,
            CHAR_ALPHA,
            BASE_DATE,
            overrides={20: ("home_living", "客厅看纪录片", "", "planned", 0, "daily_gen")},
        )
        await _seed_24h_slots(
            db,
            CHAR_BETA,
            BASE_DATE,
            overrides={20: ("home_kitchen", "厨房煮热茶", "", "planned", 0, "daily_gen")},
        )
        await _seed_24h_slots(
            db,
            CHAR_GAMMA,
            BASE_DATE,
            overrides={20: ("home_char_a_bedroom", "回房听音乐", "", "planned", 0, "daily_gen")},
        )

        t_19_55 = datetime(2026, 12, 14, 19, 55, tzinfo=SH_TZ)
        t_20_00 = datetime(2026, 12, 14, 20, 0, tzinfo=SH_TZ)
        t_20_15 = datetime(2026, 12, 14, 20, 15, tzinfo=SH_TZ)
        await _insert_in_person_message(
            db,
            room_id="home_secret_basement",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_ALPHA, CHAR_BETA, CHAR_GAMMA],
            content="先聊聊今天的趣事",
            created_at_dt=t_19_55,
        )

        # At 20:00 while user is in basement -> held in basement
        await scheduler.run_minute_sync_tick(now=t_20_00)
        st_2000 = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (CHAR_ALPHA,))
        assert st_2000 is not None and st_2000["room_id"] == "home_secret_basement"

        # User leaves basement to home_living before 20:15
        await db.set_config("user_room_id", "home_living")
        ws_hub.clear()
        tick_2015 = await scheduler.run_minute_sync_tick(now=t_20_15)

        moved_ids = {m["character_id"] for m in tick_2015["moved_characters"]}
        assert moved_ids == {CHAR_ALPHA, CHAR_BETA, CHAR_GAMMA}

        st_a = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (CHAR_ALPHA,))
        st_b = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (CHAR_BETA,))
        st_c = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (CHAR_GAMMA,))
        assert st_a is not None and st_a["room_id"] == "home_living"
        assert st_b is not None and st_b["room_id"] == "home_kitchen"
        assert st_c is not None and st_c["room_id"] == "home_char_a_bedroom"
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()


@pytest.mark.asyncio
async def test_release_boundary_idle_over_20_minutes(tmp_path: Path) -> None:
    """After >20 minutes without in-person chat (19:50 -> 20:15 = 25m), character departs even if user stays."""
    env = await _setup_three_char_world(
        tmp_path,
        subdir="boundary_idle_timeout",
        walk_seconds_per_hop=0.0,
        initial_room_id="home_secret_basement",
        user_room_id="home_secret_basement",
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        await _seed_24h_slots(
            db,
            CHAR_ALPHA,
            BASE_DATE,
            overrides={20: ("home_living", "客厅看书", "", "planned", 0, "daily_gen")},
        )
        await _seed_24h_slots(
            db,
            CHAR_BETA,
            BASE_DATE,
            overrides={20: ("home_secret_basement", "留地下室", "", "planned", 0, "daily_gen")},
        )
        await _seed_24h_slots(
            db,
            CHAR_GAMMA,
            BASE_DATE,
            overrides={20: ("home_secret_basement", "留地下室", "", "planned", 0, "daily_gen")},
        )

        t_19_50 = datetime(2026, 12, 14, 19, 50, tzinfo=SH_TZ)
        t_20_00 = datetime(2026, 12, 14, 20, 0, tzinfo=SH_TZ)
        t_20_15 = datetime(2026, 12, 14, 20, 15, tzinfo=SH_TZ)

        await _insert_in_person_message(
            db,
            room_id="home_secret_basement",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_ALPHA],
            content="刚刚这首歌好好听",
            created_at_dt=t_19_50,
        )

        # At 20:00 (10m elapsed <= 20m): held in basement
        await scheduler.run_minute_sync_tick(now=t_20_00)
        st_2000 = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (CHAR_ALPHA,))
        assert st_2000 is not None and st_2000["room_id"] == "home_secret_basement"

        # At 20:15 (25m elapsed > 20m): released to home_living
        tick_2015 = await scheduler.run_minute_sync_tick(now=t_20_15)
        assert any(m["character_id"] == CHAR_ALPHA and m["to_room_id"] == "home_living" for m in tick_2015["moved_characters"])
        st_2015 = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (CHAR_ALPHA,))
        assert st_2015 is not None and st_2015["room_id"] == "home_living"
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()


@pytest.mark.asyncio
async def test_release_boundary_departure_closing_vs_retention_phrase(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Closing phrase releases immediately; retention phrase keeps holding in room."""
    env = await _setup_three_char_world(
        tmp_path,
        subdir="boundary_closing_vs_retention",
        walk_seconds_per_hop=0.0,
        initial_room_id="home_secret_basement",
        user_room_id="home_secret_basement",
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        await _seed_24h_slots(
            db,
            CHAR_ALPHA,
            BASE_DATE,
            overrides={20: ("home_char_a_bedroom", "回房看书", "", "planned", 0, "daily_gen")},
        )
        await _seed_24h_slots(
            db,
            CHAR_BETA,
            BASE_DATE,
            overrides={20: ("home_char_b_bedroom", "回房写日记", "", "planned", 0, "daily_gen")},
        )
        await _seed_24h_slots(
            db,
            CHAR_GAMMA,
            BASE_DATE,
            overrides={20: ("home_kitchen", "厨房泡茶", "", "planned", 0, "daily_gen")},
        )

        t_19_58 = datetime(2026, 12, 14, 19, 58, tzinfo=SH_TZ)
        t_20_00 = datetime(2026, 12, 14, 20, 0, tzinfo=SH_TZ)

        # Case 1: User sends closing phrase to CHAR_ALPHA (plus neutral ack reply to CHAR_BETA)
        await _insert_in_person_message(
            db,
            room_id="home_secret_basement",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_ALPHA, CHAR_BETA],
            content="先散了，各自回房吧",
            created_at_dt=t_19_58,
        )
        await _insert_in_person_message(
            db,
            room_id="home_secret_basement",
            sender_type="character",
            sender_id=CHAR_BETA,
            visible_char_ids=[CHAR_BETA],
            content="好呀，我收拾下东西就上去",
            created_at_dt=t_19_58 + timedelta(seconds=10),
        )

        # Case 2 (Reverse): User sends retention phrase to CHAR_GAMMA -> MUST NOT release
        await _insert_in_person_message(
            db,
            room_id="home_secret_basement",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_GAMMA],
            content="别走，再陪我待会儿",
            created_at_dt=t_19_58,
        )

        with caplog.at_level(logging.INFO):
            tick = await scheduler.run_minute_sync_tick(now=t_20_00)

        moved_by_char = {m["character_id"]: m["to_room_id"] for m in tick["moved_characters"]}
        assert moved_by_char == {
            CHAR_ALPHA: "home_char_a_bedroom",
            CHAR_BETA: "home_char_b_bedroom",
        }
        assert any("reached departure closing" in rec.getMessage() for rec in caplog.records)

        # CHAR_GAMMA held in basement with 20:00-20:15 hold sub-slot
        st_gamma = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (CHAR_GAMMA,))
        assert st_gamma is not None and st_gamma["room_id"] == "home_secret_basement"
        segs_gamma = await _fetch_hour_segments(db, CHAR_GAMMA, BASE_DATE, 20)
        assert [(s["start_minute"], s["duration_minutes"], s["source"]) for s in segs_gamma] == [
            (0, 15, "in_person_chat_hold"),
            (15, 45, "daily_gen"),
        ]
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()


@pytest.mark.asyncio
async def test_release_boundary_locked_and_manual_slots_are_respected(tmp_path: Path) -> None:
    """locked_by_user=1 and source='manual' slots must NEVER be intercepted by hot-chat room hold."""
    env = await _setup_three_char_world(
        tmp_path,
        subdir="boundary_locked_manual",
        walk_seconds_per_hop=0.0,
        initial_room_id="home_secret_basement",
        user_room_id="home_secret_basement",
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        await _seed_24h_slots(
            db,
            CHAR_ALPHA,
            BASE_DATE,
            overrides={20: ("home_living", "锁定客厅活动", "", "planned", 1, "daily_gen")},
        )
        await _seed_24h_slots(
            db,
            CHAR_BETA,
            BASE_DATE,
            overrides={20: ("home_kitchen", "手动排班做饭", "", "planned", 0, "manual")},
        )
        await _seed_24h_slots(
            db,
            CHAR_GAMMA,
            BASE_DATE,
            overrides={20: ("home_char_a_bedroom", "普通自动计划", "", "planned", 0, "daily_gen")},
        )

        t_19_56 = datetime(2026, 12, 14, 19, 56, tzinfo=SH_TZ)
        t_20_00 = datetime(2026, 12, 14, 20, 0, tzinfo=SH_TZ)
        await _insert_in_person_message(
            db,
            room_id="home_secret_basement",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_ALPHA, CHAR_BETA, CHAR_GAMMA],
            content="聊得正开心呢，继续聊！",
            created_at_dt=t_19_56,
        )

        tick = await scheduler.run_minute_sync_tick(now=t_20_00)
        moved_by_char = {m["character_id"]: m["to_room_id"] for m in tick["moved_characters"]}
        assert moved_by_char == {
            CHAR_ALPHA: "home_living",
            CHAR_BETA: "home_kitchen",
        }

        # CHAR_ALPHA & CHAR_BETA moved per explicit user schedule; CHAR_GAMMA held in basement
        st_a = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (CHAR_ALPHA,))
        st_b = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (CHAR_BETA,))
        st_c = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (CHAR_GAMMA,))
        assert st_a is not None and st_a["room_id"] == "home_living"
        assert st_b is not None and st_b["room_id"] == "home_kitchen"
        assert st_c is not None and st_c["room_id"] == "home_secret_basement"

        # Locked & manual slots must NOT be split
        assert len(await _fetch_hour_segments(db, CHAR_ALPHA, BASE_DATE, 20)) == 1
        assert len(await _fetch_hour_segments(db, CHAR_BETA, BASE_DATE, 20)) == 1
        assert len(await _fetch_hour_segments(db, CHAR_GAMMA, BASE_DATE, 20)) == 2
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()


@pytest.mark.asyncio
async def test_config_override_disable_and_degraded_fallback_hold(tmp_path: Path) -> None:
    """Verify in_person_room_protect_minutes config priority/disable and schedule_service=None fallback."""
    assert DEFAULT_IN_PERSON_ROOM_PROTECT_MINUTES == 20
    env = await _setup_three_char_world(
        tmp_path,
        subdir="boundary_config_fallback",
        walk_seconds_per_hop=0.0,
        initial_room_id="home_secret_basement",
        user_room_id="home_secret_basement",
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        await _seed_24h_slots(
            db,
            CHAR_ALPHA,
            BASE_DATE,
            overrides={20: ("home_living", "客厅日常", "", "planned", 0, "daily_gen")},
        )
        await _seed_24h_slots(
            db,
            CHAR_BETA,
            BASE_DATE,
            overrides={20: ("home_secret_basement", "留地下室", "", "planned", 0, "daily_gen")},
        )
        await _seed_24h_slots(
            db,
            CHAR_GAMMA,
            BASE_DATE,
            overrides={20: ("home_secret_basement", "留地下室", "", "planned", 0, "daily_gen")},
        )

        t_19_54 = datetime(2026, 12, 14, 19, 54, tzinfo=SH_TZ)
        t_20_00 = datetime(2026, 12, 14, 20, 0, tzinfo=SH_TZ)
        await _insert_in_person_message(
            db,
            room_id="home_secret_basement",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_ALPHA],
            content="聊个不停",
            created_at_dt=t_19_54,
        )

        # 1. Custom protect_minutes=5 overrides sleep_protect=20 -> 6m elapsed releases CHAR_ALPHA
        await db.set_config("in_person_sleep_protect_minutes", 20)
        await db.set_config("in_person_room_protect_minutes", 5)
        async with db.write_transaction() as conn:
            slot_row = await conn.execute(
                "SELECT * FROM schedule_slots WHERE character_id = ? AND local_date = ? AND hour = 20",
                (CHAR_ALPHA, BASE_DATE),
            )
            active_slot = await slot_row.fetchone()
            held_5m, reason_5m = await scheduler._evaluate_in_person_room_hold_guard(
                conn,
                char_id=CHAR_ALPHA,
                old_room_id="home_secret_basement",
                target_room_id="home_living",
                active_slot=active_slot,
                reference_utc=t_20_00.astimezone(timezone.utc),
            )
        assert (held_5m, reason_5m) == (False, "no_recent_in_person_chat")

        # 2. Setting in_person_room_protect_minutes=0 disables guard cleanly (does NOT fall back to 20)
        await db.set_config("in_person_room_protect_minutes", 0)
        async with db.write_transaction() as conn:
            held_0, reason_0 = await scheduler._evaluate_in_person_room_hold_guard(
                conn,
                char_id=CHAR_ALPHA,
                old_room_id="home_secret_basement",
                target_room_id="home_living",
                active_slot=active_slot,
                reference_utc=(t_19_54 + timedelta(seconds=30)).astimezone(timezone.utc),
            )
        assert (held_0, reason_0) == (False, "guard_disabled")

        # 3. Degraded fallback: schedule_service=None skips room sync so character remains in old_room_id
        await db.set_config("in_person_room_protect_minutes", 20)
        valid_rooms = await env["schedule_service"]._load_valid_rooms()
        degraded_scheduler = BackgroundLifeScheduler(
            db=db,
            settings=env["settings"],
            schedule_service=None,  # type: ignore[arg-type]
            ws_hub=env["ws_hub"],
        )
        chars = await db.fetchall("SELECT id, name FROM characters WHERE id = ?", (CHAR_ALPHA,))
        sync_res = await degraded_scheduler._sync_active_slots_for_minute(
            characters=chars,
            valid_rooms=valid_rooms,
            today_str=BASE_DATE,
            current_hour=20,
            current_minute=0,
            now_iso=utc_now_iso(),
            reference_utc=t_20_00.astimezone(timezone.utc),
        )
        assert sync_res["moved_characters"] == []
        st_fb = await db.fetchone("SELECT room_id FROM character_states WHERE character_id = ?", (CHAR_ALPHA,))
        assert st_fb is not None and st_fb["room_id"] == "home_secret_basement"
    finally:
        await env["transit"].cancel_all()
        await env["db"].close()


@pytest.mark.asyncio
async def test_legacy_schedule_slots_check_upgrades_for_in_person_chat_hold(tmp_path: Path) -> None:
    """Existing pre-upgrade v12 DBs without 'in_person_chat_hold' in CHECK upgrade idempotently without data loss."""
    db_path = tmp_path / "legacy_pre_hold.db"
    db = Database(db_path)
    await db.connect()
    try:
        await run_migrations(db)
        now_iso = utc_now_iso()
        # Simulate pre-upgrade v12 schedule_slots table lacking 'in_person_chat_hold' in CHECK constraint
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, persona_text, created_at, updated_at)
                VALUES ('char_legacy', '旧角色', '人设', ?, ?)
                """,
                (now_iso, now_iso),
            )
            await conn.execute("DROP TABLE schedule_slots")
            await conn.execute(
                """
                CREATE TABLE schedule_slots (
                  id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                  character_id          TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
                  local_date            TEXT NOT NULL,
                  hour                  INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
                  start_minute          INTEGER NOT NULL DEFAULT 0 CHECK (start_minute IN (0, 15, 30, 45)),
                  duration_minutes      INTEGER NOT NULL DEFAULT 60 CHECK (duration_minutes IN (15, 30, 45, 60)),
                  room_id               TEXT REFERENCES rooms(id) ON DELETE SET NULL,
                  activity              TEXT NOT NULL,
                  detail_note           TEXT NOT NULL DEFAULT '',
                  companion_with_json   TEXT NOT NULL DEFAULT '[]',
                  status                TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'in_progress', 'completed', 'modified', 'skipped')),
                  execution_receipt     TEXT,
                  source                TEXT NOT NULL DEFAULT 'daily_gen' CHECK (source IN ('daily_gen', 'user_interaction', 'peer_interaction', 'manual', 'manual_override', 'fallback')),
                  locked_by_user        INTEGER NOT NULL DEFAULT 0,
                  updated_at            TEXT NOT NULL,
                  CHECK (start_minute + duration_minutes <= 60),
                  UNIQUE(character_id, local_date, hour, start_minute)
                )
                """
            )
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, source, updated_at
                )
                VALUES ('char_legacy', ?, 20, 0, 60, 'home_living', '存量日程', 'daily_gen', ?)
                """,
                (BASE_DATE, now_iso),
            )

        # Pre-upgrade rejects 'in_person_chat_hold'
        with pytest.raises(sqlite3.IntegrityError):
            await db.execute_write(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, source, updated_at
                )
                VALUES ('char_legacy', ?, 21, 0, 15, 'home_living', '测试留房', 'in_person_chat_hold', ?)
                """,
                (BASE_DATE, now_iso),
            )

        # Idempotent run_migrations rebuilds schedule_slots cleanly & preserves existing rows
        await run_migrations(db)
        await run_migrations(db)

        await db.execute_write(
            """
            INSERT INTO schedule_slots (
              character_id, local_date, hour, start_minute, duration_minutes,
              room_id, activity, source, updated_at
            )
            VALUES ('char_legacy', ?, 21, 0, 15, 'home_living', '测试留房', 'in_person_chat_hold', ?)
            """,
            (BASE_DATE, now_iso),
        )
        rows = await db.fetchall(
            "SELECT hour, activity, source FROM schedule_slots WHERE character_id = 'char_legacy' ORDER BY hour ASC"
        )
        assert [(int(r["hour"]), r["activity"], r["source"]) for r in rows] == [
            (20, "存量日程", "daily_gen"),
            (21, "测试留房", "in_person_chat_hold"),
        ]
    finally:
        await db.close()
