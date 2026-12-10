"""Comprehensive M3-08 tests for BackstageService & BackgroundLifeScheduler integration:
- Offline dual-character backstage theater preconditions, cheap routing, atomic writes & daily limit (3/day via 5 ticks)
- Per-character 4-tier evidence ledger daily diary, strict visibility isolation & same-day deduplication
- Local anti-hallucination QA (numeric state leaks, fabricated planned completion, recent-3-day similarity >= 0.48)
  with exactly 1 error-guided rewrite and honest short-diary degradation
- 04:00 nightly low-frequency consolidation protecting imprint / pinned / durable / diary memories 100%
- Bedtime (22:00-23:59) diary trigger and next-day catch-up via BackgroundLifeScheduler.run_tick
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
import respx

from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMClient
from app.llm.wire_inspector import WireInspector
from app.memory.classifier import tokenize_zh
from app.world.background_life import BackgroundLifeScheduler
from app.world.backstage_service import BackstageService, validate_diary_draft
from app.world.schedule_service import ScheduleService
from app.world.state_service import StateService

TZ = ZoneInfo("Asia/Shanghai")


def _sse_openai_text(text: str) -> bytes:
    chunks = [
        "data: "
        + json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": None}]}, ensure_ascii=False)
        + "\n\n",
        "data: "
        + json.dumps(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 50, "total_tokens": 130},
            },
            ensure_ascii=False,
        )
        + "\n\n",
        "data: [DONE]\n\n",
    ]
    return "".join(chunks).encode("utf-8")


def _sse_openai_json(payload_obj: dict[str, Any]) -> bytes:
    return _sse_openai_text(json.dumps(payload_obj, ensure_ascii=False))


class RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


async def _setup_env(
    tmp_path: Path,
) -> tuple[Settings, Database, SecretManager, WireInspector, LLMClient, StateService, RecordingWSHub]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="BackstageTestPassword!1")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)
    llm_client = LLMClient(db=db, secrets=secrets, wire_inspector=wire, settings=settings)
    state_service = StateService(db=db, settings=settings)
    ws_hub = RecordingWSHub()

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO providers (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
            VALUES ('prov_main', 'Main RP', 'openai_chat', 'http://main-rp.test/v1', ?, 1, '["main-rp-model"]', 1, ?, ?)
            """,
            (secrets.encrypt("sk-main"), now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO providers (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
            VALUES ('prov_util', 'Cheap Util', 'openai_chat', 'http://cheap-util.test/v1', ?, 0, '["cheap-flash"]', 1, ?, ?)
            """,
            (secrets.encrypt("sk-util"), now_iso, now_iso),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_main', model_id = 'main-rp-model', updated_at = ? WHERE purpose = 'chat_main'",
            (now_iso,),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_util', model_id = 'cheap-flash', updated_at = ? WHERE purpose = 'utility_default'",
            (now_iso,),
        )

        await conn.execute(
            """
            INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_a', '林晚', '温和爱喝茶的室友', '林晚人设', '{"wake_hour":7,"sleep_hour":23}', 0, 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_b', '苏晴', '活泼爱看绘本的室友', '苏晴人设', '{"wake_hour":8,"sleep_hour":23}', 1, 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, sleep_state, energy, mood_joy, mood_updated_at, updated_at)
            VALUES ('char_a', 'home_living', '在客厅泡热茶', 'awake', 73, 7.8, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, sleep_state, energy, mood_joy, mood_updated_at, updated_at)
            VALUES ('char_b', 'home_living', '在客厅翻画册', 'awake', 81, 6.8, ?, ?)
            """,
            (now_iso, now_iso),
        )

    return settings, db, secrets, wire, llm_client, state_service, ws_hub


async def _seed_24h_slots(
    db: Database,
    character_id: str,
    local_date: str,
    *,
    daytime_room: str = "home_living",
    daytime_activity: str = "在客厅聊天休息",
    overrides: dict[int, tuple[str, str, str, str | None]] | None = None,
) -> None:
    """Seed deterministic 24h slots so BackgroundLifeScheduler doesn't burn LLM calls on schedule_planner."""
    now_iso = utc_now_iso()
    ov = overrides or {}
    async with db.write_transaction() as conn:
        for h in range(24):
            if h in ov:
                rid, act, status, receipt = ov[h]
            elif h < 7:
                rid = "home_char_a_bedroom" if character_id == "char_a" else "home_char_b_bedroom"
                act, status, receipt = "在卧室熟睡", "planned", None
            else:
                rid, act, status, receipt = daytime_room, daytime_activity, "planned", None
            await conn.execute(
                """
                INSERT OR REPLACE INTO schedule_slots (
                  character_id, local_date, hour, room_id, activity, detail_note,
                  companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, ?, ?, '', '[]', ?, ?, 'daily_gen', 0, ?)
                """,
                (character_id, local_date, h, rid, act, status, receipt, now_iso),
            )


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
    ts_iso = created_at_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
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


# ---------------------------------------------------------------------------
# 1. Backstage Theater Preconditions & Cheap Route Enforcement
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backstage_theater_preconditions_and_cheap_routing(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, state_service, ws_hub = await _setup_env(tmp_path)
    try:
        svc = BackstageService(
            db=db,
            settings=settings,
            llm_client=llm_client,
            state_service=state_service,
            ws_hub=ws_hub,
        )
        now_dt = datetime(2026, 12, 1, 15, 0, tzinfo=TZ)

        # (a) Different rooms -> skipped
        await db.execute_write("UPDATE character_states SET room_id = 'cafe_window' WHERE character_id = 'char_b'")
        res_diff = await svc.maybe_run_backstage_theater(now=now_dt)
        assert res_diff["triggered"] is False
        assert res_diff["skipped_reason"] == "not_in_same_room"
        await db.execute_write("UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_b'")

        # (b) One character asleep -> skipped
        await db.execute_write("UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = 'char_a'")
        res_asleep = await svc.maybe_run_backstage_theater(now=now_dt)
        assert res_asleep["triggered"] is False
        assert res_asleep["skipped_reason"] == "character_not_awake"
        await db.execute_write("UPDATE character_states SET sleep_state = 'awake' WHERE character_id = 'char_a'")

        # (c) User spoke 15 minutes ago (< default 45 min idle) -> skipped
        await _insert_timeline_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_b"],
            content="我先去忙一下",
            created_at_utc=(now_dt - timedelta(minutes=15)).astimezone(timezone.utc),
        )
        res_active = await svc.maybe_run_backstage_theater(now=now_dt)
        assert res_active["triggered"] is False
        assert res_active["skipped_reason"] == "user_recently_active"

        # (d) Disabled via system_config -> skipped
        await db.set_config("backstage_enabled", False)
        res_off = await svc.maybe_run_backstage_theater(now=now_dt + timedelta(minutes=60))
        assert res_off["triggered"] is False
        assert res_off["skipped_reason"] == "backstage_disabled"
        await db.set_config("backstage_enabled", True)

        # (e) Fewer than 2 enabled characters -> skipped
        await db.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_b'")
        res_one = await svc.maybe_run_backstage_theater(now=now_dt + timedelta(minutes=60))
        assert res_one["triggered"] is False
        assert res_one["skipped_reason"] == "insufficient_characters"
        await db.execute_write("UPDATE characters SET enabled = 1 WHERE id = 'char_b'")

        # (f) All 5 preconditions satisfied (user idle 60 min >= 45 min) -> runs on cheap route!
        later_dt = now_dt + timedelta(minutes=60)
        with respx.mock(assert_all_called=True) as mock_http:
            util_route = mock_http.post("http://cheap-util.test/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_json(
                        {
                            "turns": [
                                {"speaker_id": "char_a", "content": "苏晴，这壶桂花乌龙刚泡好，要不要来一杯？"},
                                {"speaker_id": "char_b", "content": "要要要！我刚好画完这一页草图，闻着好香。"},
                                {"speaker_id": "char_a", "content": "那先放茶几上凉一会，别烫着。"},
                            ]
                        }
                    ),
                )
            )
            res_ok = await svc.maybe_run_backstage_theater(now=later_dt)
            assert util_route.call_count == 1

        assert res_ok["triggered"] is True
        assert res_ok["room_id"] == "home_living"
        assert res_ok["room_key"] == "backstage:home_living"
        assert res_ok["turn_count"] == 3
        assert res_ok["daily_count"] == 1

        # Verify atomic DB rows & zero pollution to phone channel
        bs_rows = await db.fetchall("SELECT * FROM timeline_messages WHERE channel = 'backstage' ORDER BY seq ASC")
        assert len(bs_rows) == 3
        for row in bs_rows:
            assert row["room_key"] == "backstage:home_living"
            assert row["room_id"] == "home_living"
            assert json.loads(row["visible_char_ids_json"]) == ["char_a", "char_b"]
            assert row["is_proactive"] == 0
        phone_rows = await db.fetchall("SELECT * FROM timeline_messages WHERE channel = 'phone'")
        assert len(phone_rows) == 0

        # Verify cheap route trace (purpose='backstage', provider='prov_util', NOT 'prov_main')
        traces = await db.fetchall("SELECT purpose, provider_id, model_id FROM llm_call_traces")
        assert len(traces) == 1
        assert traces[0]["purpose"] == "backstage"
        assert traces[0]["provider_id"] == "prov_util"
        assert traces[0]["model_id"] == "cheap-flash"

        # Verify WS broadcast
        ws_types = [evt[0] for evt in ws_hub.events]
        assert "backstage.updated" in ws_types
        assert "backstage.created" in ws_types
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. M3-08: Backstage Daily Limit (3/day) Across 5 Consecutive Background Ticks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_08_backstage_daily_limit_3_via_five_ticks(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, state_service, ws_hub = await _setup_env(tmp_path)
    try:
        today = "2026-12-01"
        await _seed_24h_slots(db, "char_a", today, daytime_room="home_living", daytime_activity="在客厅喝茶")
        await _seed_24h_slots(db, "char_b", today, daytime_room="home_living", daytime_activity="在客厅拼图")

        base_dt = datetime(2026, 12, 1, 14, 0, tzinfo=TZ)
        # User last spoke 90 minutes before base_dt -> idle exceeds 45 min
        await _insert_timeline_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_b"],
            content="我出门办事啦",
            created_at_utc=(base_dt - timedelta(minutes=90)).astimezone(timezone.utc),
        )

        schedule_service = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)
        backstage_service = BackstageService(
            db=db,
            settings=settings,
            llm_client=llm_client,
            state_service=state_service,
            ws_hub=ws_hub,
        )
        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=schedule_service,
            state_service=state_service,
            ws_hub=ws_hub,
            backstage_service=backstage_service,
        )

        call_counter = 0

        def _respond(_request: httpx.Request) -> httpx.Response:
            nonlocal call_counter
            call_counter += 1
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_openai_json(
                    {
                        "turns": [
                            {"speaker_id": "char_a", "content": f"第{call_counter}次闲聊：窗外风好像小了一点。"},
                            {"speaker_id": "char_b", "content": f"第{call_counter}次接话：嗯嗯，客厅里挺暖和的。"},
                        ]
                    }
                ),
            )

        # Ticks at 14:00 (run #1), 14:30 (same-room/hour cooldown!), 15:00 (run #2),
        # 16:00 (run #3), 17:00 (daily_limit_reached), 18:00 (daily_limit_reached).
        tick_offsets_min = [0, 30, 60, 120, 180, 240]
        results: list[dict[str, Any]] = []
        with respx.mock(assert_all_called=True) as mock_http:
            util_route = mock_http.post("http://cheap-util.test/v1/chat/completions").mock(side_effect=_respond)
            for offset_min in tick_offsets_min:
                tick_dt = base_dt + timedelta(minutes=offset_min)
                results.append(await scheduler.run_tick(now=tick_dt))
            assert util_route.call_count == 3

        assert [r["backstage_generated"] for r in results] == [1, 0, 1, 1, 0, 0]
        assert [r["backstage"]["triggered"] for r in results] == [True, False, True, True, False, False]
        assert results[1]["backstage"]["skipped_reason"] == "same_room_cooldown"
        assert results[4]["backstage"]["skipped_reason"] == "daily_limit_reached"
        assert results[5]["backstage"]["skipped_reason"] == "daily_limit_reached"

        # 3 sessions * 2 turns = 6 backstage messages total
        bs_rows = await db.fetchall("SELECT * FROM timeline_messages WHERE channel = 'backstage'")
        assert len(bs_rows) == 6
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. M3-08: 4-Tier Evidence Ledger, Character Hard Isolation & Same-Day Dedup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_08_daily_diary_four_tier_ledger_isolation_and_same_day_dedup(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, state_service, ws_hub = await _setup_env(tmp_path)
    try:
        today = "2026-12-01"
        now_dt = datetime(2026, 12, 1, 22, 30, tzinfo=TZ)

        await _seed_24h_slots(
            db,
            "char_a",
            today,
            overrides={
                9: ("cafe_window", "在窗边喝热美式", "completed", "确认和你在窗边喝完了热美式"),
                15: ("bookstore_reading", "去书店挑新出的摄影集", "planned", None),
            },
        )

        # Confirmed private chat visible ONLY to char_a
        msg_a_id = await _insert_timeline_msg(
            db,
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="我买了一块蓝莓芝士蛋糕留给你",
            created_at_utc=datetime(2026, 12, 1, 12, 15, tzinfo=TZ).astimezone(timezone.utc),
        )
        # Confirmed private chat visible ONLY to char_b (MUST NEVER leak into char_a diary!)
        msg_b_id = await _insert_timeline_msg(
            db,
            channel="phone",
            room_key="phone:dm:char_b",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_b"],
            content="绝密琥珀钥匙藏在书房抽屉里",
            created_at_utc=datetime(2026, 12, 1, 13, 0, tzinfo=TZ).astimezone(timezone.utc),
        )
        # Shared backstage message visible to both
        msg_bs_id = await _insert_timeline_msg(
            db,
            channel="backstage",
            room_key="backstage:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="晚晚，这盆绿萝长出新叶子啦",
            created_at_utc=datetime(2026, 12, 1, 16, 10, tzinfo=TZ).astimezone(timezone.utc),
        )

        svc = BackstageService(
            db=db,
            settings=settings,
            llm_client=llm_client,
            state_service=state_service,
            ws_hub=ws_hub,
        )

        captured_prompts: list[str] = []

        def _capture_and_reply(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_prompts.append(json.dumps(body["messages"], ensure_ascii=False))
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_openai_text(
                    "今天早上和你在窗边喝完了热美式，中午收到消息说留了蓝莓芝士蛋糕，心里暖融融的。"
                    "下午在客厅听苏晴念叨绿萝长出新叶子，原本打算去书店挑摄影集，不过还没来得及去成，改天再去吧。"
                ),
            )

        with respx.mock(assert_all_called=True) as mock_http:
            util_route = mock_http.post("http://cheap-util.test/v1/chat/completions").mock(
                side_effect=_capture_and_reply
            )
            first = await svc.generate_daily_diary("char_a", local_date=today, now=now_dt)
            second = await svc.generate_daily_diary("char_a", local_date=today, now=now_dt)
            assert util_route.call_count == 1  # Second call strictly idempotent: 0 LLM calls!

        assert first["created"] is True
        assert first["already_exists"] is False
        assert first["rewritten"] is False
        assert first["degraded"] is False
        assert second["created"] is False
        assert second["already_exists"] is True
        assert second["memory_id"] == first["memory_id"]

        # Verify 4-tier evidence ledger prompt & strict isolation & zero raw numeric state leaks
        assert len(captured_prompts) == 1
        sent = captured_prompts[0]
        assert "[已确认发生]" in sent
        assert "[幕后推演]" in sent
        assert "[原计划，不能声称已完成]" in sent
        assert "[状态底色，不是事件]" in sent
        assert "蓝莓芝士蛋糕" in sent
        assert "绿萝长出新叶子" in sent
        assert "绝密琥珀钥匙" not in sent
        assert "mood_joy" not in sent
        assert "energy=" not in sent
        assert "7.8" not in sent
        assert "73" not in sent

        # Verify DB storage, provenance, FTS5 indexing & unique index enforcement
        diary_rows = await db.fetchall(
            "SELECT * FROM memories WHERE character_id = 'char_a' AND tier = 'diary' AND diary_date = ?",
            (today,),
        )
        assert len(diary_rows) == 1
        row = diary_rows[0]
        assert row["tokenized_content"].strip() != ""
        source_ids = json.loads(row["source_msg_ids_json"])
        assert msg_a_id in source_ids
        assert msg_bs_id in source_ids
        assert msg_b_id not in source_ids

        # FTS5 searchable
        fts_hits = await db.fetchall(
            """
            SELECT m.id FROM memories_fts fts
            JOIN memories m ON m.id = fts.rowid
            WHERE m.character_id = 'char_a' AND memories_fts MATCH '"蓝莓"'
            """
        )
        assert [int(r["id"]) for r in fts_hits] == [first["memory_id"]]

        # DB-level idx_memories_diary_unique blocks raw duplicate insert
        with pytest.raises(sqlite3.IntegrityError):
            await db.execute_write(
                """
                INSERT INTO memories (
                  character_id, tier, diary_date, content, tokenized_content, created_at, updated_at
                )
                VALUES ('char_a', 'diary', ?, '重复日记', '重复 日记', ?, ?)
                """,
                (today, utc_now_iso(), utc_now_iso()),
            )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Local Anti-Hallucination QA Unit & Rewrite / Degradation Tests
# ---------------------------------------------------------------------------


def test_validate_diary_draft_unit_rules() -> None:
    # (1) Low-level state numeric leaks
    for leaky in (
        "今天很开心，我的 energy=80，状态还不错。",
        "今天感觉 mood_joy 很高，晒了会儿太阳。",
        "收尾的时候能量 80，打算早点睡觉。",
        "今天心情 6.0，安安静静待在房间里。",
    ):
        ok, errs = validate_diary_draft(leaky, planned_only_activities=[], recent_diaries=[])
        assert ok is False, f"Expected numeric leak failure for: {leaky}"
        assert any("数值" in e or "字段" in e for e in errs)

    # (2) Fabricated completion of planned-only activities
    for fabricated in (
        "今天完成了去咖啡馆喝手冲，香气特别好闻。",
        "下午去过了街角咖啡馆，坐在窗边发呆。",
        "今天已经完成了去咖啡馆的计划，很充实。",
        "原本打算去咖啡馆，结果下午还是去了咖啡馆。",
    ):
        ok, errs = validate_diary_draft(
            fabricated,
            planned_only_activities=["去咖啡馆喝手冲"],
            recent_diaries=[],
        )
        assert ok is False, f"Expected fabricated completion failure for: {fabricated}"
        assert any("原计划" in e for e in errs)

    # Honest hedging & unrelated home-room chat MUST pass
    ok_honest, errs_honest = validate_diary_draft(
        "下午在客厅和你喝了热茶聊了好久，原本打算去咖啡馆喝手冲，不过今天一直没来得及去成。",
        planned_only_activities=["去咖啡馆喝手冲", "在客厅看书"],
        recent_diaries=[],
    )
    assert ok_honest is True, f"Unexpected QA failure: {errs_honest}"

    # (3) Similarity >= 0.48 against recent 3-day diary
    yesterday = "今天在客厅喝了热茶，窗外有点微风，晚上翻了会儿旧相册准备早点休息。"
    nearly_same = "今天在客厅喝了热茶，窗外有点微风，晚上又翻了会儿旧相册准备早点休息。"
    ok_sim, errs_sim = validate_diary_draft(
        nearly_same,
        planned_only_activities=[],
        recent_diaries=[yesterday],
    )
    assert ok_sim is False
    assert any("雷同" in e for e in errs_sim)


@pytest.mark.asyncio
async def test_m3_08_diary_qa_rewrite_fabricated_similar_and_degrade(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, state_service, ws_hub = await _setup_env(tmp_path)
    try:
        svc = BackstageService(
            db=db,
            settings=settings,
            llm_client=llm_client,
            state_service=state_service,
            ws_hub=ws_hub,
        )

        # --- Subcase A: Fabricated planned completion -> 1 error-guided rewrite succeeds ---
        date_a = "2026-12-01"
        await _seed_24h_slots(
            db,
            "char_a",
            date_a,
            overrides={14: ("cafe_window", "去咖啡馆喝手冲", "planned", None)},
        )
        a_prompts: list[str] = []
        a_replies = [
            "今天心情不错，下午完成了去咖啡馆喝手冲，还拍了窗外的云。",
            "今天待在屋里安安静静听着风声，原本打算下午去咖啡馆喝手冲，不过最后没确认去成，就留到改天吧。",
        ]

        def _reply_a(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            a_prompts.append(body["messages"][-1]["content"])
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_openai_text(a_replies[len(a_prompts) - 1]),
            )

        with respx.mock(assert_all_called=True) as mock_http:
            route = mock_http.post("http://cheap-util.test/v1/chat/completions").mock(side_effect=_reply_a)
            res_a = await svc.generate_daily_diary("char_a", local_date=date_a, now=datetime(2026, 12, 1, 22, 30, tzinfo=TZ))
            assert route.call_count == 2

        assert res_a["created"] is True
        assert res_a["rewritten"] is True
        assert res_a["degraded"] is False
        assert any("原计划" in issue for issue in res_a["qa_issues"])
        # Second LLM prompt MUST include the QA error list!
        assert "必须全部修正的质检错误" in a_prompts[1]
        assert "去咖啡馆喝手冲" in a_prompts[1]
        assert "原本打算" in res_a["content"]

        # --- Subcase B: Similar to recent 3-day diary -> 1 error-guided rewrite succeeds ---
        date_b = "2026-12-02"
        await _seed_24h_slots(db, "char_a", date_b)
        b_prompts: list[str] = []
        # Draft 1 copies res_a["content"] almost verbatim (ratio >> 0.48)
        b_replies = [
            res_a["content"].replace("风声", "雨声"),
            "十二月二号晚上听着窗檐滴答声整理了书桌，把旧明信片重新按颜色排了一遍，睡前泡了杯温牛奶。",
        ]

        def _reply_b(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            b_prompts.append(body["messages"][-1]["content"])
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_openai_text(b_replies[len(b_prompts) - 1]),
            )

        with respx.mock(assert_all_called=True) as mock_http:
            route = mock_http.post("http://cheap-util.test/v1/chat/completions").mock(side_effect=_reply_b)
            res_b = await svc.generate_daily_diary("char_a", local_date=date_b, now=datetime(2026, 12, 2, 22, 30, tzinfo=TZ))
            assert route.call_count == 2

        assert res_b["created"] is True
        assert res_b["rewritten"] is True
        assert res_b["degraded"] is False
        assert any("雷同" in issue for issue in res_b["qa_issues"])
        assert "雷同" in b_prompts[1]
        assert "旧明信片" in res_b["content"]

        # --- Subcase C: Both attempt 1 and rewrite fail QA -> strictly 1 rewrite then honest degrade ---
        date_c = "2026-12-03"
        await _seed_24h_slots(
            db,
            "char_a",
            date_c,
            overrides={16: ("park_lake", "去湖边喂鸭子", "planned", None)},
        )
        c_calls = 0

        def _reply_c(_request: httpx.Request) -> httpx.Response:
            nonlocal c_calls
            c_calls += 1
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_openai_text("今天 energy=80，mood_joy 很高，下午完成了去湖边喂鸭子。"),
            )

        with respx.mock(assert_all_called=True) as mock_http:
            route = mock_http.post("http://cheap-util.test/v1/chat/completions").mock(side_effect=_reply_c)
            res_c = await svc.generate_daily_diary("char_a", local_date=date_c, now=datetime(2026, 12, 3, 22, 30, tzinfo=TZ))
            assert route.call_count == 2  # Never retries more than 1 rewrite!

        assert res_c["created"] is True
        assert res_c["rewritten"] is True
        assert res_c["degraded"] is True
        # Degraded honest short diary MUST itself pass validate_diary_draft cleanly
        ok_deg, deg_errs = validate_diary_draft(
            res_c["content"],
            planned_only_activities=["去湖边喂鸭子"],
            recent_diaries=[res_a["content"], res_b["content"]],
        )
        assert ok_deg is True, f"Degraded diary failed QA: {deg_errs}"
        assert "energy=" not in res_c["content"]
        assert "mood_joy" not in res_c["content"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. M3-08: 04:00 Nightly Consolidation Protecting imprint/pinned/durable/diary
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_08_nightly_consolidation_04_window_and_protections(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, state_service, ws_hub = await _setup_env(tmp_path)
    try:
        today = "2026-12-01"
        await _seed_24h_slots(db, "char_a", today)
        await _seed_24h_slots(db, "char_b", today)

        old_dt_1 = (datetime(2026, 12, 1, 4, 0, tzinfo=TZ) - timedelta(days=45)).astimezone(timezone.utc)
        old_dt_2 = (datetime(2026, 12, 1, 4, 0, tzinfo=TZ) - timedelta(days=43)).astimezone(timezone.utc)
        old_iso_1 = old_dt_1.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        old_iso_2 = old_dt_2.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        async def _seed_mem(
            char_id: str,
            tier: str,
            durability: str,
            imprint_level: str,
            content: str,
            importance: float,
            created_iso: str,
            diary_date: str | None = None,
        ) -> int:
            return await db.execute_write(
                """
                INSERT INTO memories (
                  character_id, tier, atom_type, durability, imprint_level,
                  diary_date, subject, polarity, content, tokenized_content,
                  topics_json, importance, salience, status, created_at, updated_at
                )
                VALUES (?, ?, 'episodic', ?, ?, ?, '', 'affirm', ?, ?, '["日常"]', ?, ?, 'active', ?, ?)
                """,
                (
                    char_id,
                    tier,
                    durability,
                    imprint_level,
                    diary_date,
                    content,
                    tokenize_zh(content),
                    importance,
                    importance,
                    created_iso,
                    created_iso,
                ),
            )

        # Eligible >30-day low-importance fragments for char_a
        frag_1 = await _seed_mem("char_a", "atom", "short", "normal", "今天在巷口买了一杯温豆浆配油条", 0.3, old_iso_1)
        frag_2 = await _seed_mem("char_a", "atom", "short", "normal", "早上在巷口又买了温豆浆和小笼包", 0.3, old_iso_2)

        # Protected memories (deliberately >30 days old & low importance to verify type/durability/imprint guards!)
        imprint_id = await _seed_mem(
            "char_a", "episodic", "normal", "imprint", "世界末日也要带一瓶橘子汽水去天台", 0.2, old_iso_1
        )
        pinned_id = await _seed_mem(
            "char_a", "pinned", "pinned", "normal", "永远记住你的芒果过敏忌口", 0.2, old_iso_1
        )
        durable_id = await _seed_mem(
            "char_a", "atom", "durable", "normal", "你最喜欢的季节是晚秋", 0.2, old_iso_1
        )
        diary_id = await _seed_mem(
            "char_a", "diary", "normal", "normal", "十月中旬那天的老日记记录", 0.2, old_iso_1, diary_date="2026-10-15"
        )

        # Eligible fragments for char_b
        b_frag_1 = await _seed_mem("char_b", "atom", "short", "normal", "午后在阳台修剪了薄荷叶子", 0.25, old_iso_1)
        b_frag_2 = await _seed_mem("char_b", "atom", "short", "normal", "下午在阳台又给薄荷浇了水", 0.25, old_iso_2)

        schedule_service = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)
        backstage_service = BackstageService(
            db=db,
            settings=settings,
            llm_client=llm_client,
            state_service=state_service,
            ws_hub=ws_hub,
        )
        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=schedule_service,
            state_service=state_service,
            ws_hub=ws_hub,
            backstage_service=backstage_service,
        )

        # Keep chars in different rooms so backstage theater doesn't interfere with consolidation test
        await db.execute_write("UPDATE schedule_slots SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'")
        await db.execute_write("UPDATE schedule_slots SET room_id = 'home_char_b_bedroom' WHERE character_id = 'char_b'")

        # (1) 14:00 tick -> consolidation skipped (outside 04:00 window)
        tick_14 = await scheduler.run_tick(now=datetime(2026, 12, 1, 14, 0, tzinfo=TZ))
        assert tick_14["nightly_consolidation"]["ran"] is False
        assert tick_14["nightly_consolidation"]["skipped_reason"] == "outside_04_window"

        # (2) 04:00 tick -> consolidation runs for both characters
        with respx.mock(assert_all_called=True) as mock_http:
            mock_http.post("http://cheap-util.test/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_json(
                        {
                            "content": "十月中旬那几天清晨常去巷口买温豆浆吃早点，挺惬意的。",
                            "topics": ["早点", "日常"],
                            "importance": 0.45,
                        }
                    ),
                )
            )
            tick_04 = await scheduler.run_tick(now=datetime(2026, 12, 1, 4, 0, tzinfo=TZ))

        cons = tick_04["nightly_consolidation"]
        assert cons["ran"] is True
        assert cons["characters_processed"] == 2
        assert cons["total_archived"] == 4
        assert cons["total_created"] == 2

        # Verify eligible fragments were archived
        for fid in (frag_1, frag_2, b_frag_1, b_frag_2):
            r = await db.fetchone("SELECT status FROM memories WHERE id = ?", (fid,))
            assert r is not None and r["status"] == "archived"

        # Verify protected rows remain 100% active & untouched!
        for pid, expected_text in (
            (imprint_id, "世界末日也要带一瓶橘子汽水去天台"),
            (pinned_id, "永远记住你的芒果过敏忌口"),
            (durable_id, "你最喜欢的季节是晚秋"),
            (diary_id, "十月中旬那天的老日记记录"),
        ):
            r = await db.fetchone("SELECT status, content FROM memories WHERE id = ?", (pid,))
            assert r is not None
            assert r["status"] == "active"
            assert r["content"] == expected_text

        # (3) 04:30 tick same day -> idempotently skipped (already_ran_today)
        tick_0430 = await scheduler.run_tick(now=datetime(2026, 12, 1, 4, 30, tzinfo=TZ))
        assert tick_0430["nightly_consolidation"]["ran"] is False
        assert tick_0430["nightly_consolidation"]["skipped_reason"] == "already_ran_today"

        # (4) force=True works even outside 04:00 window
        forced = await backstage_service.maybe_run_nightly_consolidation(
            now=datetime(2026, 12, 1, 16, 0, tzinfo=TZ),
            force=True,
        )
        assert forced["ran"] is True
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Bedtime (22:00-23:59) Diary Trigger & Next-Day Catch-Up via run_tick
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_background_tick_bedtime_diary_and_next_day_catchup(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, state_service, ws_hub = await _setup_env(tmp_path)
    try:
        # Disable utility route so diaries cleanly degrade without needing HTTP mocks for this scheduler test
        await db.execute_write(
            "UPDATE model_routes SET provider_id = NULL, model_id = NULL WHERE purpose = 'utility_default'"
        )
        await _seed_24h_slots(db, "char_a", "2026-12-01", daytime_room="home_char_a_bedroom", daytime_activity="看书")
        await _seed_24h_slots(db, "char_b", "2026-12-01", daytime_room="home_char_b_bedroom", daytime_activity="画画")

        schedule_service = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)
        backstage_service = BackstageService(
            db=db,
            settings=settings,
            llm_client=llm_client,
            state_service=state_service,
            ws_hub=ws_hub,
        )
        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=schedule_service,
            state_service=state_service,
            ws_hub=ws_hub,
            backstage_service=backstage_service,
        )

        # Bedtime tick at 22:30 -> creates today's diary for both characters
        tick_2230 = await scheduler.run_tick(now=datetime(2026, 12, 1, 22, 30, tzinfo=TZ))
        assert tick_2230["diaries_generated"] == 2

        # Second bedtime tick at 23:30 -> idempotently creates 0 new diaries
        tick_2330 = await scheduler.run_tick(now=datetime(2026, 12, 1, 23, 30, tzinfo=TZ))
        assert tick_2330["diaries_generated"] == 0

        # Next-day catch-up: seed activity for 2026-12-02 (no diary written at night), then tick on 2026-12-03 08:00
        await _seed_24h_slots(db, "char_a", "2026-12-02", daytime_room="home_char_a_bedroom", daytime_activity="听歌")
        await _seed_24h_slots(db, "char_b", "2026-12-02", daytime_room="home_char_b_bedroom", daytime_activity="写手账")
        await _seed_24h_slots(db, "char_a", "2026-12-03", daytime_room="home_char_a_bedroom", daytime_activity="吃早饭")
        await _seed_24h_slots(db, "char_b", "2026-12-03", daytime_room="home_char_b_bedroom", daytime_activity="整理桌")

        tick_catchup = await scheduler.run_tick(now=datetime(2026, 12, 3, 8, 0, tzinfo=TZ))
        assert tick_catchup["diaries_generated"] == 2
        created_dates = {d["diary_date"] for d in tick_catchup["diaries"] if d["created"]}
        assert created_dates == {"2026-12-02"}

        # Subsequent tick at 08:30 does not duplicate catch-up diaries
        tick_again = await scheduler.run_tick(now=datetime(2026, 12, 3, 8, 30, tzinfo=TZ))
        assert tick_again["diaries_generated"] == 0
    finally:
        await db.close()
