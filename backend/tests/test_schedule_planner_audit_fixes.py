"""Focused unit and integration tests for schedule_service planner audit fixes.

Covers:
1. ``generate_coordinated_daily_schedules`` default per-character timeout relaxed to 150.0s
   (with explicit caller override & ``None`` disable preserved).
2. ``llm_call_traces.manifest_json`` post-parse back-sync of ``subslot_hours_count``,
   ``total_segments_count``, and ``duplicate_meal_conflicts_initial`` (both normal and
   guard-rewrite adopted flows, plus fault-tolerant error isolation).
3. Free-form daily outfit names never persist as empty string ``""``:
   explicit ``daily_outfit_name`` adopted verbatim, deterministic fallback
   ``_derive_outfit_name_from_text`` for colon-titled and plain-description texts,
   and exact wardrobe item name preservation when ``outfit_item_id`` matches.
4. ``category='formal'`` (and formal gown/bridal) daily wearing boundary annotations
   and prompt guidance in ``_format_wardrobe_for_planner`` and ``generate_daily_schedule``.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMClient, LLMResult
from app.llm.wire_inspector import WireInspector
from app.world import wardrobe_store
from app.world.schedule_service import (
    DEFAULT_COORDINATED_CHAR_TIMEOUT_SECONDS,
    ScheduleService,
    _clean_outfit_name,
    _derive_outfit_name_from_text,
    _format_wardrobe_for_planner,
    _is_formal_wardrobe_item,
)

TZ = ZoneInfo("Asia/Shanghai")


def _sse_openai_json(payload_obj: dict[str, Any]) -> bytes:
    content = json.dumps(payload_obj, ensure_ascii=False)
    chunks = [
        "data: "
        + json.dumps(
            {"choices": [{"delta": {"content": content}, "finish_reason": None}]},
            ensure_ascii=False,
        )
        + "\n\n",
        "data: "
        + json.dumps(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
            },
            ensure_ascii=False,
        )
        + "\n\n",
        "data: [DONE]\n\n",
    ]
    return "".join(chunks).encode("utf-8")


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


class _StubPlannerLLM:
    """Explicit [STUB: LLM] returning queued JSON payloads and recording prompts."""

    def __init__(
        self,
        responses: list[dict[str, Any]],
        *,
        delay_seconds: float = 0.0,
    ) -> None:
        self._responses = list(responses)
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
        **kwargs: Any,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
            }
        )
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        payload = self._responses.pop(0) if self._responses else {"slots": []}
        return LLMResult(
            content=json.dumps(payload, ensure_ascii=False),
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_stub_{len(self.calls)}",
        )


def _make_24h_slots_with_subslots(
    bedroom_id: str = "home_char_a_bedroom",
    *,
    include_subslots: bool = True,
    day_room: str = "bookstore_reading",
) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    for h in range(24):
        if include_subslots and h == 8:
            slots.append(
                {
                    "hour": 8,
                    "segments": [
                        {
                            "start_minute": 0,
                            "duration_minutes": 15,
                            "room_id": bedroom_id,
                            "activity": "在床上醒神赖床",
                            "detail_note": "",
                            "companion_with": [],
                        },
                        {
                            "start_minute": 15,
                            "duration_minutes": 15,
                            "room_id": "home_bath",
                            "activity": "刷牙洗漱换装",
                            "detail_note": "",
                            "companion_with": [],
                        },
                        {
                            "start_minute": 30,
                            "duration_minutes": 30,
                            "room_id": "home_living",
                            "activity": "喝温水整理计划",
                            "detail_note": "",
                            "companion_with": [],
                        },
                    ],
                }
            )
        elif include_subslots and h == 21:
            slots.append(
                {
                    "hour": 21,
                    "segments": [
                        {
                            "start_minute": 0,
                            "duration_minutes": 45,
                            "room_id": "home_bath",
                            "activity": "泡热水澡放松",
                            "detail_note": "",
                            "companion_with": [],
                        },
                        {
                            "start_minute": 45,
                            "duration_minutes": 15,
                            "room_id": bedroom_id,
                            "activity": "吹头发护肤",
                            "detail_note": "",
                            "companion_with": [],
                        },
                    ],
                }
            )
        elif include_subslots and h == 22:
            slots.append(
                {
                    "hour": 22,
                    "segments": [
                        {
                            "start_minute": 0,
                            "duration_minutes": 30,
                            "room_id": "home_living",
                            "activity": "收拾茶杯准备回房",
                            "detail_note": "",
                            "companion_with": [],
                        },
                        {
                            "start_minute": 30,
                            "duration_minutes": 30,
                            "room_id": bedroom_id,
                            "activity": "睡前翻几页书",
                            "detail_note": "",
                            "companion_with": [],
                        },
                    ],
                }
            )
        elif h < 8 or h >= 23:
            slots.append(
                {
                    "hour": h,
                    "room_id": bedroom_id,
                    "activity": "熟睡休息",
                    "detail_note": "",
                    "companion_with": [],
                }
            )
        elif h == 12:
            slots.append(
                {
                    "hour": h,
                    "room_id": "home_kitchen",
                    "activity": "煮简餐吃午饭",
                    "detail_note": "",
                    "companion_with": [],
                }
            )
        else:
            slots.append(
                {
                    "hour": h,
                    "room_id": day_room,
                    "activity": "看书记笔记",
                    "detail_note": "",
                    "companion_with": [],
                }
            )
    return slots


async def _setup_real_db_env(
    tmp_path: Path,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[Settings, Database, SecretManager, WireInspector, LLMClient, _RecordingWSHub]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="AuditTestPassword!1")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)
    llm_client = LLMClient(
        db=db,
        secrets=secrets,
        wire_inspector=wire,
        settings=settings,
        http_client=http_client,
    )
    ws_hub = _RecordingWSHub()

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO providers (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
            VALUES (?, ?, 'openai_chat', ?, ?, 0, '["cheap-flash"]', 1, ?, ?)
            """,
            ("prov_util", "Cheap Utility", "http://cheap-util.test/v1", secrets.encrypt("sk-util"), now_iso, now_iso),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_util', model_id = 'cheap-flash', updated_at = ? WHERE purpose = 'utility_default'",
            (now_iso,),
        )
        await conn.execute(
            """
            INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_a', '角色A', '温和爱看书的室友', '喜欢安静阅读和做家常菜的室友', '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_b', '角色B', '喜欢写生和散步的室友', '性格明朗、习惯早起散步的室友', '{"wake_hour":8,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, sleep_state, input_epoch, mood_updated_at, updated_at)
            VALUES ('char_a', 'home_living', '在客厅看书', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, sleep_state, input_epoch, mood_updated_at, updated_at)
            VALUES ('char_b', 'home_char_b_bedroom', '整理画本', 'planned', 'awake', 1, ?, ?)
            """,
            (now_iso, now_iso),
        )

    return settings, db, secrets, wire, llm_client, ws_hub


# ---------------------------------------------------------------------------
# 1. Default per-character timeout in generate_coordinated_daily_schedules = 150.0s
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_coordinated_schedule_default_timeout_is_150s_and_overridable(tmp_path: Path) -> None:
    """Verify default char_timeout_seconds is 150.0s while explicit overrides remain honored."""
    assert DEFAULT_COORDINATED_CHAR_TIMEOUT_SECONDS == pytest.approx(150.0)
    sig = inspect.signature(ScheduleService.generate_coordinated_daily_schedules)
    default_timeout = sig.parameters["char_timeout_seconds"].default
    assert default_timeout == pytest.approx(150.0)

    settings, db, _secrets, _wire, _llm_client, ws_hub = await _setup_real_db_env(tmp_path)
    try:
        slow_stub = _StubPlannerLLM(
            responses=[
                {
                    "town_weather": "冬日微晴",
                    "daily_outfit": "米白高领毛衣配灯芯绒长裤",
                    "slots": _make_24h_slots_with_subslots("home_char_a_bedroom", include_subslots=False),
                },
                {
                    "town_weather": "冬日微晴",
                    "daily_outfit": "米白高领毛衣配灯芯绒长裤",
                    "slots": _make_24h_slots_with_subslots("home_char_a_bedroom", include_subslots=False),
                },
            ],
            delay_seconds=0.12,
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=slow_stub, ws_hub=ws_hub)

        # Explicit short override times out cleanly
        timed_out_res = await svc.generate_coordinated_daily_schedules(
            [("char_a", True, "test_override")],
            local_date="2026-12-23",
            now=datetime(2026, 12, 23, 9, 0, tzinfo=TZ),
            char_timeout_seconds=0.05,
        )
        assert len(timed_out_res) == 1
        assert timed_out_res[0]["ok"] is False
        assert timed_out_res[0]["timed_out"] is True

        # Default 150.0s allows a 0.12s task to complete smoothly
        ok_res = await svc.generate_coordinated_daily_schedules(
            [("char_a", True, "test_default_150")],
            local_date="2026-12-23",
            now=datetime(2026, 12, 23, 9, 0, tzinfo=TZ),
        )
        assert len(ok_res) == 1
        assert ok_res[0]["ok"] is True
        assert ok_res[0]["timed_out"] is False
        assert ok_res[0]["schedule"]["fallback_used"] is False
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. llm_call_traces.manifest_json sync for subslot_hours_count & total_segments_count
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_planner_syncs_subslot_metrics_into_llm_call_traces_manifest_json(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: HTTP upstream] Real LLMClient + WireInspector + SQLite trace row reflects actual subslot metrics."""
    # 3 sub-slot hours (h=8 has 3 segs, h=21 has 2 segs, h=22 has 2 segs) -> 21 + 3 + 2 + 2 = 28 segments
    payload_with_subslots = {
        "town_weather": "小雪微寒",
        "daily_outfit": "焦糖色毛呢外套配羊绒围巾",
        "slots": _make_24h_slots_with_subslots("home_char_a_bedroom", include_subslots=True),
    }
    bad_draft_b = {
        "town_weather": "小雪微寒",
        "daily_outfit": "深蓝羽绒服配牛仔裤",
        "slots": _make_24h_slots_with_subslots(
            "home_char_b_bedroom",
            include_subslots=False,
            day_room="park_lake",
        ),
    }
    good_rewrite_b_slots = _make_24h_slots_with_subslots(
        "home_char_b_bedroom",
        include_subslots=True,
        day_room="park_lake",
    )
    for item in good_rewrite_b_slots:
        if item.get("hour") == 12:
            item["room_id"] = "home_living"
            item["activity"] = "和角色A一起吃留好的热午饭"
    good_rewrite_b = {
        "town_weather": "小雪微寒",
        "daily_outfit": "深蓝羽绒服配牛仔裤",
        "slots": good_rewrite_b_slots,
    }

    queued_payloads = [payload_with_subslots, bad_draft_b, good_rewrite_b]

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://cheap-util.test/v1/chat/completions"
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_openai_json(queued_payloads.pop(0)),
        )

    mock_http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
    settings, db, _secrets, _wire, llm_client, ws_hub = await _setup_real_db_env(
        tmp_path,
        http_client=mock_http_client,
    )
    try:
        svc = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)

        sched = await svc.generate_daily_schedule(
            "char_a",
            local_date="2026-12-24",
            now=datetime(2026, 12, 24, 9, 0, tzinfo=TZ),
        )

        assert sched["fallback_used"] is False
        trace_id = sched["trace_id"]
        assert trace_id

        row = await db.fetchone(
            "SELECT manifest_json FROM llm_call_traces WHERE id = ?",
            (trace_id,),
        )
        assert row is not None
        manifest = json.loads(row["manifest_json"])
        assert manifest["purpose"] == "schedule_planner"
        assert manifest["character_id"] == "char_a"
        assert manifest["subslot_hours_count"] == 3
        assert manifest["total_segments_count"] == 28
        assert manifest["subslot_hours_count"] > 0
        assert manifest["total_segments_count"] > 24
        assert manifest["duplicate_meal_conflicts_initial"] == 0
        assert isinstance(manifest.get("slots"), list) and len(manifest["slots"]) == 2

        # Also verify guard-rewrite adopted path updates BOTH initial and adopted traces in llm_call_traces
        # char_a cooked lunch at 12:00 so char_b's initial draft triggers duplicate_meal_conflicts_initial=1
        sched_b = await svc.generate_daily_schedule(
            "char_b",
            local_date="2026-12-24",
            now=datetime(2026, 12, 24, 9, 0, tzinfo=TZ),
        )

        assert sched_b["guard_rewritten"] is True
        assert not queued_payloads
        b_traces = await db.fetchall(
            "SELECT id, manifest_json FROM llm_call_traces WHERE character_id = 'char_b' ORDER BY rowid ASC"
        )
        assert len(b_traces) == 2
        init_manifest = json.loads(b_traces[0]["manifest_json"])
        rw_manifest = json.loads(b_traces[1]["manifest_json"])
        assert init_manifest["subslot_hours_count"] == 0
        assert init_manifest["total_segments_count"] == 24
        assert init_manifest["duplicate_meal_conflicts_initial"] == 1
        assert b_traces[1]["id"] == sched_b["trace_id"]
        assert rw_manifest["subslot_hours_count"] == 3
        assert rw_manifest["total_segments_count"] == 28
        assert rw_manifest["duplicate_meal_conflicts_initial"] == 1

        # Fault tolerance: broken DB during trace sync logs WARNING and never raises
        class _BrokenDB:
            def write_transaction(self) -> Any:
                raise RuntimeError("simulated sqlite lock")

        broken_svc = ScheduleService(db=_BrokenDB(), settings=settings, llm_client=None)  # type: ignore[arg-type]
        with caplog.at_level(logging.WARNING, logger="app.world.schedule_service"):
            await broken_svc._sync_planner_trace_manifest_metrics(
                "tr_broken",
                subslot_hours_count=2,
                total_segments_count=27,
                duplicate_meal_conflicts_initial=0,
            )
        assert any("failed syncing manifest metrics" in r.message for r in caplog.records)
    finally:
        await mock_http_client.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 3. Free-form daily outfit name resolution (never empty outfit_name="")
# ---------------------------------------------------------------------------


def test_derive_outfit_name_from_text_and_clean_name_cases() -> None:
    # Colon-prefixed title (Chinese and ASCII colons, wrapped quotes)
    assert (
        _derive_outfit_name_from_text("暖冬毛呢套：焦糖色双排扣大衣配高领毛衣与短靴")
        == "暖冬毛呢套"
    )
    assert (
        _derive_outfit_name_from_text("雪日居家服: 奶白色珊瑚绒卫衣配软底拖鞋")
        == "雪日居家服"
    )
    assert (
        _derive_outfit_name_from_text("「海风轻装」：浅蓝亚麻衬衫配米白阔腿裤")
        == "海风轻装"
    )
    # Generic prefix label is skipped cleanly
    assert (
        _derive_outfit_name_from_text("今日穿搭：米白针织衫配百褶裙")
        == "米白针织衫配百褶裙"
    )
    # Colon inside parentheses is NOT mistaken for a title separator (parenthetical cleanly dropped)
    assert (
        _derive_outfit_name_from_text("米白针织衫配格纹长裙（配饰：珍珠耳钉）")
        == "米白针织衫配格纹长裙"
    )
    # Pure description sentences: short, medium, long, conversational lead filler, no-connector long
    assert _derive_outfit_name_from_text("焦糖毛衣配灯芯绒长裤") == "焦糖毛衣配灯芯绒长裤"
    assert (
        _derive_outfit_name_from_text("米白色高领针织毛衣配格纹长裙与浅棕短靴")
        == "米白色高领针织毛衣"
    )
    assert (
        _derive_outfit_name_from_text("身穿酒红色灯芯绒长裙，外搭米色厚开衫与短靴")
        == "酒红色灯芯绒长裙"
    )
    long_no_sep = _derive_outfit_name_from_text("极简复古温柔风浅米白羊绒高领宽松长款针织连衣裙")
    assert 2 <= len(long_no_sep) <= 16
    assert not long_no_sep.endswith("…")
    assert _derive_outfit_name_from_text("   。。。  ") == ""

    # Explicit daily_outfit_name cleaning
    assert _clean_outfit_name("雪日暖绒私服") == "雪日暖绒私服"
    assert _clean_outfit_name("「雪日暖绒私服」") == "雪日暖绒私服"
    assert _clean_outfit_name("null") == ""
    assert _clean_outfit_name("") == ""
    assert len(_clean_outfit_name("超长穿搭标题名称测试用于验证十六字上限裁剪能力")) <= 16


@pytest.mark.asyncio
async def test_freeform_and_wardrobe_outfit_names_persisted_correctly(tmp_path: Path) -> None:
    """[STUB: LLM] Verify explicit daily_outfit_name, colon fallback, plain-text fallback, and wardrobe hit."""
    settings, db, _secrets, _wire, _llm_client, ws_hub = await _setup_real_db_env(tmp_path)
    try:
        wardrobe_coat = await wardrobe_store.create_wardrobe_item(
            db,
            "char_a",
            name="焦糖双面呢大衣",
            category="outdoor",
            description="焦糖色双排扣羊毛大衣配奶白高领打底与短靴",
            seasons=["winter"],
            weather_tags=["寒冷", "小雪"],
        )

        stub_llm = _StubPlannerLLM(
            responses=[
                # Case 1: Free-form WITH explicit daily_outfit_name
                {
                    "town_weather": "小雪微晴",
                    "daily_outfit_name": "雪日暖绒私服",
                    "daily_outfit": "米白羊绒高领毛衣配深灰灯芯绒长裤与短靴",
                    "outfit_item_id": None,
                    "slots": _make_24h_slots_with_subslots("home_char_a_bedroom", include_subslots=False),
                },
                # Case 2: Free-form WITHOUT daily_outfit_name (colon-titled description)
                {
                    "town_weather": "小雪微晴",
                    "daily_outfit": "冬日书店套：燕麦色粗针毛衣配格纹半身裙与短靴",
                    "outfit_item_id": None,
                    "slots": _make_24h_slots_with_subslots("home_char_a_bedroom", include_subslots=False),
                },
                # Case 3: Free-form WITHOUT daily_outfit_name (plain description sentence)
                {
                    "town_weather": "小雪微晴",
                    "daily_outfit": "米白色高领针织毛衣配格纹长裙与浅棕短靴",
                    "outfit_item_id": None,
                    "slots": _make_24h_slots_with_subslots("home_char_a_bedroom", include_subslots=False),
                },
                # Case 4: Matched wardrobe item -> preserves exact wardrobe item name
                {
                    "town_weather": "小雪微晴",
                    "daily_outfit_name": "临时改写的名字不应覆盖",
                    "daily_outfit": wardrobe_coat["description"],
                    "outfit_item_id": wardrobe_coat["id"],
                    "slots": _make_24h_slots_with_subslots("home_char_a_bedroom", include_subslots=False),
                },
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)

        # Case 1
        await svc.generate_daily_schedule(
            "char_a",
            local_date="2026-12-20",
            now=datetime(2026, 12, 20, 9, 0, tzinfo=TZ),
        )
        assert "daily_outfit_name" in stub_llm.calls[0]["system_prompt"]
        cur1 = await wardrobe_store.get_current_outfit(db, "char_a", local_date="2026-12-20")
        logs1 = await wardrobe_store.list_outfit_logs(db, "char_a", local_date="2026-12-20")
        assert cur1 is not None and cur1["name"] == "雪日暖绒私服"
        assert logs1 and logs1[0]["outfit_name"] == "雪日暖绒私服"

        # Case 2 (colon title fallback)
        await svc.generate_daily_schedule(
            "char_a",
            local_date="2026-12-21",
            now=datetime(2026, 12, 21, 9, 0, tzinfo=TZ),
        )
        cur2 = await wardrobe_store.get_current_outfit(db, "char_a", local_date="2026-12-21")
        logs2 = await wardrobe_store.list_outfit_logs(db, "char_a", local_date="2026-12-21")
        assert cur2 is not None and cur2["name"] == "冬日书店套"
        assert logs2 and logs2[0]["outfit_name"] == "冬日书店套"

        # Case 3 (plain sentence fallback, no redundant prefix duplication in formatted daily_outfit)
        sched3 = await svc.generate_daily_schedule(
            "char_a",
            local_date="2026-12-22",
            now=datetime(2026, 12, 22, 9, 0, tzinfo=TZ),
        )
        cur3 = await wardrobe_store.get_current_outfit(db, "char_a", local_date="2026-12-22")
        logs3 = await wardrobe_store.list_outfit_logs(db, "char_a", local_date="2026-12-22")
        assert cur3 is not None and cur3["name"] == "米白色高领针织毛衣"
        assert logs3 and logs3[0]["outfit_name"] == "米白色高领针织毛衣"
        assert sched3["daily_outfit"] == "米白色高领针织毛衣配格纹长裙与浅棕短靴"

        # Case 4 (wardrobe item match keeps original item name)
        await svc.generate_daily_schedule(
            "char_a",
            local_date="2026-12-23",
            now=datetime(2026, 12, 23, 9, 0, tzinfo=TZ),
        )
        cur4 = await wardrobe_store.get_current_outfit(db, "char_a", local_date="2026-12-23")
        logs4 = await wardrobe_store.list_outfit_logs(db, "char_a", local_date="2026-12-23")
        assert cur4 is not None
        assert cur4["wardrobe_item_id"] == wardrobe_coat["id"]
        assert cur4["name"] == "焦糖双面呢大衣"
        assert logs4 and logs4[0]["outfit_name"] == "焦糖双面呢大衣"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Formal / bridal / evening attire daily wearing boundary in planner prompt
# ---------------------------------------------------------------------------


def test_format_wardrobe_for_planner_annotates_formal_items_and_adds_boundaries() -> None:
    formal_item = {
        "id": "wi_formal_01",
        "name": "白纱宴会礼裙",
        "category": "formal",
        "weather_tags": ["室内", "庆典"],
        "source": "gift",
    }
    outdoor_item = {
        "id": "wi_outdoor_01",
        "name": "深灰羊毛大衣",
        "category": "outdoor",
        "weather_tags": ["寒冷", "下雪"],
        "source": "user",
    }
    assert _is_formal_wardrobe_item(formal_item) is True
    assert _is_formal_wardrobe_item(outdoor_item) is False
    assert (
        _is_formal_wardrobe_item(
            {"id": "wi_sp_01", "name": "定制婚纱", "category": "special", "weather_tags": []}
        )
        is True
    )
    assert (
        _is_formal_wardrobe_item(
            {"id": "wi_acc_01", "name": "礼服丝带发夹", "category": "accessory", "weather_tags": []}
        )
        is False
    )

    brief_text = (
        "- id=wi_formal_01 | 白纱宴会礼裙（礼服，季节:春秋，常用）：象牙白曳地长礼裙 [你送的礼物]\n"
        "- id=wi_outdoor_01 | 深灰羊毛大衣（外出，季节:冬，天气:寒冷/下雪）：厚实羊毛大衣配围巾"
    )
    block, has_gift_hint, has_formal = _format_wardrobe_for_planner(
        brief_text,
        [formal_item, outdoor_item],
        calendar_ctx={"festival": "平安夜", "important_events": []},
        is_warm_mood=False,
    )
    assert has_gift_hint is True
    assert has_formal is True

    formal_line = next(ln for ln in block.splitlines() if "wi_formal_01" in ln)
    outdoor_line = next(ln for ln in block.splitlines() if "wi_outdoor_01" in ln)
    assert "正式盛装" in formal_line
    assert "正式盛装" not in outdoor_line
    assert "正式盛装穿着边界" in block
    assert "category='formal'" in block
    assert "重要纪念日" in block
    assert "居家做饭" in block and "踏雪" in block
    assert "outdoor" in block and "homewear" in block
    assert "勿为呼应礼物而在常规日常强穿婚纱或正式晚礼服" in block

    # Reverse case: wardrobe without any formal items emits no formal boundary block
    outdoor_only_brief = (
        "- id=wi_outdoor_01 | 深灰羊毛大衣（外出，季节:冬，天气:寒冷/下雪）：厚实羊毛大衣配围巾"
    )
    block_plain, _, has_formal_plain = _format_wardrobe_for_planner(
        outdoor_only_brief,
        [outdoor_item],
        calendar_ctx={"festival": "平安夜", "important_events": []},
    )
    assert has_formal_plain is False
    assert "正式盛装穿着边界" not in block_plain


@pytest.mark.asyncio
async def test_generate_daily_schedule_injects_formal_wardrobe_guardrail_on_ordinary_festival(
    tmp_path: Path,
) -> None:
    """[STUB: LLM] End-to-end prompt for a character owning a formal gift dress carries clear daily constraints."""
    settings, db, _secrets, _wire, _llm_client, ws_hub = await _setup_real_db_env(tmp_path)
    try:
        formal_gown = await wardrobe_store.create_wardrobe_item(
            db,
            "char_a",
            name="星辰白纱礼服",
            category="formal",
            description="象牙白拖尾礼服长裙配薄纱披肩",
            seasons=["spring", "autumn", "winter"],
            weather_tags=["庆典", "晚宴"],
            source="gift",
            is_favorite=True,
        )
        winter_coat = await wardrobe_store.create_wardrobe_item(
            db,
            "char_a",
            name="燕麦羊绒大衣",
            category="outdoor",
            description="燕麦色中长款羊绒大衣配深棕围巾与雪地靴",
            seasons=["winter"],
            weather_tags=["下雪", "寒冷"],
            source="user",
        )

        stub_llm = _StubPlannerLLM(
            responses=[
                {
                    "town_weather": "小雪微寒",
                    "daily_outfit": winter_coat["description"],
                    "outfit_item_id": winter_coat["id"],
                    "slots": _make_24h_slots_with_subslots("home_char_a_bedroom", include_subslots=False),
                }
            ]
        )

        async def _fake_calendar(_dt: datetime) -> dict[str, Any]:
            return {
                "summary": "2026-12-24 周四 平安夜",
                "festival": "平安夜",
                "important_events": [],
                "important_event_details": [],
            }

        svc = ScheduleService(
            db=db,
            settings=settings,
            llm_client=stub_llm,
            ws_hub=ws_hub,
            calendar_fn=_fake_calendar,
        )
        sched = await svc.generate_daily_schedule(
            "char_a",
            local_date="2026-12-24",
            now=datetime(2026, 12, 24, 8, 0, tzinfo=TZ),
        )
        assert sched["fallback_used"] is False
        assert len(stub_llm.calls) == 1

        sys_prompt = stub_llm.calls[0]["system_prompt"]
        user_prompt = stub_llm.calls[0]["messages"][0]["content"]
        assert "正式礼服/婚纱" in sys_prompt

        formal_line = next(ln for ln in user_prompt.splitlines() if formal_gown["id"] in ln)
        coat_line = next(ln for ln in user_prompt.splitlines() if winter_coat["id"] in ln)
        assert "正式盛装" in formal_line
        assert "正式盛装" not in coat_line
        assert "正式盛装穿着边界" in user_prompt
        assert "重要纪念日" in user_prompt
        assert "居家做饭" in user_prompt and "踏雪" in user_prompt
        assert stub_llm.calls[0]["manifest"]["has_formal_wardrobe_items"] is True
    finally:
        await db.close()
