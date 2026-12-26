"""Targeted tests for Scheme A schedule diversity, guardrails, revisor fixes, and default_routine validation.

Covers:
1. A-1: _extract_persona_profile (<Role_Profile>, unclosed <Output_Constraints>, <output_contract>, truncation)
2. A-2: Stable dedicated bedroom assignment, fallback diversity (zero bedroom/24h collision), night-owl 0..23 hours
3. A-3: Planner prompt inspection (core persona, bedroom tags, <=3 deterministic peer anchors) [STUB LLM]
4. A-4: Post-generation overlap (>8h) & wrong home_my_bedroom (>=4h) guard with 1-shot auto-rewrite [STUB LLM]
5. A-5: Revisor Gate 1 co-sleeping keywords, multi-char speaker attribution fix, home_my_bedroom revision [STUB LLM]
6. A-6 (Schedule): force_unlocked=True past-hour protection + immediate character_states sync + future date full regen
7. A-6 (Characters API): default_routine validation (400 on invalid inputs, dedupe, 80-char outfit, preserve unknown keys)
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import httpx
import pytest

try:
    import respx

    _HAS_RESPX = True
except ImportError:  # pragma: no cover - optional in minimal local Python
    respx = None  # type: ignore[assignment]
    _HAS_RESPX = False

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from app.api import auth as auth_api
    from app.api import characters as characters_api

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - optional in minimal local Python
    FastAPI = None  # type: ignore[misc, assignment]
    Request = None  # type: ignore[misc, assignment]
    JSONResponse = None  # type: ignore[misc, assignment]
    TestClient = None  # type: ignore[misc, assignment]
    auth_api = None  # type: ignore[assignment]
    characters_api = None  # type: ignore[assignment]
    _HAS_FASTAPI = False

_SKIP_WITHOUT_RESPX = pytest.mark.skipif(not _HAS_RESPX, reason="respx not installed in local environment")
_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in local environment")

from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMClient, LLMResult
from app.llm.wire_inspector import WireInspector
from app.runtime import AppContainer
from app.world.schedule_service import (
    _SFW_INLINE_CREATOR_PREFIX_RE,
    ScheduleService,
    _build_default_24h_slots,
    _extract_persona_profile,
    _is_hour_in_sleep_window,
    _is_moderation_refusal,
    _preview_llm_text,
    _resolve_character_bedroom,
    _sample_peer_public_anchors,
    _sanitize_persona_for_sfw_retry,
    _sanitize_sfw_text_segment,
    is_sleep_slot,
    needs_schedule_revision,
)

TZ = ZoneInfo("Asia/Shanghai")


def _sse_openai_json(payload_obj: dict[str, Any]) -> bytes:
    content = json.dumps(payload_obj, ensure_ascii=False)
    chunks = [
        "data: "
        + json.dumps({"choices": [{"delta": {"content": content}, "finish_reason": None}]}, ensure_ascii=False)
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


class RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


class StubPlannerLLM:
    """[STUB] Deterministic LLM client returning queued JSON payloads, raw strings, or exceptions."""

    def __init__(self, responses: list[dict[str, Any] | str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(self, **kwargs: Any) -> LLMResult:
        self.calls.append(kwargs)
        if not self._responses:
            raise RuntimeError("StubPlannerLLM ran out of queued responses")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        content = nxt if isinstance(nxt, str) else json.dumps(nxt, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_trace_{len(self.calls)}",
            provider_id="stub_util",
            model_id="stub-flash",
        )


def _make_24h_slots(room_fn: Any, activity_fn: Any = None) -> list[dict[str, Any]]:
    return [
        {
            "hour": h,
            "room_id": room_fn(h),
            "activity": activity_fn(h) if callable(activity_fn) else f"活动_{h:02d}",
            "detail_note": "",
            "companion_with": [],
        }
        for h in range(24)
    ]


async def _setup_db_env(
    tmp_path: Path,
) -> tuple[Settings, Database, SecretManager, WireInspector, LLMClient, RecordingWSHub]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="DiversityTestPassword!1")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)
    llm_client = LLMClient(db=db, secrets=secrets, wire_inspector=wire, settings=settings)
    ws_hub = RecordingWSHub()

    now_iso = utc_now_iso()
    try:
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES ('prov_util', 'Cheap Utility', 'openai_chat', 'http://cheap-util.test/v1', ?, 0, '["cheap-flash"]', 1, ?, ?)
                """,
                (secrets.encrypt("sk-util"), now_iso, now_iso),
            )
            await conn.execute(
                "UPDATE model_routes SET provider_id = 'prov_util', model_id = 'cheap-flash', updated_at = ? WHERE purpose = 'utility_default'",
                (now_iso,),
            )
    except Exception:
        await db.close()
        raise
    return settings, db, secrets, wire, llm_client, ws_hub


# ---------------------------------------------------------------------------
# 1. A-1: Persona Profile Extractor
# ---------------------------------------------------------------------------


def test_a1_extract_persona_profile_variants() -> None:
    # Case 1: <Role_Profile> with unclosed trailing <Output_Constraints>
    with_role_profile = (
        "前导无关说明\n"
        "<Role_Profile>\n"
        "姓名：林晚\n"
        "作息：凌晨两点睡觉、上午十一点起床的夜猫子插画师。\n"
        "穿搭：偏好黑红哥特长裙与银饰。\n"
        "</Role_Profile>\n"
        "<Output_Constraints>\n"
        "回复必须控制在 120 字以内，Few-Shot 示例：用户：你好 -> 角色：嗯。\n"
        "这里故意没有闭合标签..."
    )
    extracted = _extract_persona_profile(with_role_profile)
    assert "夜猫子插画师" in extracted
    assert "黑红哥特长裙" in extracted
    assert "Output_Constraints" not in extracted
    assert "Few-Shot" not in extracted
    assert "前导无关说明" not in extracted

    # Case 2: No <Role_Profile>, has <output_contract>...</output_contract> and unclosed <Output_Constraints>
    without_role_tag = (
        "<output_contract>\n必须输出 JSON 和思考标签\n</output_contract>\n\n"
        "核心人设：苏禾是早起慢跑的元气烘焙师，喜欢逛湖边与研究 sourdough。\n\n"
        "<Output_Constraints>\n禁止打破第四面墙，未闭合尾巴..."
    )
    extracted2 = _extract_persona_profile(without_role_tag)
    assert "元气烘焙师" in extracted2
    assert "output_contract" not in extracted2
    assert "必须输出 JSON" not in extracted2
    assert "Output_Constraints" not in extracted2
    assert "第四面墙" not in extracted2

    # Case 3: Closed <Output_Constraints> preserves text after it if any
    with_closed_constraints = (
        "<output_contract>头部契约</output_contract>\n"
        "中段人设正文A\n"
        "<Output_Constraints>规范区块</Output_Constraints>\n"
        "补充爱好：收集黑胶唱片"
    )
    extracted3 = _extract_persona_profile(with_closed_constraints)
    assert "中段人设正文A" in extracted3
    assert "收集黑胶唱片" in extracted3
    assert "头部契约" not in extracted3
    assert "规范区块" not in extracted3

    # Case 4: Plain text truncation respecting max_chars
    long_plain = "夜猫子人设详情" * 600  # 4200 chars
    truncated = _extract_persona_profile(long_plain, max_chars=3600)
    assert len(truncated) <= 3600
    assert truncated.startswith("夜猫子人设详情")
    assert _extract_persona_profile("   \n\t ") == ""


# ---------------------------------------------------------------------------
# 2. A-2: Stable Bedroom Assignment, Fallback Diversity & Night-Owl Support
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a2_stable_bedroom_fallback_diversity_and_night_owl(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, ws_hub = await _setup_db_env(tmp_path)
    try:
        # Unconfigure utility model so generate_daily_schedule exercises fallback path
        await db.execute_write(
            "UPDATE model_routes SET provider_id = NULL, model_id = NULL WHERE purpose = 'utility_default'"
        )
        # Seed two characters with IDENTICAL sort_order=0, non-char_a/b IDs, and EMPTY default_routine_json
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_luna', '露娜', '安静的夜猫子', '露娜人设', '{}', 0, 1, '2026-12-01T00:00:01Z', '2026-12-01T00:00:01Z'),
                  ('char_sora', '索拉', '喜欢逛街与画画', '索拉人设', '{}', 0, 1, '2026-12-01T00:00:02Z', '2026-12-01T00:00:02Z'),
                  ('char_owl', '夜羽', '凌晨睡上午起', '夜羽人设', '{"wake_hour": 11, "sleep_hour": 2}', 2, 1, '2026-12-01T00:00:03Z', '2026-12-01T00:00:03Z')
                """
            )

        svc = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)
        valid_rooms = await svc._load_valid_rooms()

        # Verify _resolve_character_bedroom works with both Database and raw aiosqlite connection
        bed_luna = await _resolve_character_bedroom(db, "char_luna", {}, valid_rooms)
        bed_sora = await _resolve_character_bedroom(db, "char_sora", {}, valid_rooms)
        assert bed_luna == "home_char_a_bedroom"
        assert bed_sora == "home_char_b_bedroom"
        assert bed_luna != bed_sora
        assert "home_my_bedroom" not in (bed_luna, bed_sora)

        async with db.write_transaction() as conn:
            bed_sora_raw = await _resolve_character_bedroom(conn, "char_sora", {}, valid_rooms)
            assert bed_sora_raw == "home_char_b_bedroom"

        # Explicit bedroom_room_id overrides index assignment
        bed_override = await _resolve_character_bedroom(
            db, "char_luna", {"bedroom_room_id": "home_char_b_bedroom"}, valid_rooms
        )
        assert bed_override == "home_char_b_bedroom"

        # Generate fallback schedules for char_luna & char_sora
        fixed_now = datetime(2026, 12, 1, 10, 0, tzinfo=TZ)
        sched_luna = await svc.generate_daily_schedule("char_luna", local_date="2026-12-01", now=fixed_now)
        sched_sora = await svc.generate_daily_schedule("char_sora", local_date="2026-12-01", now=fixed_now)
        assert sched_luna["fallback_used"] is True
        assert sched_sora["fallback_used"] is True

        luna_by_h = {s["hour"]: s for s in sched_luna["slots"]}
        sora_by_h = {s["hour"]: s for s in sched_sora["slots"]}
        assert set(luna_by_h.keys()) == set(range(24))
        assert set(sora_by_h.keys()) == set(range(24))

        # Zero bedroom collisions, zero home_my_bedroom occupancy, zero 24/24 collision, distinct outfits
        same_hours = [h for h in range(24) if luna_by_h[h]["room_id"] == sora_by_h[h]["room_id"]]
        assert same_hours == [], f"Expected zero fallback room collision between char_luna & char_sora, got {same_hours}"
        assert all(s["room_id"] != "home_my_bedroom" for s in sched_luna["slots"])
        assert all(s["room_id"] != "home_my_bedroom" for s in sched_sora["slots"])
        assert luna_by_h[3]["room_id"] == "home_char_a_bedroom"
        assert sora_by_h[3]["room_id"] == "home_char_b_bedroom"
        assert sched_luna["daily_outfit"] != sched_sora["daily_outfit"]

        # Night-owl cross-midnight schedule: wake_hour=11, sleep_hour=2
        assert _is_hour_in_sleep_window(1, 11, 2) is False
        assert _is_hour_in_sleep_window(2, 11, 2) is True
        assert _is_hour_in_sleep_window(10, 11, 2) is True
        assert _is_hour_in_sleep_window(11, 11, 2) is False
        assert _is_hour_in_sleep_window(0, 11, 2) is False

        owl_slots = _build_default_24h_slots(
            {"id": "char_owl", "name": "夜羽", "sort_order": 2},
            valid_rooms,
            {"wake_hour": 11, "sleep_hour": 2},
            char_idx=2,
            bedroom_id_override="home_char_a_bedroom",
        )
        sleep_hours = {h for h, s in owl_slots.items() if is_sleep_slot(h, s["activity"])}
        expected_sleep = set(range(2, 11))  # 02:00 .. 10:00
        assert sleep_hours == expected_sleep, f"Night-owl sleep diff: {sleep_hours.symmetric_difference(expected_sleep)}"
        for h in expected_sleep:
            assert owl_slots[h]["room_id"] == "home_char_a_bedroom"
        # Awake late-night hours (00:00, 01:00) stay indoors at home, never outdoor/commercial
        for h in (0, 1):
            assert not is_sleep_slot(h, owl_slots[h]["activity"])
            assert valid_rooms[owl_slots[h]["room_id"]]["place_id"] == "home"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. A-3: Planner Prompt Content & Deterministic <=3 Peer Anchors [STUB LLM]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a3_planner_prompt_injects_persona_bedroom_and_capped_peer_anchors(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, _llm_client, ws_hub = await _setup_db_env(tmp_path)
    try:
        persona_a = (
            "<Role_Profile>\n"
            "林晚：极度喜静的夜猫子独立书店常客，爱穿深靛蓝针织衫。\n"
            "</Role_Profile>\n"
            "<Output_Constraints>\n"
            "OUTPUT_NOISE_SHOULD_BE_STRIPPED_999\n"
        )
        persona_b = (
            "<Role_Profile>\n"
            "苏禾：热爱公园湖边写生与烘焙的早起画手，常穿焦糖背带裤。\n"
            "</Role_Profile>\n"
            "<Output_Constraints>\n"
            "OUTPUT_NOISE_PEER_888"
        )
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_a', '林晚', '安静插画师', ?, '{}', 0, 1, ?, ?),
                  ('char_b', '苏禾', '早起画手', ?, '{}', 1, 1, ?, ?)
                """,
                (persona_a, now_iso, now_iso, persona_b, now_iso, now_iso),
            )
            # Seed 15 public slots for char_a across morning/afternoon/evening
            for h in range(24):
                rid = "home_char_a_bedroom" if (h < 7 or h >= 22) else ("cafe_window" if h < 14 else "bookstore_reading")
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, room_id, activity, detail_note,
                      companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', '2026-12-01', ?, ?, ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                    """,
                    (h, rid, f"林晚第{h}点公共活动", now_iso),
                )

        # Verify pure sampler determinism & cap (2~3 anchors out of 15)
        fake_refs = [
            {"character_name": "林晚", "hour": h, "room_id": "cafe_window", "room_label": "街角咖啡馆·窗边卡座", "activity": f"活动{h}"}
            for h in range(7, 22)
        ]
        s1 = _sample_peer_public_anchors(fake_refs, "2026-12-01", "char_b", max_anchors=3)
        s2 = _sample_peer_public_anchors(fake_refs, "2026-12-01", "char_b", max_anchors=3)
        assert s1 == s2
        assert 2 <= len(s1) <= 3

        # [STUB] LLM returning a valid non-colliding schedule for char_b
        stub_llm = StubPlannerLLM(
            [
                {
                    "town_weather": "冬日微晴",
                    "daily_outfit": "焦糖色灯芯绒背带裤配米白卫衣",
                    "slots": _make_24h_slots(
                        lambda h: "home_char_b_bedroom" if (h < 7 or h >= 22) else "park_lake"
                    ),
                }
            ]
        )
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)
        await svc.generate_daily_schedule(
            "char_b", local_date="2026-12-01", now=datetime(2026, 12, 1, 9, 0, tzinfo=TZ)
        )

        assert len(stub_llm.calls) == 1
        call = stub_llm.calls[0]
        sys_p = call["system_prompt"]
        usr_p = call["messages"][-1]["content"]

        # Core persona injected, <Output_Constraints> stripped
        assert "热爱公园湖边写生与烘焙的早起画手" in usr_p
        assert "OUTPUT_NOISE_PEER_888" not in usr_p

        # Bedroom annotations present
        assert "home_char_b_bedroom" in usr_p and "你的专属卧室" in usr_p
        assert "home_my_bedroom" in usr_p and "用户的卧室，非约定勿默认占用" in usr_p

        # System prompt carries independence & 2~4h cap & dedicated bedroom rules
        assert "2~4 小时" in sys_p
        assert "严禁逐小时跟随或照抄同伴行程" in sys_p
        assert "home_my_bedroom" in sys_p

        # Peer references strictly <= 3 (never 12!)
        peer_lines = [line for line in usr_p.splitlines() if "林晚 预计在" in line]
        assert 1 <= len(peer_lines) <= 3, f"Expected <=3 peer anchor lines, got {len(peer_lines)}: {peer_lines}"
        assert call["manifest"]["peer_reference_count"] == len(peer_lines)
        assert call["manifest"]["peer_total_public_count"] == 15
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. A-4: Overlap & Wrong home_my_bedroom Guard with 1-Shot Rewrite [STUB LLM]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a4_guard_rewrites_high_overlap_and_wrong_my_bedroom(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings, db, _secrets, _wire, _llm_client, ws_hub = await _setup_db_env(tmp_path)
    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_a', '林晚', '室友A', '林晚人设', '{"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?),
                  ('char_b', '苏禾', '室友B', '苏禾人设', '{"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?)
                """,
                (now_iso, now_iso, now_iso, now_iso),
            )
            # char_a occupies home_living for hours 8..21 (14h) and home_char_a_bedroom for sleep
            for h in range(24):
                rid = "home_char_a_bedroom" if (h < 8 or h >= 22) else "home_living"
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, room_id, activity, detail_note,
                      companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', '2026-12-01', ?, ?, '林晚安排', '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                    """,
                    (h, rid, now_iso),
                )

        # Case A + B combined: 1st [STUB] draft collides with char_a for 12h AND occupies home_my_bedroom for 6h!
        bad_draft = {
            "town_weather": "晴冷微风",
            "daily_outfit": "灰蓝卫衣配牛仔裤",
            "slots": _make_24h_slots(
                lambda h: "home_my_bedroom"
                if h < 6
                else ("home_living" if 8 <= h <= 19 else "home_char_b_bedroom")
            ),
        }
        # 2nd [STUB] rewrite draft fixes both: own bedroom for sleep, park_lake/bookstore for day (2h overlap at 12, 18)
        good_rewrite = {
            "town_weather": "晴冷微风",
            "daily_outfit": "焦糖毛衣配灯芯绒长裤",
            "slots": _make_24h_slots(
                lambda h: "home_char_b_bedroom"
                if (h < 8 or h >= 22)
                else ("home_living" if h in (12, 18) else "park_lake")
            ),
        }

        stub_llm = StubPlannerLLM([bad_draft, good_rewrite])
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)

        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            sched_b = await svc.generate_daily_schedule(
                "char_b", local_date="2026-12-01", now=datetime(2026, 12, 1, 9, 0, tzinfo=TZ)
            )

        assert len(stub_llm.calls) == 2, "Guard must trigger exactly 1 automatic rewrite"
        assert sched_b["guard_rewritten"] is True
        assert sched_b["daily_outfit"] == "焦糖毛衣配灯芯绒长裤"

        # Verify rewrite prompt explicitly listed conflict hours and own_bedroom
        rewrite_msg = stub_llm.calls[1]["messages"][-1]["content"]
        assert "home_char_b_bedroom" in rewrite_msg
        assert "home_my_bedroom" in rewrite_msg
        assert "08:00" in rewrite_msg
        assert "00:00" in rewrite_msg

        # Verify persisted slots adopted the independent rewrite (0 wrong bedroom, 2h overlap)
        b_slots = {s["hour"]: s["room_id"] for s in sched_b["slots"]}
        assert all(rid != "home_my_bedroom" for rid in b_slots.values())
        assert b_slots[2] == "home_char_b_bedroom"
        overlap_hours = [h for h in range(8, 22) if b_slots[h] == "home_living"]
        assert overlap_hours == [12, 18]
        assert any("guard triggered rewrite" in rec.message for rec in caplog.records)
        assert any("guard adopted rewrite" in rec.message for rec in caplog.records)

        # Case C: If rewrite is WORSE than initial draft, keep initial draft (never silently worsen)
        worse_rewrite = {
            "town_weather": "晴冷微风",
            "daily_outfit": "更差重写穿搭",
            "slots": _make_24h_slots(
                lambda h: "home_my_bedroom" if h < 8 else ("home_living" if 8 <= h <= 21 else "home_my_bedroom")
            ),
        }
        stub_llm_keep = StubPlannerLLM([bad_draft, worse_rewrite])
        svc_keep = ScheduleService(db=db, settings=settings, llm_client=stub_llm_keep, ws_hub=ws_hub)
        sched_kept = await svc_keep.generate_daily_schedule(
            "char_b", local_date="2026-12-02", force_unlocked=True, now=datetime(2026, 12, 1, 9, 0, tzinfo=TZ)
        )
        assert len(stub_llm_keep.calls) == 2
        assert sched_kept["guard_rewritten"] is False
        assert sched_kept["daily_outfit"] == "灰蓝卫衣配牛仔裤"

        # Case D: User-locked home_my_bedroom slots are excluded from wrong_my_bedroom guard
        async with db.write_transaction() as conn:
            for h in range(6):
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, room_id, activity, detail_note,
                      companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_b', '2026-12-03', ?, 'home_my_bedroom', '用户锁定留宿', '', '["user"]', 'planned', NULL, 'manual', 1, ?)
                    """,
                    (h, now_iso),
                )
        stub_llm_locked = StubPlannerLLM([bad_draft])
        svc_locked = ScheduleService(db=db, settings=settings, llm_client=stub_llm_locked, ws_hub=ws_hub)
        sched_locked = await svc_locked.generate_daily_schedule(
            "char_b", local_date="2026-12-03", force_unlocked=True, now=datetime(2026, 12, 1, 9, 0, tzinfo=TZ)
        )
        assert len(stub_llm_locked.calls) == 1, "Locked home_my_bedroom hours must not trigger unnecessary guard rewrite"
        assert sched_locked["guard_rewritten"] is False
        assert sched_locked["skipped_locked_hours"] == [0, 1, 2, 3, 4, 5]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. A-5: Revisor Gate 1 Co-Sleeping, Multi-Char Speaker Labels & home_my_bedroom
# ---------------------------------------------------------------------------


@_SKIP_WITHOUT_RESPX
@pytest.mark.asyncio
async def test_a5_revisor_gate1_speaker_attribution_and_my_bedroom_revision(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, llm_client, ws_hub = await _setup_db_env(tmp_path)
    try:
        # Gate 1 must pass colloquial overnight / my-bedroom intents and keep blocking chitchat
        for phrase in (
            "今晚来我房间睡吧",
            "来我房间睡吧",
            "来我卧室聊会儿",
            "过来留宿吧",
            "一起睡吧",
            "今晚过夜好不好",
            "去我房里躲雨",
        ):
            assert needs_schedule_revision(phrase, ("客厅", "窗边卡座")) is True, f"Expected Gate 1 pass for {phrase!r}"

        for chitchat in ("今天天气真好呀", "哈哈笑死我了", "摸摸头", "多喝热水早点休息"):
            assert needs_schedule_revision(chitchat, ("客厅", "窗边卡座")) is False

        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_a', '林晚', '室友A', '林晚人设', '{"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?),
                  ('char_b', '苏禾', '室友B', '苏禾人设', '{"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?)
                """,
                (now_iso, now_iso, now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, sleep_state, input_epoch, mood_updated_at, updated_at)
                VALUES
                  ('char_a', 'home_living', '在客厅看书', 'planned', 'awake', 3, ?, ?),
                  ('char_b', 'home_living', '在客厅画画', 'planned', 'awake', 3, ?, ?)
                """,
                (now_iso, now_iso, now_iso, now_iso),
            )
            # Seed multi-character room conversation including user, char_a, char_b, and system_event
            await conn.execute(
                """
                INSERT INTO timeline_messages (seq, channel, room_key, room_id, sender_type, sender_id, visible_char_ids_json, content, created_at)
                VALUES
                  (1, 'in_person', 'room:home_living', 'home_living', 'system_event', 'system', '["char_a","char_b"]', '外面下起了小雪', ?),
                  (2, 'in_person', 'room:home_living', 'home_living', 'character', 'char_b', '["char_a","char_b"]', '我画完这幅草图就准备收工啦', ?),
                  (3, 'in_person', 'room:home_living', 'home_living', 'character', 'char_a', '["char_a","char_b"]', '我也刚泡好热可可', ?),
                  (4, 'in_person', 'room:home_living', 'home_living', 'user', 'user', '["char_a","char_b"]', '林晚，今晚来我房间睡吧', ?)
                """,
                (now_iso, now_iso, now_iso, now_iso),
            )
            for h in range(24):
                rid = "home_char_a_bedroom" if (h < 7 or h >= 22) else "home_living"
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, room_id, activity, detail_note,
                      companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', '2026-12-01', ?, ?, ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                    """,
                    (h, rid, "卧室休息" if h >= 22 else "客厅日常", now_iso),
                )

        svc = ScheduleService(db=db, settings=settings, llm_client=llm_client, ws_hub=ws_hub)
        captured_bodies: list[dict[str, Any]] = []

        # [STUB] HTTP response for schedule_revisor moving unlocked 22:00 & 23:00 to home_my_bedroom
        with respx.mock(assert_all_mocked=True, assert_all_called=True) as mock_http:
            def _handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                captured_bodies.append(body)
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=_sse_openai_json(
                        {
                            "should_revise": True,
                            "revisions": [
                                {
                                    "local_date": "2026-12-01",
                                    "hour": 22,
                                    "room_id": "home_my_bedroom",
                                    "activity": "在用户卧室一起聊天准备睡觉",
                                    "companion_with": ["user"],
                                    "reason": "用户邀请林晚今晚来自己房间一起睡",
                                },
                                {
                                    "local_date": "2026-12-01",
                                    "hour": 23,
                                    "room_id": "home_my_bedroom",
                                    "activity": "在用户卧室一起入睡",
                                    "companion_with": ["user"],
                                    "reason": "用户邀请林晚今晚来自己房间一起睡",
                                },
                            ],
                        }
                    ),
                )

            mock_http.post("http://cheap-util.test/v1/chat/completions").mock(side_effect=_handler)

            res = await svc.revise_from_interaction(
                "char_a",
                "林晚，今晚来我房间睡吧",
                trigger_message_id=4,
                expected_epoch=3,
                now=datetime(2026, 12, 1, 20, 15, tzinfo=TZ),
            )

        assert res["revised"] is True
        assert len(res["applied"]) == 2
        assert len(captured_bodies) == 1

        sys_msg = captured_bodies[0]["messages"][0]["content"]
        usr_msg = captured_bodies[0]["messages"][-1]["content"]

        # Verify true speaker labels — zero misattribution of char_b's speech to char_a!
        assert "系统事件: 外面下起了小雪" in usr_msg
        assert "苏禾: 我画完这幅草图就准备收工啦" in usr_msg
        assert "林晚: 我画完这幅草图就准备收工啦" not in usr_msg
        assert "林晚: 我也刚泡好热可可" in usr_msg
        assert "用户: 林晚，今晚来我房间睡吧" in usr_msg
        # Verify System Prompt contains multi-char scoping & home_my_bedroom overnight rule
        assert "多角色同场对话" in sys_msg
        assert "home_my_bedroom" in sys_msg

        # Verify DB updated 22:00 & 23:00 to home_my_bedroom with companion_with=['user']
        for hr in (22, 23):
            slot = await db.fetchone(
                "SELECT room_id, companion_with_json, status, source FROM schedule_slots "
                "WHERE character_id='char_a' AND local_date='2026-12-01' AND hour=?",
                (hr,),
            )
            assert slot is not None
            assert slot["room_id"] == "home_my_bedroom"
            assert json.loads(slot["companion_with_json"]) == ["user"]
            assert slot["status"] == "modified"
            assert slot["source"] == "user_interaction"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. A-6 (Schedule): force_unlocked=True Past Protection & Live State Sync
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a6_force_unlocked_protects_past_and_locked_and_syncs_current_state(tmp_path: Path) -> None:
    settings, db, _secrets, _wire, _llm_client, ws_hub = await _setup_db_env(tmp_path)
    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                VALUES ('char_a', '林晚', '室友A', '林晚人设', '{"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?)
                """,
                (now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, sleep_state, input_epoch, mood_updated_at, updated_at)
                VALUES ('char_a', 'home_living', '旧当前活动', 'planned', 'awake', 1, ?, ?)
                """,
                (now_iso, now_iso),
            )
            # Seed complete 24h schedule on today (2026-12-01) and tomorrow (2026-12-02)
            for target_d in ("2026-12-01", "2026-12-02"):
                for h in range(24):
                    status = "completed" if (target_d == "2026-12-01" and h == 9) else "planned"
                    receipt = "已确认喝完手冲咖啡" if (target_d == "2026-12-01" and h == 9) else None
                    locked = 1 if (target_d == "2026-12-01" and h == 16) else 0
                    rid = "bookstore_terrace" if locked else "home_living"
                    act = "用户锁定露台下午茶" if locked else f"旧活动_{h:02d}"
                    await conn.execute(
                        """
                        INSERT INTO schedule_slots (
                          character_id, local_date, hour, room_id, activity, detail_note,
                          companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                        )
                        VALUES ('char_a', ?, ?, ?, ?, '', '[]', ?, ?, 'daily_gen', ?, ?)
                        """,
                        (target_d, h, rid, act, status, receipt, locked, now_iso),
                    )

        new_day_payload = {
            "town_weather": "晴朗微风",
            "daily_outfit": "米白针织毛衣配浅棕长裙",
            "slots": _make_24h_slots(
                lambda h: "home_char_a_bedroom" if (h < 7 or h >= 23) else ("cafe_window" if h == 14 else "park_lake"),
                lambda h: "卧室安睡" if (h < 7 or h >= 23) else ("新当前窗边阅读" if h == 14 else f"新活动_{h:02d}"),
            ),
        }
        tomorrow_payload = {
            "town_weather": "冬日薄雾",
            "daily_outfit": "深蓝风衣配格纹围巾",
            "slots": _make_24h_slots(
                lambda h: "home_char_a_bedroom" if (h < 7 or h >= 23) else "bookstore_reading",
                lambda h: f"明日新活动_{h:02d}",
            ),
        }

        stub_llm = StubPlannerLLM([new_day_payload, tomorrow_payload])
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)

        now_dt = datetime(2026, 12, 1, 14, 30, tzinfo=TZ)
        regen_today = await svc.generate_daily_schedule(
            "char_a", local_date="2026-12-01", force_unlocked=True, now=now_dt
        )

        # Past hours 0..13 MUST be untouched (including completed status & execution_receipt at hour 9)
        assert regen_today["skipped_past_hours"] == list(range(14))
        assert regen_today["skipped_locked_hours"] == [16]

        slots_today = {s["hour"]: s for s in regen_today["slots"]}
        for h in range(14):
            assert slots_today[h]["room_id"] == "home_living", f"Past hour {h} was overwritten!"
            assert slots_today[h]["activity"] == f"旧活动_{h:02d}"
        assert slots_today[9]["status"] == "completed"
        assert slots_today[9]["execution_receipt"] == "已确认喝完手冲咖啡"

        # Locked future hour 16 MUST be untouched
        assert slots_today[16]["room_id"] == "bookstore_terrace"
        assert slots_today[16]["activity"] == "用户锁定露台下午茶"
        assert slots_today[16]["locked_by_user"] is True

        # Current hour 14 and unlocked future hours MUST be updated
        assert slots_today[14]["room_id"] == "cafe_window"
        assert slots_today[14]["activity"] == "新当前窗边阅读"
        assert slots_today[15]["room_id"] == "park_lake"
        assert slots_today[23]["room_id"] == "home_char_a_bedroom"

        # character_states MUST be synced immediately to current hour's updated slot!
        state = await db.fetchone(
            "SELECT room_id, activity_text, activity_basis, sleep_state FROM character_states WHERE character_id='char_a'"
        )
        assert state is not None
        assert state["room_id"] == "cafe_window"
        assert state["activity_text"] == "新当前窗边阅读"
        assert state["activity_basis"] == "planned"
        assert state["sleep_state"] == "awake"

        # character.moved WS event emitted for immediate map/sidebar refresh
        moved_events = [p for et, p in ws_hub.events if et == "character.moved"]
        assert len(moved_events) == 1
        assert moved_events[0]["from_room_id"] == "home_living"
        assert moved_events[0]["to_room_id"] == "cafe_window"
        assert moved_events[0]["to_place_id"] == "cafe"

        # Future date (2026-12-02) force_unlocked=True MUST regenerate ALL 0..23 unlocked hours & NOT touch live state
        ws_hub.events.clear()
        regen_tomorrow = await svc.generate_daily_schedule(
            "char_a", local_date="2026-12-02", force_unlocked=True, now=now_dt
        )
        assert regen_tomorrow["skipped_past_hours"] == []
        slots_tmrw = {s["hour"]: s for s in regen_tomorrow["slots"]}
        for h in range(24):
            assert slots_tmrw[h]["activity"] == f"明日新活动_{h:02d}"
        state_after_tmrw = await db.fetchone("SELECT room_id, activity_text FROM character_states WHERE character_id='char_a'")
        assert state_after_tmrw is not None
        assert state_after_tmrw["room_id"] == "cafe_window"
        assert state_after_tmrw["activity_text"] == "新当前窗边阅读"
        assert not any(et == "character.moved" for et, _ in ws_hub.events)

        # Locked current hour (14) must NOT overwrite character_states on force_unlocked=True
        slot_14 = next(s for s in regen_today["slots"] if s["hour"] == 14)
        await svc.patch_slot(slot_14["id"], {"locked_by_user": True}, now=now_dt)
        ws_hub.events.clear()
        stub_llm_locked_cur = StubPlannerLLM(
            [
                {
                    "town_weather": "晴朗微风",
                    "daily_outfit": "新穿搭",
                    "slots": _make_24h_slots(lambda h: "park_path", lambda h: f"尝试覆盖_{h:02d}"),
                }
            ]
        )
        svc_locked_cur = ScheduleService(db=db, settings=settings, llm_client=stub_llm_locked_cur, ws_hub=ws_hub)
        regen_locked_cur = await svc_locked_cur.generate_daily_schedule(
            "char_a", local_date="2026-12-01", force_unlocked=True, now=now_dt
        )
        assert 14 in regen_locked_cur["skipped_locked_hours"]
        state_locked = await db.fetchone("SELECT room_id, activity_text FROM character_states WHERE character_id='char_a'")
        assert state_locked is not None
        assert state_locked["room_id"] == "cafe_window"
        assert state_locked["activity_text"] == "新当前窗边阅读"
        assert not any(et == "character.moved" for et, _ in ws_hub.events)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. A-6 (Characters API): Lightweight default_routine Validation & Round-Trip
# ---------------------------------------------------------------------------


@_SKIP_WITHOUT_FASTAPI
def test_a6_characters_api_default_routine_validation_and_passthrough(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "char_api_data", admin_password="CharRoutinePassword!9")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.ensure_data_dirs()
        db = Database(settings.db_path)
        await db.connect()
        await run_migrations(db)
        secrets = SecretManager(settings.secret_path)
        auth_service = AuthService(db=db, settings=settings)
        await auth_service.ensure_password_initialized()
        app.state.container = AppContainer(
            settings=settings,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
        )
        try:
            yield
        finally:
            await db.close()

    test_app = FastAPI(lifespan=lifespan)

    @test_app.exception_handler(AppError)
    async def _handle_err(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    test_app.include_router(auth_api.router)
    test_app.include_router(characters_api.router)

    with TestClient(test_app) as client:
        login = client.post("/api/auth/login", json={"password": "CharRoutinePassword!9"})
        assert login.status_code == 200

        invalid_routines: list[tuple[str, dict[str, Any]]] = [
            ("nonexistent_bedroom", {"bedroom_room_id": "nonexistent_room_xyz"}),
            ("bedroom_non_str", {"bedroom_room_id": 12345}),
            ("favorite_room_missing", {"favorite_rooms": ["cafe_window", "ghost_room"]}),
            ("favorite_rooms_not_list", {"favorite_rooms": "cafe_window"}),
            ("favorite_rooms_non_str_elem", {"favorite_rooms": [123]}),
            ("favorite_rooms_blank_elem", {"favorite_rooms": ["   "]}),
            ("wake_hour_over_23", {"wake_hour": 25}),
            ("wake_hour_negative", {"wake_hour": -1}),
            ("wake_hour_bool", {"wake_hour": True}),
            ("wake_hour_string", {"wake_hour": "7"}),
            ("sleep_hour_over_23", {"sleep_hour": 24}),
            ("sleep_hour_bool", {"sleep_hour": False}),
            ("outfit_too_long", {"default_outfit": "裙" * 81}),
            ("outfit_non_str", {"default_outfit": ["长裙"]}),
        ]

        # Reject all invalid routines on POST /api/characters with HTTP 400
        for label, bad_routine in invalid_routines:
            resp = client.post(
                "/api/characters",
                json={
                    "id": f"bad_{label}",
                    "name": "测试角色",
                    "persona_text": "人设原文",
                    "default_routine": bad_routine,
                },
            )
            assert resp.status_code == 400, f"POST should return 400 for {label}, got {resp.status_code}: {resp.text}"
            err = resp.json()["error"]
            assert err["code"] == "ERR_INVALID_DEFAULT_ROUTINE"
            assert err["message"]

        # Create valid night-owl character with deduped favorite_rooms, 80-char outfit, and compatible extra keys
        outfit_80 = " 哥特黑红长裙配银色十字架吊坠" + "与蕾丝袖口" * 13  # exact 80 chars check below
        outfit_80 = outfit_80[:80]
        assert len(outfit_80) == 80
        valid_routine = {
            "bedroom_room_id": "home_char_b_bedroom",
            "favorite_rooms": ["cafe_window", "bookstore_reading", "cafe_window", "park_lake"],
            "wake_hour": 11,
            "sleep_hour": 2,
            "default_outfit": outfit_80,
            "slots": {"14": {"room_id": "cafe_window", "activity": "自定义下午茶"}},
            "hours": [{"hour": 20, "room_id": "home_living", "activity": "自定义追剧"}],
        }
        create_res = client.post(
            "/api/characters",
            json={
                "id": "char_night",
                "name": "夜羽",
                "persona_text": "夜羽人设原文",
                "default_routine": valid_routine,
            },
        )
        assert create_res.status_code == 201, create_res.text
        created_routine = create_res.json()["default_routine"]
        assert created_routine["bedroom_room_id"] == "home_char_b_bedroom"
        assert created_routine["favorite_rooms"] == ["cafe_window", "bookstore_reading", "park_lake"]
        assert created_routine["wake_hour"] == 11
        assert created_routine["sleep_hour"] == 2
        assert created_routine["default_outfit"] == outfit_80
        assert created_routine["slots"] == valid_routine["slots"]
        assert created_routine["hours"] == valid_routine["hours"]

        # Verify read-back via GET /api/characters
        list_res = client.get("/api/characters")
        assert list_res.status_code == 200
        fetched = next(c for c in list_res.json()["characters"] if c["id"] == "char_night")
        assert fetched["default_routine"] == created_routine

        # Reject invalid routine on PUT /api/characters/{id} without corrupting persisted data
        for label, bad_routine in invalid_routines[:6] + [("wake_25", {"wake_hour": 25}), ("outfit_81", {"default_outfit": "a" * 81})]:
            put_bad = client.put(
                "/api/characters/char_night",
                json={"default_routine": bad_routine},
            )
            assert put_bad.status_code == 400, f"PUT should return 400 for {label}, got {put_bad.status_code}"

        # Confirm previous valid routine was NOT corrupted by failed PUTs
        after_bad = next(c for c in client.get("/api/characters").json()["characters"] if c["id"] == "char_night")
        assert after_bad["default_routine"] == created_routine

        # Valid PUT clearing optional fields while preserving unknown slots key
        put_ok = client.put(
            "/api/characters/char_night",
            json={
                "default_routine": {
                    "bedroom_room_id": "",
                    "wake_hour": None,
                    "sleep_hour": None,
                    "favorite_rooms": [],
                    "default_outfit": "   ",
                    "slots": valid_routine["slots"],
                }
            },
        )
        assert put_ok.status_code == 200, put_ok.text
        cleared = put_ok.json()["default_routine"]
        assert cleared["bedroom_room_id"] is None
        assert cleared["wake_hour"] is None
        assert cleared["sleep_hour"] is None
        assert cleared["favorite_rooms"] == []
        assert cleared["default_outfit"] is None
        assert cleared["slots"] == valid_routine["slots"]


# ---------------------------------------------------------------------------
# 8. Moderation Refusal Logging & Automatic 1-Shot SFW Retry [STUB LLM]
# ---------------------------------------------------------------------------


_CPA_42_CHAR_REFUSAL = "抱歉，系统检测到您当前输入的信息存在敏感内容，我无法响应您的请求，请检查后重新输入。"

_LINXI_PROFILE = (
    "<Role_Profile>\n"
    "## 基本信息\n"
    "- 姓名：林汐\n"
    "- 身份与职业：夜猫子成人向插画师，平时宅在家里画奇幻插画，极度怕晒太阳，昼伏夜出经常熬夜到凌晨三点。\n"
    "- 穿搭风格：偏爱深蓝复古长裙、丝带颈饰与针织披肩。\n"
    "- 饮食与爱好：爱喝冰红茶和番茄汁，喜欢深夜在画板前听古典乐，刚参加完社区成人礼志愿活动。\n"
    "- 性格：嘴硬心软的宅系创作者，对阳光很敏感。\n"
    "## 亲密互动与隐私偏好\n"
    "- 含限制级与不可描述的私密亲密描写，属于 NSFW 成人内容。\n"
    "- 包含挑逗诱惑与大尺度露骨片段。\n"
    "</Role_Profile>\n"
    "<Output_Constraints>\n"
    "尾部约束不应出现"
)

_BAITAO_PROFILE = (
    "<Role_Profile>\n"
    "# 白桃\n"
    "- 外观与气质：海边小镇烘焙学徒，浅蓝短发，软乎乎且怕热（含限制级补充注释）。\n"
    "- 穿搭风格：常穿宽大的白色猫耳卫衣和软底拖鞋。\n"
    "- 性格与爱好：非常粘人爱撒娇、怕动脑、爱吃甜点奶油布丁，喜欢和室友日常拌嘴，平时可以自由支配时间窝在沙发看番。\n"
    "- 敏感偏好：包含擦边、露骨、大尺度与不可描述的亲密接触设定。\n"
    "- 扩展标记：标注了 adult-only、explicit、18+ 与香艳描写，以及自定义词星尘秘境与[custom+tag]。\n"
    "</Role_Profile>"
)


def test_sfw_sanitizer_and_refusal_preview_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RP_TOWN_EXTRA_SFW_KEYWORDS", raising=False)

    # _preview_llm_text flattens whitespace, truncates cleanly, and redacts accidental secrets
    raw_multiline = "  第一行\n\n  第二行   Bearer secret_token_1234567890   sk-testsecret9999  "
    preview = _preview_llm_text(raw_multiline, limit=160)
    assert "\n" not in preview
    assert "secret_token_1234567890" not in preview
    assert "sk-testsecret9999" not in preview
    assert "[REDACTED]" in preview
    assert len(_preview_llm_text("长文本" * 100, limit=30)) <= 30
    assert _preview_llm_text("") == ""

    # _is_moderation_refusal detects Chinese & English refusals without false positives on valid JSON
    assert _is_moderation_refusal(_CPA_42_CHAR_REFUSAL) is True
    assert _is_moderation_refusal("I cannot assist with this request because it violates content policy.") is True
    assert _is_moderation_refusal("抱歉，该内容违反安全政策，无法满足请求。") is True
    assert _is_moderation_refusal('{"town_weather": "晴", "slots": []}') is False
    assert _is_moderation_refusal("") is False

    # _sanitize_persona_for_sfw_retry keeps everyday cues (incl. 成人礼 / 对阳光很敏感 / 自由支配时间), drops unsafe sections & clauses
    linxi_raw = _extract_persona_profile(_LINXI_PROFILE)
    linxi_sfw = _sanitize_persona_for_sfw_retry(linxi_raw)
    for must_keep in ("夜猫子插画师", "深蓝复古长裙", "极度怕晒太阳", "熬夜到凌晨三点", "对阳光很敏感", "冰红茶", "成人礼"):
        assert must_keep in linxi_sfw, f"Expected daily cue {must_keep!r} kept in: {linxi_sfw}"
    for must_strip in ("成人向", "亲密互动", "隐私偏好", "限制级", "不可描述", "私密亲密", "NSFW", "挑逗诱惑", "大尺度", "露骨"):
        assert must_strip not in linxi_sfw, f"Expected unsafe term {must_strip!r} stripped from: {linxi_sfw}"

    baitao_raw = _extract_persona_profile(_BAITAO_PROFILE)
    baitao_sfw = _sanitize_persona_for_sfw_retry(baitao_raw)
    for must_keep in ("烘焙学徒", "浅蓝短发", "白色猫耳卫衣", "粘人爱撒娇", "怕动脑", "爱吃甜点", "和室友日常拌嘴", "自由支配时间"):
        assert must_keep in baitao_sfw, f"Expected daily cue {must_keep!r} kept in: {baitao_sfw}"
    for must_strip in (
        "限制级", "敏感偏好", "擦边", "露骨", "大尺度", "不可描述",
        "亲密接触", "adult-only", "explicit", "18+", "香艳",
    ):
        assert must_strip not in baitao_sfw, f"Expected unsafe term {must_strip!r} stripped from: {baitao_sfw}"

    # RP_TOWN_EXTRA_SFW_KEYWORDS dynamically filters custom keywords with regex metacharacters safely escaped
    monkeypatch.setenv("RP_TOWN_EXTRA_SFW_KEYWORDS", "星尘秘境；[custom+tag]")
    baitao_extra_sfw = _sanitize_persona_for_sfw_retry(baitao_raw)
    assert "烘焙学徒" in baitao_extra_sfw and "自由支配时间" in baitao_extra_sfw
    assert "星尘秘境" not in baitao_extra_sfw
    assert "[custom+tag]" not in baitao_extra_sfw
    monkeypatch.delenv("RP_TOWN_EXTRA_SFW_KEYWORDS", raising=False)

    # Pure unsafe or < 40 surviving chars returns empty string so short_bio + default_routine take over
    only_nsfw = "## 亲密互动\n包含 NSFW、18+、限制级、不可描述、露骨与挑逗诱惑描写。"
    assert _sanitize_persona_for_sfw_retry(only_nsfw) == ""


@pytest.mark.asyncio
async def test_planner_uncensored_normal_path_sends_verbatim_profile_single_call(tmp_path: Path) -> None:
    """[STUB] Uncensored model receives full verbatim Role_Profile on attempt 1 with zero SFW retry."""
    settings, db, _secrets, _wire, _llm_client, ws_hub = await _setup_db_env(tmp_path)
    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                VALUES ('char_linxi', '林汐', '昼伏夜出的夜猫子插画师', ?, '{"wake_hour":13,"sleep_hour":4,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?)
                """,
                (_LINXI_PROFILE, now_iso, now_iso),
            )

        valid_payload = {
            "town_weather": "冬夜微晴",
            "daily_outfit": "深蓝复古长裙配针织披肩与银饰",
            "slots": _make_24h_slots(
                lambda h: "home_char_a_bedroom" if 4 <= h < 13 else "home_living",
                lambda h: "拉紧窗帘补觉" if 4 <= h < 13 else "深夜画插画喝冰红茶",
            ),
        }
        stub_llm = StubPlannerLLM([valid_payload])
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)

        sched = await svc.generate_daily_schedule(
            "char_linxi", local_date="2026-12-02", now=datetime(2026, 12, 2, 15, 0, tzinfo=TZ)
        )

        assert len(stub_llm.calls) == 1, "Uncensored model must complete in 1 call with no SFW retry"
        assert sched["fallback_used"] is False
        assert sched["sfw_retry_used"] is False
        assert sched["daily_outfit"] == "深蓝复古长裙配针织披肩与银饰"

        first_prompt = stub_llm.calls[0]["messages"][-1]["content"]
        assert "角色核心人设：" in first_prompt
        assert "夜猫子成人向插画师" in first_prompt
        assert "角色日常画像（安全摘要）" not in first_prompt
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_planner_moderation_refusal_logs_preview_and_auto_sfw_retries_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """[STUB] 42-char moderation refusal logs raw_preview, retries once with SFW profile, succeeds."""
    settings, db, _secrets, _wire, _llm_client, ws_hub = await _setup_db_env(tmp_path)
    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                VALUES ('char_linxi', '林汐', '昼伏夜出的夜猫子插画师', ?, '{"wake_hour":13,"sleep_hour":4,"bedroom_room_id":"home_char_a_bedroom"}', 0, 1, ?, ?)
                """,
                (_LINXI_PROFILE, now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, sleep_state, input_epoch, mood_updated_at, updated_at)
                VALUES ('char_linxi', 'home_living', '画草图', 'planned', 'awake', 1, ?, ?)
                """,
                (now_iso, now_iso),
            )

        retry_ok_payload = {
            "town_weather": "初冬晴冷",
            "daily_outfit": "深蓝复古长裙配丝带颈饰与短靴",
            "slots": _make_24h_slots(
                lambda h: "home_char_a_bedroom" if 4 <= h < 13 else ("bookstore_reading" if h in (19, 20) else "home_living"),
                lambda h: "在专属卧室躲避阳光补觉" if 4 <= h < 13 else "喝冰红茶熬夜画奇幻插画",
            ),
        }
        # [STUB] Attempt 1 returns exact 42-char refusal; Attempt 2 (SFW retry) succeeds
        stub_llm = StubPlannerLLM([_CPA_42_CHAR_REFUSAL, retry_ok_payload])
        svc = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)

        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            sched = await svc.generate_daily_schedule(
                "char_linxi", local_date="2026-12-02", now=datetime(2026, 12, 2, 15, 0, tzinfo=TZ)
            )

        assert len(stub_llm.calls) == 2
        assert sched["fallback_used"] is False
        assert sched["sfw_retry_used"] is True
        assert sched["daily_outfit"] == "深蓝复古长裙配丝带颈饰与短靴"
        assert {s["hour"] for s in sched["slots"]} == set(range(24))

        # Attempt 1 sent verbatim profile; Attempt 2 sent SFW summary
        p1 = stub_llm.calls[0]["messages"][-1]["content"]
        p2 = stub_llm.calls[1]["messages"][-1]["content"]
        assert "角色核心人设：" in p1 and "夜猫子成人向插画师" in p1
        assert "角色日常画像（安全摘要）：" in p2
        assert "夜猫子插画师" in p2 and "深蓝复古长裙" in p2 and "极度怕晒太阳" in p2
        assert "成人向" not in p2 and "限制级" not in p2 and "NSFW" not in p2 and "挑逗诱惑" not in p2

        # Warning log explicitly includes raw_preview with the refusal text
        assert any(
            "raw_preview=" in rec.message and "抱歉，系统检测到您当前输入的信息存在敏感内容" in rec.message and "refusal=True" in rec.message
            for rec in caplog.records
        ), f"Expected refusal raw_preview log, got: {[r.message for r in caplog.records]}"

        # Also verify schedule_revisor logs refusal metadata without echoing raw model text (P1-03 privacy guard)
        caplog.clear()
        stub_revisor = StubPlannerLLM([_CPA_42_CHAR_REFUSAL])
        svc_rev = ScheduleService(db=db, settings=settings, llm_client=stub_revisor, ws_hub=ws_hub)
        with caplog.at_level(logging.WARNING, logger="app.world.schedule_service"):
            rev_res = await svc_rev.revise_from_interaction(
                "char_linxi",
                "今晚一起在客厅看电影吧",
                expected_epoch=1,
                now=datetime(2026, 12, 2, 21, 0, tzinfo=TZ),
            )
        assert rev_res["revised"] is False
        assert rev_res["skipped_reason"] == "llm_error"
        assert any(
            "schedule_revisor LLM call/parse failed" in rec.message
            and "refusal=True" in rec.message
            and "err_type=ValueError" in rec.message
            and f"raw_len={len(_CPA_42_CHAR_REFUSAL)}" in rec.message
            and "raw_preview=" not in rec.message
            and "抱歉，系统检测到您当前输入的信息存在敏感内容" not in rec.message
            for rec in caplog.records
        )

        # Also verify SFW retry + A-4 guard rewrite keeps SFW prompt (never re-injects raw NSFW profile) & caps at 3 calls
        bad_bedroom_after_sfw = {
            "town_weather": "初冬晴冷",
            "daily_outfit": "深蓝复古长裙",
            "slots": _make_24h_slots(
                lambda h: "home_my_bedroom" if 4 <= h < 13 else "home_living",
                lambda h: "补觉" if 4 <= h < 13 else "画插画",
            ),
        }
        stub_sfw_plus_guard = StubPlannerLLM([_CPA_42_CHAR_REFUSAL, bad_bedroom_after_sfw, retry_ok_payload])
        svc_combo = ScheduleService(db=db, settings=settings, llm_client=stub_sfw_plus_guard, ws_hub=ws_hub)
        sched_combo = await svc_combo.generate_daily_schedule(
            "char_linxi", local_date="2026-12-03", now=datetime(2026, 12, 2, 15, 0, tzinfo=TZ)
        )
        assert len(stub_sfw_plus_guard.calls) == 3
        assert sched_combo["fallback_used"] is False
        assert sched_combo["sfw_retry_used"] is True
        assert sched_combo["guard_rewritten"] is True
        guard_prompt = stub_sfw_plus_guard.calls[2]["messages"][-1]["content"]
        assert "角色日常画像（安全摘要）：" in guard_prompt
        assert "成人向" not in guard_prompt and "NSFW" not in guard_prompt
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_planner_three_stage_minimal_safe_retry_and_fallback_cap(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """[STUB] Verify 3-stage escalation: initial refusal -> SFW refusal -> minimal_safe_retry (no persona_text).

    - Stage 3 succeeds -> fallback_used=False, minimal_safe_retry_used=True, total 3 calls.
    - All 3 stages refuse -> capped at 3 calls (no infinite loop), fallback_used=True.
    - Stage 2 non-refusal network error -> skips Stage 3 (total 2 calls), fallback_used=True.
    """
    settings, db, _secrets, _wire, _llm_client, ws_hub = await _setup_db_env(tmp_path)
    try:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                VALUES ('char_baitao', '白桃', '爱穿白色猫耳卫衣的元气烘焙学徒室友', ?, '{"bedroom_room_id":"home_char_b_bedroom"}', 1, 1, ?, ?)
                """,
                (_BAITAO_PROFILE, now_iso, now_iso),
            )

        minimal_ok_payload = {
            "town_weather": "冬日暖阳",
            "daily_outfit": "白色宽大猫耳卫衣配淡蓝棉袜与软拖",
            "slots": _make_24h_slots(
                lambda h: "home_char_b_bedroom" if (h < 9 or h >= 23) else ("cafe_bar" if h in (15, 16) else "home_living"),
                lambda h: "在专属卧室抱被子睡懒觉" if (h < 9 or h >= 23) else "窝在客厅吃奶油布丁看番",
            ),
        }

        # Case A: Stage 1 refusal -> Stage 2 SFW refusal -> Stage 3 minimal_safe_retry succeeds!
        stub_three_stage_ok = StubPlannerLLM(
            [_CPA_42_CHAR_REFUSAL, _CPA_42_CHAR_REFUSAL, minimal_ok_payload]
        )
        svc_ok = ScheduleService(db=db, settings=settings, llm_client=stub_three_stage_ok, ws_hub=ws_hub)
        with caplog.at_level(logging.INFO, logger="app.world.schedule_service"):
            sched_ok = await svc_ok.generate_daily_schedule(
                "char_baitao", local_date="2026-12-02", now=datetime(2026, 12, 2, 10, 0, tzinfo=TZ)
            )

        assert len(stub_three_stage_ok.calls) == 3
        assert sched_ok["fallback_used"] is False
        assert sched_ok["sfw_retry_used"] is True
        assert sched_ok["minimal_safe_retry_used"] is True
        assert sched_ok["daily_outfit"] == "白色宽大猫耳卫衣配淡蓝棉袜与软拖"
        assert {s["hour"] for s in sched_ok["slots"]} == set(range(24))

        # Stage 3 prompt MUST omit persona_text body while keeping name, short_bio, bedroom & valid rooms
        p3 = stub_three_stage_ok.calls[2]["messages"][-1]["content"]
        assert "白桃" in p3
        assert "爱穿白色猫耳卫衣的元气烘焙学徒室友" in p3
        assert "home_char_b_bedroom" in p3
        assert "角色核心人设" not in p3
        assert "角色日常画像" not in p3
        assert "浅蓝短发" not in p3  # proves persona_text body was completely omitted!
        assert any("minimal_safe_retry" in r.message for r in caplog.records)

        # Case B: All 3 stages refuse -> strictly capped at 3 calls, degrades cleanly to fallback_used=True
        caplog.clear()
        stub_triple_refusal = StubPlannerLLM(
            [
                _CPA_42_CHAR_REFUSAL,
                "I cannot assist with this request due to safety policy.",
                _CPA_42_CHAR_REFUSAL,
            ]
        )
        svc_fail3 = ScheduleService(db=db, settings=settings, llm_client=stub_triple_refusal, ws_hub=ws_hub)
        with caplog.at_level(logging.WARNING, logger="app.world.schedule_service"):
            sched_fail3 = await svc_fail3.generate_daily_schedule(
                "char_baitao", local_date="2026-12-03", now=datetime(2026, 12, 2, 10, 0, tzinfo=TZ)
            )

        assert len(stub_triple_refusal.calls) == 3
        assert sched_fail3["fallback_used"] is True
        assert sched_fail3["sfw_retry_used"] is False
        assert sched_fail3["minimal_safe_retry_used"] is False
        assert {s["hour"] for s in sched_fail3["slots"]} == set(range(24))
        assert any("retrying once with SFW persona summary" in r.message for r in caplog.records)
        assert any("running minimal_safe_retry" in r.message for r in caplog.records)
        assert any("minimal_safe_retry failed" in r.message for r in caplog.records)

        # Case C: Stage 1 refusal + Stage 2 non-refusal network error -> skips Stage 3 (2 calls max), fallback_used=True
        caplog.clear()
        stub_refusal_then_err = StubPlannerLLM([_CPA_42_CHAR_REFUSAL, RuntimeError("upstream 502 timeout")])
        svc_net = ScheduleService(db=db, settings=settings, llm_client=stub_refusal_then_err, ws_hub=ws_hub)
        with caplog.at_level(logging.WARNING, logger="app.world.schedule_service"):
            sched_net = await svc_net.generate_daily_schedule(
                "char_baitao", local_date="2026-12-04", now=datetime(2026, 12, 2, 10, 0, tzinfo=TZ)
            )
        assert len(stub_refusal_then_err.calls) == 2
        assert sched_net["fallback_used"] is True
        assert sched_net["sfw_retry_used"] is False
        assert sched_net["minimal_safe_retry_used"] is False
        assert {s["hour"] for s in sched_net["slots"]} == set(range(24))
        assert any("SFW retry failed" in r.message and "upstream 502 timeout" in r.message for r in caplog.records)
    finally:
        await db.close()


def test_sfw_redos_guard_and_everyday_adult_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _SFW_INLINE_CREATOR_PREFIX_RE stays linear-time (<50ms on adversarial input) and keeps everyday words."""
    monkeypatch.delenv("RP_TOWN_EXTRA_SFW_KEYWORDS", raising=False)

    # 1. ReDoS regression guard: 4000 repeated prefixes without creator suffix must run well under 50ms
    adversarial = "r-18g " * 4000 + "!"
    t0 = time.perf_counter()
    subbed = _SFW_INLINE_CREATOR_PREFIX_RE.sub("", adversarial)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert subbed == adversarial
    assert elapsed_ms < 50.0, f"ReDoS regression: regex took {elapsed_ms:.2f}ms on adversarial input"

    t1 = time.perf_counter()
    _sanitize_sfw_text_segment(adversarial)
    seg_elapsed_ms = (time.perf_counter() - t1) * 1000.0
    assert seg_elapsed_ms < 50.0, f"ReDoS regression: sanitizer took {seg_elapsed_ms:.2f}ms"

    # Original creator-prefix stripping behavior preserved
    assert _SFW_INLINE_CREATOR_PREFIX_RE.sub("", "r-18g 限制级 插画师") == "插画师"
    assert _SFW_INLINE_CREATOR_PREFIX_RE.sub("", "夜猫子成人向漫画家") == "夜猫子漫画家"
    assert _SFW_INLINE_CREATOR_PREFIX_RE.sub("", "18+ nsfw 作品") == "作品"

    # 2. Everyday '成人' compounds must NOT be falsely stripped in headings or body clauses
    everyday_profile = (
        "## 成人票与周末出游\n"
        "- 计划：周末买了两张游乐园成人票，最喜欢成人之美，还收藏了经典小说成人版和成人礼纪念册。\n"
        "- 学习：偶尔旁听社区成人教育与成人大学公开课，平时也会整理画具。\n"
        "- 禁忌：包含成人内容与限制级描写。\n"
    )
    cleaned = _sanitize_persona_for_sfw_retry(everyday_profile)
    for must_keep in ("成人票", "成人之美", "成人版", "成人礼", "成人教育", "成人大学"):
        assert must_keep in cleaned, f"Everyday term {must_keep!r} was falsely stripped: {cleaned}"
    for must_strip in ("成人内容", "限制级"):
        assert must_strip not in cleaned, f"Unsafe term {must_strip!r} survived: {cleaned}"


@pytest.mark.asyncio
async def test_planner_stage3_minimal_safe_retry_honors_extra_sfw_keywords_on_short_bio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB] Stage 3 minimal_safe_retry applies RP_TOWN_EXTRA_SFW_KEYWORDS to short_bio."""
    settings, db, _secrets, _wire, _llm_client, ws_hub = await _setup_db_env(tmp_path)
    try:
        monkeypatch.setenv("RP_TOWN_EXTRA_SFW_KEYWORDS", "星尘秘境；禁忌徽章")
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_extra_1', '白桃', '爱逛星尘秘境的烘焙学徒，喜欢画画和做布丁', ?, '{"bedroom_room_id":"home_char_b_bedroom"}', 0, 1, ?, ?),
                  ('char_extra_2', '林汐', '禁忌徽章收藏家', ?, '{"bedroom_room_id":"home_char_a_bedroom"}', 1, 1, ?, ?)
                """,
                (_BAITAO_PROFILE, now_iso, now_iso, _LINXI_PROFILE, now_iso, now_iso),
            )

        ok_payload = {
            "town_weather": "晴冷微风",
            "daily_outfit": "白色针织毛衣配浅蓝围巾",
            "slots": _make_24h_slots(
                lambda h: "home_char_b_bedroom" if (h < 8 or h >= 23) else "home_living",
                lambda h: "卧室休息" if (h < 8 or h >= 23) else "画画做布丁",
            ),
        }

        # Case 1: short_bio mixes custom keyword clause + safe clause -> strips unsafe clause, keeps safe clause
        stub_partial = StubPlannerLLM([_CPA_42_CHAR_REFUSAL, _CPA_42_CHAR_REFUSAL, ok_payload])
        svc_partial = ScheduleService(db=db, settings=settings, llm_client=stub_partial, ws_hub=ws_hub)
        sched_partial = await svc_partial.generate_daily_schedule(
            "char_extra_1", local_date="2026-12-05", now=datetime(2026, 12, 5, 10, 0, tzinfo=TZ)
        )
        assert sched_partial["minimal_safe_retry_used"] is True
        p3_partial = stub_partial.calls[2]["messages"][-1]["content"]
        assert "星尘秘境" not in p3_partial
        assert "喜欢画画和做布丁" in p3_partial

        # Case 2: entire short_bio hits custom keyword -> degrades cleanly to '无'
        stub_full = StubPlannerLLM([_CPA_42_CHAR_REFUSAL, _CPA_42_CHAR_REFUSAL, ok_payload])
        svc_full = ScheduleService(db=db, settings=settings, llm_client=stub_full, ws_hub=ws_hub)
        sched_full = await svc_full.generate_daily_schedule(
            "char_extra_2", local_date="2026-12-05", now=datetime(2026, 12, 5, 10, 0, tzinfo=TZ)
        )
        assert sched_full["minimal_safe_retry_used"] is True
        p3_full = stub_full.calls[2]["messages"][-1]["content"]
        assert "禁忌徽章" not in p3_full
        assert "角色简介：无" in p3_full
    finally:
        await db.close()
